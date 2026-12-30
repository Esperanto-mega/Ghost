# Ghost

[English](README.md) · [简体中文](README.zh-CN.md) · [한국어](README.ko.md) · [日本語](README.ja.md)

Ghost is a generative recommender. Given a user's interactions in time order, it predicts the next item by spelling out its **semantic ID (SID)**, one token at a time. Popular items appear in many training histories, so their IDs can win even when a less frequent item fits the user better. Ghost addresses that bias in two places. It gives long-tail items IDs that express how they differ from related popular items, then trains the model to distinguish plausible alternatives when predicting the next item.

For a lightweight recommendation backbone trained from scratch, use the [small T5 version](#small-t5-backbone). It retains Ghost's SKT identifiers and AUO loss without loading pretrained language-model weights.

[NeurIPS 2026 paper · Towards Pareto Optimality in Popularity Debiasing for Generative Recommender Systems](https://neurips.cc/virtual/2026/poster/148459) · [arXiv preprint](https://arxiv.org/abs/2605.16825) · [Datasets](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6)

## How Ghost works, with two real items

These entries come from the released `Instruments` index. The raw ID is the key used to look up an item. The SID is the sequence the model generates.

| Raw ID | Item | Semantic ID |
| --- | --- | --- |
| 1635 | On-Stage MY320 microphone clip (head) | `<a_30><b_170><c_159><d_30><p_1>` |
| 4 | PylePro PDMIK4 dynamic microphone (tail) | `<a_30><b_170><c_159><d_30><e_143><f_232><p_1>` |

1. **Give related items a shared prefix with SKT.** Skeleton-founded tokenization first applies residual K-means to the text embeddings of frequently observed *head* items. Each *tail* item borrows the four-token prefix of its nearest head item. Two more tokens encode the difference between the tail embedding and the reconstruction of that prefix. The microphone above shares four tokens with the clip and adds `<e_143><f_232>`. A final `<p_…>` token distinguishes items that would otherwise have identical codes. [SKT implementation](RQ-KMeans/main.py)
2. **Teach the language model what the tokens mean.** The warm-up stage adds SID tokens to the vocabulary. Its five tasks connect item text with SIDs in both directions, combine item text and interaction history for recommendation, retrieve items from queries, and describe user preferences. [Warm-up code](warm_up.py)
3. **Distinguish competing items with AUO.** Asymmetric unlikelihood optimization raises the likelihood of the observed next item and penalizes tokens in a sampled alternative. The paper focuses on popular items competing with relevant tail targets. The released sampler builds pools in both directions, across the head/tail split. It retrieves up to 50 neighbors by embedding similarity, keeps K candidates with the shortest shared SID prefixes, and samples one per training example. [Negative sampling](data.py) · [Training loss](finetune.py)

![Head and tail hit rates, recommendation counts, and the gap across model sizes](https://github.com/user-attachments/assets/bdb38a11-58a0-4f78-935e-6a6485f7232f)

![Accuracy and fairness trade-offs alongside the SKT and AUO stages of Ghost](https://github.com/user-attachments/assets/84e07383-4620-4e64-9b76-42611b5ee52c)

## Inspect the data without a GPU

```bash
git clone --branch Astra-6.3-Impro https://github.com/Esperanto-mega/Ghost.git
cd Ghost
python3 - <<'PY'
import json
from pathlib import Path

data = Path("data/Instruments")
index = json.loads((data / "Instruments.RQK.index.json").read_text())
history = json.loads((data / "Instruments.inter.json").read_text())
print(len(index), len(history))
for item_id in ("1635", "4"):
    print(item_id, "".join(index[item_id]))
PY
```

The first line should read `9922 24772` for 9,922 items and 24,772 user histories. The next two lines reproduce the table above. The repository also includes `Games` and `Arts`. In each dataset directory, `*.inter.json` holds ordered interactions, `*.item.json` and `*.user.json` hold item text and user information, `*.RQK.index.json` maps raw IDs to SIDs, and `*.head.json` / `*.tail.json` list raw IDs by group. For next-item prediction, each user's penultimate interaction is held out for validation and the last for testing.

## Train and evaluate on Instruments

Run the commands below from the repository root. **With the released index, you can start at warm-up.** Stage 2 also needs item embeddings. If you want to build SIDs from your own embeddings, [rebuild the index](#rebuild) before warm-up. Both training stages and evaluation need the same index for a given run.

### 1. Prepare the environment and inputs

The supplied launchers use two BF16-capable NVIDIA GPUs on one machine, with one `torchrun` process per GPU. Training uses DeepSpeed ZeRO-2 and evaluation uses NCCL. On Linux, create a Python environment first.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install a CUDA build of PyTorch compatible with your driver in the active environment, then install the remaining dependencies. The example selects Transformers, Accelerate and PEFT versions for the Trainer API used here. The repository does not pin a full environment. On the default two-GPU setup, the check should print `2 True` (the count can be higher if more GPUs are visible). [PyTorch installation options](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "transformers==4.51.3" "peft==0.15.2" "accelerate==1.6.0" deepspeed numpy tqdm sentencepiece filelock
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

Choose a causal language model, such as [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). For Stage 2, prepare a floating-point matrix of shape **[number of items, embedding dimension]**, with row `i` holding the embedding of raw item ID `i`. The checkout includes the JSON data. Model weights and embeddings are separate inputs. The authors encode item text with the same model architecture as the backbone. SKT reads a NumPy `.npy` array with `np.load`. AUO reads a PyTorch tensor saved as `.pt` with `torch.load`.

<details>
<summary>Starting with just the JSON files? Encode titles and descriptions with Qwen.</summary>

This example writes both formats from one matrix. It truncates text to 256 tokens and mean-pools the final hidden states over non-padding tokens in raw ID order. These choices give you a runnable example and can produce different embeddings from those used in the paper.

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

data = Path("data/Instruments")
items = json.loads((data / "Instruments.item.json").read_text())
model_id = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
encoder = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda").eval()

rows = []
with torch.inference_mode():
    for start in range(0, len(items), 8):
        batch = [items[str(i)] for i in range(start, min(start + 8, len(items)))]
        texts = [item["title"] + "\n" + item["description"] for item in batch]
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to("cuda")
        hidden = encoder(**inputs, use_cache=False).last_hidden_state.float()
        mask = inputs.attention_mask.unsqueeze(-1)
        rows.append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
matrix = torch.cat(rows)
torch.save(matrix, data / "Instruments.item.embedding.pt")
np.save(data / "Instruments.item.embedding.npy", matrix.numpy())
PY
```

</details>

### 2. Warm up the model

Edit the assignment **inside** `stage_1.sh`. Use a model ID or a local directory containing its weights and tokenizer.

```bash
BASE_MODEL=Qwen/Qwen2.5-3B-Instruct
```

```bash
bash stage_1.sh
```

The launcher trains for four epochs and saves the model and expanded tokenizer to `./ckpt/Instruments/stage_1`.

### 3. Fine-tune with AUO

In `stage_2.sh`, set the warm-up checkpoint and the path to your embedding tensor.

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
EMBED_FILE=./data/Instruments/Instruments.item.embedding.pt
```

```bash
bash stage_2.sh
```

The default run trains for eight epochs and writes to `./ckpt/Instruments/stage_2`. `K=5` is the number of negative candidates retained per target. `ALPHA=0.1` weights the unlikelihood term.

By default, the first Stage 2 process builds the hard-negative pool in `./data/Instruments/.ghost-cache/`. Other processes that share the directory reuse the same ordered candidates. Every training example still draws a negative at random. Each process reads the embedding file to compute its hash. Changing the embedding bytes, ordered SID index, head split, K, retrieval width or cache version selects a new cache entry.

For a read-only dataset, run `NEGATIVE_CACHE_DIR=./ckpt/negative-cache bash stage_2.sh` to select a writable directory that supports file locks and atomic renames. To disable caching, use `NEGATIVE_CACHE_DIR=off bash stage_2.sh`. The equivalent option for `finetune.py` is `--negative_cache_dir`.

### 4. Evaluate and read the results

Fill in both assignments in `run_test_ddp.sh`. In the default full-model run, the evaluator loads the model and tokenizer from `CKPT_PATH`. The launcher also passes `BASE_MODEL`, which supplies the backbone weights when evaluating an adapter with `--lora`.

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
CKPT_PATH=./ckpt/Instruments/stage_2
```

```bash
bash run_test_ddp.sh
```

The launcher starts with **4 users per GPU and 20 beams per user**. It groups similar-length SeqRec histories on each rank and left-pads the prompts. If generation runs out of GPU memory, that rank halves its batch limit and retries with the same beam width. A single-user OOM stops the run.

Use `TEST_BATCH_SIZE=1 bash run_test_ddp.sh` for the previous single-user order. Direct calls to `test_ddp.py` still default to `--test_batch_size 1`. The evaluator prints the checkpoint's generation settings and preserves its sampling mode. If `do_sample` is enabled, changes to batch size, order or retries can change predictions even with the same seed.

The launcher writes `./ckpt/Instruments/stage_2/results.json`. Start with `mean_results`, the average over prompt templates (only template 0 by default). Individual scores are in `all_prompt_results`.

| Result field | What it tells you |
| --- | --- |
| `hit@10`, `ndcg@10` | Whether the actual next item appeared in the top ten, and how high it ranked. |
| `Head_hit@10`, `Tail_hit@10` | Hit rate grouped by the *target* item's popularity. Read the tail rate alongside the overall rate to see where accuracy gains occur. |
| `GU_tail@10`, `MGU@10` | Tail exposure in the top ten minus the tail share of training interactions. A negative gap indicates underexposure. MGU averages the absolute gaps for both groups, so values near zero indicate exposure close to the historical mix. |
| `ARP@10` | Mean training interaction count of the top-ten recommendations. Higher values indicate more popular recommendations. |

For a concrete comparison, the preprint reports a tail hit@10 of **0.0173** for Ghost and **0.0040** for LC-Rec on Instruments. Their overall hit@10 scores are **0.1017** and **0.1046**, respectively. Reading both columns shows the gain on rare targets and its cost in overall accuracy. [Table I of the preprint](https://arxiv.org/pdf/2605.16825#page=7)

## Small T5 backbone

[train_t5.py](train_t5.py) trains an encoder–decoder T5 on integer SID sequences, without natural-language prompts, a pretrained LM tokenizer, or pretrained recommendation-backbone weights. [t5_model.py](t5_model.py) implements the following dimensions from [TIGER, Section 4](https://arxiv.org/html/2305.05065#S4):

| Setting | Value |
| --- | --- |
| Encoder / decoder layers | 4 / 4 |
| Input / hidden dimension | 128 |
| Attention heads / per-head dimension | 6 / 64 |
| Feed-forward dimension / activation | 1024 / ReLU |
| Dropout | 0.1 |
| Vocabulary | Observed SKT tokens + 2,000 hashed user tokens + PAD and EOS |
| Input | Hashed user token, up to 20 recent items' SIDs, EOS |
| Target | Next item's complete variable-length SID, EOS |

The vocabulary is built from the supplied index and saved in the model configuration. Training, resume, and evaluation check the index fingerprint to prevent silently changing the item-to-SID mapping. User hashing is deterministic across processes. Parameter count is printed at startup; it depends on the SID vocabulary. These are the paper's stated dimensions implemented in Hugging Face T5, not a claim to reproduce the paper's reported 13M parameter count or recommendation scores.

**Inputs.** Reuse `*.inter.json`, `*.RQK.index.json`, `*.head.json`, and the item embedding tensor used by Ghost's AUO sampler. The released SKT index remains unchanged, including its longer tail-item identifiers. Embeddings are an offline input for candidate construction, not the trainable recommendation backbone. No item text is encoded during T5 training. A new text encoder or newly built index is a separate experimental change.

Install PyTorch 2.4 or later for your hardware, then the T5 training dependencies:

```bash
python -m pip install "transformers==4.51.3" "accelerate==1.6.0" numpy tqdm filelock
```

Train on one GPU from the repository root:

```bash
python train_t5.py \
    --dataset Instruments --data_path ./data \
    --embed_file ./data/Instruments/Instruments.item.embedding.pt \
    --output_dir ./ckpt/Instruments/t5 \
    --per_device_batch_size 256 --max_steps 200000 \
    --ul_alpha 0.1 --negative_k 5 --bf16
```

Omit `--bf16` on hardware without BF16 support; `--use_cpu` enables CPU smoke runs. The index, interactions and head split default to `<data_path>/<dataset>/<dataset>.{RQK.index,inter,head}.json`; override `--index_file`, `--inter_file` or `--head_items` when needed. An NLL-only ablation runs with `--ul_alpha 0` and does not require `--embed_file`. The T5 path trains next-item prediction directly and does not use the LLM's text/SID warm-up tasks.

AUO uses the existing cached head-to-tail and tail-to-head candidate pools, sampling one negative per training example. The loss is positive token-mean NLL plus `ul_alpha` times negative token-mean unlikelihood, including EOS and excluding padding. Histories are encoded once for each positive/negative pair; only the short decoder targets are expanded. The loss uses independent token means per microbatch, as in the existing Ghost trainer.

The default optimizer is Adafactor with an explicit learning rate. The schedule follows TIGER's stated recipe: 0.01 for the first 10,000 optimizer steps, followed by inverse-square-root decay. Default training length is 200,000 steps; TIGER used 100,000 for Toys. Ghost's AUO and variable SID lengths remain adaptations, and validation NLL selects the best checkpoint here. Checkpoints are evaluated/saved every 2,000 steps by default (`--save_steps`), with two checkpoints retained. Final weights and configuration are written to `--output_dir`.

For two GPUs and the same global batch size of 256, use 128 examples per device:

```bash
torchrun --standalone --nproc_per_node=2 train_t5.py \
    --dataset Instruments --data_path ./data \
    --embed_file ./data/Instruments/Instruments.item.embedding.pt \
    --output_dir ./ckpt/Instruments/t5 \
    --per_device_batch_size 128 --max_steps 200000 --bf16
```

To resume, repeat the training command with `--resume_from_checkpoint ./ckpt/Instruments/t5/checkpoint-2000`. Keep the same index, history limit, AUO weight, batch configuration and input files. `--max_steps` is the total step budget, not the number of additional steps. The global batch size is `per_device_batch_size × number_of_processes × gradient_accumulation_steps`. Trainer prefetches examples before restoring RNG state on resume, so sampled AUO negatives can differ from an uninterrupted run; bitwise equivalence is not guaranteed.

Evaluate with [test_t5.py](test_t5.py):

```bash
python test_t5.py \
    --dataset Instruments --data_path ./data \
    --ckpt_path ./ckpt/Instruments/t5 \
    --test_batch_size 64 --num_beams 20
```

The evaluator uses full-catalog, deterministic beam search constrained to the supplied SID trie, with `length_penalty=1.0` by default. This is distinct from the LLM evaluator's default unconstrained decoding; use the same decoding protocol when comparing backbones. EOS is valid after complete head or tail SIDs, and predictions are deduplicated before scoring. Previously interacted items remain eligible. The split is chronological leave-one-out: training excludes the last two interactions, validation predicts the penultimate item, and testing predicts the last. `--split valid` evaluates the validation targets.

Results are saved to `<ckpt_path>/results_t5_test.json`. `mean_results` includes Recall@5/10 (also named `hit@5/10`), NDCG@5/10, head/tail hit rates, MGU and ARP. The same command supports `torchrun --standalone --nproc_per_node=2`; evaluation shards never pad or duplicate users. Set `--device cpu` for CPU evaluation. For CPU training under `torchrun`, also set `ACCELERATE_TORCH_DEVICE=cpu` with `--use_cpu`: this avoids Accelerate 1.6 passing `cpu:0` to the optimizer-state loader on resume. Standard `AutoModelForSeq2SeqLM.from_pretrained(checkpoint)` can load the saved weights; use `GhostT5ForConditionalGeneration` when continuing AUO training.

Validation used PyTorch 2.5.1, Transformers 4.51.3 and Accelerate 1.6.0 on CPU. All 21 regression tests passed. A two-step NLL smoke run loaded the released Instruments data (131,837 training examples): the model has 4,914,560 parameters and 3,554 vocabulary entries. Two-process AUO training, gradient checkpointing and resume passed with a synthetic fixture; single-process and two-process evaluation metrics matched on an uneven three-user split, and an empty evaluation shard also completed. Synthetic-fixture scores and short smoke runs are not recommendation-quality measurements.

This path removes the large pretrained backbone, language vocabulary, instruction tokens, and duplicate history encoding for AUO. Actual throughput, peak GPU memory, and accuracy still need measurement on the target dataset and hardware.

## Training and evaluation performance

| Path | What changes on this branch |
| --- | --- |
| [Training loss](response_model.py) | With Qwen2 and `--only_train_response`, both stages apply the full vocabulary projection only at supervised positions. The checkpoint loads with `AutoModelForCausalLM`. |
| [Stage 2 batches](collator.py) | [Group training histories by length](length_sampler.py). For SeqRec with the Qwen2 fast tokenizer and added SID tokens, encode each prompt once and append cached positive and negative SID tokens plus EOS. Other response formats use full-text tokenization. |
| [Evaluation](test_ddp.py) | Without `--filter_items`, decode only the generated suffix of the highest-ranked beams needed by all metrics (10 by default) and skip per-step vocabulary score storage. Filtering retains all candidates and scores for reranking. Each rank accumulates metrics locally and reduces once per prompt template. |

Run the offline regression suite from the repository root with the T5 dependencies above and `peft==0.15.2` for the existing LLM tests. The tests use local fixtures and randomly initialized tiny Qwen2 and T5 models. T5 checks cover token-mean losses and gradients, variable-length SID generation, checkpoint reload, and training resume with gradient checkpointing.

```bash
python -m unittest discover -s tests -v
```

### Measurements on Instruments

These checks used macOS arm64, PyTorch 2.5.1, Transformers 4.51.3 and the Qwen2.5-3B-Instruct tokenizer. The CPU timings used one Torch thread with tokenizer parallelism disabled and synthetic FP32 embeddings of shape `[9922, 2048]` (seed 42).

| Check | Reference | Optimized | Scope |
| --- | ---: | ---: | --- |
| Stage 2 collation, 8 pairs | 4.41 ms | 1.04 ms | Median of five runs over 256 prebuilt batches. All six tensors matched [the previous implementation](https://github.com/Esperanto-mega/Ghost/commit/3b444d0a41b0618bf707214826b5075614327654). |
| Negative pool, K = 5 | 420 ms | 45 ms | Median of three builds versus three cache hits including hashing. All 9,922 ordered candidate lists matched. |
| Padding in evaluation prompts | 25.29% | 0.29% | Same 24,772 users, template 0, two simulated shards and batch size 4 in both cases. Compared shuffled and length-grouped batches. |

For 20 beams, 10 generated tokens and 153,217 vocabulary entries, the omitted FP32 score history would occupy about **116.9 MiB per user**. Earlier EOS reduces that amount.

A two-process CPU check with fixed candidates matched the previous evaluator's metrics with filtering both on and off, including an empty shard. End-to-end GPU throughput, peak memory and recommendation quality still need measurement on the target hardware and checkpoint.

<a id="rebuild"></a>

## Optional: rebuild the split and semantic IDs

1. To recompute the split, run the command below. It takes the catalog IDs from the existing index and counts only training interactions. Items whose count is **strictly above** the 80th-percentile threshold among observed items form the head. The rest of the catalog forms the tail. This rewrites `Instruments.head.json` and `Instruments.tail.json`.

```bash
(cd data/process && python process_head-tail.py)
```

2. Run SKT on the `.npy` matrix. This command saves a separate index so the released one is available for comparison. You can also fill in `--data_path` and the output path in `RQ-KMeans/run.sh` and launch it from `RQ-KMeans/`. The SKT script calls `GroupBy.count()`, an API available in Polars 1.x.

```bash
python -m pip install "polars>=1,<2" k-means-constrained
python RQ-KMeans/main.py \
    --data_path data/Instruments/Instruments.item.embedding.npy \
    --head_file data/Instruments/Instruments.head.json \
    --tail_file data/Instruments/Instruments.tail.json \
    --output_path data/Instruments/Instruments.rebuilt.index.json \
    --head_depth 4 --tail_depth 2
```

3. Set `INDEX=./data/Instruments/Instruments.rebuilt.index.json` in `stage_1.sh`, `stage_2.sh`, and `run_test_ddp.sh` before starting warm-up. To use `Games` or `Arts`, change `DATASET` and every hard-coded `Instruments` path, including the split files, embeddings, checkpoints, and results. For a single GPU with sufficient memory, set both `CUDA_VISIBLE_DEVICES=0` and `--nproc_per_node=1` in all three launchers.

## Citation

The conference paper and the preprint have different titles. The BibTeX below cites the preprint. [NeurIPS 2026 conference version](https://neurips.cc/virtual/2026/poster/148459) · [arXiv:2605.16825](https://arxiv.org/abs/2605.16825)

```bibtex
@article{yin2026echoes,
  title={Echoes in Filter Bubble: Diagnosing and Curing Popularity Bias in Generative Recommenders},
  author={Yin, Jun and Zhu, Bangguo and Huo, Peng and Liu, Ruochen and Chen, Hao and Wang, Senzhang and Pan, Shirui and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2605.16825},
  year={2026}
}
```

## Get in touch

If you find Ghost useful, please give the repository a free [star](https://github.com/Esperanto-mega/Ghost). For questions or suggestions, [open an issue](https://github.com/Esperanto-mega/Ghost/issues) or reach the authors at [Junmay.yin@connect.polyu.hk](mailto:Junmay.yin@connect.polyu.hk) or [8210231122@csu.edu.cn](mailto:8210231122@csu.edu.cn).
