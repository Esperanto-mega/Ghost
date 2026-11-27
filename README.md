# Ghost

[English](README.md) · [简体中文](README.zh-CN.md) · [한국어](README.ko.md) · [日本語](README.ja.md)

Ghost is a generative recommender. Given a user's interactions in time order, it predicts the next item by spelling out its **semantic ID (SID)**, one token at a time. Popular items appear in many training histories, so their IDs can win even when a less frequent item fits the user better. Ghost addresses that bias in two places. It gives long-tail items IDs that express how they differ from related popular items, then trains the model to distinguish plausible alternatives when predicting the next item.

[NeurIPS 2026 paper · Towards Pareto Optimality in Popularity Debiasing for Generative Recommender Systems](https://neurips.cc/virtual/2026/poster/148459) · [arXiv preprint](https://arxiv.org/abs/2605.16825) · [Datasets](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6)

## How Ghost works, with two real items

These entries come from the released `Instruments` index. The raw ID is the key used to look up an item. The SID is the sequence the model generates.

| Raw ID | Item | Semantic ID |
| --- | --- | --- |
| 1635 | On-Stage MY320 microphone clip (head) | `<a_30><b_170><c_159><d_30><p_1>` |
| 4 | PylePro PDMIK4 dynamic microphone (tail) | `<a_30><b_170><c_159><d_30><e_143><f_232><p_1>` |

1. **Give related items a shared prefix with SKT.** Skeleton-founded tokenization first applies residual K-means to the text embeddings of frequently observed *head* items. Each *tail* item borrows the four-token prefix of its nearest head item. Two more tokens encode the difference between the tail embedding and the reconstruction of that prefix. The microphone above shares four tokens with the clip and adds `<e_143><f_232>`. A final `<p_…>` token distinguishes items that would otherwise have identical codes. [SKT implementation](https://github.com/Esperanto-mega/Ghost/blob/main/RQ-KMeans/main.py)
2. **Teach the language model what the tokens mean.** The warm-up stage adds SID tokens to the vocabulary. Its five tasks connect item text with SIDs in both directions, combine item text and interaction history for recommendation, retrieve items from queries, and describe user preferences. [Warm-up code](https://github.com/Esperanto-mega/Ghost/blob/main/warm_up.py)
3. **Distinguish competing items with AUO.** Asymmetric unlikelihood optimization raises the likelihood of the observed next item and penalizes tokens in a sampled alternative. The paper focuses on popular items competing with relevant tail targets. The released sampler builds pools in both directions, across the head/tail split. It retrieves up to 50 neighbors by embedding similarity, keeps K candidates with the shortest shared SID prefixes, and samples one per training example. [Negative sampling](https://github.com/Esperanto-mega/Ghost/blob/main/data.py) · [Training loss](https://github.com/Esperanto-mega/Ghost/blob/main/finetune.py)

![Head and tail hit rates, recommendation counts, and the gap across model sizes](https://github.com/user-attachments/assets/bdb38a11-58a0-4f78-935e-6a6485f7232f)

![Accuracy and fairness trade-offs alongside the SKT and AUO stages of Ghost](https://github.com/user-attachments/assets/84e07383-4620-4e64-9b76-42611b5ee52c)

## Inspect the data without a GPU

```bash
git clone https://github.com/Esperanto-mega/Ghost.git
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

Install a CUDA build of PyTorch compatible with your driver in the active environment, then install the remaining dependencies. The example selects Transformers and PEFT versions for the Trainer API used here. The repository does not pin a full environment. On the default two-GPU setup, the check should print `2 True` (the count can be higher if more GPUs are visible). [PyTorch installation options](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "transformers==4.51.3" "peft==0.15.2" accelerate deepspeed numpy tqdm sentencepiece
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

### 4. Evaluate and read the results

Fill in both assignments in `run_test_ddp.sh`. In the default full-model run, the evaluator loads the model and tokenizer from `CKPT_PATH`. The launcher also passes `BASE_MODEL`, which supplies the backbone weights when evaluating an adapter with `--lora`.

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
CKPT_PATH=./ckpt/Instruments/stage_2
```

```bash
bash run_test_ddp.sh
```

The launcher predicts SIDs with 20 beams and writes `./ckpt/Instruments/stage_2/results.json`. Start with `mean_results`, the average over prompt templates (only template 0 by default). Individual scores are in `all_prompt_results`.

| Result field | What it tells you |
| --- | --- |
| `hit@10`, `ndcg@10` | Whether the actual next item appeared in the top ten, and how high it ranked. |
| `Head_hit@10`, `Tail_hit@10` | Hit rate grouped by the *target* item's popularity. Read the tail rate alongside the overall rate to see where accuracy gains occur. |
| `GU_tail@10`, `MGU@10` | Tail exposure in the top ten minus the tail share of training interactions. A negative gap indicates underexposure. MGU averages the absolute gaps for both groups, so values near zero indicate exposure close to the historical mix. |
| `ARP@10` | Mean training interaction count of the top-ten recommendations. Higher values indicate more popular recommendations. |

For a concrete comparison, the preprint reports a tail hit@10 of **0.0173** for Ghost and **0.0040** for LC-Rec on Instruments. Their overall hit@10 scores are **0.1017** and **0.1046**, respectively. Reading both columns shows the gain on rare targets and its cost in overall accuracy. [Table I of the preprint](https://arxiv.org/pdf/2605.16825#page=7)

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
