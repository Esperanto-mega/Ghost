# Ghost

[English](README.md) · [简体中文](README.zh-CN.md) · [한국어](README.ko.md) · [日本語](README.ja.md)

Ghost 是一个生成式序列推荐模型。给定用户按时间排列的商品交互记录，它逐个生成 token，拼出用户下一件可能感兴趣的商品的**语义 ID（SID）**。热门商品在训练中反复出现，即使一件长尾商品更符合用户的兴趣，模型也容易生成更熟悉的热门商品 ID。Ghost 从两个地方入手缓解这种偏差：给长尾商品设计能体现其差异的 ID，再教模型在预测下一件商品时区分容易混淆的候选项。

[NeurIPS 2026 论文 · Towards Pareto Optimality in Popularity Debiasing for Generative Recommender Systems](https://neurips.cc/virtual/2026/poster/148459) · [arXiv 预印本](https://arxiv.org/abs/2605.16825) · [实验数据](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6)

## 从两件商品看懂 Ghost

下面是仓库 `Instruments` 索引中的两个真实条目。左侧是查数据用的原始 ID，右侧是模型实际生成的序列。

| 原始 ID | 商品 | 语义 ID |
| --- | --- | --- |
| 1635 | On-Stage MY320 麦克风夹（头部） | `<a_30><b_170><c_159><d_30><p_1>` |
| 4 | PylePro PDMIK4 动圈麦克风（长尾） | `<a_30><b_170><c_159><d_30><e_143><f_232><p_1>` |

1. **SKT 为商品编码。** 先对头部商品的文本向量做残差 K-Means，得到四个 token 组成的“骨架”。每件长尾商品沿用向量最相近的头部商品的骨架，再用两个 token 编码自己与该骨架重建向量之间的差异。所以上例共享前四个 token，麦克风多出 `<e_143><f_232>`。最后的 `<p_…>` 用于区分编码相同的商品。[SKT 实现](https://github.com/Esperanto-mega/Ghost/blob/main/RQ-KMeans/main.py)
2. **预热让语言模型学会使用 SID。** 第一阶段把索引中的新 token 加入词表，用商品文本与 SID 互译、结合文本和历史做推荐、商品检索、用户偏好描述等任务，把新 token 和商品含义联系起来。[预热代码](https://github.com/Esperanto-mega/Ghost/blob/main/warm_up.py)
3. **AUO 教模型区分相似商品。** 第二阶段既提高真实下一件商品的生成概率，也降低模型生成选定负例 token 的概率。论文关注长尾目标受到热门商品挤压的问题。发布的采样代码会为头部和长尾目标分别从另一组找负例：先取文本向量最相近的至多 50 件商品，再优先保留 SID 公共前缀较短的 K 件，每个训练样本随机抽一件。[负例采样](https://github.com/Esperanto-mega/Ghost/blob/main/data.py) · [训练损失](https://github.com/Esperanto-mega/Ghost/blob/main/finetune.py)

![头部与长尾商品的命中率、推荐数量，以及随模型规模变化的差距](https://github.com/user-attachments/assets/bdb38a11-58a0-4f78-935e-6a6485f7232f)

![整体效果、长尾效果与公平性的权衡，以及 Ghost 的 SKT 和 AUO 流程](https://github.com/user-attachments/assets/84e07383-4620-4e64-9b76-42611b5ee52c)

## 先看一眼数据（无需 GPU）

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

第一行应输出 `9922 24772`，即 9,922 件商品、24,772 条用户序列。后两行对应上表。仓库也附带 `Games` 和 `Arts`。每个数据集目录下，`*.inter.json` 保存有序交互，`*.item.json` 和 `*.user.json` 保存商品文本与用户偏好等信息，`*.RQK.index.json` 将原始 ID 映射为 SID，`*.head.json` 和 `*.tail.json` 列出两组商品的原始 ID。序列推荐保留每位用户的倒数第二次交互做验证，最后一次做测试。

## 在 Instruments 上训练与评估

以下命令从仓库根目录运行。**使用随仓库发布的索引可以直接预热**；第二阶段还需要商品向量。如果要用自己的向量从头构建 SID，请在预热前完成[重建索引](#rebuild)。同一次实验的两个训练阶段和评估都要使用同一份索引。

### 1. 准备环境与输入

默认启动脚本在一台机器上使用两张支持 BF16 的 NVIDIA GPU，以 `torchrun` 启动两个进程。训练使用 DeepSpeed ZeRO-2，评估使用 NCCL。可在 Linux 的 Python 虚拟环境中安装依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

先在已激活的环境里安装与 GPU 驱动匹配的 CUDA 版 PyTorch，再安装其余依赖。下面给出一组使用仓库所需 Trainer 接口的 Transformers 和 PEFT 版本；仓库没有锁定完整运行环境。默认双卡配置下，检查命令应打印 `2 True`（可见 GPU 更多时，第一项相应增大）。[PyTorch 安装选项](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "transformers==4.51.3" "peft==0.15.2" accelerate deepspeed numpy tqdm sentencepiece
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

准备一个因果语言模型，例如 [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)。第二阶段还要准备浮点型商品向量矩阵，形状为 **[商品数, 向量维度]**，第 `i` 行必须对应原始商品 ID `i`。仓库提供 JSON 数据，向量和模型权重需另行准备。论文使用与主干模型同架构的编码器提取商品特征。SKT 用 `np.load` 读取 `.npy`，AUO 用 `torch.load` 读取保存为 `.pt` 的张量。

<details>
<summary>手头只有 JSON？用 Qwen 从标题和描述生成两种格式的商品向量</summary>

下面是可运行的替代示例。它将文本截断至 256 个 token，对最后一层的非填充位置取均值，按原始 ID 顺序写出矩阵。这些是示例选取的编码参数，生成的向量可能与论文实验不同。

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

### 2. 预热模型

编辑 `stage_1.sh` 内的赋值，填入模型 ID 或含权重和 tokenizer 的本地目录。

```bash
BASE_MODEL=Qwen/Qwen2.5-3B-Instruct
```

```bash
bash stage_1.sh
```

脚本默认运行 4 个 epoch，把扩展过词表的 tokenizer 和模型写入 `./ckpt/Instruments/stage_1`。

### 3. 运行 AUO 微调

在 `stage_2.sh` 中填写上一步的输出和自己的向量路径。

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
EMBED_FILE=./data/Instruments/Instruments.item.embedding.pt
```

```bash
bash stage_2.sh
```

默认训练 8 个 epoch，输出到 `./ckpt/Instruments/stage_2`。`K=5` 是每个目标保留的负例候选数，`ALPHA=0.1` 是 unlikelihood 损失的权重。

### 4. 评估并读懂结果

在 `run_test_ddp.sh` 中填好以下两项。默认评估直接从 `CKPT_PATH` 加载完整模型和 tokenizer；脚本也会将 `BASE_MODEL` 作为参数传入，加上 `--lora` 评估适配器时才会用它加载主干权重。

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
CKPT_PATH=./ckpt/Instruments/stage_2
```

```bash
bash run_test_ddp.sh
```

脚本使用 20 路束搜索预测 SID，将结果写入 `./ckpt/Instruments/stage_2/results.json`。先看 `mean_results`（各提示模板的均值，默认仅用模板 0），单个模板的分数在 `all_prompt_results` 中。

| 结果字段 | 如何解读 |
| --- | --- |
| `hit@10`、`ndcg@10` | 前十项是否命中真实下一件商品，以及命中的位置有多靠前。 |
| `Head_hit@10`、`Tail_hit@10` | 按真实目标所属组分别计算命中率。对照整体命中率和长尾命中率，可以看出改进落在哪组。 |
| `GU_tail@10`、`MGU@10` | 前者是长尾商品在推荐列表中的占比减去其在训练历史中的交互占比，负值表示曝光不足。后者取两组差值绝对值的平均，越接近零，两组曝光越接近历史分布。 |
| `ARP@10` | 前十个推荐位置上商品的平均训练交互次数，数值越大表示推荐越偏向热门商品。 |

以预印本的 Instruments 实验为例，Ghost 和 LC-Rec 的长尾 hit@10 分别为 **0.0173** 和 **0.0040**，整体 hit@10 分别为 **0.1017** 和 **0.1046**。两列放在一起看，就能看出长尾商品的命中率提高了多少，以及整体命中率为此付出的代价。[预印本表 I](https://arxiv.org/pdf/2605.16825#page=7)

<a id="rebuild"></a>

## 可选：重新划分头尾并构建 SID

1. 若要重新划分，运行下面的命令。脚本用已有索引的键确定商品全集，仅在训练交互中统计频次。出现次数**严格高于**已出现商品频次第 80 百分位阈值的商品归为头部，其余归为长尾。命令会重写 `Instruments.head.json` 和 `Instruments.tail.json`。

```bash
(cd data/process && python process_head-tail.py)
```

2. 准备上述 `.npy` 矩阵后运行 SKT。这里另存索引以保留发布版本。也可以在 `RQ-KMeans/run.sh` 填好 `--data_path` 和输出路径后，在 `RQ-KMeans/` 下运行它。 SKT 脚本使用 Polars 1.x 中的 `GroupBy.count()` 接口。

```bash
python -m pip install "polars>=1,<2" k-means-constrained
python RQ-KMeans/main.py \
    --data_path data/Instruments/Instruments.item.embedding.npy \
    --head_file data/Instruments/Instruments.head.json \
    --tail_file data/Instruments/Instruments.tail.json \
    --output_path data/Instruments/Instruments.rebuilt.index.json \
    --head_depth 4 --tail_depth 2
```

3. 在 `stage_1.sh`、`stage_2.sh` 和 `run_test_ddp.sh` 中都将 `INDEX` 指向 `./data/Instruments/Instruments.rebuilt.index.json`，然后从预热开始训练。切换到 `Games` 或 `Arts` 时，除了 `DATASET`，还要替换脚本中所有写死的 `Instruments` 路径，包括头尾文件、向量、检查点和结果文件。若只用一张 GPU，则在三个启动脚本中同时改为 `CUDA_VISIBLE_DEVICES=0` 和 `--nproc_per_node=1`，并确保显存足够。

## 引用

会议版与预印本采用不同标题。下方保留预印本的 BibTeX。[NeurIPS 2026 会议版](https://neurips.cc/virtual/2026/poster/148459) · [arXiv:2605.16825](https://arxiv.org/abs/2605.16825)

```bibtex
@article{yin2026echoes,
  title={Echoes in Filter Bubble: Diagnosing and Curing Popularity Bias in Generative Recommenders},
  author={Yin, Jun and Zhu, Bangguo and Huo, Peng and Liu, Ruochen and Chen, Hao and Wang, Senzhang and Pan, Shirui and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2605.16825},
  year={2026}
}
```

## 联系我们

如果您觉得我们的工作还不错，不妨点一个免费的 [star](https://github.com/Esperanto-mega/Ghost)；如果有问题和建议，欢迎提出 [issue](https://github.com/Esperanto-mega/Ghost/issues) 或者联系作者团队「[Junmay.yin@connect.polyu.hk](mailto:Junmay.yin@connect.polyu.hk)」「[8210231122@csu.edu.cn](mailto:8210231122@csu.edu.cn)」。
