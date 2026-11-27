# Ghost

[English](README.md) · [简体中文](README.zh-CN.md) · [한국어](README.ko.md) · [日本語](README.ja.md)

Ghost는 사용자의 과거 상호작용을 시간순으로 읽고, 다음에 관심을 가질 상품의 **의미 ID(semantic ID, SID)**를 토큰 단위로 생성하는 추천 모델입니다. 인기 상품은 학습 기록에 자주 등장합니다. 그래서 사용자 취향에 더 잘 맞는 롱테일 상품이 있어도 모델은 익숙한 인기 상품의 ID를 생성하기 쉽습니다. Ghost는 이 편향을 두 단계에서 줄입니다. 먼저 관련 상품끼리 공통점을 갖되 롱테일 상품의 차이도 드러나도록 ID를 설계합니다. 그런 다음, 다음 상품을 예측할 때 혼동하기 쉬운 후보를 구별하도록 모델을 학습시킵니다.

[NeurIPS 2026 논문 · Towards Pareto Optimality in Popularity Debiasing for Generative Recommender Systems](https://neurips.cc/virtual/2026/poster/148459) · [arXiv 사전 공개본](https://arxiv.org/abs/2605.16825) · [데이터셋](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6)

## 두 상품으로 살펴보는 Ghost의 작동 원리

다음은 저장소의 `Instruments` 인덱스에 들어 있는 실제 상품입니다. 원본 ID는 데이터에서 상품을 찾는 키이고, SID는 모델이 직접 생성하는 토큰열입니다.

| 원본 ID | 상품 | 의미 ID |
| --- | --- | --- |
| 1635 | On-Stage MY320 마이크 클립(헤드) | `<a_30><b_170><c_159><d_30><p_1>` |
| 4 | PylePro PDMIK4 다이내믹 마이크(테일) | `<a_30><b_170><c_159><d_30><e_143><f_232><p_1>` |

1. **SKT로 유사한 상품에 공통 접두부를 부여합니다.** 먼저 상호작용이 잦은 헤드 상품의 텍스트 임베딩에 잔차 K-means를 적용해 토큰 네 개로 된 골격을 얻습니다. 각 테일 상품은 가장 가까운 헤드 상품의 골격을 물려받습니다. 테일 상품의 임베딩과 골격에서 복원한 벡터 사이의 차이는 토큰 두 개로 표현합니다. 위 표에서 마이크와 클립은 처음 네 토큰을 공유하고, 마이크에는 `<e_143><f_232>`가 붙습니다. 마지막 `<p_…>`는 코드가 겹치는 상품을 구별합니다. [SKT 구현](https://github.com/Esperanto-mega/Ghost/blob/main/RQ-KMeans/main.py)
2. **언어 모델에 SID의 의미를 학습시킵니다.** 준비 학습(warm-up) 단계에서 SID 토큰을 어휘에 추가합니다. 상품 텍스트를 SID로 변환하는 과제와 그 역방향 과제, 상품 텍스트와 이력을 함께 쓰는 추천, 상품 검색, 사용자 선호 설명까지 다섯 과제를 사용합니다. [준비 학습 코드](https://github.com/Esperanto-mega/Ghost/blob/main/warm_up.py)
3. **AUO로 경쟁 후보를 구별합니다.** 비대칭 비우도 최적화(AUO)는 정답 상품의 생성 확률을 높이는 동시에 선택한 오답 후보의 토큰을 생성할 확률에 페널티를 줍니다. 논문은 인기 상품 때문에 관련성 높은 테일 상품이 밀려나는 문제에 주목합니다. 공개 코드는 헤드가 정답일 때는 테일에서, 테일이 정답일 때는 헤드에서 후보를 찾습니다. 임베딩이 가장 유사한 최대 50개 중 SID의 공통 접두부가 짧은 후보 K개를 남기고, 학습 예시마다 하나를 뽑습니다. [후보 선택 코드](https://github.com/Esperanto-mega/Ghost/blob/main/data.py) · [손실 함수](https://github.com/Esperanto-mega/Ghost/blob/main/finetune.py)

![헤드와 테일 상품의 적중률 및 추천 횟수와 모델 크기에 따른 적중률 격차](https://github.com/user-attachments/assets/bdb38a11-58a0-4f78-935e-6a6485f7232f)

![전체 정확도, 테일 정확도, 공정성 사이의 관계와 Ghost의 SKT 및 AUO 과정](https://github.com/user-attachments/assets/84e07383-4620-4e64-9b76-42611b5ee52c)

## GPU 없이 데이터 살펴보기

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

첫 줄의 `9922 24772`는 상품 9,922개와 사용자 이력 24,772개를 뜻합니다. 이어지는 두 줄에서 위 표의 SID를 확인할 수 있습니다. 저장소에는 `Games`와 `Arts`도 들어 있습니다. 각 데이터셋의 `*.inter.json`은 시간순 상호작용을, `*.item.json`과 `*.user.json`은 상품 텍스트와 사용자 선호 등의 정보를 담습니다. `*.RQK.index.json`은 원본 ID를 SID에 대응시키며, `*.head.json`과 `*.tail.json`은 그룹별 원본 ID 목록입니다. 다음 상품 예측에서는 사용자별 마지막에서 두 번째 상호작용을 검증용으로, 마지막 상호작용을 테스트용으로 남겨 둡니다.

## Instruments로 학습하고 평가하기

아래 명령은 저장소 최상위 디렉터리에서 실행합니다. **제공된 인덱스를 사용하면 준비 학습부터 시작할 수 있습니다.** 2단계에는 상품 임베딩도 필요합니다. 직접 추출한 임베딩으로 SID를 만들려면 준비 학습 전에 [인덱스를 다시 생성](#rebuild)하세요. 한 실험의 두 학습 단계와 평가에는 동일한 인덱스를 사용합니다.

### 1. 실행 환경과 입력 준비

기본 실행 스크립트는 한 대의 머신에서 BF16을 지원하는 NVIDIA GPU 두 장을 사용하며, GPU마다 `torchrun` 프로세스 하나를 실행합니다. 학습에는 DeepSpeed ZeRO-2를, 평가에는 NCCL을 사용합니다. Linux에서 먼저 Python 가상 환경을 만듭니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

활성화된 환경에 GPU 드라이버와 호환되는 CUDA용 PyTorch를 설치한 뒤 나머지 패키지를 설치하세요. 아래 Transformers와 PEFT 버전은 코드가 사용하는 Trainer API에 맞춘 예시입니다. 저장소는 전체 환경의 버전을 고정하지 않습니다. 기본 두 장 구성에서 확인 명령은 `2 True`를 출력하며, 보이는 GPU가 더 많으면 첫 번째 값도 커집니다. [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "transformers==4.51.3" "peft==0.15.2" accelerate deepspeed numpy tqdm sentencepiece
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)와 같은 인과 언어 모델을 준비합니다. 2단계에는 **[상품 수, 임베딩 차원]** 모양의 실수 행렬이 필요하며, `i`번째 행은 원본 ID가 `i`인 상품과 대응해야 합니다. JSON 데이터는 저장소에 있고, 모델 가중치와 임베딩은 별도로 준비합니다. 논문은 주 모델과 같은 아키텍처의 인코더로 상품 텍스트를 벡터화합니다. SKT는 `np.load`로 NumPy 배열(`.npy`)을 읽고, AUO는 `torch.load`로 PyTorch 텐서(`.pt`)를 읽습니다.

<details>
<summary>JSON 파일만 있다면 Qwen으로 상품명과 설명에서 임베딩 추출하기</summary>

아래 예시는 텍스트를 최대 256개 토큰으로 자르고, 마지막 층에서 패딩을 제외한 토큰의 은닉 상태를 평균 냅니다. 원본 ID 순서로 행을 쌓아 같은 행렬을 두 형식으로 저장합니다. 이 예시의 인코딩 설정에 따라 논문 실험과 다른 벡터가 나올 수 있습니다.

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

### 2. 모델 준비 학습

`stage_1.sh` **파일 안에서** 다음 값을 설정합니다. 모델 ID 또는 가중치와 토크나이저가 있는 로컬 디렉터리를 지정하세요.

```bash
BASE_MODEL=Qwen/Qwen2.5-3B-Instruct
```

```bash
bash stage_1.sh
```

기본 설정은 4에포크 동안 학습합니다. 모델과 어휘가 확장된 토크나이저는 `./ckpt/Instruments/stage_1`에 저장됩니다.

### 3. AUO 미세 조정

`stage_2.sh`에서 준비 학습의 출력 경로와 상품 임베딩의 경로를 지정하세요.

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
EMBED_FILE=./data/Instruments/Instruments.item.embedding.pt
```

```bash
bash stage_2.sh
```

기본 설정은 8에포크 동안 학습하며 결과를 `./ckpt/Instruments/stage_2`에 저장합니다. `K=5`는 정답 상품당 남겨 둘 오답 후보 수이고, `ALPHA=0.1`은 비우도 손실의 가중치입니다.

### 4. 평가와 결과 해석

`run_test_ddp.sh` 안에서 아래 두 값을 채웁니다. 기본 평가에서는 전체 모델과 토크나이저를 `CKPT_PATH`에서 불러옵니다. 스크립트는 `BASE_MODEL`도 인자로 전달하며, `--lora`로 어댑터를 평가할 때 이 경로에서 주 모델의 가중치를 읽습니다.

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
CKPT_PATH=./ckpt/Instruments/stage_2
```

```bash
bash run_test_ddp.sh
```

평가 스크립트는 빔 너비 20으로 SID를 생성하고 `./ckpt/Instruments/stage_2/results.json`에 결과를 저장합니다. 먼저 `mean_results`에서 프롬프트 템플릿별 점수의 평균을 확인하세요. 기본 설정은 템플릿 0만 사용합니다. 템플릿별 결과는 `all_prompt_results`에 있습니다.

| 결과 필드 | 해석 |
| --- | --- |
| `hit@10`, `ndcg@10` | 실제 다음 상품이 상위 10개 안에 들었는지, 얼마나 높은 순위에 올랐는지 나타냅니다. |
| `Head_hit@10`, `Tail_hit@10` | 정답 상품이 속한 그룹별 적중률입니다. 테일 적중률과 전체 적중률을 함께 보면 어느 그룹에서 정확도가 달라졌는지 알 수 있습니다. |
| `GU_tail@10`, `MGU@10` | 전자는 상위 10개 추천에서 테일 상품이 차지하는 비율에서 학습 이력의 테일 상호작용 비율을 뺀 값입니다. 음수이면 테일 상품의 노출이 부족합니다. MGU는 두 그룹의 격차를 절댓값으로 평균한 값이며, 0에 가까울수록 과거 상호작용 분포에 가깝습니다. |
| `ARP@10` | 상위 10개 추천 상품의 평균 학습 상호작용 횟수입니다. 값이 클수록 인기 있는 상품을 더 많이 추천합니다. |

사전 공개본의 Instruments 실험에서 Ghost와 LC-Rec의 테일 hit@10은 각각 **0.0173**과 **0.0040**이었고, 전체 hit@10은 각각 **0.1017**과 **0.1046**이었습니다. 두 열을 함께 보면 드문 상품을 맞히는 비율이 얼마나 높아졌고 전체 적중률은 얼마나 낮아졌는지 알 수 있습니다. [사전 공개본 표 I](https://arxiv.org/pdf/2605.16825#page=7)

<a id="rebuild"></a>

## 선택 사항 · 헤드와 테일을 나누고 SID 다시 만들기

1. 그룹을 다시 나누려면 아래 명령을 실행하세요. 스크립트는 기존 인덱스의 키를 전체 상품 목록으로 사용하고, 학습 이력에서만 등장 횟수를 셉니다. 등장한 상품들의 빈도 분포에서 **80백분위수보다 횟수가 큰** 상품을 헤드로, 나머지 상품을 테일로 분류합니다. 이 명령은 `Instruments.head.json`과 `Instruments.tail.json`을 다시 씁니다.

```bash
(cd data/process && python process_head-tail.py)
```

2. 앞서 준비한 `.npy` 행렬로 SKT를 실행합니다. 아래 명령은 새 인덱스를 별도 파일에 저장합니다. 또는 `RQ-KMeans/run.sh`에서 `--data_path`와 출력 경로를 채운 뒤 `RQ-KMeans/`에서 실행할 수 있습니다. SKT 스크립트는 Polars 1.x의 `GroupBy.count()`를 사용합니다.

```bash
python -m pip install "polars>=1,<2" k-means-constrained
python RQ-KMeans/main.py \
    --data_path data/Instruments/Instruments.item.embedding.npy \
    --head_file data/Instruments/Instruments.head.json \
    --tail_file data/Instruments/Instruments.tail.json \
    --output_path data/Instruments/Instruments.rebuilt.index.json \
    --head_depth 4 --tail_depth 2
```

3. 준비 학습 전에 `stage_1.sh`, `stage_2.sh`, `run_test_ddp.sh` 세 파일 모두에서 `INDEX=./data/Instruments/Instruments.rebuilt.index.json`으로 설정합니다. `Games` 또는 `Arts`로 바꿀 때는 `DATASET`과 함께 그룹 파일, 임베딩, 체크포인트, 결과 파일 등 `Instruments`가 들어간 모든 경로도 변경하세요. 메모리가 충분한 GPU 한 장으로 실행하려면 세 스크립트에서 `CUDA_VISIBLE_DEVICES=0`과 `--nproc_per_node=1`을 함께 설정합니다.

## 인용

학회 발표본과 사전 공개본은 제목이 다릅니다. 아래는 사전 공개본의 BibTeX입니다. [NeurIPS 2026 발표본](https://neurips.cc/virtual/2026/poster/148459) · [arXiv:2605.16825](https://arxiv.org/abs/2605.16825)

```bibtex
@article{yin2026echoes,
  title={Echoes in Filter Bubble: Diagnosing and Curing Popularity Bias in Generative Recommenders},
  author={Yin, Jun and Zhu, Bangguo and Huo, Peng and Liu, Ruochen and Chen, Hao and Wang, Senzhang and Pan, Shirui and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2605.16825},
  year={2026}
}
```

## 문의

Ghost가 도움이 되었다면 저장소에 무료 [스타](https://github.com/Esperanto-mega/Ghost)를 눌러 주세요. 질문이나 제안은 [이슈](https://github.com/Esperanto-mega/Ghost/issues)로 남기거나 저자팀에 이메일로 보내 주세요. [Junmay.yin@connect.polyu.hk](mailto:Junmay.yin@connect.polyu.hk) · [8210231122@csu.edu.cn](mailto:8210231122@csu.edu.cn)
