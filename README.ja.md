# Ghost

[English](README.md) · [简体中文](README.zh-CN.md) · [한국어](README.ko.md) · [日本語](README.ja.md)

Ghost は、ユーザーの商品とのやり取りを時系列に読み取り、次に関心を持ちそうな商品の**意味 ID（semantic ID、SID）**を 1 トークンずつ生成する推薦モデルです。人気商品は学習履歴に何度も現れるため、利用頻度の低い商品のほうがユーザーの好みに合う場面でも、モデルは見慣れた人気商品の ID を生成しがちです。Ghost はこの偏りに二つの段階で働きかけます。まず、関連する人気商品との違いが ID に表れるようにロングテール商品を符号化します。次に、紛らわしい候補を区別しながら次の商品を予測するようにモデルを学習させます。

[NeurIPS 2026 論文 · Towards Pareto Optimality in Popularity Debiasing for Generative Recommender Systems](https://neurips.cc/virtual/2026/poster/148459) · [arXiv プレプリント](https://arxiv.org/abs/2605.16825) · [データセット](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6)

## 二つの商品で見る Ghost の仕組み

次の例は、リポジトリに含まれる `Instruments` のインデックスから抜き出したものです。元の商品 ID はデータを引くためのキーで、右端の SID はモデルが生成するトークン列です。

| 元の商品 ID | 商品 | 意味 ID |
| --- | --- | --- |
| 1635 | On-Stage MY320 マイククリップ（ヘッド） | `<a_30><b_170><c_159><d_30><p_1>` |
| 4 | PylePro PDMIK4 ダイナミックマイク（テール） | `<a_30><b_170><c_159><d_30><e_143><f_232><p_1>` |

1. **SKT で関連商品の接頭部をそろえる。** まず、履歴に頻繁に現れるヘッド商品のテキスト埋め込みに残差 K-means を適用し、4 トークンの骨格を得ます。各テール商品は、埋め込みが最も近いヘッド商品の骨格を引き継ぎます。自身の埋め込みと骨格から復元したベクトルとの差を、さらに 2 トークンで表します。表のマイクとクリップは先頭の 4 トークンが共通で、マイクには `<e_143><f_232>` が続きます。末尾の `<p_…>` は、それまでの符号が一致する商品に別々の ID を与えるためのものです。[SKT の実装](https://github.com/Esperanto-mega/Ghost/blob/main/RQ-KMeans/main.py)
2. **言語モデルに SID の意味を学習させる。** ウォームアップでは SID のトークンを語彙に加えます。商品テキストと SID の双方向の変換、商品テキストと履歴を組み合わせた推薦、商品検索、ユーザーの好みの記述という計五つのタスクを使い、新しいトークンを商品の意味と結び付けます。[ウォームアップの実装](https://github.com/Esperanto-mega/Ghost/blob/main/warm_up.py)
3. **AUO で競合する候補を区別する。** 非対称 unlikelihood 最適化（AUO）は、実際に選ばれた次の商品の生成確率を高めると同時に、負例として選んだ商品のトークンを生成する確率にペナルティを課します。論文が着目するのは、テール商品が正解のときに人気商品が競合する問題です。公開実装ではヘッドとテールの両方向で、正解と反対側のグループから負例を探します。埋め込みの類似度が高い商品を最大 50 件集め、SID の共通接頭部が短い順に K 件を残し、学習例ごとに 1 件を抽出します。[負例の選択](https://github.com/Esperanto-mega/Ghost/blob/main/data.py) · [損失関数](https://github.com/Esperanto-mega/Ghost/blob/main/finetune.py)

![ヘッド商品とテール商品のヒット率、推薦件数、モデル規模ごとのヒット率の差](https://github.com/user-attachments/assets/bdb38a11-58a0-4f78-935e-6a6485f7232f)

![全体精度・テール精度・公平性の関係と、Ghost の SKT および AUO の流れ](https://github.com/user-attachments/assets/84e07383-4620-4e64-9b76-42611b5ee52c)

## GPU を使わずにデータを見る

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

最初の行には `9922 24772` と表示されます。これは商品 9,922 件とユーザー履歴 24,772 件に対応し、続く 2 行で表の SID を確認できます。リポジトリには `Games` と `Arts` も含まれます。各データセットの `*.inter.json` は時系列の履歴、`*.item.json` と `*.user.json` は商品テキストやユーザーの好みなどの情報を収めています。`*.RQK.index.json` は元の商品 ID と SID の対応表、`*.head.json` と `*.tail.json` はグループ別の商品 ID 一覧です。次の商品を予測するタスクでは、各ユーザーの最後から 2 番目の記録を検証用、最後の記録をテスト用に取り分けます。

## Instruments で学習・評価する

以下のコマンドはリポジトリのルートから実行します。**同梱のインデックスを使う場合は、ウォームアップから開始できます。** 第 2 段階では商品埋め込みも必要です。自分の埋め込みから SID を作る場合は、ウォームアップの前に[インデックスを再構築](#rebuild)してください。一つの実験では、二つの学習段階と評価を通じて同じインデックスを使用します。

### 1. 環境と入力を準備する

標準の起動スクリプトは、1 台のマシン上で BF16 に対応する NVIDIA GPU を 2 基使用し、GPU ごとに `torchrun` のプロセスを一つ起動します。学習には DeepSpeed ZeRO-2、評価には NCCL を使います。まず Linux 上で Python の仮想環境を作成します。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

有効にした環境に、GPU ドライバに合う CUDA 版 PyTorch をインストールしてから、残りのパッケージを入れます。以下の Transformers と PEFT は、コードが使用する Trainer API に合わせたバージョン例です。リポジトリで環境全体のバージョン指定はありません。標準の 2 GPU 構成なら確認コマンドの出力は `2 True` です。認識される GPU が多ければ最初の値も増えます。[PyTorch のインストール手順](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "transformers==4.51.3" "peft==0.15.2" accelerate deepspeed numpy tqdm sentencepiece
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) などの因果言語モデルを用意します。第 2 段階には **[商品数, 埋め込み次元]** の浮動小数点行列が必要です。`i` 行目が元の商品 ID `i` の埋め込みに対応するようにしてください。JSON データは同梱されています。モデルの重みと埋め込みは別途用意します。論文では主モデルと同じアーキテクチャのエンコーダで商品テキストをベクトル化しています。SKT は NumPy 配列（`.npy`）を `np.load` で、AUO は PyTorch テンソル（`.pt`）を `torch.load` で読み込みます。

<details>
<summary>JSON だけを使って始める場合：Qwen で商品名と説明文をベクトル化する</summary>

以下は、テキストを最大 256 トークンに切り詰め、パディングを除く最終層の隠れ状態を平均する例です。元の商品 ID の順にベクトルを並べ、同じ行列を両方の形式で保存します。ここでの符号化設定は一例であり、得られるベクトルは論文の実験で使われたものと異なる場合があります。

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

### 2. ウォームアップを実行する

`stage_1.sh` **の中で**次の変数を設定します。モデル ID または重みとトークナイザが入ったローカルディレクトリを指定できます。

```bash
BASE_MODEL=Qwen/Qwen2.5-3B-Instruct
```

```bash
bash stage_1.sh
```

標準設定では 4 エポック学習し、モデルと語彙を拡張したトークナイザを `./ckpt/Instruments/stage_1` に保存します。

### 3. AUO でファインチューニングする

`stage_2.sh` に、ウォームアップで保存したモデルと商品埋め込みのパスを設定します。

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
EMBED_FILE=./data/Instruments/Instruments.item.embedding.pt
```

```bash
bash stage_2.sh
```

標準では 8 エポック学習し、結果を `./ckpt/Instruments/stage_2` に保存します。`K=5` は正解商品ごとに残す負例候補の数、`ALPHA=0.1` は unlikelihood 損失の重みです。

### 4. 評価して結果を読む

`run_test_ddp.sh` の次の二つの変数を設定します。標準の評価ではモデル全体とトークナイザを `CKPT_PATH` から読み込みます。起動スクリプトは `BASE_MODEL` も引数に渡し、`--lora` でアダプタを評価する場合にこのパスから主モデルの重みを読み込みます。

```bash
BASE_MODEL=./ckpt/Instruments/stage_1
CKPT_PATH=./ckpt/Instruments/stage_2
```

```bash
bash run_test_ddp.sh
```

評価ではビーム幅 20 で SID を予測し、結果を `./ckpt/Instruments/stage_2/results.json` に書き出します。まず `mean_results` でプロンプトテンプレートごとのスコアの平均を確認してください。標準ではテンプレート 0 だけを使います。各テンプレートの結果は `all_prompt_results` にあります。

| 結果フィールド | 読み方 |
| --- | --- |
| `hit@10`、`ndcg@10` | 実際に選ばれた次の商品が上位 10 件に含まれたか、何位に入ったかを示します。 |
| `Head_hit@10`、`Tail_hit@10` | 正解商品が属するグループ別のヒット率です。テールのヒット率を全体の値と併せて見ると、精度がどのグループで変化したかを読み取れます。 |
| `GU_tail@10`、`MGU@10` | 前者は上位 10 件にテール商品が占める割合から、学習履歴でのテール商品の割合を引いた値です。負ならテール商品の露出が少ないことを示します。MGU は両グループの差の絶対値を平均した値で、0 に近いほど推薦の構成が履歴に近くなります。 |
| `ARP@10` | 上位 10 件の推薦商品が学習履歴に現れた回数の平均です。値が大きいほど人気の高い商品が推薦されています。 |

プレプリントの Instruments での実験では、テールの hit@10 は Ghost が **0.0173**、LC-Rec が **0.0040** でした。全体の hit@10 はそれぞれ **0.1017** と **0.1046** です。両方の値を見ると、テール商品を当てやすくなった分と、全体のヒット率が下がった分を読み取れます。[プレプリントの表 I](https://arxiv.org/pdf/2605.16825#page=7)

<a id="rebuild"></a>

## 任意の手順：グループと SID を再構築する

1. グループを作り直すには、以下を実行します。スクリプトは既存インデックスのキーを全商品 ID として使い、学習用の履歴だけを数えます。履歴に現れた商品の出現回数のうち、**80 パーセンタイルを超える**商品がヘッドになり、残りの商品がテールになります。`Instruments.head.json` と `Instruments.tail.json` はこの処理で上書きされます。

```bash
(cd data/process && python process_head-tail.py)
```

2. 先ほどの `.npy` 行列を使って SKT を実行します。この例は配布版と比較できるよう、新しいインデックスを別名で保存します。`RQ-KMeans/run.sh` に `--data_path` と出力先を設定し、`RQ-KMeans/` から起動することもできます。 SKT のスクリプトは Polars 1.x の `GroupBy.count()` を使用します。

```bash
python -m pip install "polars>=1,<2" k-means-constrained
python RQ-KMeans/main.py \
    --data_path data/Instruments/Instruments.item.embedding.npy \
    --head_file data/Instruments/Instruments.head.json \
    --tail_file data/Instruments/Instruments.tail.json \
    --output_path data/Instruments/Instruments.rebuilt.index.json \
    --head_depth 4 --tail_depth 2
```

3. ウォームアップを始める前に、`stage_1.sh`、`stage_2.sh`、`run_test_ddp.sh` のすべてで `INDEX=./data/Instruments/Instruments.rebuilt.index.json` と設定します。`Games` や `Arts` への切り替え時は、`DATASET` に加え、グループのファイル、埋め込み、チェックポイント、結果ファイルなど、`Instruments` を含むすべてのパスを変更してください。メモリに余裕のある GPU 1 基で試す場合は、三つのスクリプトで `CUDA_VISIBLE_DEVICES=0` と `--nproc_per_node=1` の両方を設定します。

## 引用

会議版とプレプリントではタイトルが異なります。以下はプレプリントの BibTeX です。[NeurIPS 2026 会議版](https://neurips.cc/virtual/2026/poster/148459) · [arXiv:2605.16825](https://arxiv.org/abs/2605.16825)

```bibtex
@article{yin2026echoes,
  title={Echoes in Filter Bubble: Diagnosing and Curing Popularity Bias in Generative Recommenders},
  author={Yin, Jun and Zhu, Bangguo and Huo, Peng and Liu, Ruochen and Chen, Hao and Wang, Senzhang and Pan, Shirui and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2605.16825},
  year={2026}
}
```

## お問い合わせ

Ghost がお役に立ちましたら、ぜひリポジトリに無料の [Star](https://github.com/Esperanto-mega/Ghost) を付けてください。ご質問やご提案は [Issue](https://github.com/Esperanto-mega/Ghost/issues) にお寄せいただくか、著者チームまでメールでご連絡ください。[Junmay.yin@connect.polyu.hk](mailto:Junmay.yin@connect.polyu.hk) ／ [8210231122@csu.edu.cn](mailto:8210231122@csu.edu.cn)
