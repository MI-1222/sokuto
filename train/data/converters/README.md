# data/converters

データセットを、共通の形 (`data/schema.py` の `UnifiedSample`) に変換する変換器です。
変換器はデータセット名で `data/builders.py` の登録表に並べ、学習のデータの準備がそこから選んで読みます。
新しいデータセットを足す手順は [docs/training/datasets.md](../../../docs/training/datasets.md) にあります。

## ファイル

**基底と共通の処理**

| ファイル        | 内容                                                                                                                                      |
| :-------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `base.py`       | 変換器の基底クラス (`BaseDatasetConverter`)。スプリットを指定してサンプルを順に返す (`convert_split`)                                     |
| `jglue.py`      | JGLUE の変換器の基底クラス (`JGlueConverter`)。Hugging Face のリポジトリと版の定数、validation を test の代わりに使うスプリットの読み替え |
| `hash_split.py` | 手元のファイルから読むデータセットを、ID のハッシュで訓練と検証に振り分ける (`keep_in_split`)                                             |

**Hugging Face から読む変換器**

| ファイル                  | データセット                                       |
| :------------------------ | :------------------------------------------------- |
| `banking77.py`            | Banking77 (銀行の問い合わせの意図、Choice)         |
| `clinc150.py`             | CLINC150 (意図の分類、Choice)                      |
| `mnli.py`                 | MNLI (含意、Choice と Noul)                        |
| `ag_news.py`              | AG News (ニュースの分類、Choice)                   |
| `sst5.py`                 | SST-5 (感情の 5 段階、Score)                       |
| `jglue_marc_ja.py`        | JGLUE MARC-ja (レビューの極性、Noul と Choice)     |
| `jglue_jnli.py`           | JGLUE JNLI (含意、Choice と Noul)                  |
| `jglue_jsts.py`           | JGLUE JSTS (文の類似度、Score)                     |
| `jglue_jcommonsenseqa.py` | JGLUE JCommonsenseQA (常識の 5 択、Choice)         |
| `massive.py`              | MASSIVE ja-JP (意図の分類)。登録表には入れていない |

**手元のファイルや生成したデータから読む変換器**

| ファイル            | データセット                                                                                                                                                             |
| :------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `jbe_qa.py`         | JBE-QA (司法試験の短答式)。ファイルが無ければ、変換器に書いた少数のサンプルを使う                                                                                        |
| `legal_rikai.py`    | LegalRikai (契約書と利用規約)。同上                                                                                                                                      |
| `compliance_ja.py`  | コンプライアンスと就業規則。同上                                                                                                                                         |
| `synthetic.py`      | `data/synthetic/` で生成した合成データ                                                                                                                                   |
| `synthetic_long.py` | 長文の判断データ。生成した JSONL (既定のパスか指定したパス) を読み、ファイルが無ければ、組み込みの契約書と規程から `data/synthetic/long_context/` で読み込み時に合成する |
| `niah.py`           | 日本語の NIAH (`data/benchmarks/niah_long.py`)                                                                                                                           |

## 関係図

矢印は import の向きです。

各要素は、このディレクトリのファイルを青の太い枠、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  builders["data/builders.py（登録表）"] --> converters["各変換器（massive を除く）"]
  converters -->|"jglue_* は jglue を経由"| base["base"]
  jglue_each["jglue_*"] --> jglue["jglue"]
  jglue --> base
  jbe_qa["jbe_qa"] --> hash_split["hash_split"]
  local["legal_rikai、compliance_ja"] --> hash_split
  converters --> schema["data/schema.py"]
  public["公開データの変換器（jglue_*、banking77 など）"] --> prompt_pool["data/prompt_pool.py（指示文の言い換え）"]
  synthetic_long["synthetic_long"] --> long_context["data/synthetic/long_context"]
  massive["massive"] --> hierarchical["data/hierarchical.py"]
  massive --> base
  massive --> schema
  massive --> prompt_pool
  synthetic_long -->|"同梱の文書を借りる"| local
  niah["niah"] --> benchmarks["data/benchmarks"]
  score_diag["eval/score/score_diagnostic"] -->|"取得元とリビジョン"| jglue
  score_diag -->|"jglue_jsts の尺度、基準、サブセットの名前"| jglue_each
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class converters,base,jglue_each,jglue,jbe_qa,hash_split,local,public,synthetic_long,massive,niah own
  class builders,schema,prompt_pool,long_context,hierarchical,benchmarks,score_diag ext
```

次の 2 つは、変換器どうしや、評価から変換器へ、定数などを借りる依存です。学習データの作り直しで変換器の構成を見直すため、今は変えていません。

- `synthetic_long` は、長文の合成の元にする同梱の文書 (`BUILTIN_WORK_RULES_TEXT`、`BUILTIN_LEGAL_CONTRACT_NDA`、`BUILTIN_LEGAL_TERMS_SAAS`) を、`compliance_ja` と `legal_rikai` から読み込みます
- 評価の `eval/score/score_diagnostic` は、JSTS の取得元とリビジョン、尺度と基準、サブセットの名前 (`JGlueJSTSConverter.subset`) を、`jglue` と `jglue_jsts` から読み込みます。取得元、尺度、基準を学習データと同じにするためです (指示文は別です)

## 担当する範囲

- データセットの読み込みと、共通の形への変換 (質問、候補、正解、メタデータ)
- スプリットの読み替えと、手元のデータの訓練と検証への振り分け

## 担当しない範囲

- サンプルのトークナイズと、候補の並べ替え (`data/formatter.py`)
- 合成ネガティブの混入 (`data/negative_sampler.py`)
- データセットの取得と保存 (Hugging Face の `datasets` のキャッシュに任せる)
