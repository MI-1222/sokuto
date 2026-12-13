# data

学習データの変換、整形、トークナイズと、バッチの組み方です。
公開データセットと手元のファイルを、共通の形 (`UnifiedSample`) に変換し、`[OP]` を挟んだモデルの入力にします。
データセットの一覧と追加の手順は [docs/training/datasets.md](../../docs/training/datasets.md) にあります。

## サブディレクトリ

| ディレクトリ                          | 内容                                                                                      |
| :------------------------------------ | :---------------------------------------------------------------------------------------- |
| [`converters/`](converters/README.md) | データセットごとの変換器 (Hugging Face と手元のファイル)                                  |
| [`synthetic/`](synthetic/README.md)   | LLM を使った合成データの生成 (Evol-Instruct) と、長文の判断データの合成 (`long_context/`) |
| [`benchmarks/`](benchmarks/README.md) | ベンチマークのデータ (Banking77-ja の検証用の JSONL、日本語の NIAH)                       |

## ファイル

| ファイル                  | 内容                                                                                                                                           |
| :------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema.py`               | 共通の形 (`UnifiedSample`) と質問の型 (`QuestionType`: Choice、Score、Noul)                                                                    |
| `builders.py`             | 変換器の登録表 (`UnifiedDatasetBuilder`)。データセット名でサンプルを読み出す。合成ネガティブの混入器を持つ                                     |
| `negative_sampler.py`     | 合成ネガティブ (正解の無い Choice など) の生成と、train への混入                                                                               |
| `prompt_pool.py`          | 指示文の言い換えのテンプレート                                                                                                                 |
| `formatter.py`            | プロンプトの組み立てとトークナイズ。候補の並べ替え、`[OP]` の位置、`criteria` の文                                                             |
| `identifier.py`           | 説明文の無い Choice の候補の識別子を語に区切る規則。Rust のランタイムと同じ結果にする                                                          |
| `criteria_json.py`        | `criteria` のオブジェクトと配列を、推論側と同じ JSON の文字列にする。学習のパイプラインにはまだつないでいない                                  |
| `dataset.py`              | PyTorch の `Dataset` (`JevDataset`) とバッチの組み立て (`jev_collate_fn`)                                                                      |
| `epoch_seed.py`           | エポックごとに変える乱数のシードの式                                                                                                           |
| `type_sampler.py`         | 質問の型の温度サンプリング (`TypeTemperatureSampler`)                                                                                          |
| `length_grouping.py`      | 長さの近いサンプルを同じバッチにまとめるサンプラー                                                                                             |
| `hierarchical.py`         | 粗い候補と細かい候補の対応 (`HierarchicalMapping`)                                                                                             |
| `hierarchical_dataset.py` | 粗密の 2 段のサンプルの生成とトークナイズ                                                                                                      |
| `contamination.py`        | 評価セットと学習データの重なりの検査。学習のパイプラインにはまだつないでいない                                                                 |
| `*_cases.json`            | `identifier.py` と `criteria_json.py` の入力と期待値の対応表。Rust のテスト (`crates/sokuto-runtime/tests/tokenizer_parity.rs`) も同じ表を読む |

## 関係図

矢印は import の向きです (主なものだけ)。

各要素は、このディレクトリのファイルを青の太い枠、下のディレクトリを緑、ほかの場所を灰色の点線の枠で表します。

```mermaid
flowchart LR
  builders["builders"] --> converters["converters/"]
  builders --> negative["negative_sampler"]
  converters --> schema["schema"]
  converters --> prompt_pool["prompt_pool"]
  dataset["dataset"] --> formatter["formatter"]
  dataset --> epoch_seed["epoch_seed"]
  hier_dataset["hierarchical_dataset"] --> formatter
  hier_dataset --> hierarchical["hierarchical"]
  formatter --> identifier["identifier"]
  formatter --> contract["contract.py（[OP]、系列長の上限）"]
  type_sampler["type_sampler"] --> epoch_seed
  length_grouping["length_grouping"] --> epoch_seed
  training["training"] --> builders
  training --> dataset
  training --> type_sampler
  training --> length_grouping
  synthetic["synthetic/"] --> schema
  classDef own fill:#dbe7f7,stroke:#3f6aa8,stroke-width:2px,color:#1b2430
  classDef sub fill:#e6efe3,stroke:#6a8a5f,stroke-width:1px,color:#1b2430
  classDef ext fill:#f4f4f2,stroke:#9a9a96,stroke-width:1px,stroke-dasharray:4 3,color:#4a4a48
  class builders,negative,schema,prompt_pool,dataset,formatter,epoch_seed,hier_dataset,hierarchical,identifier,type_sampler,length_grouping own
  class converters,synthetic sub
  class contract,training ext
```

## 担当する範囲

- データセットの読み込みと、共通の形への変換
- プロンプトの組み立て、トークナイズ、バッチの組み方 (並べ替えとサンプリングの乱数を含む)
- 学習データと評価セットの重なりの検査

## 担当しない範囲

- 損失と学習ループ (`training/`)
- 配布モデルの評価に使う評価セット (`eval/` の `*_sets/`)
- 手元のファイルから読むデータセット (`compliance_ja`、`jbe_qa`、`legal_rikai`) のファイルそのもの。変換器の引数 (`file_path`) で渡し、登録表 (`builders.py`) の既定では、変換器に書いた少数のサンプルを使う
