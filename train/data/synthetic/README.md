# data/synthetic

LLM を使って学習用の合成データを作るパイプライン (Evol-Instruct) です。
業務の分類 (トリアージ、規約の判断) の種から質問を進化させ、構文の検査、重複の除去、2 つの LLM の照合を通ったものだけを残します。
生成したデータは同梱しません。手順は [docs/training/datasets.md](../../../docs/training/datasets.md) にあります。

## コマンド

```bash
cd train
uv run python -m data.synthetic.run_synthetic --mock --num-samples 30 --output-dir runs/test_synthetic
```

`--mock` は LLM を呼ばずに、決まった応答を返すクライアントで動かします。

## ファイル

| ファイル                                  | 内容                                                                                                                                                 |
| :---------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                               | パイプラインの設定 (件数、進化の段数、照合の条件)                                                                                                    |
| `taxonomy.py`                             | 業務の分野の階層と、種の質問の抽出                                                                                                                   |
| `prompt_templates.py`                     | 進化の操作のプロンプトの雛形                                                                                                                         |
| `client.py`                               | LLM のクライアント。試験用の `MockLLMClient` と、HTTP のクライアント (`HttpLLMClient`。通信は未実装で、呼ぶと例外になる。動かせるのは `--mock` だけ) |
| `evolver.py`                              | 種の質問を、操作を重ねて難しくする                                                                                                                   |
| `deduplicator.py`                         | 文字の 3-gram の出現数のコサイン類似度による、重複の除去                                                                                             |
| `validator.py`                            | 品質の検査 (構文、重複、2 つの LLM の照合)                                                                                                           |
| `pipeline.py`                             | 生成から検査までを順に実行し、結果を書き出す                                                                                                         |
| `run_synthetic.py`                        | コマンド                                                                                                                                             |
| [`long_context/`](long_context/README.md) | 長文の文書から、判断のデータを作るパイプライン                                                                                                       |

## 関係図

矢印は import の向きです。`data/schema.py` への矢印は、`pipeline` のほかに `client`、`taxonomy`、`prompt_templates`、`validator` からもありますが、省きます。`common/` への矢印も省きます。点線は、生成したファイルを読む関係です。

```mermaid
flowchart LR
  run["run_synthetic（コマンド）"] --> pipeline["pipeline"]
  run --> client["client"]
  pipeline --> evolver["evolver"]
  pipeline --> validator["validator"]
  pipeline --> deduplicator["deduplicator"]
  pipeline --> client
  pipeline --> taxonomy["taxonomy"]
  evolver --> prompt_templates["prompt_templates"]
  evolver --> client
  validator --> client
  validator --> deduplicator
  taxonomy --> config["config"]
  client --> taxonomy
  evolver --> taxonomy
  prompt_templates --> taxonomy
  validator --> config
  validator --> prompt_templates
  pipeline --> config
  run --> config
  pipeline --> schema["data/schema.py"]
  converter["data/converters/synthetic.py"] -.->|"生成した JSONL を読む"| pipeline
```

## 担当する範囲

- 合成データの生成と、品質の検査
- LLM のクライアントの型と、試験用の代わりのクライアント (実際の LLM への通信は未実装)

## 担当しない範囲

- 生成したデータを学習のサンプルにする変換 (`data/converters/synthetic.py`)
- 評価セットとの重なりの検査 (`data/contamination.py`)
