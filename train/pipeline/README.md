# pipeline

学習の後の運用で使うパイプラインです。今は `self_evolution/` だけがあります。

| ディレクトリ                                  | 内容                                                                                     |
| :-------------------------------------------- | :--------------------------------------------------------------------------------------- |
| [`self_evolution/`](self_evolution/README.md) | エスカレーションした難しい事例から、LLM の推論を蒸留して学習し直す自己進化のパイプライン |

## 関係図

矢印は import の向きです。

```mermaid
flowchart LR
  self_evolution["self_evolution"] --> data["data（Dataset、整形、スキーマ）"]
  self_evolution --> contract["contract.py（マスク値）"]
  exit["eval/system/verify_system_criteria"] --> self_evolution
```

## 担当する範囲

- 運用中の事例から、学習し直すデータを作って学習する手順

## 担当しない範囲

- 最初の学習 (`training/`)
- 配布モデルの評価 (`eval/`)
