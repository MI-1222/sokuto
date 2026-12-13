# testing

テストで共有する補助関数と、実物の代わりに使う軽い部品です。テストからだけ import します。
pytest のフィクスチャ (`fixture`) は、`train/conftest.py` と各テストファイルにあり、ここには置きません。

## ファイル

| ファイル              | 内容                                                                                           |
| :-------------------- | :--------------------------------------------------------------------------------------------- |
| `cli.py`              | コマンドのモジュールの確かめ方 (読み込んでもログの設定を変えない、`main` が引数の列を受け取る) |
| `training_doubles.py` | 学習のテストで、バックボーンとトークナイザーの代わりに使う軽い部品                             |
| `dual_seq.py`         | State と質問を分けた構成のモデルのテストで使う補助関数                                         |
| `onnx_graphs.py`      | テストで手組みする ONNX のグラフ                                                               |

## 関係図

矢印は import の向きです (主なものだけ)。

```mermaid
flowchart LR
  tests["各パッケージの test_*.py"] --> testing["testing"]
  testing --> models["models（dual_seq、decision_head）"]
  testing --> contract["contract.py"]
```

## 担当する範囲

- 複数のテストファイルで同じ形が要る、テストだけの補助

## 担当しない範囲

- 本体のコードから使う処理 (`common/` など)
