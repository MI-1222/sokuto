# ONNX エクスポート ＆ INT8 量子化ガイド

学習・較正が完了した PyTorch チェックポイントから、
動的軸対応の ONNX グラフをエクスポートし、決定ヘッド側の演算を FP32 で保護するハイブリッド動的 INT8 量子化(Post-Training Quantization: PTQ)を適用して、
Rust 推論ランタイム向けの成果物バンドルをビルドする手順を解説します。

---

## 1. パイプライン概要

Rust 本番推論ランタイム(`crates/sokuto-runtime`)でのミリ秒単位の推論を実現するため、
モデル変換パイプラインは 3 つのフェーズで実行されます。

```mermaid
flowchart TD
  subgraph ExportPhase ["Phase 1: ONNX 動的軸エクスポート （exporter.py）"]
    PyTorch["PyTorch チェックポイント （best_checkpoint）"] --> TorchONNX["torch.onnx.export （Opset 17）"]
    TorchONNX --> FP32_ONNX["FP32 ONNX モデル （model.onnx）<br/>入力: input_ids, attention_mask, op_indices, question_type<br/>動的軸: batch_size, sequence_length, num_options"]
    FP32_ONNX --> Parity1["PyTorch ↔ ONNX 検証 （形状の検証 atol 1e-5, rtol 1e-4 と、4 つのゲート）"]
  end

  subgraph QuantPhase ["Phase 2: ハイブリッド動的 INT8 量子化 （quantize.py）"]
    Parity1 --> Traverse["グラフの接続と初期化子の名前による除外ノードの決定<br/>（find_nodes_to_exclude）"]
    Traverse --> ExcludeList["FP32 保護対象ノードリスト<br/>（Gather, 型の FiLM, SAB, スカラー MLP）"]
    FP32_ONNX --> QuantEngine["onnxruntime.quantization.quantize_dynamic<br/>（per_channel = True）"]
    ExcludeList --> QuantEngine
    QuantEngine --> INT8_ONNX["INT8 ONNX モデル （model.onnx）"]
    INT8_ONNX --> Parity2["FP32 ↔ INT8 決定パリティ検証 （判定がはっきりした入力で Top-1 全件一致）"]
  end

  subgraph BundlePhase ["Phase 3: 成果物バンドル統合 （bundle.py）"]
    Parity2 --> Bundle["配布成果物ディレクトリ<br/>（models/modernbert-310m-int8/）"]
    Bundle --> F1["model.onnx （INT8）"]
    Bundle --> F2["tokenizer.json + 特殊トークン"]
    Bundle --> F3["calibration.json （較正温度マップ）"]
    Bundle --> F4["config.json + quantize_metadata.json"]
  end
```

---

## 2. ONNX 動的軸定義

推論リクエストごとに可変長となるバッチサイズ、文章トークン数、および選択肢候補数を単一のモデルグラフで受け付けるため、
以下の動的軸(Dynamic Axes)を定義してエクスポートします(`train/export/exporter.py`)。

| テンソル名          | 形状 (Shape)                | 動的軸定義 (Dynamic Axes)           | 役割                               |
| :------------------ | :-------------------------- | :---------------------------------- | :--------------------------------- |
| `input_ids`         | `[batch_size, seq_len]`     | `0: batch_size, 1: sequence_length` | 入力トークン ID 列                 |
| `attention_mask`    | `[batch_size, seq_len]`     | `0: batch_size, 1: sequence_length` | 有効トークンマスク                 |
| `op_indices`        | `[batch_size, num_options]` | `0: batch_size, 1: num_options`     | 各候補の `[OP]` トークン出現位置   |
| `question_type`     | `[batch_size]`              | `0: batch_size`                     | 質問の型 (Choice / Score / Noul)   |
| **`logits`** (出力) | `[batch_size, num_options]` | `0: batch_size, 1: num_options`     | 各候補に対する未正規化出力ロジット |

エクスポート時には Opset 17 を指定し、Advanced Indexing 演算(`Gather`)の展開整合性を担保します。

---

## 3. Head FP32 保護ハイブリッド動的 INT8 量子化

### 3.1 全層 INT8 量子化の弊害と解決策

一般的な全層 INT8 量子化を適用した場合、
バックボーンの言語表現だけでなく、
最終層のデシジョンヘッドや `[OP]` マーカー抽出層(`OptionGatherLayer`)まで整数化されます。

これによりロジットの微細なスケール差が丸め誤差で潰れ、
**事後較正温度 $\tau^\ast$ が機能不全に陥る問題**や、
境界サンプルの逆転が発生します([PR #6](https://github.com/MI-1222/sokuto/pull/6) での課題)。

`sokuto` では、
Transformer エンコーダ層の行列積(Linear / MatMul)を INT8 化し、
決定ヘッド側の演算を FP32 のまま保護する **Selective Quantization** を採用しています。

### 3.2 保護対象ノードの同定ロジック (`find_nodes_to_exclude`)

`train/export/head_nodes.py` の `find_nodes_to_exclude` は、ノード名を使わず、グラフの接続と初期化子の名前から保護するノードを決めます。
ノード名は、エクスポートの方式で付け方が変わるため、判定に使いません。

`logits` の計算に使われるノード (出力から入力へ遡って集めたもの) のうち、次のいずれかを満たすものを除外します。

1. **`op_indices` か `question_type` の値に依存する**: バックボーンはこの 2 つの値を読みません。候補の抽出 (Gather)、型の FiLM、Set Attention Block (SAB)、スカラー MLP が当たります。
2. **名前が `decision_head.` で始まる初期化子を読む**。
3. **2 のバイアスを加算する Add に、値を渡す MatMul**: TorchScript のエクスポートでは、線形層の重みの初期化子が改名され、バイアスの名前だけが残るためです。

次の場合は `ValueError` になります。
ヘッドが 1 つも除外されないまま量子化されるのを防ぐためです。

- ノードの名前が空、または重複している
- 入力 `op_indices` か出力 `logits` が無い
- `logits` が `op_indices` に依存しない

量子化の後に、チェックポイントの決定ヘッドの重みを基準にしたグラフの監査 (5.2 節) で、ヘッドが FP32 のまま残ったことを確かめます。

---

## 4. パリティ検証と実測削減効果

### 4.1 配布モデルでの実績

| モデル            | FP32 容量                     | INT8 容量                     | 容量削減率      | Top-1 一致率 (代表 10 件) | MAE (代表 10 件 + 合成 20 件) | コサイン類似度 (代表 10 件 + 合成 20 件) |
| :---------------- | :---------------------------- | :---------------------------- | :-------------- | :------------------------ | :---------------------------- | :--------------------------------------- |
| **Tier 2 (310M)** | 1,270,052,804 B (1,211.2 MiB) | **563,632,511 B** (537.5 MiB) | **55.62% 削減** | 100.0%                    | 0.0711                        | 0.9993                                   |
| **Tier 1 (130M)** | 530,308,141 B (505.7 MiB)     | **291,956,556 B** (278.4 MiB) | **44.95% 削減** | 100.0%                    | 0.2019                        | 0.9990                                   |

- 容量は、ファイルのバイト数です。MB (10^6) と MiB (2^20) を混ぜずに、バイト数を併記しています
- Top-1 一致率 100% は、**代表 10 件**での値です。評価一式 (診断用評価、各 57〜6,930 件) では、判定の一致率は 0.93〜1.00 で、正解率の差は 1.7pt 以内でした
- MAE とコサイン類似度は、代表 10 件と合成テンソル 20 件を合算した値です。代表 10 件だけでは、コサイン類似度は両 Tier とも 0.9997、MAE は Tier 2 が 0.0576、Tier 1 が 0.1647 でした。コサイン類似度は `quantize_metadata.json` に記録されません

条件と評価一式での比較表は、
[ベンチマーク: 量子化パリティ評価 (docs/benchmarks/quantization-parity.md)](../benchmarks/quantization-parity.md) を参照してください。

---

## 5. エクスポート ＆ 量子化の実行手順

### 5.1 ステップ 1: FP32 ONNX エクスポート

`export.run_export` を実行し、訓練済みチェックポイントと較正設定を ONNX 形式にエクスポートします。

```bash
cd train

# Tier 2 (310M) の FP32 エクスポート (config.json に未記載の場合は --backbone を明示)
uv run python -m export.run_export \
  --checkpoint runs/rlcd_tier2/best_checkpoint \
  --backbone sbintuitions/modernbert-ja-310m \
  --calibration runs/calibration/calib_<日時>/calibration.json \
  --output-dir ../models/modernbert-310m-fp32

# (参考) Tier 1 (130M) の FP32 エクスポート
uv run python -m export.run_export \
  --checkpoint runs/rlcd_tier1/best_checkpoint \
  --calibration runs/calibration/calib_<日時>/calibration.json \
  --output-dir ../models/modernbert-130m-fp32
```

#### エクスポートの検証

`export.run_export` は、ONNX を書き出した後に、バンドルを作る前に、次の 2 種類の検証を実行します。

1. **形状の検証**: 5 通りの形状で、PyTorch と ONNX Runtime のロジットを比べます。形状は、(バッチ、系列長、候補数) = (1, 64, 2)、(4, 256, 5)、(3, 128, 16)、(2, 512, 32)、(1, 1024, 4) です。判定は `|差| <= atol + rtol * |ORT の値|` で、既定は atol 1e-5、rtol 1e-4 です。`--tolerance` と `--rtol` で変えられます。
2. **検証ゲート**: 学習データとサーバーを要しない 4 つの確認です。1 つが不合格でも、残りは実行します。誤差の上限は既定で 1e-4 で、`--tolerance` と `--rtol` では変わりません。

| ゲート              | 確かめること                                                                                           |
| :------------------ | :----------------------------------------------------------------------------------------------------- |
| `graph_audit`       | グラフに、型の入力と契約の版があり、決定ヘッドの重みを使うこと                                         |
| `torch_onnx_parity` | 型と系列長と候補数が混ざったバッチで、PyTorch と ONNX Runtime の、有効な候補のロジットが一致すること   |
| `permutation`       | Choice の候補の読み取り順 (`op_indices`) を入れ替えると、ロジットも同じ順に入れ替わること (置換同変性) |
| `padding`           | 系列長と候補数のパディングを変えても、有効な候補のロジットが変わらないこと (パディングの不変性)        |

- どちらかに 1 つでも不合格があると、終了コード 1 で終了し、成果物のバンドル (トークナイザー、較正設定、メタデータ) は作りません。このとき、書き出した FP32 の `model.onnx` は、出力先に残ります
- 出力の差が小さく、欠陥を見分けられない行があると、ゲートは不合格になります
- 結果は `export_metadata.json` の `validation_summary` に、形状ごとの誤差とゲートごとの合否で残ります
- `--skip-validation` を付けると、形状の検証とゲートの両方を実行しません。このとき `validation_summary` は `null` になります。量子化の後のグラフの監査 (5.2) は、この指定と関係なく実行します

### 5.2 ステップ 2: ハイブリッド動的 INT8 量子化

エクスポートされた FP32 バンドルに対して `export.quantize` を実行し、
INT8 量子化モデルとパリティ検証メタデータを生成します。
`--checkpoint` には、ステップ 1 と同じチェックポイントを指定します。
量子化の後に、チェックポイントの決定ヘッドの重みを基準にして、FP32 と INT8 のグラフを監査します
(ヘッドの重みの有無、ヘッドが FP32 のまま残ること、バックボーンが INT8 化されること、記録との一致)。
パリティ検証は、代表サンプルのうち FP32 側の上位 2 候補の確率の差が 0.1 以上の入力で、判定がすべて一致することを求めます。該当する入力が無い場合は不合格です。あわせて、平均コサイン類似度 0.99 以上と平均絶対誤差 0.25 未満を求めます。
パリティ検証か、グラフの監査に不合格の場合は、終了コード 1 で終了します。
このとき、出力先の `model.onnx` は `model.onnx.rejected` に改名して退避します。配布の手順が `model.onnx` の存在だけで成果物を採用しても、不合格のモデルを同梱しないためです。検証が例外で落ちた場合も同じです。
結果は `quantize_metadata.json` の `audit_passed` と `audit_violations` に残ります。
旧契約 (v1) のモデルは、グラフに型の入力が無く、チェックポイントも現行のヘッドで読めないため、量子化できません。
開発用の `sokuto quantize` も、同じ `--checkpoint` を必須の引数に取り、Python の量子化パイプラインへ渡します。

`export.quantize` は、`--model-dir` を省略すると、実行したディレクトリによらず、リポジトリのルートの `models/default` を読みます。`--output-dir` は、既存の成果物を上書きしないよう、必ず指定してください。

```bash
cd train

# Tier 2 (310M) ハイブリッド動的 INT8 量子化の実行
uv run python -m export.quantize \
  --model-dir ../models/modernbert-310m-fp32 \
  --output-dir ../models/modernbert-310m-int8 \
  --checkpoint runs/rlcd_tier2/best_checkpoint \
  --per-channel \
  --verify

# (参考) Tier 1 (130M) ハイブリッド動的 INT8 量子化の実行
uv run python -m export.quantize \
  --model-dir ../models/modernbert-130m-fp32 \
  --output-dir ../models/quantized \
  --checkpoint runs/rlcd_tier1/best_checkpoint \
  --per-channel \
  --verify
```

### 5.3 ステップ 3: 量子化ユニットテストの実行

ヘッド保護ノード同定ロジック、動的軸の許容性、およびバンドル整合性をテストスイートで検証します。

```bash
cd train

# 量子化パイプラインのユニットテスト
uv run pytest export/test_head_nodes.py export/test_quantize.py -v
```

生成された `models/modernbert-310m-int8/` (Tier 1 は `models/quantized/`) ディレクトリは、
Rust 推論サーバー(`sokuto-server`)のモデルディレクトリや、Docker コンテナのマウント先に指定できます。

> [!WARNING]
> `export.run_export` は、`--output-dir` を省略すると `models/default` に出力し、既存の成果物を上書きします。
> 出力先は、必ず指定してください。
