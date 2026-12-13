# 事後温度較正 (Calibration) ガイド

`sokuto` が出力する予測確率の信頼性を高めるため、
検証データを用いてタスク種別・候補数バケット別に最適温度係数 $\tau^*$ を探索し、
本番推論設定 `calibration.json` を生成する手順を解説します。

> [!NOTE]
> 配布中の Tier 1 / Tier 2 の確率は、較正が不十分です (診断用評価の Choice で、Adaptive ECE は 27.2〜32.1%)。
> 配布モデルの温度は、Tier 2 が 0.989〜1.113 でほぼ 1 で、Tier 1 は候補数 3〜5 の Choice で 3.31 です。
> 温度を求めたときのデータと手順の記録は残っていません。
> 測定値は [ベンチマーク: 精度と較正 (docs/benchmarks/accuracy-calibration.md)](../benchmarks/accuracy-calibration.md) を参照してください。

---

## 1. 事後温度較正の必要性と目的

モデルの学習(SFT / RLCD)が完了した時点でも、
候補数(2 択、5 択、77 択など)の相違や Softmax の幾何学的性質により、
候補数ごとに確率の歪み度合いが異なります。

事後温度較正では、
**予測順位(Top-1 の正解)を変化させることなく** 、
ロジットスケーリング $z_i \leftarrow z_i / \tau$ を適用することで、
期待較正誤差(Expected Calibration Error: ECE)を小さくします。

```mermaid
flowchart TD
  subgraph DataCache ["1. ロジットキャッシュ （LogitCache）"]
    ValData["検証データ"] --> Forward["モデル推論 （勾配なし）"]
    Forward --> Cache["インメモリキャッシュ<br/>（logits, op_mask, labels, q_types, counts）"]
  end

  subgraph Bucketing ["2. バケット分割"]
    Cache --> B_Choice["Choice 型<br/>（2, 3-5, 6-10, 11+）"]
    Cache --> B_Score["Score 型<br/>（2-5, 6-10）"]
    Cache --> B_Noul["Noul 型<br/>（noul）"]
  end

  subgraph Optimization ["3. 正則化付き 1 変数凸最適化 （Bounded Brent 法）"]
    B_Choice --> Opt["min_τ { NLL(τ) + λ(ln τ)² }<br/>探索範囲: [0.05, 5.0]"]
    B_Score --> Opt
    B_Noul --> Opt
  end

  subgraph Output ["4. 成果物出力"]
    Opt --> CalibJSON["calibration.json<br/>（Rust ランタイム向け温度マップ）"]
    Opt --> Report["信頼性ダイアグラム ＆ 評価レポート<br/>（ECE, Brier, ウィルソン信頼区間）"]
  end
```

---

## 2. 候補数バケット分割仕様

候補数の多寡によってロジットの総和およびエントロピーのダイナミクスが異なるため、
以下のバケット定義([`train/calibration/config.py`](../../train/calibration/config.py))に従って独立に温度係数を同定します。
この定義は Rust ランタイム([`crates/sokuto-core/src/contract/calibration.rs`](../../crates/sokuto-core/src/contract/calibration.rs))の判定ロジックと整合しています。

| タスク種別 | バケット名 | 適用条件                    | 想定する用途                 |
| :--------- | :--------- | :-------------------------- | :--------------------------- |
| **Choice** | `"2"`      | 候補数 $K = 2$              | 二者択一                     |
| **Choice** | `"3-5"`    | 候補数 $3 \le K \le 5$      | 常識推論・多肢選択の標準領域 |
| **Choice** | `"6-10"`   | 候補数 $6 \le K \le 10$     | 中規模カテゴリ分類           |
| **Choice** | `"11+"`    | 候補数 $K \ge 11$           | Banking77 などの広基数分類   |
| **Score**  | `"2-5"`    | 評価段階数 $2 \le K \le 5$  | JSTS / 5 段階星評価          |
| **Score**  | `"6-10"`   | 評価段階数 $6 \le K \le 10$ | 詳細順序尺度評価             |
| **Noul**   | `"noul"`   | 二値真偽判定 ($K = 2$)      | 真偽の確率                   |

### 2.1 バケットの状態と、温度の決まり方

各バケットの温度は、次のいずれかの状態で決まります。
サンプルが不足するバケットと、精度が偶然水準に近いバケットは、最適化せず、`default_temperature` (既定 `1.0`) のままにします。
バケットごとの規定値 (候補数が多いほど大きい温度) は、較正の実行では使いません。
ただし、`export.run_export` で `calibration.json` が見つからないときに書き出す既定の設定は、契約の既定値 (`train/contract.py` の `TemperatureMap`) を使い、Choice の温度が 1.05〜1.35 になります。Rust 側の既定 (すべて 1.0) とは一致しません。`--calibration` を必ず指定してください。

| 状態              | 条件                                                                   | 温度                        |
| :---------------- | :--------------------------------------------------------------------- | :-------------------------- |
| `SPARSE_FALLBACK` | バケットのサンプル数が `min_samples_per_bucket` (既定 15) 未満         | `default_temperature` (1.0) |
| `ACCURACY_GATED`  | 検証正解率が、期待偶然確率 × `accuracy_gating_factor` (既定 1.15) 以下 | `default_temperature` (1.0) |
| `OPTIMIZED`       | 上の 2 つに当てはまらない                                              | 最適化で求めた $\tau^*$     |

---

## 3. 正則化付き温度最適化 (Bounded Brent 法)

従来の温度スケーリングでは、負の対数尤度(NLL)のみを最小化するため、
サンプル数が少ないバケットやモデルが未収束の場合に
**温度 $\tau$ が探索上限(5.0)へ張り付き、予測が一様分布(ランダム予測)化する** という重大な失敗が発生していました(PR [#1](https://github.com/MI-1222/sokuto/pull/1), [#2](https://github.com/MI-1222/sokuto/pull/2) での課題)。

`sokuto` では、この問題を防ぐため**二重の安全弁**を導入しています([`train/calibration/optimizer.py`](../../train/calibration/optimizer.py))。

### 3.1 対数温度事前分布ペナルティ

基準温度 $\tau = 1.0$ からの過度な乖離を抑止するため、
幾何学的対称性を持つ対数空間での正則化項を導入した目的関数を採用しています。

$$\min_{\tau \in [0.05, 5.0]} \left\{ \text{NLL}(\tau) + \lambda (\ln \tau)^2 \right\}$$

ここで $\lambda = 0.2$ (デフォルト `reg_lambda`、[`train/calibration/config.py`](../../train/calibration/config.py)) とし、
Scipy の `minimize_scalar(method='bounded')`(Bounded Brent 法)を用いて高速・決定論的に最適解を同定します。

### 3.2 精度ゲーティング安全弁

モデルの予測能力が偶然確率(Chance Level)程度に留まっている状態で温度最適化を行うと、
NLL を下げるために不当に温度が高まり、出力が一様分布化します。

これを遮断するため、各サンプルの有効候補数 $K_i$ から算出される期待偶然確率
$\text{Chance Level} = \frac{1}{N} \sum_{i=1}^N \frac{1}{K_i}$
に対し、ゲーティング倍率(`accuracy_gating_factor = 1.15`)を乗じた閾値を設定しています。

$$\text{閾値} = \text{Chance Level} \times 1.15$$

検証正解率がこの閾値以下の場合は最適化処理を中断し、
ステータス `ACCURACY_GATED` として温度を `default_temperature` (既定 $\tau = 1.0000$) に固定します。

---

## 4. `calibration.json` のスキーマ仕様

最適化されたパラメータは、
Python と Rust の契約仕様([`train/contract.py`](../../train/contract.py), [`crates/sokuto-core/src/contract/calibration.rs`](../../crates/sokuto-core/src/contract/calibration.rs))に従い、
以下の JSON フォーマットで保存されます。
値は、形式を示す例です (Tier 2 の配布モデルの温度)。

```json
{
  "version": "1.0",
  "default_temperature": 1.0,
  "temperature_map": {
    "choice": {
      "2": 1.0,
      "3-5": 1.113,
      "6-10": 1.0,
      "11+": 1.0
    },
    "score": {
      "2-5": 1.0,
      "6-10": 1.0513
    },
    "noul": 0.989
  },
  "gating_thresholds": {
    "high_threshold": 0.7,
    "low_threshold": 0.35,
    "top_margin_threshold": 0.15,
    "ood_enabled": true,
    "energy_threshold": -1.0,
    "energy_temperature": null,
    "loose_energy_threshold": null,
    "ood_min_confidence": null,
    "ood_min_margin": null
  }
}
```

較正の実行が出力する `gating_thresholds` は、上の既定値のままです。
ゲーティングと OOD の閾値は、較正では求めません。
配布モデルの `calibration.json` では、Tier 2 が閾値を別に調整して持ち、Tier 1 は `gating_thresholds` を持ちません。

エクスポート (`export.run_export`、`export.quantize`) は、配置するモデルの `model_sha256` と、
契約の版を持つモデルでは `contract_version` を `calibration.json` へ書き足します。

> [!IMPORTANT]
> Rust ランタイム側の型定義において、
> `temperature_map.noul` は辞書型ではなくスカラー浮動小数点数型 (`f64`) です。
> また、ゲーティング閾値フィールドは `"gating_thresholds"` としてシリアライズされます。

---

## 5. 較正の実行手順と評価

### 5.1 `calibration.json` の生成 (ノートブック 04)

`calibration.json` を出力するのは、[`train/notebooks/04_temperature_scaling.py`](../../train/notebooks/04_temperature_scaling.py) (marimo のノートブック) です。
チェックポイントを選び、探索範囲、最小サンプル数、正則化の強さ、ゲーティングの倍率を指定して実行します。

```bash
cd train

# ノートブックを開く
uv run marimo edit notebooks/04_temperature_scaling.py
```

実行すると、`runs/calibration/calib_<日時>/` に次の成果物が保存されます。

| ファイル                                           | 内容                           |
| :------------------------------------------------- | :----------------------------- |
| `calibration.json`                                 | Rust 側の契約ファイル          |
| `calibration_run_config.yaml`                      | 較正の実行設定                 |
| `calibration_metrics.json`                         | 最適化の前後のメトリクス       |
| `run_metadata.json`                                | 環境と Git の情報              |
| `summary.md`                                       | 人間向けの確認レポート         |
| `plots/`                                           | 信頼性ダイアグラム (PNG / SVG) |
| `calibration_report.json`、`calibration_report.md` | 合否判定のレポート             |

> [!WARNING]
> ノートブックの「合成シミュレーションデータ (高速デモモード)」は、乱数のロジットを使う動作確認用です。
> このモードの温度と ECE は、モデルの性能を表しません。
>
> チェックポイントを選んだ場合、ノートブックは検証データとして `banking77`、`mnli_choice`、`sst5`、`mnli_noul` の validation スプリットを固定で読み込みます。
> 日本語のモデルの較正には、読み込むデータセットをコードで差し替える必要があります。
>
> バックボーンの識別子は、チェックポイントの**親ディレクトリ**の `config.json` から読みます。無い場合 (RLCD の出力など) は、英語の `answerdotai/ModernBERT-base` になります。
> また、デシジョンヘッドの `mlp_hidden_size` を渡さないため、これを指定して学習したチェックポイントは読み込めません。

### 5.2 合否判定の一括評価 (`verify_model_criteria`)

訓練済みチェックポイントを検証データで評価し、固定の基準で合否を表示します。
**`calibration.json` は出力しません。** 温度は、評価のためにメモリ上で求めるだけです。

```bash
cd train

# Tier 2 (310M) チェックポイントに対する一括評価
uv run python -m calibration.verify_model_criteria \
  --checkpoint-dir runs/rlcd_tier2/best_checkpoint \
  --batch-size 64
```

判定する項目は、次のとおりです。

- 事後 ECE が 0.08 以下
- 確信度 0.8 の区間の実正答率が 78〜82%
- Brier スコアが 10% 以上改善
- Choice の精度が 88% 以上、Score の MAE が 0.40 以下
- 位置バイアスの最大変動幅が 1.0% 以下
- Rust のガードレールのテスト (`cargo test -p sokuto-server --test guardrails`) が通る

温度と事後 ECE は、同じ検証データで求めます。
この検証データは、SFT の最良エポックの選択にも使うため、事後 ECE は楽観的な値になりえます。

### 5.3 信頼性ダイアグラムの描画

保存済みの `calibration_metrics.json` から、ウィルソン信頼区間付きの信頼性ダイアグラム画像と判定レポートを再生成します。

```bash
cd train

# 較正メトリクスからプロットと判定レポートを生成
uv run python -m calibration.run_eval \
  --metrics runs/calibration/calib_<日時>/calibration_metrics.json \
  --output-dir runs/calibration/eval_report
```

出力先 `runs/calibration/eval_report/plots/` に、
各バケットの信頼性ダイアグラム画像(PNG)および Markdown 評価レポートが保存されます。

### 5.4 ユニットテストの実行

較正アルゴリズム(適応的 ECE、正則化による発散防止、ウィルソン信頼区間)の数理テスト

```bash
cd train

# 較正エンジンのユニットテスト実行
uv run pytest calibration/test_calibration_evaluation.py -v
uv run pytest calibration/test_calibration.py -v -k "ece or metrics or regularized"
```

本章で生成された `calibration.json` を用いて、
[ONNX エクスポート ＆ INT8 量子化ガイド (quantization.md)](quantization.md) で本番推論バンドルをビルドします。
