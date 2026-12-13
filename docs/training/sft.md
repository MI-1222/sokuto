# 多重タスク SFT (教師あり指示学習) ガイド

`sokuto` のデシジョンヘッドおよび ModernBERT バックボーンを、Choice(選択)、Score(順序評価)、Noul(真偽判定)
の 3 大プリミティブに適合させる教師あり指示学習(Supervised Fine-Tuning: SFT)の手順と設計仕様を解説します。

> [!NOTE]
> この文書は、学習コードの現行の既定値と構成を説明します。
> 現行のコードに CORAL と NLI の専用ヘッドは無く、損失の既定は Choice が CE、Score が RPS、Noul が BCE です。
> 配布中の Tier 1 / Tier 2 の学習時の損失とヘッドの構成について、確認できる記録は残っていません。
> 配布の ONNX に CORAL や NLI の専用ヘッドは含まれません。
> Tier 1 は全プリミティブ共通の MLP だけ、Tier 2 は SAB と Choice のヘッドだけで、Score と Noul も Choice のヘッドで計算します。

---

## 1. SFT パイプラインの概要

SFT の目的は、事前学習済み双方向エンコーダに対し、
動的オプションマーカー `[OP]` の表現学習と、
提示順序への依存を減らした確率決定境界を形成することです。

```mermaid
flowchart TD
  subgraph Inputs ["入力バッチ構築"]
    Tokens["input_ids + attention_mask"]
    OP_Idx["op_indices （各候補 [OP] 位置）"]
    Mask["op_mask （パディング候補遮断マスク）"]
  end

  subgraph Forward ["フォワードパス"]
    Tokens --> Embed["[OP] 埋め込み層<br/>（lr_embed = 5e-5）"]
    Embed --> Backbone["ModernBERT エンコーダ全層<br/>（lr_backbone = 2e-5）"]
    Backbone --> Hidden["全トークン隠れ層表現"]
    OP_Idx --> Gather["OptionGatherLayer （FP32）"]
    Hidden --> Gather
    Gather --> SAB["型の FiLM 変調 → 置換同変アテンション （SAB）<br/>（lr_head = 2e-4）"]
    SAB --> Head["スカラー MLP<br/>（全候補で共有。型の違いは FiLM で与える）"]
  end

  subgraph LossEngine ["複合損失エンジン （JevMultiTaskLoss）"]
    Head --> Logits["有効候補ロジット"]
    Mask --> LossCalc["動的損失ディスパッチ"]
    Logits --> LossCalc
    LossCalc --> L_Choice["Choice: CE （任意で Label Smoothing / Focal）"]
    LossCalc --> L_Score["Score: RPS （任意で EMD）"]
    LossCalc --> L_Noul["Noul: BCE （任意で ASL）"]
    LossCalc --> L_Aux["補助対照損失: InfoNCE （既定は重み 0 で無効）"]
  end
```

---

## 2. 3 系統 Differential LR (層別学習率制御)

モデルの各層は初期状態と役割が大きく異なるため、
単一の学習率ではなく 3 系統の Differential Learning Rate を設定しています([`train/training/sft/optim.py`](../../train/training/sft/optim.py))。

| パラメータグループ | 推奨学習率 | 主な対象層                                                                           | 設計意図・過去の改善理由                                                                                   |
| :----------------- | :--------- | :----------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| **`lr_backbone`**  | `2.0e-5`   | ModernBERT Transformer エンコーダ全層                                                | 事前学習済みの豊かな日本語言語表現・文脈理解能力の破滅的忘却(Catastrophic Forgetting)を防止。              |
| **`lr_embed`**     | `5.0e-5`   | 名前に `embeddings` を含む入力埋め込み層                                             | 語彙に追加された特殊トークン `[OP]` のセントロイド初期化ベクトルを、既存語彙空間と調和させつつ素早く適合。 |
| **`lr_head`**      | `2.0e-4`   | `decision_head` (型の FiLM、SAB、スカラー MLP)、`gather_layer` (`OptionGatherLayer`) | ランダム初期化されたデシジョンヘッドを迅速に収束させ、バックボーンへ適切な勾配をフィードバック。           |

また、バイアス項、正規化層(`LayerNorm.weight`, `norm.weight`)、および型の FiLM の埋め込みは重み減衰率 `0.0` とし、
デシジョンヘッドのそれ以外の重みには `head_weight_decay = 0.001`、
バックボーンと入力埋め込み層には `weight_decay = 0.01` をグループ分離して適用します。

---

## 3. 複合損失エンジン (`JevMultiTaskLoss`)

可変候補数に対応するバッチにおいて、
パディング領域への確率漏洩を遮断しつつ、各決定タスクに適合した損失を計算します([`train/training/losses/loss.py`](../../train/training/losses/loss.py))。

既定の損失は、Choice が CE、Score が RPS、Noul が BCE です。
ラベル平滑化、Focal Loss、EMD、ASL、InfoNCE は、設定で指定したときだけ使う任意の損失です。

各プリミティブの理論的数理背景については、
[アーキテクチャ: プリミティブ数理 (docs/architecture/primitives.md)](../architecture/primitives.md) を参照してください。

### 3.1 Choice 型: クロスエントロピー (既定) とその拡張

既定は、有効候補だけの softmax に対するクロスエントロピーです。
次の 2 つは、設定で指定したときだけ加わります。

- **ラベル平滑化 (`label_smoothing`、既定 0.0)**: 正解ワンホットベクトル $y_k$ を $(1 - \epsilon)y_k + \frac{\epsilon}{K}$ へ緩和し、ロジットの無限大発散を抑制。
- **Focal Loss の変調係数 (`focal_gamma`、既定 0.0)**: 容易に識別可能なサンプルの損失寄与を $(1 - p_t)^\gamma$ で減衰させ、境界サンプルの勾配を強調。0 より大きいときに有効。

### 3.2 Score 型: RPS (既定) と EMD

従来の多クラス Softmax / クロスエントロピーでは、
「正解 1 に対する誤答 2」と「正解 1 に対する誤答 5」が同一のペナルティとして扱われ、
順序関係が学習できませんでした([PR #3](https://github.com/MI-1222/sokuto/pull/3) での課題)。

現行のコードは、累積分布関数(CDF)の差を使う順序損失で学習します。
`score_loss_type` で次のどちらかを選びます。

- **`rps` (既定)**: 順位確率スコア (Ranked Probability Score) 損失。CDF の差の二乗を、段階数 $K - 1$ で割って平均します。
- **`emd`**: Earth Mover's Distance (Wasserstein-1 距離) 損失。`score_loss_power` で 1 (Smooth L1) か 2 (二乗) を選びます。

$$\mathcal{L}_{\text{RPS}} = \frac{1}{K-1} \sum_{m=0}^{K-2} (P_m - Q_m)^2$$

$$\mathcal{L}_{\text{EMD}} = \sum_{k=0}^{K-2} |P_k - Q_k|^{r}$$

ここで $P_k$ は予測分布の累積確率、$Q_k$ は正解ワンホットの累積確率、$r$ は `score_loss_power` です。
正解から離れた段階を予測するほど、大きなペナルティが課されます。

> [!NOTE]
> CORAL (順序回帰の累積リンク) の専用ヘッドは、現行のコードにありません。
> `score_loss_type` に `"coral"` を指定すると `ValueError` になります。
> 配布中のモデルの学習時の損失について、確認できる記録は残っておらず、配布の ONNX に CORAL のヘッドは含まれません。

### 3.3 Noul 型: 非対称重み付き BCE & ASL (Asymmetric BCE / ASL)

真偽判定において、負例(偽・異常)の見逃しリスクと誤検知リスクが非対称である実務要件に応えるため、
正例重み係数 $\alpha_{\text{pos}}$ とラベル平滑化係数 $\epsilon$ を持つ二値クロスエントロピー(`AsymmetricBCELoss`)を、
既定の損失として適用します。
既定の $\alpha_{\text{pos}} = 1$、$\epsilon = 0$ は、2 候補の softmax のクロスエントロピーと一致します。
`noul_loss_type: asl` を指定すると、負例に対する動的マージン減衰を備えた非対称損失(`AsymmetricLoss: ASL`)に切り替えられます。
ASL は、真の比率が 0.5 の点でも最適な出力が約 0.64 になり、確率が偏るため、既定にはしていません。

### 3.4 補助対照損失 (State-[OP] InfoNCE)

State の文脈埋め込み $h_{\text{state}}$ と、
正解の $[OP]$ 候補埋め込み $h_{[OP]}^*$ のコサイン類似度を直接高める補助対照損失です。
重み `contrastive_weight` の既定は 0.0 で、**既定では無効**です。
0 より大きい値を指定したときだけ、温度 `contrastive_temperature` (既定 0.07) の InfoNCE が総損失に加わります。

---

## 4. 過去の課題と方針転換(PR #1 〜 PR #5)

`sokuto` の SFT 学習パイプラインは、以下の失敗と改善を経て現在の構造に到達しました。

1. **英語 ModernBERT による日本語破綻 (PR [#1](https://github.com/MI-1222/sokuto/pull/1), [#2](https://github.com/MI-1222/sokuto/pull/2))**:
   当初検証した英語向けの ModernBERT では、日本語の入力で確率が一様分布に縮退しました。形態素解析器が不要な `sbintuitions/modernbert-ja` へ移行しました。
2. **位置バイアスへの対策 (PR [#3](https://github.com/MI-1222/sokuto/pull/3), [#5](https://github.com/MI-1222/sokuto/pull/5))**:
   初期の線形射影ヘッドでは、選択肢の提示順序によって確率が大きく変わりました。動的シャッフル学習に加え、位置埋め込みを持たない **Set Attention Block (SAB)** をヘッドに挿入しました。
   ただし、SAB があるのは配布モデルでは Tier 2 だけで、Tier 1 にはありません。Tier 2 でも順序の入れ替えで確率は変わります。診断用評価では、変動の平均が 0.73〜4.07%、最大が 36% 超でした ([ベンチマーク](../benchmarks/index.md))。

---

## 5. SFT 学習の実行手順

### 5.1 設定ファイル (`config.yaml`)

基本設定は [`train/training/sft/config.py`](../../train/training/sft/config.py) に定義されていますが、
パラメータを一括カスタマイズしたい場合は、
以下のような YAML ファイルを作成して `--config <設定ファイルパス>` で読み込ませることができます。

```yaml
# Tier 2 (310M) の設定例 (損失は、省略時の既定値のまま)
model_name_or_path: 'sbintuitions/modernbert-ja-310m'
max_sequence_length: 8192
dataset_names:
  - 'jglue_marc_ja'
  - 'jglue_jnli'
  - 'jglue_jsts'
  - 'jglue_jcommonsenseqa'
negative_ratio: 0.15
max_samples_per_dataset: 5000
batch_size: 8
gradient_accumulation_steps: 2
learning_rate_backbone: 2.0e-5
learning_rate_embed: 5.0e-5
learning_rate_head: 2.0e-4
weight_decay: 0.01
num_epochs: 3
warmup_ratio: 0.1
mixed_precision: 'bf16'
eval_metric: 'composite_metric'
evaluate_position_bias: true
seed: 42
output_dir: 'runs/sft'
```

設定例と異なる既定値と、設定例で省略した主な既定値は、次のとおりです。

| 項目                      | 既定値     |
| :------------------------ | :--------- |
| `batch_size`              | 16         |
| `num_epochs`              | 5          |
| `mixed_precision`         | `'no'`     |
| `early_stopping_patience` | 3          |
| `label_smoothing`         | 0.0 (無効) |
| `focal_gamma`             | 0.0 (無効) |
| `score_loss_type`         | `'rps'`    |
| `noul_loss_type`          | `'bce'`    |
| `contrastive_weight`      | 0.0 (無効) |

> [!NOTE]
> 合成データ (`synthetic_all` など) は、リポジトリに同梱していません。
> `train/data/synthetic/output/synthetic_all.jsonl` が無い状態で指定すると、警告を出して 0 件として扱います。
> 生成の仕組みは [データセット作成・変換ガイド](datasets.md) を参照してください。

### 5.2 コマンドライン実行

`train/` ディレクトリに移動し、`main.py` または `training.sft.run_sft` を実行します。

```bash
cd train

# Tier 2 (310M) の学習の実行
uv run python main.py \
  --model-name-or-path sbintuitions/modernbert-ja-310m \
  --dataset-names jglue_marc_ja jglue_jnli jglue_jsts jglue_jcommonsenseqa \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --num-epochs 3 \
  --mixed-precision bf16 \
  --output-dir runs/sft_tier2

# (参考) Tier 1 (130M) 軽量版での実行
uv run python main.py \
  --model-name-or-path sbintuitions/modernbert-ja-130m \
  --batch-size 16 \
  --gradient-accumulation-steps 1 \
  --num-epochs 3 \
  --output-dir runs/sft_tier1
```

### 5.3 検証メトリクスと最良モデルの選定

検証フェーズでは、各エポック終了時に Choice(50%)、Score(25%)、Noul(25%)の加重平均からなる複合メトリクス `composite_metric` を算出し、
最良チェックポイント(`best_checkpoint/`)を自動保存します([`train/training/sft/metrics.py`](../../train/training/sft/metrics.py))。

$$\text{composite\_metric} = 0.50 \times \text{Acc}_{\text{choice}} + 0.25 \times \max(0.0, 1.0 - \min(\text{MAE}_{\text{score}}, 1.0)) + 0.25 \times \text{Acc}_{\text{noul}}$$

検証の指標には、型ごとの較正と順序の指標も含まれます。Choice の `choice_ece`、Score の `score_qwk`・`score_mae_normalized`(段階数 K − 1 で割った MAE)・`score_normalized_rps`・`score_ece`、Noul の `noul_auc`・`noul_ece` です。
定義は評価ハーネス([`train/eval/harness/metrics.py`](../../train/eval/harness/metrics.py))と同じで、ECE の区間の数は件数に合わせて決まります(1 区間あたり 20 件を下限とし、最大 10 区間)。これらは検証の終わりにまとめて計算し、訓練のステップでは計算しません。

Score の二峰性を調べる診断値として、予測分布の標準偏差の平均 `score_predictive_std` と、最大確率の段階と期待値の絶対差の平均 `score_argmax_expectation_gap` も出ます(どちらも段階の幅の単位)。期待値が「山と山の間」に落ちる二峰の予測では、後者が大きくなります。また、正解の段階の確率が `confident_wrong_threshold` 未満の Score の件数 `score_confident_wrong`、Score の件数 `score_samples`、その割合 `score_confident_wrong_rate` も、訓練と同じ名前で出ます。

最良チェックポイントと早期終了の判定には、`eval_metric` で指定した指標を使います。指標ごとに向きが決まっており、`composite_metric`・各正解率・`score_qwk`・`noul_auc` は大きいほど良く、`loss`・`score_mae`・`score_normalized_rps`・`score_confident_wrong_rate`・各 ECE は小さいほど良い指標として比べます。向きの不明な名前(件数や、小さいほど良いとは限らない `score_predictive_std`・`score_argmax_expectation_gap` を含む)と、検証の結果に無い名前を指定すると `ValueError` になります。

※ なお、選択肢順序シャッフルに対する位置バイアス(変動幅 $\Delta p_{\max}$ や合格率 Pass Rate)は、`evaluate_position_bias: true` 設定時に独立して自動計測・追跡されます。

SFT 完了後、出力された最良チェックポイントを
次章 [RLCD ガイド (rlcd.md)](rlcd.md) の強化学習初期重みとして使用します。
