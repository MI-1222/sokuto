# 厳密適格スコアに基づく RLCD (較正強化学習) ガイド

SFT 後のチェックポイントに対し、
厳密適格スコアリング規則(Strictly Proper Scoring Rules)を報酬関数とした強化学習
(RLCD: Reinforcement Learning from Calibrated Decisions / Listwise DPO)
を適用し、出力確率の過信を抑えて確率較正誤差(ECE)を減らすことを目指す手順を解説します。

> [!NOTE]
> 配布中の Tier 1 / Tier 2 は、RLCD を通っていません。
> 現行のヘッド (型の FiLM、SAB、スカラー MLP) での RLCD の効果は、測っていません。
> 現行のコードで確認したのは、小さな SFT チェックポイントを 1 エポック回し、学習、検証、保存が最後まで動くことだけです。

---

## 1. RLCD の目的と設計思想

クロスエントロピー損失を用いた SFT のみでは、
予測確率が実際の正答率とずれることがあります。
配布モデルの診断用評価では、Tier 1 が過信、Tier 2 が自信不足の傾向を示し、較正は不十分です ([ベンチマーク](../benchmarks/accuracy-calibration.md))。

「確信度 80% と出力された判断は、実際に 80% の確率で正解である」という状態を目指し、
**「正直に真の事後確率を出力したときにのみ期待報酬が最大化される」数理的性質(厳密適格性)** を持つスコアリング規則を報酬としてポリシーをファインチューニングします。

```mermaid
flowchart TD
  subgraph PolicyRollout ["1. ロジット空間摂動サンプリング （GRPO）"]
    Head["SFT 済みデシジョンヘッド"] --> CleanLogits["ベース決定ロジット z"]
    CleanLogits --> Perturb["ガウス摂動付与: z + N（0, σ²I）<br/>（G 個のグループ候補生成）"]
    Perturb --> Probs["摂動確率分布群 P_1, ..., P_G"]
  end

  subgraph RewardEngine ["2. 厳密適格スコア報酬計算 （ProperScoringEngine）"]
    Probs --> Scoring["タスク別動的ディスパッチ"]
    Scoring --> R_Choice["Choice: 有界対数 + 球面の混合報酬 （brier_weight > 0 のとき Brier を加える）"]
    Scoring --> R_Noul["Noul: 有界対数 + 球面の混合報酬 （brier_weight > 0 のときは、Brier + 球面の混合報酬）"]
    Scoring --> R_Score["Score: RPS 順序報酬と有界対数の混合"]
    Scoring --> Adv["グループ内平均正規化アドバンテージ A_g"]
  end

  subgraph Update ["3. ポリシー更新 （Listwise DPO / GRPO）"]
    Adv --> LossCalc["選好ランキング損失 / 方策勾配計算"]
    LossCalc --> GradBack["ヘッド勾配逆伝播<br/>（※ バックボーン Transformer は凍結保護）"]
  end
```

---

## 2. 厳密適格スコアリング規則 (Strictly Proper Scoring Rules)

`train/training/rlcd/scoring.py` に実装されている 4 種類の適格スコアリング関数を解説します。
各スコアリング関数の理論的証明については、
[アーキテクチャ: プリミティブ数理 (docs/architecture/primitives.md)](../architecture/primitives.md) を参照してください。

### 2.1 有界対数スコア ($S_{\log}$ / $\tilde{S}_{\log}$)

正解候補 $y$ に対する予測確率 $p_y$ の対数を取り、
下限値(デフォルト: $-10.0$)でクランプして勾配爆発を防ぎます。

$$S_{\log}(p, y) = \max(\ln(p_y), -10.0)$$

$$\tilde{S}_{\log} = 1.0 - \frac{S_{\log}}{-10.0} \in [0, 1]$$

### 2.2 球面スコア ($S_{\text{sph}}$)

確率ベクトルの $L_2$ ノルムで正規化されたスコアであり、大域的な有界性と滑らかな勾配を提供します。

$$S_{\text{sph}}(p, y) = \frac{p_y}{\sqrt{\sum_{k=1}^K p_k^2}} \in [0, 1]$$

### 2.3 Brier スコア ($S_{\text{brier}}$)

予測確率ベクトルと正解ワンホットベクトルの二乗ユークリッド距離に基づくスコアです。

$$S_{\text{brier}}(p, y) = 1.0 - \frac{1}{2} \sum_{k=1}^K (p_k - \mathbb{I}(k = y))^2 \in [0, 1]$$

### 2.4 順位確率スコア ($S_{\text{rps}}$: Score 型専用)

順序尺度における累積分布関数(CDF)の差分二乗和であり、
正解からの離れ度合いに応じた連続的ペナルティを課します。

$$S_{\text{rps}}(p, y) = 1.0 - \frac{1}{K-1} \sum_{m=1}^{K-1} \left( \sum_{k=1}^m p_k - \mathbb{I}(y \le m) \right)^2 \in [0, 1]$$

---

## 3. 最適化方式: GRPO と Listwise DPO

`train/training/rlcd/rlcd_trainer.py` では 2 種類の最適化方式をサポートしています。

1. **GRPO (Group Relative Policy Optimization)**:
   単一の入力サンプルに対し、ロジット空間でガウス摂動 $\mathcal{N}(0, \sigma^2)$(デフォルト $\sigma=0.10$)を加えた $G$ 個の摂動出力候補を生成。グループ内の平均報酬 $\bar{R}$ と標準偏差 $\sigma_R$ で正規化した相対アドバンテージ $A_g = \frac{R_g - \bar{R}}{\sigma_R}$ を用いて方策勾配更新を行います。
2. **Listwise DPO (Plackett-Luce Ranking Loss)**:
   生成された摂動候補群を適格スコア順にランク付けし、選好確率(Plackett-Luce モデル)に対するクロスエントロピー損失を直接最小化します。

### バックボーン凍結制御

言語バックボーン(ModernBERT)の事前学習重みを破壊しないよう、
RLCD の CLI では `--freeze-backbone`(デフォルト: 有効)によりバックボーンの勾配計算を停止し、
デシジョンヘッド(型の FiLM、SAB、スカラー MLP)のみを最適化します。
`RLCDConfig.freeze_backbone` の既定は無効ですが、CLI の `--freeze-backbone` の既定は有効です (`--no-freeze-backbone` で解除)。

---

## 4. 効果の測定状況

RLCD が較正誤差や位置バイアスを減らすかどうかは、現行のヘッドでは測っていません。
以前、この節には RLCD の導入による ECE、Brier スコア、位置バイアスの改善を示す表がありましたが、
出典のランを特定できないため削除しました。

配布モデルと RLCD の関係は、次のとおりです。

- 配布中の Tier 1 / Tier 2 の元のランは、どちらも RLCD を通っていない
- 配布モデルの較正は、SFT の後の温度スケーリングだけで行っており、不十分である ([事後温度較正ガイド](calibration.md))

---

## 5. RLCD 学習の実行手順

### 5.1 コマンドライン実行

SFT で出力された最良チェックポイントを指定し、`training.rlcd.run_rlcd` を実行します。

```bash
cd train

# Tier 2 (310M) RLCD (GRPO モード) の実行
uv run python -m training.rlcd.run_rlcd \
  --checkpoint-dir runs/sft_tier2/best_checkpoint \
  --output-dir runs/rlcd_tier2 \
  --optimization-mode grpo \
  --epochs 2 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 5.0e-5

# (参考) Listwise DPO モードでの実行
uv run python -m training.rlcd.run_rlcd \
  --checkpoint-dir runs/sft_tier2/best_checkpoint \
  --output-dir runs/rlcd_tier2_dpo \
  --optimization-mode listwise_dpo \
  --epochs 2 \
  --batch-size 8
```

### 5.2 ユニットテストによる数理検証

適格スコアリング規則、RLCD 方策勾配、および損失逆伝播の健全性をテストスイートで確認できます。

```bash
cd train

# 厳密適格スコア関数のユニットテスト
uv run pytest training/rlcd/test_scoring.py -v

# RLCD パイプライン・損失関数のユニットテスト
uv run pytest training/rlcd/test_rlcd.py -v
```

RLCD 完了後、
得られた最適化重みを用いて次章 [事後温度較正ガイド (calibration.md)](calibration.md) に進みます。
