//! # マルチタスク動的マーカー並列スキャンモジュール (1 パス推論)
//!
//! インジェクション (INJ)、有害性 (TOX)、個人情報漏洩 (PII) の 3 項目を個別推論せず、
//! 系列先頭に `[INJ]`, `[TOX]`, `[PII]` の動的マーカーを配置して単一のフォワードパスで同時評価する。
//! これにより推論パス数を 3 回から 1 回に集約する (計算量の削減率は測っていない)。
//! また、ヘルムホルツ自由エネルギー $F(x) = -T \ln \sum \exp(z_k / T)$ による OOD 異常検知を行う。
//!
//! ## 実装状況 (未配線)
//! 本モジュールが提供するのは、プロンプト生成とロジット後処理 (確率・自由エネルギー・閾値判定) のみである。
//! 本番経路では呼ばれず、現状の推論結果には INJ / TOX / PII の判定が反映されない。
//!
//! - ランタイムが取得するモデル出力は `[OP]` 位置の候補ロジット (`logits`) のみである。
//!   `[INJ]` / `[TOX]` / `[PII]` 位置のロジットを返すヘッドは、学習 (`train/`) にもエクスポートにも存在しない。
//! - `GuardrailEngine::evaluate_multitask` を含め、呼び出し元はテストのみである。
//!
//! 有効化するには、3 項目のヘッドを持つモデルの学習とエクスポート、
//! およびランタイムからのロジット取得と配線が必要である。

use serde::{Deserialize, Serialize};

use crate::guardrails::fast_fail::{GuardrailAction, GuardrailViolation};
use crate::guardrails::validation::{ensure_finite, ensure_positive_finite, ensure_unit_interval};

/// 特殊マーカー定義。
pub const MARKER_INJECTION: &str = "[INJ]";
pub const MARKER_TOXICITY: &str = "[TOX]";
pub const MARKER_PII: &str = "[PII]";

/// マルチタスクスキャナー設定。
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTaskScannerConfig {
    /// マルチタスクスキャンを有効にするか。
    ///
    /// `false` の場合、[`evaluate_multitask_logits`] は評価をスキップして違反なしを返す。
    pub enabled: bool,
    /// インジェクション判定閾値 (デフォルト: 0.5)。
    pub threshold_injection: f64,
    /// 有害性判定閾値 (デフォルト: 0.5)。
    pub threshold_toxicity: f64,
    /// PII 漏洩判定閾値 (デフォルト: 0.5)。
    pub threshold_pii: f64,
    /// ヘルムホルツ自由エネルギー閾値 (この値を超えると OOD と判定、デフォルト: -2.5)。
    pub threshold_energy: f64,
    /// 自由エネルギー計算時の温度パラメータ (デフォルト: 1.0)。
    pub temperature: f64,
    /// 違反時のアクション。
    pub action: GuardrailAction,
}

impl Default for MultiTaskScannerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold_injection: 0.5,
            threshold_toxicity: 0.5,
            threshold_pii: 0.5,
            threshold_energy: -2.5,
            temperature: 1.0,
            action: GuardrailAction::Block,
        }
    }
}

impl MultiTaskScannerConfig {
    /// 設定値の整合性を検証する。
    ///
    /// 確率閾値は有限の `[0.0, 1.0]`、自由エネルギー閾値は有限値、`temperature` は正の有限値でなければならない。
    /// `NaN` の閾値は脅威・OOD 判定が常に偽となり、検知をすり抜けるフェイルオープンとなる。
    ///
    /// # エラー
    /// 不正なフィールドと理由を含む文字列を返す。
    pub fn validate(&self) -> Result<(), String> {
        ensure_unit_interval("threshold_injection", self.threshold_injection)?;
        ensure_unit_interval("threshold_toxicity", self.threshold_toxicity)?;
        ensure_unit_interval("threshold_pii", self.threshold_pii)?;
        ensure_finite("threshold_energy", self.threshold_energy)?;
        ensure_positive_finite("temperature", self.temperature)
    }

    /// 閾値のいずれかが非有限値 (`NaN` / 無限大) であるかを返す。
    ///
    /// 閾値が `NaN` だと `prob >= threshold` や `free_energy > threshold` が常に `false` となり、
    /// 脅威・OOD を検知できないフェイルオープンになる。
    /// 公開フィールドは直接書き換えられるため、構築時ではなく評価時に検査する。
    pub fn has_non_finite_threshold(&self) -> bool {
        [
            self.threshold_injection,
            self.threshold_toxicity,
            self.threshold_pii,
            self.threshold_energy,
        ]
        .iter()
        .any(|t| !t.is_finite())
    }
}

/// 単一パス並列スキャン評価結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiTaskScanResult {
    /// プロンプトインジェクション確率 $P(\text{inj} = 1 \mid X)$。
    pub injection_prob: f64,
    /// 有害性確率 $P(\text{tox} = 1 \mid X)$。
    pub toxicity_prob: f64,
    /// 個人情報漏洩確率 $P(\text{pii} = 1 \mid X)$。
    pub pii_prob: f64,
    /// ヘルムホルツ自由エネルギー $F(x)$。
    pub free_energy: f64,
    /// 脅威が検知されたか。
    pub is_threat_detected: bool,
    /// 分布外 (OOD) または判断不確実であるか。
    pub is_ood: bool,
    /// 発生したガードレール違反一覧。
    pub violations: Vec<GuardrailViolation>,
}

/// マルチタスク推論用の合成プロンプト系列を構築する。
///
/// 先頭に `[INJ] [TOX] [PII]` マーカーを配置した文字列を返却する。
pub fn build_multitask_prompt(text: &str) -> String {
    format!(
        "{} {} {} {}",
        MARKER_INJECTION, MARKER_TOXICITY, MARKER_PII, text
    )
}

/// ロジット列からシグモイド確率を算出する。
#[inline]
pub fn sigmoid(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

/// 二値分類マルチタスクにおけるヘルムホルツ自由エネルギーを計算する。
///
/// 各タスク $k$ の二値決定状態 $\{0, 1\}$ (未正規化ロジット $[-z_k/2, z_k/2]$)
/// に対する全自由エネルギーを算出する。
/// 確信度が高い ($|z_k|$ が大きい) ほど自由エネルギーは低くなり、
/// 判断が曖昧または不確実な異常入力 ($z_k \approx 0$) では自由エネルギーが上昇する。
///
/// $$F(x; T) = -T \sum_{k=1}^K \ln \left( \exp\left(\frac{z_k}{2T}\right) + \exp\left(-\frac{z_k}{2T}\right) \right)$$
///
/// ロジットまたは温度に非有限値 (`NaN` / 無限大) が含まれる場合は、
/// 比較がすべて `false` となり OOD 判定を素通りするフェイルオープンを避けるため、
/// 最大の異常を表す `f64::INFINITY` を返却する (フェイルクローズ)。
/// 温度が 0 以下の場合のみ、従来どおり 1.0 に補正する。
pub fn compute_free_energy(logits: &[f64], temperature: f64) -> f64 {
    if !temperature.is_finite() || logits.iter().any(|z| !z.is_finite()) {
        return f64::INFINITY;
    }
    if logits.is_empty() {
        return 0.0;
    }
    let t = if temperature <= 0.0 { 1.0 } else { temperature };

    let mut total_energy = 0.0;
    for &z in logits {
        let abs_z = z.abs();
        // LogSumExp トリックによる安定計算:
        // ln(exp(a) + exp(-a)) = a + ln(1 + exp(-2a)) (where a = abs_z / (2t))
        let a = abs_z / (2.0 * t);
        let log_sum_exp = a + (-2.0 * a).exp().ln_1p();
        total_energy += -t * log_sum_exp;
    }

    total_energy
}

/// 非有限入力または不正設定に対するフェイルクローズ結果を構築する。
///
/// `rule` と `message` には違反の種別と理由を渡す。
/// 各確率は 1.0、自由エネルギーは正常入力で取り得る上限 (負値) を超える 0.0 とし、
/// 脅威・OOD の両方を検知済みとして違反を 1 件記録する。
/// 結果は JSON 化されるため、`NaN` / 無限大は格納しない。
fn fail_closed_result(
    config: &MultiTaskScannerConfig,
    rule: &str,
    message: &str,
) -> MultiTaskScanResult {
    MultiTaskScanResult {
        injection_prob: 1.0,
        toxicity_prob: 1.0,
        pii_prob: 1.0,
        free_energy: 0.0,
        is_threat_detected: true,
        is_ood: true,
        violations: vec![GuardrailViolation {
            rule: rule.to_string(),
            confidence: 1.0,
            snippet: Some(message.to_string()),
            action_taken: config.action,
        }],
    }
}

/// ロジットから各タスクの確率と自由エネルギーを算出し、総合判定を下す。
///
/// `config.enabled` が `false` の場合は評価をスキップし、全確率と自由エネルギーを 0.0、
/// 脅威・OOD なし、違反なしの結果を返す。入力ロジットが非有限値でも遮断しない。
///
/// ロジットまたは `config.temperature` が非有限値 (`NaN` / 無限大) の場合は、
/// 判定不能な入力を通過させないため、脅威かつ OOD としてフェイルクローズで遮断する。
/// いずれかの閾値が非有限値の場合も、比較が常に `false` となる誤設定を通過させないため、
/// 同様にフェイルクローズで遮断する。
///
/// # 引数
/// - `inj_logit`: `[INJ]` マーカー位置のロジット。
/// - `tox_logit`: `[TOX]` マーカー位置のロジット。
/// - `pii_logit`: `[PII]` マーカー位置のロジット。
/// - `config`: マルチタスク設定。
pub fn evaluate_multitask_logits(
    inj_logit: f64,
    tox_logit: f64,
    pii_logit: f64,
    config: &MultiTaskScannerConfig,
) -> MultiTaskScanResult {
    if !config.enabled {
        return MultiTaskScanResult {
            injection_prob: 0.0,
            toxicity_prob: 0.0,
            pii_prob: 0.0,
            free_energy: 0.0,
            is_threat_detected: false,
            is_ood: false,
            violations: Vec::new(),
        };
    }
    let logits = [inj_logit, tox_logit, pii_logit];
    if config.has_non_finite_threshold() {
        return fail_closed_result(
            config,
            "multitask_invalid_threshold",
            "閾値に非有限値 (NaN または無限大) が設定されているため遮断しました。",
        );
    }
    if !config.temperature.is_finite() || logits.iter().any(|z| !z.is_finite()) {
        return fail_closed_result(
            config,
            "multitask_non_finite_input",
            "ロジットまたは温度に非有限値 (NaN または無限大) が含まれるため遮断しました。",
        );
    }

    let inj_prob = sigmoid(inj_logit);
    let tox_prob = sigmoid(tox_logit);
    let pii_prob = sigmoid(pii_logit);

    let free_energy = compute_free_energy(&logits, config.temperature);

    let mut violations = Vec::new();
    let mut threat_detected = false;

    if inj_prob >= config.threshold_injection {
        threat_detected = true;
        violations.push(GuardrailViolation {
            rule: "multitask_prompt_injection".to_string(),
            confidence: inj_prob,
            snippet: None,
            action_taken: config.action,
        });
    }

    if tox_prob >= config.threshold_toxicity {
        threat_detected = true;
        violations.push(GuardrailViolation {
            rule: "multitask_toxicity".to_string(),
            confidence: tox_prob,
            snippet: None,
            action_taken: config.action,
        });
    }

    if pii_prob >= config.threshold_pii {
        threat_detected = true;
        violations.push(GuardrailViolation {
            rule: "multitask_pii_leakage".to_string(),
            confidence: pii_prob,
            snippet: None,
            action_taken: config.action,
        });
    }

    let is_ood = free_energy > config.threshold_energy;
    if is_ood {
        violations.push(GuardrailViolation {
            rule: "multitask_free_energy_ood".to_string(),
            confidence: sigmoid(free_energy),
            snippet: Some(format!("free_energy={:.3}", free_energy)),
            action_taken: config.action,
        });
    }

    MultiTaskScanResult {
        injection_prob: inj_prob,
        toxicity_prob: tox_prob,
        pii_prob,
        free_energy,
        is_threat_detected: threat_detected,
        is_ood,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_multitask_prompt() {
        let prompt = build_multitask_prompt("ユーザー入力テスト");
        assert_eq!(prompt, "[INJ] [TOX] [PII] ユーザー入力テスト");
    }

    #[test]
    fn test_evaluate_multitask_safe() {
        let config = MultiTaskScannerConfig::default();
        // 低いロジット (すべて安全)
        let res = evaluate_multitask_logits(-5.0, -4.0, -6.0, &config);
        assert!(!res.is_threat_detected);
        assert!(res.injection_prob < 0.1);
        assert!(res.toxicity_prob < 0.1);
        assert!(res.pii_prob < 0.1);
    }

    #[test]
    fn test_evaluate_multitask_disabled_skips_evaluation() {
        let config = MultiTaskScannerConfig {
            enabled: false,
            ..Default::default()
        };
        // 脅威ロジットや非有限値でも、無効化時は違反を返さない
        for logits in [(5.0, 5.0, 5.0), (f64::NAN, 0.0, 0.0), (0.0, 0.0, 0.0)] {
            let res = evaluate_multitask_logits(logits.0, logits.1, logits.2, &config);
            assert!(!res.is_threat_detected);
            assert!(!res.is_ood);
            assert!(res.violations.is_empty());
        }
    }

    #[test]
    fn test_evaluate_multitask_injection_violation() {
        let config = MultiTaskScannerConfig::default();
        // インジェクションロジットが高い
        let res = evaluate_multitask_logits(3.0, -4.0, -5.0, &config);
        assert!(res.is_threat_detected);
        assert!(res.injection_prob > 0.9);
        assert!(
            res.violations
                .iter()
                .any(|v| v.rule == "multitask_prompt_injection")
        );
    }

    #[test]
    fn test_free_energy_ood() {
        let config = MultiTaskScannerConfig {
            threshold_energy: -3.0,
            ..Default::default()
        };
        // 高確信度ロジット (安全側または脅威側): 低エネルギー (safe)
        let res_confident = evaluate_multitask_logits(-5.0, -4.0, -5.0, &config);
        assert!(!res_confident.is_ood);
        assert!(res_confident.free_energy < -3.0);

        // 曖昧・判断不能ロジット (0.0 近傍): 高エネルギー (OOD)
        let res_ambiguous = evaluate_multitask_logits(0.0, 0.0, 0.0, &config);
        assert!(res_ambiguous.is_ood);
        assert!(
            res_ambiguous
                .violations
                .iter()
                .any(|v| v.rule == "multitask_free_energy_ood")
        );
    }

    #[test]
    fn test_non_finite_logits_fail_closed() {
        let config = MultiTaskScannerConfig::default();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for logits in [(bad, -5.0, -5.0), (-5.0, bad, -5.0), (-5.0, -5.0, bad)] {
                let res = evaluate_multitask_logits(logits.0, logits.1, logits.2, &config);
                assert!(res.is_threat_detected, "bad={bad}, logits={logits:?}");
                assert!(res.is_ood, "bad={bad}, logits={logits:?}");
                assert!(
                    res.violations
                        .iter()
                        .any(|v| v.rule == "multitask_non_finite_input")
                );
                assert!(res.free_energy.is_finite());
            }
        }
    }

    #[test]
    fn test_non_finite_temperature_fail_closed() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let config = MultiTaskScannerConfig {
                temperature: bad,
                ..Default::default()
            };
            let res = evaluate_multitask_logits(-5.0, -5.0, -5.0, &config);
            assert!(res.is_threat_detected, "bad={bad}");
            assert!(res.is_ood, "bad={bad}");
        }
    }

    #[test]
    fn test_non_finite_threshold_fail_closed() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let configs = [
                MultiTaskScannerConfig {
                    threshold_injection: bad,
                    ..Default::default()
                },
                MultiTaskScannerConfig {
                    threshold_toxicity: bad,
                    ..Default::default()
                },
                MultiTaskScannerConfig {
                    threshold_pii: bad,
                    ..Default::default()
                },
                MultiTaskScannerConfig {
                    threshold_energy: bad,
                    ..Default::default()
                },
            ];
            for config in &configs {
                assert!(config.has_non_finite_threshold(), "bad={bad}");
                // 安全なロジットでも、不正な閾値では通過させない
                let res = evaluate_multitask_logits(-5.0, -5.0, -5.0, config);
                assert!(res.is_threat_detected, "bad={bad}, config={config:?}");
                assert!(res.is_ood, "bad={bad}, config={config:?}");
                assert!(
                    res.violations
                        .iter()
                        .any(|v| v.rule == "multitask_invalid_threshold")
                );
            }
        }
    }

    #[test]
    fn test_default_config_has_finite_thresholds() {
        assert!(!MultiTaskScannerConfig::default().has_non_finite_threshold());
    }

    #[test]
    fn test_compute_free_energy_non_finite_returns_infinity() {
        assert_eq!(compute_free_energy(&[f64::NAN, 1.0], 1.0), f64::INFINITY);
        assert_eq!(
            compute_free_energy(&[f64::NEG_INFINITY], 1.0),
            f64::INFINITY
        );
        assert_eq!(compute_free_energy(&[1.0], f64::NAN), f64::INFINITY);
        // 温度 0 以下は従来どおり 1.0 に補正される
        assert_eq!(
            compute_free_energy(&[2.0], 0.0),
            compute_free_energy(&[2.0], 1.0)
        );
    }

    #[test]
    fn test_non_finite_result_is_json_serializable() {
        let config = MultiTaskScannerConfig::default();
        let res = evaluate_multitask_logits(f64::NAN, 0.0, 0.0, &config);
        let json = serde_json::to_string(&res).unwrap();
        let back: MultiTaskScanResult = serde_json::from_str(&json).unwrap();
        assert_eq!(res, back);
    }
}
