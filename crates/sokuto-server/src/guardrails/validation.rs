//! # ガードレール設定の検証補助モジュール
//!
//! 各設定構造体の `validate` が共有する値域検査を提供する。
//! 戻り値のエラー文字列は `"<フィールド名> <理由>"` の形式で、
//! 設定セクション名の付与は `GuardrailConfig::validate` が担う。

/// 1 以上の整数であることを検査する。
pub(crate) fn ensure_at_least_one(name: &str, value: usize) -> Result<(), String> {
    if value == 0 {
        return Err(format!("{name} は 1 以上でなければならない (現在値: 0)。"));
    }
    Ok(())
}

/// 有限の浮動小数点数であることを検査する。
///
/// `NaN` や無限大の閾値は比較が常に偽となり、検知をすり抜けるフェイルオープンの原因となる。
pub(crate) fn ensure_finite(name: &str, value: f64) -> Result<(), String> {
    if !value.is_finite() {
        return Err(format!(
            "{name} は有限値でなければならない (現在値: {value})。"
        ));
    }
    Ok(())
}

/// `[0.0, 1.0]` の範囲にある有限値であることを検査する。
pub(crate) fn ensure_unit_interval(name: &str, value: f64) -> Result<(), String> {
    if !(0.0..=1.0).contains(&value) {
        return Err(format!(
            "{name} は 0.0 以上 1.0 以下の有限値でなければならない (現在値: {value})。"
        ));
    }
    Ok(())
}

/// 正の有限値であることを検査する。
pub(crate) fn ensure_positive_finite(name: &str, value: f64) -> Result<(), String> {
    if !(value.is_finite() && value > 0.0) {
        return Err(format!(
            "{name} は 0 より大きい有限値でなければならない (現在値: {value})。"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ensure_at_least_one_rejects_zero() {
        assert!(ensure_at_least_one("n", 0).is_err());
        assert!(ensure_at_least_one("n", 1).is_ok());
    }

    #[test]
    fn test_ensure_unit_interval_rejects_non_finite_and_out_of_range() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.1] {
            assert!(ensure_unit_interval("p", bad).is_err(), "bad={bad}");
        }
        for ok in [0.0, 0.5, 1.0] {
            assert!(ensure_unit_interval("p", ok).is_ok(), "ok={ok}");
        }
    }

    #[test]
    fn test_ensure_positive_finite_rejects_zero_and_non_finite() {
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert!(ensure_positive_finite("t", bad).is_err(), "bad={bad}");
        }
        assert!(ensure_positive_finite("t", 1.0).is_ok());
    }

    #[test]
    fn test_ensure_finite_rejects_non_finite() {
        assert!(ensure_finite("e", f64::NAN).is_err());
        assert!(ensure_finite("e", f64::INFINITY).is_err());
        assert!(ensure_finite("e", -2.5).is_ok());
    }
}
