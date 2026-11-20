//! # 算術・数え上げ事前集計ヘルパーモジュール (Arithmetic Annotation)
//!
//! 小規模エンコーダーモデルが原理的に苦手とする厳密な四則演算 (金額合算など) や
//! 配列要素のカウントを前処理で決定論的に代行し、State 末尾に集計メタデータを透過付加する。

use serde_json::Value;

use crate::state_text::StateValueExt;

/// 算術事前集計設定構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArithmeticConfig {
    /// 構造化 State に対する事前集計を有効にするか。
    pub enable_aggregation: bool,
    /// 集計対象とする代表的な数値フィールド名のリスト。
    pub target_numeric_keys: Vec<String>,
}

impl Default for ArithmeticConfig {
    fn default() -> Self {
        Self {
            enable_aggregation: true,
            target_numeric_keys: vec![
                "amount".to_string(),
                "total".to_string(),
                "total_amount".to_string(),
                "price".to_string(),
                "quantity".to_string(),
                "cost".to_string(),
            ],
        }
    }
}

/// 集計サマリー情報。
#[derive(Debug, Default, Clone)]
struct DerivedSummary {
    item_count: Option<usize>,
    key_count: Option<usize>,
    numeric_sums: Vec<(String, f64)>,
}

/// キー名が集計対象ターゲットに厳格に一致するか判定する。
#[inline]
fn matches_target_key(key: &str, target_keys: &[String]) -> bool {
    let lower = key.to_lowercase();
    target_keys.iter().any(|target| {
        lower == *target
            || lower.ends_with(&format!("_{target}"))
            || lower.starts_with(&format!("{target}_"))
    })
}

/// オブジェクト配列から、ターゲットキーごとの数値合計を `{label_prefix}total_{key}` 名で追記する。
///
/// 各要素のうち、オブジェクトかつ当該キーが数値であるものだけを合算対象とする。
/// 合算対象が 1 件もないキーは追記しない。
///
/// # 引数
/// - `arr`: 走査対象の配列。
/// - `target_keys`: 集計対象とするキー名のリスト。
/// - `label_prefix`: 合計名の接頭辞。複数の配列が同じキーを持つ場合に名前が衝突しないよう、
///   配列を保持するフィールド名を `"{field}_"` の形で渡す。トップレベル配列では空文字列を渡す。
/// - `numeric_sums`: 合計の追記先。
fn push_object_array_totals(
    arr: &[Value],
    target_keys: &[String],
    label_prefix: &str,
    numeric_sums: &mut Vec<(String, f64)>,
) {
    for key in target_keys {
        let mut sum = 0.0;
        let mut match_count = 0;
        for item in arr {
            if let Some(obj) = item.as_object()
                && let Some(val_num) = obj.get(key).and_then(|v| v.as_f64())
            {
                sum += val_num;
                match_count += 1;
            }
        }
        if match_count > 0 {
            numeric_sums.push((format!("{label_prefix}total_{key}"), sum));
        }
    }
}

/// 集計値を注記用の文字列へ整形する。
///
/// 整数値で `i64` の範囲内なら小数点なし、範囲外なら `i64` へ飽和させず小数点なしの 10 進表記、
/// 小数を含む場合は小数点以下 2 桁で出力する。
fn format_numeric_value(value: f64) -> String {
    if value.fract() != 0.0 {
        return format!("{value:.2}");
    }
    // `i64::MAX as f64` は 2^63 に丸められるため、上限は未満で比較する。
    if value >= i64::MIN as f64 && value < i64::MAX as f64 {
        format!("{}", value as i64)
    } else {
        format!("{value:.0}")
    }
}

/// JSON 値から統計サマリーを再帰的または表層走査で集計する。
fn inspect_and_aggregate(val: &Value, target_keys: &[String]) -> Option<DerivedSummary> {
    let mut summary = DerivedSummary::default();

    match val {
        Value::Array(arr) => {
            summary.item_count = Some(arr.len());

            // 数値配列の場合の合計
            let mut num_sum = 0.0;
            let mut num_count = 0;
            for item in arr {
                if let Some(n) = item.as_f64() {
                    num_sum += n;
                    num_count += 1;
                }
            }
            if num_count > 0 && num_count == arr.len() {
                summary
                    .numeric_sums
                    .push(("elements_sum".to_string(), num_sum));
            }

            // オブジェクト配列の場合の指定キー合計
            push_object_array_totals(arr, target_keys, "", &mut summary.numeric_sums);
        }
        Value::Object(obj) => {
            summary.key_count = Some(obj.len());

            for (k, v) in obj {
                // 配列フィールドのカウント
                if let Some(arr) = v.as_array() {
                    summary
                        .numeric_sums
                        .push((format!("{k}_count"), arr.len() as f64));

                    // 配列内のオブジェクトの数値キー合計 (フィールド名で修飾して衝突を防ぐ)
                    push_object_array_totals(
                        arr,
                        target_keys,
                        &format!("{k}_"),
                        &mut summary.numeric_sums,
                    );
                }

                // 特定数値フィールド
                if matches_target_key(k, target_keys)
                    && let Some(num) = v.as_f64()
                {
                    summary.numeric_sums.push((k.clone(), num));
                }
            }
        }
        _ => return None,
    }

    if summary.item_count.is_some() || summary.key_count.is_some() {
        Some(summary)
    } else {
        None
    }
}

/// State 文字列および JSON Value を検査し、事前集計サマリーブロックを生成する。
///
/// JSON 文字列はこの関数内でパースする。線形化などと同じパース結果を共有したい場合は、
/// `StateValueExt::as_structured_state` で 1 回だけパースして `compute_arithmetic_summary_for_structured` を用いる。
///
/// # 引数
/// - `state_val`: リクエストの State (`serde_json::Value`)。
/// - `config`: 算術設定。
///
/// # 戻り値
/// 集計可能な項目が存在した場合は `[Derived Stats: ...]` の注記文字列を返却する。
pub fn compute_arithmetic_summary(state_val: &Value, config: &ArithmeticConfig) -> Option<String> {
    if !config.enable_aggregation {
        return None;
    }
    let target = state_val.as_structured_state()?;
    compute_arithmetic_summary_for_structured(&target, config)
}

/// パース済みの構造化 JSON (`Object` / `Array`) から事前集計サマリーブロックを生成する。
///
/// # 引数
/// - `target_val`: `StateValueExt::as_structured_state` 等で得たオブジェクトまたは配列。
/// - `config`: 算術設定。
///
/// # 戻り値
/// 集計可能な項目が存在した場合は `[Derived Stats: ...]` の注記文字列を返却する。
pub fn compute_arithmetic_summary_for_structured(
    target_val: &Value,
    config: &ArithmeticConfig,
) -> Option<String> {
    if !config.enable_aggregation {
        return None;
    }

    let summary = inspect_and_aggregate(target_val, &config.target_numeric_keys)?;

    let mut parts = Vec::new();

    if let Some(items) = summary.item_count {
        parts.push(format!("item_count={items}"));
    }
    if let Some(keys) = summary.key_count {
        parts.push(format!("key_count={keys}"));
    }
    for (k, v) in summary.numeric_sums {
        parts.push(format!("{k}={}", format_numeric_value(v)));
    }

    if parts.is_empty() {
        None
    } else {
        Some(format!("\n[Derived Stats: {}]", parts.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_compute_arithmetic_summary_array_objects() {
        let config = ArithmeticConfig::default();
        let val = json!([
            {"name": "item A", "amount": 1000},
            {"name": "item B", "amount": 2500},
            {"name": "item C", "amount": 1500}
        ]);

        let summary = compute_arithmetic_summary(&val, &config);
        assert!(summary.is_some());
        let s = summary.unwrap();
        assert!(s.contains("item_count=3"));
        assert!(s.contains("total_amount=5000"));
    }

    #[test]
    fn test_compute_arithmetic_summary_numbers_array() {
        let config = ArithmeticConfig::default();
        let val = json!([10, 20, 30, 40]);

        let summary = compute_arithmetic_summary(&val, &config);
        assert!(summary.is_some());
        let s = summary.unwrap();
        assert!(s.contains("item_count=4"));
        assert!(s.contains("elements_sum=100"));
    }

    #[test]
    fn test_compute_arithmetic_summary_top_level_array_keeps_total_prefix() {
        let config = ArithmeticConfig::default();
        let val = json!([{"amount": 1}, {"amount": 2}]);

        let s = compute_arithmetic_summary(&val, &config).unwrap();
        assert!(s.contains("total_amount=3"));
    }

    #[test]
    fn test_compute_arithmetic_summary_same_key_in_multiple_arrays_is_distinguished() {
        let config = ArithmeticConfig::default();
        let val = json!({
            "items": [{"amount": 1000}, {"amount": 500}],
            "discounts": [{"amount": 200}]
        });

        let s = compute_arithmetic_summary(&val, &config).unwrap();
        assert!(s.contains("items_total_amount=1500"));
        assert!(s.contains("discounts_total_amount=200"));
        assert_eq!(s.matches("total_amount=").count(), 2);
    }

    #[test]
    fn test_compute_arithmetic_summary_array_total_does_not_collide_with_scalar_field() {
        let config = ArithmeticConfig::default();
        let val = json!({
            "total_amount": 99,
            "items": [{"amount": 1}, {"amount": 2}]
        });

        let s = compute_arithmetic_summary(&val, &config).unwrap();
        assert!(s.contains(", total_amount=99") || s.contains("total_amount=99,"));
        assert!(s.contains("items_total_amount=3"));
    }

    #[test]
    fn test_format_numeric_value_does_not_saturate_beyond_i64() {
        assert_eq!(format_numeric_value(5000.0), "5000");
        assert_eq!(format_numeric_value(-42.0), "-42");
        assert_eq!(format_numeric_value(1.5), "1.50");
        assert_eq!(format_numeric_value(1e19), "10000000000000000000");
        assert_eq!(format_numeric_value(-1e19), "-10000000000000000000");
        assert_eq!(format_numeric_value(i64::MAX as f64), "9223372036854775808");
    }

    #[test]
    fn test_compute_arithmetic_summary_large_sum_is_not_saturated() {
        let config = ArithmeticConfig::default();
        let val = json!([{"amount": 6.0e18}, {"amount": 6.0e18}]);

        let s = compute_arithmetic_summary(&val, &config).unwrap();
        assert!(s.contains("total_amount=12000000000000000000"));
    }
}
