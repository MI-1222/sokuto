//! # 環境変数読み取り補助モジュール
//!
//! 環境変数を型付きの設定値へ解釈する関数を提供する。
//! 解釈できない値は無言で既定値に置き換えず、警告ログを出力して設定ミスに気づけるようにする。

use std::str::FromStr;

/// 環境変数の文字列を `T` として解釈する。
///
/// 未設定の場合は `None` を返す。解釈できない値が指定された場合は、
/// 設定ミスに気づけるよう警告ログを出力したうえで `None` を返す。
/// 呼び出し側は `None` を既定値へのフォールバックとして扱う。
///
/// # 引数
/// - `name`: 環境変数名。警告ログに使用する。
/// - `raw`: 環境変数の値。未設定の場合は `None`。
pub fn parse_env_value<T: FromStr>(name: &str, raw: Option<&str>) -> Option<T> {
    let raw = raw?;
    match raw.parse::<T>() {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!("環境変数 {name} の値 `{raw}` を解釈できないため、既定値を使用します。");
            None
        }
    }
}

/// 環境変数の文字列を真偽値として解釈する。
///
/// `1`, `true`, `yes`, `on` を真、`0`, `false`, `no`, `off` を偽とし、大文字小文字は区別しない。
/// 未設定の場合は `None` を返す。解釈できない値が指定された場合は、
/// [`parse_env_value`] と同様に警告ログを出力して `None` を返す。
///
/// # 引数
/// - `name`: 環境変数名。警告ログに使用する。
/// - `raw`: 環境変数の値。未設定の場合は `None`。
pub fn parse_env_bool(name: &str, raw: Option<&str>) -> Option<bool> {
    let raw = raw?;
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => {
            tracing::warn!(
                "環境変数 {name} の値 `{raw}` を真偽値として解釈できないため、既定値を使用します。"
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_env_value_unset_and_invalid_return_none() {
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", None), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("abc")), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("70000")), None);
    }

    #[test]
    fn test_parse_env_value_parses_valid_values() {
        assert_eq!(
            parse_env_value::<u16>("SOKUTO_PORT", Some("8080")),
            Some(8080)
        );
    }

    #[test]
    fn test_parse_env_bool_parses_boolean_values() {
        for raw in ["1", "true", "TRUE", "Yes", "on"] {
            assert_eq!(parse_env_bool("X", Some(raw)), Some(true), "{raw}");
        }
        for raw in ["0", "false", "False", "no", "OFF"] {
            assert_eq!(parse_env_bool("X", Some(raw)), Some(false), "{raw}");
        }
    }

    #[test]
    fn test_parse_env_bool_unset_and_invalid_return_none() {
        assert_eq!(parse_env_bool("X", None), None);
        assert_eq!(parse_env_bool("X", Some("maybe")), None);
        assert_eq!(parse_env_bool("X", Some("")), None);
    }
}
