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

/// 環境変数 `name` を読み取り、`T` として解釈する。
///
/// 解釈の挙動は [`parse_env_value`] に従う。
pub fn read_env_parsed<T: FromStr>(name: &str) -> Option<T> {
    parse_env_value(name, std::env::var(name).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_env_value_未設定と不正値はnone() {
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", None), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("abc")), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("70000")), None);
    }

    #[test]
    fn test_parse_env_value_正常値の解釈に成功() {
        assert_eq!(
            parse_env_value::<u16>("SOKUTO_PORT", Some("8080")),
            Some(8080)
        );
    }
}
