//! # State JSON 値のテキスト展開モジュール
//!
//! リクエストの `state` (`serde_json::Value`) を推論や検証へ渡す文字列として取り出す処理を集約する。
//! `Value::String` は借用のまま参照し、ヒープ確保や複製を行わない。
//! 所有権を持つ呼び出し側では `into_state_text` で内部バッファを移動し、複製を避ける。

use std::borrow::Cow;

use serde_json::Value;

/// State として扱う `serde_json::Value` のテキスト展開を提供する拡張トレイト。
///
/// 展開規則は次のとおり。
///
/// | 値 | 展開結果 |
/// | --- | --- |
/// | `String` | 文字列そのもの |
/// | `Null` | 空文字 |
/// | 上記以外 | JSON 文字列表現 |
pub trait StateValueExt {
    /// State を文字列として借用する。
    ///
    /// `String` と `Null` は借用のためヒープ確保を行わず、
    /// オブジェクト・配列・数値などは JSON 文字列表現を新規に生成する。
    fn as_state_text(&self) -> Cow<'_, str>;

    /// State を所有する `String` として取り出す。
    ///
    /// `String` は内部バッファをそのまま移動するため複製しない。
    fn into_state_text(self) -> String;

    /// State が空白のみ(または `Null`)で、実質的に空かを判定する。
    ///
    /// 構造化 JSON は文字列化せず、常に空ではないとして扱う。
    fn is_state_blank(&self) -> bool;
}

impl StateValueExt for Value {
    fn as_state_text(&self) -> Cow<'_, str> {
        match self {
            Value::String(s) => Cow::Borrowed(s.as_str()),
            Value::Null => Cow::Borrowed(""),
            other => Cow::Owned(other.to_string()),
        }
    }

    fn into_state_text(self) -> String {
        match self {
            Value::String(s) => s,
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }

    fn is_state_blank(&self) -> bool {
        match self {
            Value::Null => true,
            Value::String(s) => s.trim().is_empty(),
            _ => false,
        }
    }
}

/// `Cow` に対して「変更が生じた場合のみ所有する」連鎖変換を適用する。
///
/// `f` が借用を返した場合は入力の所有状態を保ち、新規文字列を返した場合のみ置き換える。
/// `sanitize_text` → `compact_text` → `normalize_temporal` のように、
/// 借用元の寿命が連鎖する変換をヒープ確保なしで合成するために用いる。
pub(crate) fn map_cow<'a>(
    text: Cow<'a, str>,
    f: impl for<'b> FnOnce(&'b str) -> Cow<'b, str>,
) -> Cow<'a, str> {
    match text {
        Cow::Borrowed(borrowed) => f(borrowed),
        Cow::Owned(owned) => {
            // `f` の戻り値が `owned` を借用するため、置換有無のみを取り出してから `owned` を移動する。
            let replaced = match f(&owned) {
                Cow::Owned(new_text) => Some(new_text),
                Cow::Borrowed(_) => None,
            };
            Cow::Owned(replaced.unwrap_or(owned))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_as_state_text_borrows_string_and_null() {
        let string_state = Value::String("在庫が不足している。".to_string());
        let text = string_state.as_state_text();
        assert!(matches!(text, Cow::Borrowed(_)), "文字列の借用に失敗。");
        assert_eq!(text.as_ptr(), string_state.as_str().unwrap().as_ptr());

        assert!(matches!(Value::Null.as_state_text(), Cow::Borrowed("")));
    }

    #[test]
    fn test_as_state_text_serializes_structured_value() {
        let state = json!({"a": 1});
        let text = state.as_state_text();
        assert!(matches!(text, Cow::Owned(_)));
        assert_eq!(text, r#"{"a":1}"#);
    }

    #[test]
    fn test_into_state_text_moves_string_buffer() {
        let original = "x".repeat(64);
        let ptr = original.as_ptr();
        let moved = Value::String(original).into_state_text();
        assert_eq!(moved.as_ptr(), ptr, "文字列バッファの移動に失敗。");

        assert_eq!(Value::Null.into_state_text(), "");
        assert_eq!(json!([1, 2]).into_state_text(), "[1,2]");
    }

    #[test]
    fn test_is_state_blank() {
        assert!(Value::Null.is_state_blank());
        assert!(json!("  \n").is_state_blank());
        assert!(!json!("text").is_state_blank());
        assert!(!json!({}).is_state_blank());
        assert!(!json!(0).is_state_blank());
    }

    #[test]
    fn test_map_cow_keeps_borrowed_when_unchanged() {
        let src = "変更なし。";
        let out = map_cow(Cow::Borrowed(src), |t| Cow::Borrowed(t));
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out.as_ptr(), src.as_ptr());
    }

    #[test]
    fn test_map_cow_reuses_owned_buffer_when_unchanged() {
        let owned = "abc".repeat(16);
        let ptr = owned.as_ptr();
        let out = map_cow(Cow::Owned(owned), |t| Cow::Borrowed(t));
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out.as_ptr(), ptr, "所有バッファの再利用に失敗。");
    }

    #[test]
    fn test_map_cow_replaces_when_changed() {
        let out = map_cow(Cow::Borrowed("a"), |t| Cow::Owned(format!("{t}b")));
        assert_eq!(out, "ab");
        let out = map_cow(Cow::Owned("a".to_string()), |t| Cow::Owned(format!("{t}c")));
        assert_eq!(out, "ac");
    }
}
