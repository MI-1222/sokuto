//! # State JSON 値のテキスト展開モジュール
//!
//! リクエストの `state` (`serde_json::Value`) を推論や検証へ渡す文字列として取り出す処理を集約する。
//! `Value::String` は借用のまま参照し、ヒープ確保や複製を行わない。
//! 所有権を持つ呼び出し側では `into_state_text` で内部バッファを移動し、複製を避ける。

use std::borrow::Cow;
use std::io;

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

    /// `as_state_text` で得られる文字列の `(文字数, UTF-8 バイト数)` を返す。
    ///
    /// 構造化 JSON も文字列を生成せず、シリアライズ結果を数えるだけでヒープ確保を行わない。
    /// 長さの検証や見積もりのみが目的で、本文を必要としない場面で用いる。
    fn state_text_len(&self) -> (usize, usize);

    /// State を構造化 JSON (`Object` / `Array`) として取り出す。
    ///
    /// `Object` / `Array` は借用する。JSON 文字列は先頭(空白除去後)が `{` か `[` の場合のみパースし、
    /// オブジェクトまたは配列として解釈できたときに限り所有値で返す。
    /// 線形化と算術集計が同一のパース結果を共有できるよう、パースはここに集約する。
    fn as_structured_state(&self) -> Option<Cow<'_, Value>>;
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

    fn as_structured_state(&self) -> Option<Cow<'_, Value>> {
        match self {
            Value::Object(_) | Value::Array(_) => Some(Cow::Borrowed(self)),
            Value::String(s) => {
                let trimmed = s.trim();
                if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
                    return None;
                }
                let parsed: Value = serde_json::from_str(trimmed).ok()?;
                (parsed.is_object() || parsed.is_array()).then_some(Cow::Owned(parsed))
            }
            _ => None,
        }
    }

    fn state_text_len(&self) -> (usize, usize) {
        match self {
            Value::String(s) => (s.chars().count(), s.len()),
            Value::Null => (0, 0),
            other => {
                let mut counter = Utf8LenCounter::default();
                if serde_json::to_writer(&mut counter, other).is_ok() {
                    (counter.chars, counter.bytes)
                } else {
                    // `Value` のシリアライズは失敗しない想定だが、万一の場合は文字列化して数える。
                    let text = other.to_string();
                    (text.chars().count(), text.len())
                }
            }
        }
    }
}

/// 書き込まれた UTF-8 バイト列の文字数とバイト数のみを数える `io::Write` 実装。
///
/// 文字数は継続バイト(`0b10xxxxxx`)以外の先頭バイトを数えるため、書き込み単位が文字境界と無関係でも正しく数えられる。
#[derive(Default)]
struct Utf8LenCounter {
    chars: usize,
    bytes: usize,
}

impl io::Write for Utf8LenCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes += buf.len();
        self.chars += buf.iter().filter(|&&b| (b & 0xC0) != 0x80).count();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// `Cow` に対して「変更が生じた場合のみ所有する」連鎖変換を適用する。
///
/// `f` が借用を返した場合は入力の所有状態を保ち、新規文字列を返した場合のみ置き換える。
/// `compact_text` → `sanitize_text` → `normalize_temporal` のように、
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
    fn test_state_text_len_matches_materialized_text() {
        let cases = [
            Value::Null,
            json!(""),
            json!("日本語 mixed 😀 text"),
            json!(42),
            json!(true),
            json!([1, 2.5, null, "文字列"]),
            json!({"顧客": {"名前": "山田\"太郎\"", "改行": "a\nb"}, "items": [{"n": 1}]}),
        ];
        for value in &cases {
            let text = value.as_state_text();
            assert_eq!(
                value.state_text_len(),
                (text.chars().count(), text.len()),
                "文字数とバイト数の算出が文字列化結果と不一致: {value}"
            );
        }
    }

    #[test]
    fn test_as_structured_state() {
        let object = json!({"a": 1});
        assert!(matches!(
            object.as_structured_state(),
            Some(Cow::Borrowed(_))
        ));

        let from_string = json!("  {\"a\": [1, 2]}  ");
        let parsed = from_string.as_structured_state().unwrap();
        assert!(matches!(parsed, Cow::Owned(_)));
        assert_eq!(*parsed, json!({"a": [1, 2]}));

        assert!(json!("[1, 2]").as_structured_state().is_some());
        assert!(json!("通常の文章。").as_structured_state().is_none());
        assert!(json!("{壊れた JSON").as_structured_state().is_none());
        assert!(json!("123").as_structured_state().is_none());
        assert!(json!(123).as_structured_state().is_none());
        assert!(Value::Null.as_structured_state().is_none());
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
