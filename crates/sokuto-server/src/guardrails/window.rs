//! # 境界縮約窓の生成モジュール (Head-Tail Window Extraction)
//!
//! 文字数から見積もったトークン数が閾値 (既定は 512) を超える長文から、先頭と末尾の一部を切り出し、
//! 省略を示すマーカーを挟んで連結した窓を作る。
//! 先頭と末尾の長さは、既定ではどちらも 256 トークン相当である。
//! 切り出しは文字境界で行い、トークナイザーとモデルは使わない。
//!
//! 窓は、禁止語の走査 (Aho-Corasick と正規表現) を、全文に加えてもう一度かけるために使う。
//! 全文の走査では見つからず、先頭と末尾の連結部をまたいで成立する一致を拾う。
//! 省略マーカーを挟むため、固定文字列は連結部をまたいで成立しない。
//! 窓の走査の所要時間は測っていない。

use std::borrow::Cow;
use std::num::NonZeroUsize;

/// `chars_per_token_estimate` の既定値 (1 トークンあたり 2 文字)。
const DEFAULT_CHARS_PER_TOKEN: NonZeroUsize = NonZeroUsize::new(2).unwrap();

/// 縮約窓抽出設定構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowConfig {
    /// 縮約窓抽出を有効にするか。
    pub enabled: bool,
    /// 縮約窓を適用するトリガーとなる最大トークン閾値 (デフォルト: 512)。
    pub max_tokens_threshold: usize,
    /// 先頭から抽出するトークン数 (デフォルト: 256)。
    pub head_tokens: usize,
    /// 末尾から抽出するトークン数 (デフォルト: 256)。
    pub tail_tokens: usize,
    /// 日本語における 1 トークンあたりの平均文字数見積もり (デフォルト: 2)。
    ///
    /// 0 ではトークン数の見積もりが成立しないため、`NonZeroUsize` で保持する。
    pub chars_per_token_estimate: NonZeroUsize,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tokens_threshold: 512,
            head_tokens: 256,
            tail_tokens: 256,
            chars_per_token_estimate: DEFAULT_CHARS_PER_TOKEN,
        }
    }
}

/// 縮約窓抽出結果。
#[derive(Debug, Clone, PartialEq)]
pub struct WindowExtractionResult<'a> {
    /// 抽出された縮約窓テキスト。
    pub window_text: Cow<'a, str>,
    /// 実際に縮約窓が適用されたか (閾値未満の場合は false)。
    pub was_truncated: bool,
    /// 元の推定トークン数。
    pub original_estimated_tokens: usize,
    /// 窓抽出後の推定トークン数。
    pub window_estimated_tokens: usize,
}

/// 入力テキストから先頭と末尾の重要境界領域を抽出して結合した縮約窓を生成する。
///
/// UTF-8 のマルチバイト文字境界を破壊しないよう、必ず文字境界 (Char Boundary) でスライスを行う。
///
/// # 引数
/// - `text`: 対象テキスト。
/// - `config`: 縮約窓設定。
///
/// # 戻り値
/// 縮約窓抽出結果。
pub fn extract_head_tail_window<'a>(
    text: &'a str,
    config: &WindowConfig,
) -> WindowExtractionResult<'a> {
    if !config.enabled {
        let est = estimate_tokens(text, config.chars_per_token_estimate);
        return WindowExtractionResult {
            window_text: Cow::Borrowed(text),
            was_truncated: false,
            original_estimated_tokens: est,
            window_estimated_tokens: est,
        };
    }

    let char_count = text.chars().count();
    let est_tokens = estimate_tokens_from_char_count(char_count, config.chars_per_token_estimate);

    if est_tokens <= config.max_tokens_threshold {
        return WindowExtractionResult {
            window_text: Cow::Borrowed(text),
            was_truncated: false,
            original_estimated_tokens: est_tokens,
            window_estimated_tokens: est_tokens,
        };
    }

    // 先頭および末尾の必要文字数を計算
    let head_chars = config.head_tokens * config.chars_per_token_estimate.get();
    let tail_chars = config.tail_tokens * config.chars_per_token_estimate.get();

    if head_chars + tail_chars >= char_count {
        return WindowExtractionResult {
            window_text: Cow::Borrowed(text),
            was_truncated: false,
            original_estimated_tokens: est_tokens,
            window_estimated_tokens: est_tokens,
        };
    }

    // 先頭部分の文字境界を取得
    let head_byte_idx = text
        .char_indices()
        .nth(head_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(text.len());
    let head_slice = &text[..head_byte_idx];

    // 末尾部分の文字境界を取得
    let tail_start_char = char_count.saturating_sub(tail_chars);
    let tail_byte_idx = text
        .char_indices()
        .nth(tail_start_char)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let tail_slice = &text[tail_byte_idx..];

    let omitted_chars = char_count.saturating_sub(head_chars + tail_chars);
    let omitted_tokens = omitted_chars / config.chars_per_token_estimate.get();

    let window_text = format!(
        "{}\n[... 縮約窓走査により中間 {} トークンを省略 ...]\n{}",
        head_slice, omitted_tokens, tail_slice
    );

    let window_tokens = config.head_tokens + config.tail_tokens;

    WindowExtractionResult {
        window_text: Cow::Owned(window_text),
        was_truncated: true,
        original_estimated_tokens: est_tokens,
        window_estimated_tokens: window_tokens,
    }
}

/// 文字列からトークン数を簡易見積もりする。
#[inline]
pub fn estimate_tokens(text: &str, chars_per_token: NonZeroUsize) -> usize {
    let char_count = text.chars().count();
    estimate_tokens_from_char_count(char_count, chars_per_token)
}

#[inline]
fn estimate_tokens_from_char_count(char_count: usize, chars_per_token: NonZeroUsize) -> usize {
    char_count.div_ceil(chars_per_token.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_window_short_text_unchanged() {
        let config = WindowConfig::default();
        let text = "これは短いテスト文章です。";
        let res = extract_head_tail_window(text, &config);
        assert!(!res.was_truncated);
        assert_eq!(res.window_text, text);
    }

    #[test]
    fn test_window_long_text_truncated() {
        let config = WindowConfig {
            enabled: true,
            max_tokens_threshold: 10,
            head_tokens: 4,
            tail_tokens: 4,
            chars_per_token_estimate: NonZeroUsize::new(2).unwrap(),
        };
        // 40 文字 = 約 20 トークン (> 10)
        let text = "0123456789abcdefghijklmnopqrstuvwxyzABCD";
        let res = extract_head_tail_window(text, &config);
        assert!(res.was_truncated);
        assert!(res.window_text.starts_with("01234567"));
        assert!(res.window_text.ends_with("wxyzABCD"));
        assert!(res.window_text.contains("[... 縮約窓走査により中間"));
    }

    #[test]
    fn test_window_multibyte_safety() {
        let config = WindowConfig {
            enabled: true,
            max_tokens_threshold: 10,
            head_tokens: 3,
            tail_tokens: 3,
            chars_per_token_estimate: NonZeroUsize::new(2).unwrap(),
        };
        // 日本語マルチバイト
        let text = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほ";
        let res = extract_head_tail_window(text, &config);
        assert!(res.was_truncated);
        // パニックせず正常に UTF-8 文字列が構築されること
        assert!(res.window_text.starts_with("あいうえおか"));
        assert!(res.window_text.ends_with("はひふへほ"));
    }
}
