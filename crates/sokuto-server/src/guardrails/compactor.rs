//! # コンテキスト縮約・ノイズ除去モジュール (Anti-Context Rot)
//!
//! 連続する過剰な空白・改行、不可視のゼロ幅スペース、同一ログ行の極端な繰り返しを圧縮し、
//! トークン長バジェット (最大系列長) を有効活用するためのテキスト正規化を提供する。

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;

/// 3 回以上連続する改行を 2 回 (`\n\n`) に正規化する正規表現。
static EXCESSIVE_NEWLINES_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{3,}").expect("連続改行正規表現のコンパイルに成功すること。"));

/// 2 個以上連続する半角空白・タブを 1 つの空白に正規化する正規表現。
static EXCESSIVE_WHITESPACE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[^\S\r\n]{2,}").expect("連続空白正規表現のコンパイルに成功すること。")
});

/// コンテキスト縮約設定構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactorConfig {
    /// ゼロ幅スペース (`\u{200B}` 等) および不可視制御文字の除去を有効にするか。
    pub strip_invisible_chars: bool,
    /// 連続する過剰な空白・改行の縮約を有効にするか。
    pub collapse_whitespace: bool,
    /// 同一文字の極端な連続の圧縮を有効にするか。
    pub collapse_repeated_chars: bool,
    /// ログ等の同一行の極端な繰り返しの圧縮閾値 (0 の場合は無効化、推奨: 5)。
    pub max_identical_consecutive_lines: usize,
}

impl Default for CompactorConfig {
    fn default() -> Self {
        Self {
            strip_invisible_chars: true,
            collapse_whitespace: true,
            collapse_repeated_chars: true,
            max_identical_consecutive_lines: 5,
        }
    }
}

/// ゼロ幅文字や不可視制御文字を判定する。
#[inline]
fn is_invisible_or_control(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}'
    ) || (c.is_control() && c != '\n' && c != '\t' && c != '\r')
}

/// 行を `\n` 区切りで書き出すライタ。
///
/// 行ごとに末尾へ改行を付けず、2 行目以降の直前にだけ区切りを挿入する。
/// 末尾改行の有無は呼び出し側が制御する。
struct LineWriter {
    out: String,
    is_first: bool,
}

impl LineWriter {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            out: String::with_capacity(capacity),
            is_first: true,
        }
    }

    fn push_line(&mut self, line: &str) {
        if !self.is_first {
            self.out.push('\n');
        }
        self.is_first = false;
        self.out.push_str(line);
    }
}

/// 同一テキスト行の過剰な連続繰り返しを検知し圧縮する。
///
/// 空行 (空白のみの行を含む) は同一行判定を中断しない。
/// `a`, 空行, `a`, 空行, `a` のように空行を挟んだ反復も 1 つの連続として数える。
/// 保持範囲 (先頭から `max_consecutive` 回目まで) の空行は元のまま残し、
/// 省略範囲の空行は省略マーカーに含めて除去する。
/// 末尾改行の有無と改行数は入力のまま保存する。
///
/// # 戻り値
/// 圧縮が発生した場合のみ `Some`。変更が無い場合は `None`。
fn collapse_consecutive_lines(text: &str, max_consecutive: usize) -> Option<String> {
    if max_consecutive == 0 || !text.contains('\n') {
        return None;
    }

    // 末尾の改行は行区切りではなく終端として扱い、処理後に復元する。
    let (body, has_trailing_newline) = match text.strip_suffix('\n') {
        Some(body) => (body, true),
        None => (text, false),
    };

    let mut writer = LineWriter::with_capacity(text.len());
    let mut current_line: Option<&str> = None;
    let mut repeat_count = 0usize;
    // 直近の同一行以降に出現した、まだ出力していない空行。
    let mut pending_blanks: Vec<&str> = Vec::new();
    let mut modified = false;

    // 現在の連続を締めくくる。省略があればマーカーを出力し、保留中の空行を吐き出す。
    let finish_run =
        |count: usize, blanks: &mut Vec<&str>, writer: &mut LineWriter, modified: &mut bool| {
            if count > max_consecutive {
                *modified = true;
                writer.push_line(&format!(
                    "[... 同一行がさらに {} 回繰り返されたため省略 ...]",
                    count - max_consecutive
                ));
            }
            for blank in blanks.drain(..) {
                writer.push_line(blank);
            }
        };

    for line in body.split('\n') {
        if line.trim().is_empty() {
            if current_line.is_some() {
                pending_blanks.push(line);
            } else {
                writer.push_line(line);
            }
            continue;
        }

        match current_line {
            Some(prev) if prev == line => {
                repeat_count += 1;
                if repeat_count <= max_consecutive {
                    for blank in pending_blanks.drain(..) {
                        writer.push_line(blank);
                    }
                    writer.push_line(line);
                } else {
                    pending_blanks.clear();
                }
            }
            _ => {
                if current_line.is_some() {
                    finish_run(
                        repeat_count,
                        &mut pending_blanks,
                        &mut writer,
                        &mut modified,
                    );
                }
                current_line = Some(line);
                repeat_count = 1;
                writer.push_line(line);
            }
        }
    }

    if current_line.is_some() {
        finish_run(
            repeat_count,
            &mut pending_blanks,
            &mut writer,
            &mut modified,
        );
    }

    if !modified {
        return None;
    }

    let mut result = writer.out;
    if has_trailing_newline {
        result.push('\n');
    }
    Some(result)
}

/// 同一文字の極端な連続 (20 回以上) を検知して圧縮する。
fn collapse_repeated_chars_fast(text: &str) -> Option<String> {
    let mut chars = text.chars().peekable();
    let mut modified = false;
    let mut result = String::with_capacity(text.len());

    while let Some(c) = chars.next() {
        let mut count = 1;
        while let Some(&next_c) = chars.peek() {
            if next_c == c {
                count += 1;
                chars.next();
            } else {
                break;
            }
        }

        if count >= 20 {
            modified = true;
            for _ in 0..5 {
                result.push(c);
            }
            result.push_str("[...省略...]");
        } else {
            for _ in 0..count {
                result.push(c);
            }
        }
    }

    if modified { Some(result) } else { None }
}

/// テキストのコンテキスト縮約およびノイズ除去を実行する。
///
/// # 引数
/// - `text`: 正規化対象文字列。
/// - `config`: コンパクター設定。
pub fn compact_text<'a>(text: &'a str, config: &CompactorConfig) -> Cow<'a, str> {
    if text.is_empty() {
        return Cow::Borrowed(text);
    }

    let mut current = Cow::Borrowed(text);

    // 1. 不可視文字・ゼロ幅文字の除去
    if config.strip_invisible_chars && current.chars().any(is_invisible_or_control) {
        let cleaned: String = current
            .chars()
            .filter(|&c| !is_invisible_or_control(c))
            .collect();
        current = Cow::Owned(cleaned);
    }

    // 2. 同一行の繰り返し圧縮
    if config.max_identical_consecutive_lines > 0
        && let Some(collapsed) =
            collapse_consecutive_lines(&current, config.max_identical_consecutive_lines)
    {
        current = Cow::Owned(collapsed);
    }

    // 3. 同一文字の極端な連続の短縮
    if config.collapse_repeated_chars
        && let Some(collapsed) = collapse_repeated_chars_fast(&current)
    {
        current = Cow::Owned(collapsed);
    }

    // 4. 過剰な空白・改行の縮約
    if config.collapse_whitespace {
        let has_excessive_newlines = EXCESSIVE_NEWLINES_REGEX.is_match(&current);
        let has_excessive_whitespace = EXCESSIVE_WHITESPACE_REGEX.is_match(&current);

        if has_excessive_newlines || has_excessive_whitespace {
            let mut s = current.into_owned();
            if has_excessive_newlines {
                s = EXCESSIVE_NEWLINES_REGEX
                    .replace_all(&s, "\n\n")
                    .into_owned();
            }
            if has_excessive_whitespace {
                s = EXCESSIVE_WHITESPACE_REGEX.replace_all(&s, " ").into_owned();
            }
            current = Cow::Owned(s);
        }
    }

    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_invisible_chars() {
        let config = CompactorConfig {
            collapse_whitespace: false,
            collapse_repeated_chars: false,
            max_identical_consecutive_lines: 0,
            ..Default::default()
        };

        let raw = "こんにちは\u{200B}世界\u{FEFF}！";
        let res = compact_text(raw, &config);
        assert_eq!(res, "こんにちは世界！");
    }

    #[test]
    fn test_collapse_whitespace_and_newlines() {
        let config = CompactorConfig {
            strip_invisible_chars: false,
            collapse_repeated_chars: false,
            max_identical_consecutive_lines: 0,
            collapse_whitespace: true,
        };

        let raw = "行1\n\n\n\n\n行2   空白   テスト";
        let res = compact_text(raw, &config);
        assert_eq!(res, "行1\n\n行2 空白 テスト");
    }

    #[test]
    fn test_collapse_consecutive_lines() {
        let config = CompactorConfig {
            collapse_whitespace: false,
            strip_invisible_chars: false,
            collapse_repeated_chars: false,
            max_identical_consecutive_lines: 3,
        };

        let log = "INFO: healthcheck\nINFO: healthcheck\nINFO: healthcheck\nINFO: healthcheck\nINFO: healthcheck\nINFO: done";
        let res = compact_text(log, &config);
        assert!(res.contains("[... 同一行がさらに 2 回繰り返されたため省略 ...]"));
        assert!(res.contains("INFO: done"));
    }

    #[test]
    fn test_collapse_consecutive_lines_keeps_trailing_newline() {
        let text = "x\n".repeat(10);
        let res = collapse_consecutive_lines(&text, 3).expect("圧縮が発生すること。");
        assert_eq!(
            res,
            "x\nx\nx\n[... 同一行がさらに 7 回繰り返されたため省略 ...]\n"
        );
    }

    #[test]
    fn test_collapse_consecutive_lines_without_trailing_newline() {
        let text = ["x"; 5].join("\n");
        let res = collapse_consecutive_lines(&text, 2).expect("圧縮が発生すること。");
        assert_eq!(
            res,
            "x\nx\n[... 同一行がさらに 3 回繰り返されたため省略 ...]"
        );
    }

    #[test]
    fn test_collapse_consecutive_lines_ignores_blank_line_between_repeats() {
        let text = "x\n\n".repeat(6);
        let res = collapse_consecutive_lines(&text, 2).expect("圧縮が発生すること。");
        assert_eq!(
            res,
            "x\n\nx\n[... 同一行がさらに 4 回繰り返されたため省略 ...]\n\n"
        );
    }

    #[test]
    fn test_collapse_consecutive_lines_handles_crlf_blank_lines() {
        let text = "x\r\n\r\n".repeat(5);
        let res = collapse_consecutive_lines(&text, 2).expect("圧縮が発生すること。");
        assert_eq!(
            res,
            "x\r\n\r\nx\r\n[... 同一行がさらに 3 回繰り返されたため省略 ...]\n\r\n"
        );
    }

    #[test]
    fn test_collapse_consecutive_lines_preserves_other_lines_around_run() {
        let text = "head\n\nx\nx\nx\nx\n\ntail\n";
        let res = collapse_consecutive_lines(text, 2).expect("圧縮が発生すること。");
        assert_eq!(
            res,
            "head\n\nx\nx\n[... 同一行がさらに 2 回繰り返されたため省略 ...]\n\ntail\n"
        );
    }

    #[test]
    fn test_collapse_consecutive_lines_returns_none_when_unmodified() {
        assert_eq!(collapse_consecutive_lines("a\n\na\n", 3), None);
        assert_eq!(collapse_consecutive_lines("a\nb\n", 3), None);
    }
}
