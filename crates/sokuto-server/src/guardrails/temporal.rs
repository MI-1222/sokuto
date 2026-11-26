//! # 相対日時正規化・時間的接地モジュール (Temporal Grounding)
//!
//! 小規模言語モデルの弱点 (Jaggedness) である相対日時の解釈誤差を低減するため、
//! 「今日」「明日」「3日前」などの日単位の相対日時表現を、基準タイムスタンプに基づき
//! 決定論的に絶対日付注記付きの表現へとインライン正規化する。
//! 「先週」「来月」「昨年」などの週・月・年の単位の表現は、注記の対象外である。

use std::borrow::Cow;
use std::sync::LazyLock;

use chrono::{DateTime, Days, FixedOffset, Utc};
use regex::Regex;

/// 日本語および英語の相対日時表現を検出する正規表現。
/// 既に `(YYYY-MM-DD)` のような注記が付与されている場合は二重注記を防止する。
///
/// 数字は ASCII の `[0-9]` に限定する。全角数字を含む表記は日数を正しく読み取れないため、注記の対象外とする。
/// `営業日前` は祝日カレンダーなしに日付を確定できず、`日ご` は「ごと」「ごろ」と区別できないため、検出対象に含めない。
/// 前後の文脈による除外は正規表現では表現できないため、`is_ambiguous_day_offset` で判定する。
static RELATIVE_DAYS_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?P<target>\b(?:today|yesterday|tomorrow|[0-9]+\s*days?\s*ago|[0-9]+\s*days?\s*later)\b|[0-9]+\s*(?:日前|日まえ|日後)|一昨日|おととい|昨日|きのう|今日|きょう|明日|あした|明後日|あさって)(?P<annotated>\s*[\(（]\d{4}-\d{2}-\d{2}[\)）])?")
        .expect("相対日時正規表現のコンパイルに成功すること。")
});

/// 相対日時正規化設定構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemporalConfig {
    /// 相対日時表現のインライン絶対化を有効にするか。
    pub enable_inline_normalization: bool,
    /// State 末尾に基準時刻メタデータ (`[Reference Time: ...]`) を付加するか。
    ///
    /// 偽にしても、日付の絶対化は `enable_inline_normalization` に従って行う。
    pub attach_reference_time: bool,
    /// 固定する基準日時。`None` の場合は、前処理を行う時点の現在日時を使う。
    ///
    /// 日付の絶対化と基準時刻メタデータの両方で同一の値を参照する。
    /// パイプラインの呼び出しで基準日時を直接指定した場合は、指定した値を優先する。
    pub reference_time: Option<DateTime<Utc>>,
    /// 基準日時のタイムゾーンオフセット (例: JST は +09:00、UTC は +00:00)。
    ///
    /// 日付の絶対化と基準時刻メタデータの両方で同一の値を参照する。
    pub timezone_offset: FixedOffset,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self {
            enable_inline_normalization: true,
            attach_reference_time: true,
            reference_time: None,
            timezone_offset: FixedOffset::east_opt(0).expect("UTC オフセットは常に有効。"),
        }
    }
}

/// 設定可能なタイムゾーンオフセット (秒単位) の下限 (UTC-12:00)。
const MIN_TIMEZONE_OFFSET_SECS: i32 = -12 * 3600;

/// 設定可能なタイムゾーンオフセット (秒単位) の上限 (UTC+14:00)。
const MAX_TIMEZONE_OFFSET_SECS: i32 = 14 * 3600;

impl TemporalConfig {
    /// 設定値の整合性を検証する。
    ///
    /// `FixedOffset` は ±24 時間未満を型で保証するが、
    /// `timezone_offset` はさらに実在するタイムゾーンの範囲 (UTC-12:00 から UTC+14:00) に限る。
    ///
    /// # エラー
    /// 不正なフィールドと理由を含む文字列を返す。
    pub fn validate(&self) -> Result<(), String> {
        let secs = self.timezone_offset.local_minus_utc();
        if !(MIN_TIMEZONE_OFFSET_SECS..=MAX_TIMEZONE_OFFSET_SECS).contains(&secs) {
            return Err(format!(
                "timezone_offset は UTC-12:00 以上 UTC+14:00 以下でなければならない (現在値: {}、{} 秒)。",
                self.timezone_offset, secs
            ));
        }
        Ok(())
    }
}

/// 入力文字列から数字のみを抽出し、オーバーフロー安全に `u64` へパースする。
///
/// 数字が 1 桁も含まれていない場合、または算術オーバーフローした場合は `None` を返す。
fn parse_target_days(target: &str) -> Option<u64> {
    let mut has_digit = false;
    let n = target
        .bytes()
        .filter(|b| {
            if b.is_ascii_digit() {
                has_digit = true;
                true
            } else {
                false
            }
        })
        .try_fold(0u64, |acc, b| {
            acc.checked_mul(10)?.checked_add((b - b'0') as u64)
        })?;

    if has_digit { Some(n) } else { None }
}

/// 漢字 (CJK 統合漢字、拡張 A、々、〆) か判定する。
fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '々' | '〆')
}

/// カタカナ (長音符を含む) か判定する。
fn is_katakana(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FF}')
}

/// 「N日前」「N日後」が基準時刻以外を起点にしている可能性が高く、絶対日付の注記が誤りになりうるか判定する。
///
/// 次のいずれかに該当する場合は `true` を返し、呼び出し側は注記を付与しない。
/// - 直前が数字、英字、漢字、カタカナ、または助詞「の」「より」「から」で終わる。
///   絶対日付の一部 (`10月3日前`) や、別の名詞を起点にした表現 (`締切3日前`, `納品から3日後`) を除外する。
///   「今から」「本日から」「今日から」は基準時刻起点のため例外とする。
/// - `日前` の直後が「後」または「倒」。`3日前後` や `3日前倒し` は日付を表さない。
///
/// 英語表現や `今日` などの単語表現は判定対象外であり、常に `false` を返す。
fn is_ambiguous_day_offset(haystack: &str, start: usize, end: usize) -> bool {
    let target = &haystack[start..end];
    let is_before = target.ends_with("日前") || target.ends_with("日まえ");
    if !is_before && !target.ends_with("日後") {
        return false;
    }

    let prefix = haystack[..start].trim_end_matches([' ', '\t', '　']);
    if let Some(prev) = prefix.chars().next_back()
        && (prev.is_numeric()
            || prev.is_ascii_alphabetic()
            || is_kanji(prev)
            || is_katakana(prev)
            || prefix.ends_with('の')
            || prefix.ends_with("より")
            || (prefix.ends_with("から")
                && !["今から", "本日から", "今日から"]
                    .iter()
                    .any(|origin| prefix.ends_with(origin))))
    {
        return true;
    }

    target.ends_with("日前") && matches!(haystack[end..].chars().next(), Some('後' | '倒'))
}

/// 相対日時表現を絶対日付に変換する。
fn resolve_relative_date(
    target: &str,
    ref_time: DateTime<Utc>,
    offset: FixedOffset,
) -> Option<String> {
    let lower = target.to_lowercase();
    let date = ref_time.naive_utc().checked_add_offset(offset)?.date();

    if target == "今日" || target == "きょう" || lower == "today" {
        return Some(format!("{target} ({})", date.format("%Y-%m-%d")));
    }
    if target == "昨日" || target == "きのう" || lower == "yesterday" {
        let target_date = date.checked_sub_days(Days::new(1))?;
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }
    if target == "一昨日" || target == "おととい" {
        let target_date = date.checked_sub_days(Days::new(2))?;
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }
    if target == "明日" || target == "あした" || lower == "tomorrow" {
        let target_date = date.checked_add_days(Days::new(1))?;
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }
    if target == "明後日" || target == "あさって" {
        let target_date = date.checked_add_days(Days::new(2))?;
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }

    // N日前 / N日後 / N days ago / N days later
    if (target.contains("日前")
        || target.contains("日まえ")
        || lower.contains("days ago")
        || lower.contains("day ago"))
        && let Some(n) = parse_target_days(target)
        && let Some(target_date) = date.checked_sub_days(Days::new(n))
    {
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }

    if (target.contains("日後") || lower.contains("days later") || lower.contains("day later"))
        && let Some(n) = parse_target_days(target)
        && let Some(target_date) = date.checked_add_days(Days::new(n))
    {
        return Some(format!("{target} ({})", target_date.format("%Y-%m-%d")));
    }

    None
}

/// 相対日時表現を正規化する。
///
/// # 引数
/// - `text`: 入力テキスト。
/// - `ref_time`: 基準日時 (リクエスト受付時刻など)。
/// - `config`: 相対日時設定。
pub fn normalize_temporal<'a>(
    text: &'a str,
    ref_time: DateTime<Utc>,
    config: &TemporalConfig,
) -> Cow<'a, str> {
    if text.is_empty() || !config.enable_inline_normalization {
        return Cow::Borrowed(text);
    }

    let mut current = Cow::Borrowed(text);

    // 相対日時パターンが含まれている可能性があるか高速事前チェック
    if current.contains("日")
        || current.contains("今日")
        || current.contains("昨日")
        || current.contains("明日")
        || current.to_lowercase().contains("today")
        || current.to_lowercase().contains("yesterday")
        || current.to_lowercase().contains("tomorrow")
        || current.to_lowercase().contains("ago")
    {
        let replaced = RELATIVE_DAYS_REGEX.replace_all(&current, |caps: &regex::Captures| {
            // 既に注記が含まれている場合はそのままスキップ
            if caps.name("annotated").is_some() {
                return caps[0].to_string();
            }

            let target = &caps["target"];
            let range = caps.name("target").map(|m| m.range()).unwrap_or_default();
            // 起点が基準時刻でない可能性が高い表現は、誤った日付を渡さないよう注記しない。
            if is_ambiguous_day_offset(&current, range.start, range.end) {
                return target.to_string();
            }

            resolve_relative_date(target, ref_time, config.timezone_offset)
                .unwrap_or_else(|| target.to_string())
        });

        if let Cow::Owned(s) = replaced {
            current = Cow::Owned(s);
        }
    }

    current
}

/// State の末尾に基準時刻メタデータブロックを付加する。
///
/// 設定されたタイムゾーンオフセットを反映した ISO 8601 形式で出力する。
pub fn append_reference_time_metadata(
    state: &mut String,
    ref_time: DateTime<Utc>,
    offset: FixedOffset,
) {
    let date_str = if offset.local_minus_utc() == 0 {
        ref_time.format("%Y-%m-%dT%H:%M:%SZ").to_string()
    } else {
        ref_time
            .with_timezone(&offset)
            .format("%Y-%m-%dT%H:%M:%S%:z")
            .to_string()
    };
    let meta_block = format!("\n[Reference Time: {date_str}]");
    state.push_str(&meta_block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn test_normalize_temporal_days() {
        let config = TemporalConfig::default();
        let ref_time = Utc.with_ymd_and_hms(2026, 9, 22, 12, 0, 0).unwrap();

        let raw = "注文は3日前に発生し、昨日発送されました。";
        let res = normalize_temporal(raw, ref_time, &config);
        assert_eq!(
            res,
            "注文は3日前 (2026-09-19)に発生し、昨日 (2026-09-21)発送されました。"
        );
    }

    #[test]
    fn test_normalize_temporal_english() {
        let config = TemporalConfig::default();
        let ref_time = Utc.with_ymd_and_hms(2026, 9, 22, 12, 0, 0).unwrap();

        let raw = "The report was updated 5 days ago and due tomorrow.";
        let res = normalize_temporal(raw, ref_time, &config);
        assert_eq!(
            res,
            "The report was updated 5 days ago (2026-09-17) and due tomorrow (2026-09-23)."
        );
    }

    #[test]
    fn test_normalize_temporal_with_timezone_offset() {
        // UTC 2026-09-21 23:00:00 は、JST (UTC+9) では 2026-09-22 08:00:00 (翌朝)
        let ref_time_utc = Utc.with_ymd_and_hms(2026, 9, 21, 23, 0, 0).unwrap();

        // 1. UTC (offset = 0) の場合、今日は 2026-09-21
        let config_utc = TemporalConfig {
            timezone_offset: FixedOffset::east_opt(0).unwrap(),
            ..Default::default()
        };
        let res_utc = normalize_temporal("今日は晴れ。", ref_time_utc, &config_utc);
        assert_eq!(res_utc, "今日 (2026-09-21)は晴れ。");

        // 2. JST (offset = +9) の場合、日付境界を越えて今日は 2026-09-22
        let jst = FixedOffset::east_opt(9 * 3600).unwrap();
        let config_jst = TemporalConfig {
            timezone_offset: jst,
            ..Default::default()
        };
        let res_jst = normalize_temporal("今日は晴れ。", ref_time_utc, &config_jst);
        assert_eq!(res_jst, "今日 (2026-09-22)は晴れ。");

        // メタデータヘッダーも +09:00 の形式で出力されること
        let mut state = "State内容".to_string();
        append_reference_time_metadata(&mut state, ref_time_utc, jst);
        assert!(state.contains("[Reference Time: 2026-09-22T08:00:00+09:00]"));
    }

    #[test]
    fn test_normalize_temporal_skips_ambiguous_day_offsets() {
        let config = TemporalConfig::default();
        let ref_time = Utc.with_ymd_and_hms(2026, 9, 22, 12, 0, 0).unwrap();

        // 注記すると誤りになる、または意味を破壊する表現は原文のまま維持される。
        let cases = [
            ("3営業日前に提出する。", "営業日前"),
            ("2026年10月3日前後に申請する。", "絶対日付の直後"),
            ("10月3日前に申請する。", "月の直後"),
            ("3日前後で届く。", "前後"),
            ("納期を3日前倒しする。", "前倒し"),
            ("3日ごとに点検する。", "日ご"),
            ("10月3日ごろに完了する。", "日ご"),
            ("締切3日前までに通知する。", "名詞の直後"),
            ("締切 3日前までに通知する。", "空白を挟んだ名詞の直後"),
            ("利用日の3日前までに連絡する。", "助詞「の」の直後"),
            ("納品から3日後に支払う。", "「から」の直後"),
            ("契約日より3日後に発効する。", "「より」の直後"),
            ("３日前に発生した。", "全角数字"),
            ("１3日前に発生した。", "全角数字の直後"),
        ];
        for (raw, reason) in cases {
            let res = normalize_temporal(raw, ref_time, &config);
            assert_eq!(res, raw, "{reason}の注記抑止に失敗。");
        }
    }

    #[test]
    fn test_normalize_temporal_keeps_reference_based_day_offsets() {
        let config = TemporalConfig::default();
        let ref_time = Utc.with_ymd_and_hms(2026, 9, 22, 12, 0, 0).unwrap();

        // 基準時刻を起点にできる表現は、境界判定の追加後も注記される。
        let cases = [
            ("状況:3日前に発生。", "状況:3日前 (2026-09-19)に発生。"),
            ("「3日前」の件。", "「3日前 (2026-09-19)」の件。"),
            ("今から3日後に開始。", "今から3日後 (2026-09-25)に開始。"),
            (
                "本日から3日後に開始。",
                "本日から3日後 (2026-09-25)に開始。",
            ),
            ("ほぼ3日前の話。", "ほぼ3日前 (2026-09-19)の話。"),
        ];
        for (raw, expected) in cases {
            let res = normalize_temporal(raw, ref_time, &config);
            assert_eq!(res, expected, "{raw}の注記に失敗。");
        }
    }

    #[test]
    fn test_validate_timezone_offset_range() {
        for (secs, ok) in [
            (-12 * 3600, true),
            (14 * 3600, true),
            (5 * 3600 + 1800, true),
            (-12 * 3600 - 1, false),
            (14 * 3600 + 1, false),
        ] {
            let config = TemporalConfig {
                timezone_offset: FixedOffset::east_opt(secs).unwrap(),
                ..Default::default()
            };
            assert_eq!(
                config.validate().is_ok(),
                ok,
                "offset={secs}秒の検証結果が不正。"
            );
        }
    }

    #[test]
    fn test_normalize_temporal_overflow_defense() {
        let config = TemporalConfig::default();
        let ref_time = Utc.with_ymd_and_hms(2026, 9, 22, 12, 0, 0).unwrap();

        // 巨大な日数（i64 / u64 オーバーフローおよび日付範囲外）の入力でもパニックせず注記付与を安全にスキップすること。
        let raw = "99999999999999999999999999999999日前に発生し、999999999999日前と999999999999日後に連絡。";
        let res = normalize_temporal(raw, ref_time, &config);
        assert_eq!(res, raw);

        // 型が表現できる最大のオフセット (±23:59:59) でもオーバーフローせず動作すること。
        let mut state = "State内容".to_string();
        for secs in [86_399, -86_399] {
            let extreme = FixedOffset::east_opt(secs).unwrap();
            append_reference_time_metadata(&mut state, ref_time, extreme);
            assert!(state.contains("[Reference Time: "));
            let config = TemporalConfig {
                timezone_offset: extreme,
                ..Default::default()
            };
            assert!(normalize_temporal("今日", ref_time, &config).contains("今日 ("));
        }
    }
}
