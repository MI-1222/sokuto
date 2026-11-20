//! # 語彙正規化・エンティティ投影型 Post-Execution ハルシネーション検証モジュール
//!
//! System 2 (上位 LLM) が生成した主張文 (Claim) と前提文 (State) の整合性を検証する。
//!
//! ## 二段構えの検証パイプライン
//! 1. **エンティティ・数値整合性検査 (`Entity Mismatch Flag`)**:
//!    `arithmetic.rs` と連動し、数値・金額・パーセンテージ・日付表現を正規化抽出。
//!    State と Claim の間で数値や単位が食い違っている場合、NLI の埋め込み空間の曖昧さを
//!    待たずに即座に `Entity Mismatch Flag` を立てて遮断する。
//! 2. **同義語カバレッジ連動の Soft Margin Calibration (動的マージン補正)**:
//!    正当な言い換えによる過剰遮断 (偽陽性) を防止するため、同義語カバレッジに応じて
//!    要求含意確率の閾値を動的に緩和する:
//!    $$\tau_{\text{effective}} = \tau_0 - \beta \cdot \text{SynonymCoverage}(\text{State}, \text{Claim})$$

use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::str::FromStr;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::guardrails::validation::ensure_unit_interval;

/// 数値・通貨・パーセント抽出用正規表現 (符号・全角数字・ピリオド・カンマ・位取り・単位対応)。
///
/// `sign` は負数を表す符号 (`-`, `－`, `−`, `▲`, `△`, `▼`, `マイナス`) を捕捉する。
/// 範囲表記 (`10-20`) の区切りとの区別は [`is_negative_sign`] が前方文脈で行う。
///
/// `unit` は通貨・個数・期間・重量・長さ・データ量の単位を捕捉する。単位の有無や種類の違いを
/// 数値の同一視に使わせないため、`10g` と `10kg`、`3日` と `3年` が別単位として区別できる範囲を持たせている。
/// 選択肢は前方一致の誤爆を避けるため、長い表記 (`時間`, `週間`, `kg`) を先に並べる。
/// 英字単位は大文字小文字を区別せず、直後が英数字の場合 (`10 members` の `m` 等) は単位とみなさない。
static NUMERIC_ENTITY_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?P<sign>[\-－−▲△▼]|マイナス)?",
        r"(?P<val>[0-9０-９]+(?:[,\.，．][0-9０-９]+)*)",
        r"(?:\s*(?P<scale>万|億|兆))?",
        r"(?:\s*(?P<unit>",
        r"円|ドル|ユーロ|ポンド|%|％|パーセント|個|本|件|人|名|倍|社|回|台|点|枚|冊|歳|才|店|位|",
        r"年|か月|ヶ月|カ月|ケ月|月|週間|週|日|時間|時|分|秒|",
        r"(?i-u:(?:tb|gb|mb|kb|km|kg|mg|cm|mm|ms|ml|g|m|l|s|t)(?-u:\b))",
        r"))?",
    ))
    .expect("数値エンティティ抽出正規表現のコンパイルに成功すること。")
});

/// 数値エンティティの単位。
///
/// 表層表記のゆれは [`FromStr`] で同一のバリアントへ正規化する。単位の同一性判定は
/// 文字列比較ではなくバリアントの比較で行い、`NUMERIC_ENTITY_REGEX` が捕捉する単位と 1 対 1 で対応させる。
/// 読み (`時` と `時間`、`週` と `週間`、`月` と `か月`) が異なる単位は意図的に別バリアントとして区別する。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntityUnit {
    /// 円 (`円`)。
    Yen,
    /// 米ドル等のドル (`ドル`)。
    Dollar,
    /// ユーロ (`ユーロ`)。
    Euro,
    /// ポンド (`ポンド`)。
    Pound,
    /// パーセント (`%`, `％`, `パーセント`)。
    Percent,
    /// 個数 (`個`)。
    Piece,
    /// 細長い物の本数 (`本`)。
    Stick,
    /// 件数 (`件`)。
    Case,
    /// 人数 (`人`, `名`)。
    Person,
    /// 倍率 (`倍`)。
    Multiplier,
    /// 社数 (`社`)。
    Company,
    /// 回数 (`回`)。
    Occurrence,
    /// 台数 (`台`)。
    Machine,
    /// 点数 (`点`)。
    Point,
    /// 枚数 (`枚`)。
    Sheet,
    /// 冊数 (`冊`)。
    Book,
    /// 年齢 (`歳`, `才`)。
    Age,
    /// 店舗数 (`店`)。
    Store,
    /// 順位 (`位`)。
    Rank,
    /// 年 (`年`)。
    Year,
    /// 期間としての月数 (`か月`, `ヶ月`, `カ月`, `ケ月`)。
    Months,
    /// 暦の月 (`月`)。
    CalendarMonth,
    /// 期間としての週数 (`週間`)。
    Weeks,
    /// 週 (`週`)。
    Week,
    /// 日 (`日`)。
    Day,
    /// 期間としての時間数 (`時間`)。
    Hours,
    /// 時刻としての時 (`時`)。
    Hour,
    /// 分 (`分`)。
    Minute,
    /// 秒 (`秒`)。
    Second,
    /// テラバイト (`TB`)。
    Terabyte,
    /// ギガバイト (`GB`)。
    Gigabyte,
    /// メガバイト (`MB`)。
    Megabyte,
    /// キロバイト (`KB`)。
    Kilobyte,
    /// キロメートル (`km`)。
    Kilometer,
    /// キログラム (`kg`)。
    Kilogram,
    /// ミリグラム (`mg`)。
    Milligram,
    /// センチメートル (`cm`)。
    Centimeter,
    /// ミリメートル (`mm`)。
    Millimeter,
    /// ミリ秒 (`ms`)。
    Millisecond,
    /// ミリリットル (`ml`)。
    Milliliter,
    /// グラム (`g`)。
    Gram,
    /// メートル (`m`)。
    Meter,
    /// リットル (`l`)。
    Liter,
    /// 英字表記の秒 (`s`)。
    SecondAscii,
    /// トン (`t`)。
    Ton,
}

/// [`EntityUnit`] として解釈できない単位文字列を表すエラー。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownEntityUnitError(
    /// 解釈に失敗した単位文字列。
    pub String,
);

impl fmt::Display for UnknownEntityUnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "未知のエンティティ単位: {}", self.0)
    }
}

impl std::error::Error for UnknownEntityUnitError {}

impl FromStr for EntityUnit {
    type Err = UnknownEntityUnitError;

    /// 単位の表層表記を正規化して [`EntityUnit`] へ変換する。
    ///
    /// 英字単位は大文字小文字を区別しない。
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let unit = match s.to_ascii_lowercase().as_str() {
            "円" => Self::Yen,
            "ドル" => Self::Dollar,
            "ユーロ" => Self::Euro,
            "ポンド" => Self::Pound,
            "%" | "％" | "パーセント" => Self::Percent,
            "個" => Self::Piece,
            "本" => Self::Stick,
            "件" => Self::Case,
            "人" | "名" => Self::Person,
            "倍" => Self::Multiplier,
            "社" => Self::Company,
            "回" => Self::Occurrence,
            "台" => Self::Machine,
            "点" => Self::Point,
            "枚" => Self::Sheet,
            "冊" => Self::Book,
            "歳" | "才" => Self::Age,
            "店" => Self::Store,
            "位" => Self::Rank,
            "年" => Self::Year,
            "か月" | "ヶ月" | "カ月" | "ケ月" => Self::Months,
            "月" => Self::CalendarMonth,
            "週間" => Self::Weeks,
            "週" => Self::Week,
            "日" => Self::Day,
            "時間" => Self::Hours,
            "時" => Self::Hour,
            "分" => Self::Minute,
            "秒" => Self::Second,
            "tb" => Self::Terabyte,
            "gb" => Self::Gigabyte,
            "mb" => Self::Megabyte,
            "kb" => Self::Kilobyte,
            "km" => Self::Kilometer,
            "kg" => Self::Kilogram,
            "mg" => Self::Milligram,
            "cm" => Self::Centimeter,
            "mm" => Self::Millimeter,
            "ms" => Self::Millisecond,
            "ml" => Self::Milliliter,
            "g" => Self::Gram,
            "m" => Self::Meter,
            "l" => Self::Liter,
            "s" => Self::SecondAscii,
            "t" => Self::Ton,
            _ => return Err(UnknownEntityUnitError(s.to_string())),
        };
        Ok(unit)
    }
}

/// 符号文字が負数符号として扱えるかを判定する。
///
/// 会計表記の `▲`・`△`・`▼`・`−`(U+2212)・`マイナス` は常に負数とみなす。
/// ASCII/全角ハイフンは、直前が数字・半角英字の場合は範囲や識別子の区切り (`10-20`, `A-100`) とみなし負数としない。
fn is_negative_sign(sign: &str, preceding: Option<char>) -> bool {
    match sign {
        "-" | "－" => {
            !preceding.is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '０'..='９'))
        }
        _ => true,
    }
}

/// 年月日日付エンティティ抽出用正規表現 (2026年10月4日, 2026-10-04, 2026/10/04 等)。
static DATE_ENTITY_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?P<year>[0-9０-９]{4})\s*[年\-/]\s*(?P<month>[0-9０-９]{1,2})\s*[月\-/]\s*(?P<day>[0-9０-９]{1,2})\s*日?")
        .expect("日付エンティティ抽出正規表現のコンパイルに成功すること。")
});

/// 代表的な日本語同義語・言い換えペアリスト。
static SYNONYM_PAIRS: &[(&str, &str)] = &[
    ("倍増", "100%増"),
    ("倍増", "2倍"),
    ("二倍", "2倍"),
    ("減少", "低下"),
    ("増加", "上昇"),
    ("完了", "終了"),
    ("完了", "済"),
    ("開始", "スタート"),
    ("売上", "売上高"),
    ("利益", "純利益"),
    ("不具合", "バグ"),
    ("欠陥", "不良"),
    ("承認", "許可"),
    ("拒否", "却下"),
];

/// ハルシネーション検証設定構造体。
#[derive(Debug, Clone, PartialEq)]
pub struct HallucinationVerifierConfig {
    /// ハルシネーション検証を有効にするか。
    ///
    /// `false` の場合、検証をスキップして常に通過と判定する (NLI 推論器も呼ばない)。
    pub enabled: bool,
    /// 基準要求含意確率閾値 $\tau_0$ (デフォルト: 0.60)。
    /// 含意確率 $P(\text{Entailment}) < \tau_{\text{effective}}$ でハルシネーションと判定。
    pub base_threshold: f64,
    /// 同義語カバレッジによる緩和係数 $\beta$ (デフォルト: 0.20)。
    pub synonym_margin_beta: f64,
    /// 数値・エンティティ不一致時の即時遮断フラグを有効にするか。
    pub enable_entity_mismatch_check: bool,
}

impl Default for HallucinationVerifierConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            base_threshold: 0.60,
            synonym_margin_beta: 0.20,
            enable_entity_mismatch_check: true,
        }
    }
}

impl HallucinationVerifierConfig {
    /// 設定値の整合性を検証する。
    ///
    /// `base_threshold` と `synonym_margin_beta` は有限の `[0.0, 1.0]` でなければならない。
    /// `NaN` の閾値は含意確率との比較が常に偽となり、ハルシネーションを検知できなくなる。
    ///
    /// # エラー
    /// 不正なフィールドと理由を含む文字列を返す。
    pub fn validate(&self) -> Result<(), String> {
        ensure_unit_interval("base_threshold", self.base_threshold)?;
        ensure_unit_interval("synonym_margin_beta", self.synonym_margin_beta)
    }
}

/// 正規化エンティティの種別と値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormalizedEntityKind {
    /// 年月日。`yyyymmdd` は `20261004` のような 8 桁整数で、完全一致のみを同一とみなす。
    Date {
        /// `YYYYMMDD` 形式の整数値。
        yyyymmdd: u32,
    },
    /// 数値 (通貨・割合・個数等)。位取りと符号は `value` に反映済みである。
    Numeric {
        /// 正規化数値。
        value: f64,
        /// 単位 (存在する場合)。
        unit: Option<EntityUnit>,
    },
}

impl NormalizedEntityKind {
    /// 種別・値・単位がすべて照合上同一とみなせるかを判定する。
    ///
    /// 日付と数値は互いに一致しない。数値は単位が等しく、かつ浮動小数点誤差
    /// (相対誤差 `1e-4` 未満、基準値の絶対値は最小 1.0) の範囲内で等しい場合に一致とする。
    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Date { yyyymmdd: a }, Self::Date { yyyymmdd: b }) => a == b,
            (
                Self::Numeric {
                    value: a,
                    unit: unit_a,
                },
                Self::Numeric {
                    value: b,
                    unit: unit_b,
                },
            ) => unit_a == unit_b && (a - b).abs() / a.abs().max(1.0) < 1e-4,
            _ => false,
        }
    }
}

/// 抽出された正規化エンティティ (日付または数値)。
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedEntity {
    /// 表層文字列。
    pub raw: String,
    /// 種別と正規化後の値。
    pub kind: NormalizedEntityKind,
}

impl NormalizedEntity {
    /// 正規化値を `f64` で返す。日付は `YYYYMMDD` の整数値である。
    pub fn normalized_value(&self) -> f64 {
        match self.kind {
            NormalizedEntityKind::Date { yyyymmdd } => f64::from(yyyymmdd),
            NormalizedEntityKind::Numeric { value, .. } => value,
        }
    }

    /// 数値エンティティの単位を返す。日付および単位なしの数値では `None` である。
    pub fn unit(&self) -> Option<EntityUnit> {
        match self.kind {
            NormalizedEntityKind::Date { .. } => None,
            NormalizedEntityKind::Numeric { unit, .. } => unit,
        }
    }

    /// 日付エンティティかを返す。
    pub fn is_date(&self) -> bool {
        matches!(self.kind, NormalizedEntityKind::Date { .. })
    }
}

/// 出力ハルシネーション検証結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HallucinationVerificationResult {
    /// 前提文に対する含意確率 $P(\text{Entailment} \mid S, c)$。
    pub entailment_prob: f64,
    /// 中立確率 $P(\text{Neutral} \mid S, c)$。
    pub neutral_prob: f64,
    /// 矛盾確率 $P(\text{Contradiction} \mid S, c)$。
    pub contradiction_prob: f64,
    /// ハルシネーションスコア $H(c \mid S) = 1.0 - P(\text{Entailment})$。
    pub hallucination_score: f64,
    /// 動的補正後の実効閾値 $\tau_{\text{effective}}$。
    pub effective_threshold: f64,
    /// 同義語カバレッジ比率。
    pub synonym_coverage: f64,
    /// 数値・固有表現不一致即死フラグが発火したか。
    pub entity_mismatch: bool,
    /// ハルシネーション (不整合) と判定されたか。
    pub is_hallucination: bool,
    /// 遮断または警告理由。
    pub reason: Option<String>,
}

/// テキストから数値および日付エンティティを正規化抽出する。
pub fn extract_normalized_entities(text: &str) -> Vec<NormalizedEntity> {
    extract_entities_with_span(text)
        .into_iter()
        .map(|(entity, _)| entity)
        .collect()
}

/// [`extract_normalized_entities`] の本体。各エンティティの `text` 内バイト範囲を併せて返す。
///
/// 範囲には符号・位取り・単位を含む。同義語救済が出現位置で照合できるようにするための内部関数である。
fn extract_entities_with_span(text: &str) -> Vec<(NormalizedEntity, Range<usize>)> {
    let mut entities = Vec::new();
    let mut date_ranges = Vec::new();

    // 1. 年月日日付エンティティの抽出 (YYYYMMDD 整数値として正規化)
    for caps in DATE_ENTITY_REGEX.captures_iter(text) {
        let (Some(y_m), Some(m_m), Some(d_m)) =
            (caps.name("year"), caps.name("month"), caps.name("day"))
        else {
            continue;
        };

        let parse_digits = |s: &str| -> Option<u32> {
            let clean = s
                .chars()
                .map(|c| match c {
                    '０'..='９' => (c as u32 - '０' as u32 + '0' as u32) as u8 as char,
                    other => other,
                })
                .collect::<String>();
            clean.parse::<u32>().ok()
        };

        if let (Some(y), Some(m), Some(d)) = (
            parse_digits(y_m.as_str()),
            parse_digits(m_m.as_str()),
            parse_digits(d_m.as_str()),
        ) {
            // 月日が暦の範囲外の場合は日付とみなさず、型番・注文番号等として数値抽出へ委ねる
            if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
                continue;
            }
            let yyyymmdd = y * 10_000 + m * 100 + d;
            if let Some(whole_match) = caps.get(0) {
                date_ranges.push(whole_match.range());
                entities.push((
                    NormalizedEntity {
                        raw: whole_match.as_str().to_string(),
                        kind: NormalizedEntityKind::Date { yyyymmdd },
                    },
                    whole_match.range(),
                ));
            }
        }
    }

    // 2. 数値・通貨・パーセントエンティティの抽出
    for caps in NUMERIC_ENTITY_REGEX.captures_iter(text) {
        let Some(val_match) = caps.name("val") else {
            continue;
        };

        let whole_match = caps.get(0).unwrap_or(val_match);
        let whole_range = whole_match.range();

        // 日付エンティティとして抽出済みの範囲と重なる場合は除外
        let overlaps_date = date_ranges
            .iter()
            .any(|dr| !(whole_range.end <= dr.start || whole_range.start >= dr.end));
        if overlaps_date {
            continue;
        }

        // 全角数字、全角カンマ、全角ピリオドを半角へ正規化
        let clean_val_str = val_match
            .as_str()
            .replace([',', '，'], "")
            .chars()
            .map(|c| match c {
                '０'..='９' => (c as u32 - '０' as u32 + '0' as u32) as u8 as char,
                '．' => '.',
                other => other,
            })
            .collect::<String>();

        let Ok(mut val) = clean_val_str.parse::<f64>() else {
            continue;
        };

        // 負数符号の反映 (範囲表記のハイフンは除外)
        let is_negative = caps.name("sign").is_some_and(|sign_match| {
            let preceding = text[..sign_match.start()].chars().next_back();
            is_negative_sign(sign_match.as_str(), preceding)
        });

        // 位取り (万 -> 1e4, 億 -> 1e8, 兆 -> 1e12) に応じた桁数正規化
        if let Some(scale_match) = caps.name("scale") {
            match scale_match.as_str() {
                "万" => val *= 10_000.0,
                "億" => val *= 100_000_000.0,
                "兆" => val *= 1_000_000_000_000.0,
                _ => {}
            }
        }

        // 正規表現の単位選択肢は `EntityUnit::from_str` が網羅する。解釈できない場合は両者の不整合である。
        let unit = match caps.name("unit").map(|m| m.as_str().parse::<EntityUnit>()) {
            None => None,
            Some(Ok(unit)) => Some(unit),
            Some(Err(_)) => {
                debug_assert!(false, "正規表現が捕捉した単位を EntityUnit へ変換できない");
                continue;
            }
        };

        if is_negative {
            val = -val;
        }

        entities.push((
            NormalizedEntity {
                raw: whole_match.as_str().to_string(),
                kind: NormalizedEntityKind::Numeric { value: val, unit },
            },
            whole_range,
        ));
    }

    entities
}

/// `text` 中の `term` の出現箇所のうち、エンティティの範囲 `entity_range` を完全に内包するものがあるかを判定する。
///
/// 表層文字列の部分一致ではなく出現位置で照合するため、無関係な数値の救済を防げる。
/// - `2回` の `2` は、同義語 `2倍` の部分文字列であっても別の位置にあるため救済されない。
/// - `12倍` は `2倍` の出現位置より手前から始まるため、桁が欠けた形で救済されない。
/// - `-2倍`・`▲2倍` は符号が範囲に含まれ、符号なしの `2倍` より手前から始まるため救済されない。
fn entity_within_term(text: &str, term: &str, entity_range: &Range<usize>) -> bool {
    text.match_indices(term).any(|(start, matched)| {
        let end = start + matched.len();
        start <= entity_range.start && entity_range.end <= end
    })
}

/// State と Claim の数値・日付エンティティを照合し、不整合 (未記載の数値や単位の食い違い) があるか判定する。
///
/// Claim 側に現れるエンティティが State 側に存在しない場合、または数値や単位が異なる場合に不整合と判定する。
pub fn check_entity_mismatch(state: &str, claim: &str) -> bool {
    let state_entities = extract_normalized_entities(state);
    let claim_entities = extract_entities_with_span(claim);

    if claim_entities.is_empty() {
        return false;
    }

    for (claim_ent, claim_range) in &claim_entities {
        // 種別・単位・数値/日付の照合
        let found = state_entities
            .iter()
            .any(|se| se.kind.matches(&claim_ent.kind));

        if !found {
            // 同義語表現 (例: state に「倍増」があり、claim_ent が「2倍」「100%増」の場合) を救済。
            // 救済は当該エンティティを内包する同義語の出現箇所に限定し、文全体の同義語存在では適用しない。
            let is_covered_by_synonym = SYNONYM_PAIRS.iter().any(|(s1, s2)| {
                (state.contains(s1) && entity_within_term(claim, s2, claim_range))
                    || (state.contains(s2) && entity_within_term(claim, s1, claim_range))
            });

            if !is_covered_by_synonym {
                // Claim に State にない数値または単位不整合が含まれている
                return true;
            }
        }
    }

    false
}

/// State と Claim 間の同義語カバレッジ比率を算出する。
pub fn compute_synonym_coverage(state: &str, claim: &str) -> f64 {
    let mut state_words = HashSet::new();
    for (s1, s2) in SYNONYM_PAIRS.iter() {
        if state.contains(s1) {
            state_words.insert(*s1);
            state_words.insert(*s2);
        }
        if state.contains(s2) {
            state_words.insert(*s1);
            state_words.insert(*s2);
        }
    }

    if state_words.is_empty() {
        return 0.0;
    }

    let mut matches = 0;
    let mut total_claim_terms = 0;

    for (s1, s2) in SYNONYM_PAIRS.iter() {
        let has_s1 = claim.contains(s1);
        let has_s2 = claim.contains(s2);
        if has_s1 || has_s2 {
            total_claim_terms += 1;
            if (has_s1 && state_words.contains(s1)) || (has_s2 && state_words.contains(s2)) {
                matches += 1;
            }
        }
    }

    if total_claim_terms == 0 {
        0.0
    } else {
        (matches as f64) / (total_claim_terms as f64)
    }
}

/// NLI 推論器が返すエラー。
#[derive(Debug, thiserror::Error)]
pub enum NliError {
    /// NLI 推論器が接続されていない。
    #[error("NLI 推論器が接続されていません。")]
    NotConfigured,
    /// 推論の実行に失敗した (モデル読み込み失敗、ランタイム障害など)。
    #[error("NLI 推論に失敗しました: {0}")]
    Inference(String),
}

/// 前提文と主張文から NLI 3 クラスロジットを返す推論器のインターフェース。
///
/// 実モデル (ONNX 等) とテスト用の固定ロジット実装を同一の境界で差し替えるための抽象であり、
/// [`GuardrailEngine`](crate::guardrails::GuardrailEngine) と
/// [`SpeculativeStreamInterceptor`](crate::guardrails::SpeculativeStreamInterceptor) へ
/// `Arc<dyn NliInferer>` として注入する。
///
/// SSE の文単位検証から同期的に呼ばれるため、メソッドは同期とする。
/// 実装がブロッキング推論を行う場合、呼び出し側は `spawn_blocking` 等で隔離すること。
pub trait NliInferer: Send + Sync {
    /// 前提文と主張文の含意関係を推論する。
    ///
    /// # 引数
    /// - `premise`: 前提文 (Context / State)。
    /// - `claim`: 生成主張文 (Generated Claim)。
    ///
    /// # 戻り値
    /// `[含意, 中立, 矛盾]` の 3 クラス未正規化ロジット。推論に失敗した場合は [`NliError`]。
    fn infer(&self, premise: &str, claim: &str) -> Result<[f64; 3], NliError>;
}

/// 推論器未接続を表す `NliInferer` 実装 (Null Object)。
///
/// 常に [`NliError::NotConfigured`] を返すため、
/// [`verify_claim_with_inferer`] 経由の検証はフェイルクローズで遮断される。
/// 推論器が未接続のまま意味的矛盾の検証が暗黙に通過することを防ぐ。
#[derive(Debug, Default, Clone, Copy)]
pub struct UnavailableNliInferer;

impl NliInferer for UnavailableNliInferer {
    fn infer(&self, _premise: &str, _claim: &str) -> Result<[f64; 3], NliError> {
        Err(NliError::NotConfigured)
    }
}

/// 検証が無効化されている場合に返す通過判定結果を構築する。
///
/// 検証を実行していないため、含意確率は 1.0、それ以外の確率とスコアは 0.0 とする。
/// 閾値は設定値をそのまま格納し、遮断理由は付与しない。
pub(crate) fn disabled_result(
    config: &HallucinationVerifierConfig,
) -> HallucinationVerificationResult {
    HallucinationVerificationResult {
        entailment_prob: 1.0,
        neutral_prob: 0.0,
        contradiction_prob: 0.0,
        hallucination_score: 0.0,
        effective_threshold: config.base_threshold,
        synonym_coverage: 0.0,
        entity_mismatch: false,
        is_hallucination: false,
        reason: None,
    }
}

/// 確率を算出できない場合に返すフェイルクローズ判定結果を構築する。
pub(crate) fn fail_closed_result(
    config: &HallucinationVerifierConfig,
    reason: String,
) -> HallucinationVerificationResult {
    HallucinationVerificationResult {
        entailment_prob: 0.0,
        neutral_prob: 0.0,
        contradiction_prob: 0.0,
        hallucination_score: 1.0,
        effective_threshold: config.base_threshold,
        synonym_coverage: 0.0,
        entity_mismatch: false,
        is_hallucination: true,
        reason: Some(reason),
    }
}

/// 注入された NLI 推論器でロジットを取得し、ハルシネーション検証を実行する。
///
/// 推論器がエラーを返した場合は、検証不能な主張を通過させないためフェイルクローズで遮断する。
/// `config.enabled` が `false` の場合は、推論器を呼ばずに通過と判定する。
///
/// # 引数
/// - `inferer`: NLI 推論器。
/// - `state`: 前提文 (Context / State)。
/// - `claim`: 生成主張文 (Generated Claim)。
/// - `config`: 検証設定。
pub fn verify_claim_with_inferer(
    inferer: &dyn NliInferer,
    state: &str,
    claim: &str,
    config: &HallucinationVerifierConfig,
) -> HallucinationVerificationResult {
    if !config.enabled {
        return disabled_result(config);
    }
    match inferer.infer(state, claim) {
        Ok(logits) => verify_claim_nli(state, claim, logits, config),
        Err(err) => fail_closed_result(
            config,
            format!("NLI 推論器からロジットを取得できないため遮断しました: {err}"),
        ),
    }
}

/// NLI ロジット (含意, 中立, 矛盾) と前提・主張テキストからハルシネーション検証を実行する。
///
/// `config.enabled` が `false` の場合は、ロジットを評価せずに通過と判定する。
///
/// # 引数
/// - `state`: 前提文 (Context / State)。
/// - `claim`: 生成主張文 (Generated Claim)。
/// - `nli_logits`: [含意, 中立, 矛盾] の 3 クラス未正規化ロジット。
/// - `config`: 検証設定。
pub fn verify_claim_nli(
    state: &str,
    claim: &str,
    nli_logits: [f64; 3],
    config: &HallucinationVerifierConfig,
) -> HallucinationVerificationResult {
    if !config.enabled {
        return disabled_result(config);
    }

    // NaN・無限大を含むロジットは確率を計算できないためフェイルクローズで遮断する
    if nli_logits.iter().any(|l| !l.is_finite()) {
        return fail_closed_result(
            config,
            "NLI ロジットに非有限値 (NaN または無限大) が含まれるため遮断しました。".to_string(),
        );
    }

    // Softmax 計算
    let max_logit = nli_logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exp_e = (nli_logits[0] - max_logit).exp();
    let exp_n = (nli_logits[1] - max_logit).exp();
    let exp_c = (nli_logits[2] - max_logit).exp();
    let sum_exp = exp_e + exp_n + exp_c;

    let p_entailment = exp_e / sum_exp;
    let p_neutral = exp_n / sum_exp;
    let p_contradiction = exp_c / sum_exp;

    let hallucination_score = 1.0 - p_entailment;

    // 1. エンティティ照合
    let entity_mismatch = if config.enable_entity_mismatch_check {
        check_entity_mismatch(state, claim)
    } else {
        false
    };

    // 2. 同義語カバレッジと動的マージン補正
    let synonym_cov = compute_synonym_coverage(state, claim);
    // 同義語が多いほど要求含意確率閾値 tau を緩和 (引き下げ) する
    let effective_threshold =
        (config.base_threshold - config.synonym_margin_beta * synonym_cov).max(0.10);

    // 含意確率が要求閾値を下回るか、エンティティ不一致の場合にハルシネーションと判定
    let is_hallucination = entity_mismatch || p_entailment < effective_threshold;

    let reason = if entity_mismatch {
        Some("数値・エンティティの不整合を検知しました (Entity Mismatch)。".to_string())
    } else if is_hallucination {
        Some(format!(
            "含意確率 ({:.3}) が要求閾値 ({:.3}) を下回りました (ハルシネーションスコア: {:.3})。",
            p_entailment, effective_threshold, hallucination_score
        ))
    } else {
        None
    };

    HallucinationVerificationResult {
        entailment_prob: p_entailment,
        neutral_prob: p_neutral,
        contradiction_prob: p_contradiction,
        hallucination_score,
        effective_threshold,
        synonym_coverage: synonym_cov,
        entity_mismatch,
        is_hallucination,
        reason,
    }
}

/// 単体テスト用の固定ロジット推論器。
///
/// 本番コードからは参照できないよう `cfg(test)` に閉じ込める。
#[cfg(test)]
pub(crate) struct FixedLogitsInferer(pub [f64; 3]);

#[cfg(test)]
impl NliInferer for FixedLogitsInferer {
    fn infer(&self, _premise: &str, _claim: &str) -> Result<[f64; 3], NliError> {
        Ok(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verify_with_inferer_uses_injected_logits() {
        let config = HallucinationVerifierConfig::default();
        let entail = FixedLogitsInferer([3.0, -1.0, -3.0]);
        let ok = verify_claim_with_inferer(&entail, "前提", "主張", &config);
        assert!(!ok.is_hallucination);

        let contradict = FixedLogitsInferer([-3.0, -1.0, 4.0]);
        let ng = verify_claim_with_inferer(&contradict, "前提", "主張", &config);
        assert!(ng.is_hallucination);
        assert!(!ng.entity_mismatch);
    }

    #[test]
    fn test_verify_disabled_passes_without_calling_inferer() {
        let config = HallucinationVerifierConfig {
            enabled: false,
            ..Default::default()
        };
        // 推論器が未接続でも、無効化時は遮断されない
        let res = verify_claim_with_inferer(&UnavailableNliInferer, "前提", "主張", &config);
        assert!(!res.is_hallucination);
        assert!(res.reason.is_none());

        // エンティティ不整合や矛盾ロジットがあっても、無効化時は検証しない
        let res = verify_claim_nli(
            "契約金は 1,000万円です。",
            "契約金は 1,000億円です。",
            [-3.0, -1.0, 4.0],
            &config,
        );
        assert!(!res.is_hallucination);
        assert!(!res.entity_mismatch);
    }

    #[test]
    fn test_verify_with_unavailable_inferer_fails_closed() {
        let config = HallucinationVerifierConfig::default();
        let res = verify_claim_with_inferer(&UnavailableNliInferer, "前提", "主張", &config);
        assert!(res.is_hallucination);
        assert_eq!(res.hallucination_score, 1.0);
        assert!(res.reason.is_some_and(|r| r.contains("遮断")));
    }

    #[test]
    fn test_extract_normalized_entities_scales() {
        let text = "契約金額は 1,000万円で、売上は 5億円、前年比 150% です。";
        let entities = extract_normalized_entities(text);
        assert_eq!(entities.len(), 3);
        assert_eq!(entities[0].normalized_value(), 10_000_000.0);
        assert_eq!(entities[1].normalized_value(), 500_000_000.0);
        assert_eq!(entities[2].normalized_value(), 150.0);
    }

    #[test]
    fn test_entity_mismatch_flag() {
        let state = "契約金は 1,000万円です。";
        let claim_ok = "金額は 10,000,000円と合意されました。";
        assert!(!check_entity_mismatch(state, claim_ok));

        let claim_bad = "契約金は 1,000億円です。";
        assert!(check_entity_mismatch(state, claim_bad));

        // 単位不一致の検知 (人 vs 円, 人 vs %)
        let state_person = "参加者は 100人です。";
        let claim_yen = "参加費は 100円です。";
        let claim_pct = "達成率は 100% です。";
        assert!(check_entity_mismatch(state_person, claim_yen));
        assert!(check_entity_mismatch(state_person, claim_pct));

        // 単位の正規化互換 (名 -> 人)
        let claim_person_alias = "参加者は 100名です。";
        assert!(!check_entity_mismatch(state_person, claim_person_alias));
    }

    #[test]
    fn test_synonym_coverage_and_soft_margin() {
        let state = "今期の売上は前年比倍増しました。";
        let claim = "売上高は 2倍になりました。";
        let cov = compute_synonym_coverage(state, claim);
        assert!(cov > 0.0);

        let config = HallucinationVerifierConfig::default();
        // 微妙なロジットでも同義語緩和で通過することを検証
        let res = verify_claim_nli(state, claim, [1.5, 0.5, -1.0], &config);
        assert!(res.effective_threshold < config.base_threshold);
        assert!(!res.is_hallucination);
    }

    #[test]
    fn test_negative_sign_is_distinguished() {
        let entities =
            extract_normalized_entities("損失は▲500万円、差は-300円、範囲は 10-20 です。");
        assert_eq!(entities[0].normalized_value(), -5_000_000.0);
        assert_eq!(entities[1].normalized_value(), -300.0);
        assert_eq!(entities[2].normalized_value(), 10.0);
        assert_eq!(entities[3].normalized_value(), 20.0);

        assert!(check_entity_mismatch(
            "利益は500万円です。",
            "利益は-500万円です。"
        ));
        assert!(check_entity_mismatch(
            "損失は▲500万円です。",
            "損失は500万円です。"
        ));
        assert!(!check_entity_mismatch(
            "損失は-500万円です。",
            "損失は-500万円です。"
        ));
    }

    #[test]
    fn test_nan_logits_fail_closed() {
        let config = HallucinationVerifierConfig::default();
        let res = verify_claim_nli("前提", "主張", [f64::NAN, 0.0, 0.0], &config);
        assert!(res.is_hallucination);
        let res = verify_claim_nli("前提", "主張", [f64::INFINITY, f64::INFINITY, 0.0], &config);
        assert!(res.is_hallucination);
    }

    #[test]
    fn test_synonym_rescue_is_scoped_to_entity() {
        // 「2倍」は救済されるが、同一文内の無関係な「5件」は救済されない
        let state = "売上は倍増しました。";
        assert!(!check_entity_mismatch(state, "売上は2倍になりました。"));
        assert!(check_entity_mismatch(
            state,
            "売上は2倍で、不具合は5件です。"
        ));
    }

    #[test]
    fn test_unit_substitution_is_detected() {
        // 単位のすり替えを検知: 重量・期間・通貨
        for (state, claim) in [
            ("投与量は 10kgです。", "投与量は 10gです。"),
            ("投与量は 10gです。", "投与量は 10kgです。"),
            ("保証期間は 3年です。", "保証期間は 3日です。"),
            ("価格は 50ドルです。", "価格は 50ユーロです。"),
            ("期間は 3週間です。", "期間は 3か月です。"),
            ("容量は 5GBです。", "容量は 5MBです。"),
        ] {
            assert!(
                check_entity_mismatch(state, claim),
                "単位のすり替えを検知できず失敗: {state} / {claim}"
            );
        }
    }

    #[test]
    fn test_equivalent_unit_notations_match() {
        // 表記ゆれは同一単位として扱う。
        for (state, claim) in [
            ("容量は 5GBです。", "容量は 5 gbです。"),
            ("期間は 3か月です。", "期間は 3ヶ月です。"),
            ("年齢は 20歳です。", "年齢は 20才です。"),
            ("達成率は 50%です。", "達成率は 50パーセントです。"),
            ("重量は 10 kgです。", "重量は 10kgです。"),
        ] {
            assert!(
                !check_entity_mismatch(state, claim),
                "同一単位の表記ゆれを不整合と判定し失敗: {state} / {claim}"
            );
        }
    }

    #[test]
    fn test_ascii_unit_requires_word_boundary() {
        // 英単語の先頭文字を単位として誤抽出しない。
        let entities = extract_normalized_entities("members 10 members and 5 sets");
        assert_eq!(entities.len(), 2);
        assert!(entities.iter().all(|e| e.unit().is_none()));
    }

    #[test]
    fn test_synonym_rescue_rejects_unrelated_number() {
        let state = "売上は倍増しました。";
        // 同義語 `2倍` の部分文字列にすぎない無関係な数値は救済されない。
        assert!(check_entity_mismatch(
            state,
            "売上は倍増し、2社が参加しました。"
        ));
        assert!(check_entity_mismatch(
            state,
            "売上は2倍で、2回目の発表です。"
        ));
        // 桁が異なる倍率、符号付きの倍率は救済されない。
        assert!(check_entity_mismatch(state, "売上は12倍になりました。"));
        assert!(check_entity_mismatch(state, "売上は-2倍になりました。"));
        assert!(check_entity_mismatch(state, "売上は▲2倍になりました。"));
        // 同義語そのものは従来どおり救済される。
        assert!(!check_entity_mismatch(state, "売上は2倍になりました。"));
        assert!(!check_entity_mismatch(state, "売上は100%増でした。"));
        assert!(check_entity_mismatch(state, "売上は1100%増でした。"));
    }

    #[test]
    fn test_extract_normalized_decimal_and_dates() {
        let text = "締結日は 2026年10月4日、投資額は 1.5億円 (全角: １．５億円) です。";
        let entities = extract_normalized_entities(text);

        // 日付 1 件 + 数値 2 件 = 3 件 (日付内の 2026, 10, 4 は重複抽出されない)
        assert_eq!(entities.len(), 3);
        assert!(
            entities
                .iter()
                .any(|e| (e.normalized_value() - 20261004.0).abs() < 1e-4)
        );
        assert!(
            entities
                .iter()
                .any(|e| (e.normalized_value() - 150_000_000.0).abs() < 1e-4)
        );

        // 日付不整合の検知 (2026年10月4日 vs 2026年10月5日)
        let state = "締結日は 2026年10月4日です。";
        let claim_bad_date = "締結日は 2026年10月5日です。";
        assert!(check_entity_mismatch(state, claim_bad_date));

        let claim_good_date = "締結日は 2026-10-04 です。";
        assert!(!check_entity_mismatch(state, claim_good_date));

        // 日付重複除外により Claim 側の別小数字 (1件) が正しく不整合判定されること
        let claim_with_count = "締結日は 2026年10月4日で、完了は 1件です。";
        assert!(check_entity_mismatch(state, claim_with_count));
    }

    #[test]
    fn test_out_of_range_month_day_is_not_date() {
        // 月日が範囲外のハイフン区切り数字列は日付エンティティとして抽出されない。
        for text in [
            "型番 1234-56-78 です。",
            "2024-99-01",
            "2024-13-01",
            "2024-12-32",
            "2024-00-10",
            "2024-10-00",
        ] {
            let entities = extract_normalized_entities(text);
            assert!(
                entities.iter().all(|e| !e.is_date()),
                "範囲外の月日が日付として抽出された: {text}"
            );
        }

        // 境界値は日付として抽出される。
        for (text, expected) in [("2024-01-01", 20240101.0), ("2024-12-31", 20241231.0)] {
            let entities = extract_normalized_entities(text);
            assert!(
                entities
                    .iter()
                    .any(|e| e.is_date() && (e.normalized_value() - expected).abs() < 1e-4),
                "境界値が日付として抽出されず失敗: {text}"
            );
        }
    }

    #[test]
    fn test_entity_unit_from_str_covers_regex_alternatives() {
        // 正規表現が捕捉しうる単位表記はすべて `EntityUnit` へ変換できる。
        for surface in [
            "円",
            "ドル",
            "ユーロ",
            "ポンド",
            "%",
            "％",
            "パーセント",
            "個",
            "本",
            "件",
            "人",
            "名",
            "倍",
            "社",
            "回",
            "台",
            "点",
            "枚",
            "冊",
            "歳",
            "才",
            "店",
            "位",
            "年",
            "か月",
            "ヶ月",
            "カ月",
            "ケ月",
            "月",
            "週間",
            "週",
            "日",
            "時間",
            "時",
            "分",
            "秒",
            "TB",
            "gb",
            "Mb",
            "kb",
            "km",
            "KG",
            "mg",
            "cm",
            "mm",
            "ms",
            "ml",
            "g",
            "M",
            "l",
            "S",
            "t",
        ] {
            assert!(
                surface.parse::<EntityUnit>().is_ok(),
                "単位表記の変換に失敗: {surface}"
            );
        }
    }

    #[test]
    fn test_entity_unit_aliases_and_distinct_units() {
        assert_eq!("名".parse(), Ok(EntityUnit::Person));
        assert_eq!("％".parse(), Ok(EntityUnit::Percent));
        assert_eq!("才".parse(), Ok(EntityUnit::Age));
        assert_eq!("ヶ月".parse(), Ok(EntityUnit::Months));
        assert_eq!("GB".parse(), Ok(EntityUnit::Gigabyte));
        // 読みの異なる単位は別バリアントとして区別する。
        assert_ne!("週".parse::<EntityUnit>(), "週間".parse::<EntityUnit>());
        assert_ne!("月".parse::<EntityUnit>(), "か月".parse::<EntityUnit>());
        assert_eq!(
            "個数".parse::<EntityUnit>(),
            Err(UnknownEntityUnitError("個数".to_string()))
        );
    }
}
