//! # OOM 防壁・リソース制限モジュール
//!
//! リクエストの質問数、文字数、および推定トークン数を推論前に事前検証し、
//! メモリ枯渇 (OOM) や GPU/CPU リソースの過負荷を未然に遮断する Fast-Fail 機構を提供する。

use serde_json::Value;
use sokuto_core::schema::{Question, SystemOneRequest};

use crate::error::ServerError;
use crate::guardrails::validation::ensure_at_least_one;
use crate::state_text::StateValueExt;

/// デフォルトのリクエストあたり最大質問数。
pub const DEFAULT_MAX_QUESTIONS: usize = 128;

/// デフォルトの State 最大許容文字数 (65,536 文字)。
///
/// バイト数ではなく文字数の上限である。日本語の多くは 1 文字が 3 バイトなので、約 192KiB になる。
/// 4 バイトの文字 (絵文字など) だけの場合は、最大 256KiB になる。
pub const DEFAULT_MAX_STATE_CHARS: usize = 65_536;

/// デフォルトの質問あたり最大許容文字数 (8,192 文字)。
///
/// バイト数ではなく文字数の上限である。
pub const DEFAULT_MAX_QUESTION_CHARS: usize = 8_192;

/// デフォルトの推定総トークン数上限 (約 16,384 トークン)。
pub const DEFAULT_MAX_ESTIMATED_TOKENS: usize = 16_384;

/// デフォルトの DAG 総ノード数上限。
///
/// 推論ノード以外 (`Branch` / `Parallel` / `Escalate`) も含む総数に適用する。
/// `Branch` ノードは質問数にも文字数にも計上されないため、質問数上限だけでは
/// 大量ノードの DAG を遮断できない。実用的な DAG は数ノード〜数十ノードであり、
/// 1 つの `Parallel` ノードの子の上限 (16) と質問数上限 (128) に対して十分な余裕を持たせた値とする。
pub const DEFAULT_MAX_DAG_NODES: usize = 256;

/// デフォルトのリクエストボディ最大許容バイト数 (10MB)。
///
/// ボディ上限の唯一の定義元であり、以下の双方がこの値を参照する。
/// - ルーターの `DefaultBodyLimit` (`create_router` が `LimitsConfig::max_body_bytes` 経由で適用)。
/// - `GuardrailEngine` のボディ読み込み上限 (`inline_guardrail_middleware`)。
///
/// 文字数上限 (`DEFAULT_MAX_STATE_CHARS` 等) を満たす日本語リクエスト
/// (1 文字 3 バイト) が収まる大きさとし、公開 API 仕様の「最大 10MB」とも一致させる。
pub const DEFAULT_MAX_BODY_BYTES: usize = 10 * 1024 * 1024;

/// リソース制限ガードレールの設定構造体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitsConfig {
    /// 1 リクエストで許容される最大質問数。
    pub max_questions: usize,
    /// State 文字列の最大許容文字数。
    pub max_state_chars: usize,
    /// 1 質問あたりの最大許容文字数 (Instructions + Criteria)。
    pub max_question_chars: usize,
    /// リクエスト全体の最大推定トークン数。
    pub max_estimated_tokens: usize,
    /// DAG リクエストで許容される総ノード数 (推論ノード以外を含む)。
    pub max_dag_nodes: usize,
    /// リクエストボディ全体の最大許容バイト数。
    ///
    /// `create_router` がルーターの `DefaultBodyLimit` として適用する。
    pub max_body_bytes: usize,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_questions: DEFAULT_MAX_QUESTIONS,
            max_state_chars: DEFAULT_MAX_STATE_CHARS,
            max_question_chars: DEFAULT_MAX_QUESTION_CHARS,
            max_estimated_tokens: DEFAULT_MAX_ESTIMATED_TOKENS,
            max_dag_nodes: DEFAULT_MAX_DAG_NODES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

impl LimitsConfig {
    /// 設定値の整合性を検証する。
    ///
    /// すべての上限は 1 以上でなければならない。0 の上限はすべてのリクエストを拒否し、
    /// 運用上は起動直後の設定ミスとしてしか成立しない。
    ///
    /// # エラー
    /// 不正なフィールドと理由を含む文字列を返す。
    pub fn validate(&self) -> Result<(), String> {
        ensure_at_least_one("max_questions", self.max_questions)?;
        ensure_at_least_one("max_state_chars", self.max_state_chars)?;
        ensure_at_least_one("max_question_chars", self.max_question_chars)?;
        ensure_at_least_one("max_estimated_tokens", self.max_estimated_tokens)?;
        ensure_at_least_one("max_dag_nodes", self.max_dag_nodes)?;
        ensure_at_least_one("max_body_bytes", self.max_body_bytes)
    }
}

/// 文字列からトークン数を高速に安全側 (過大評価) で事前見積もりする。
///
/// UTF-8 バイト数および文字種に基づき、ゼロアロケーションで上限トークン数を算出する。
/// 英語 (1 語 1〜2 トークン) および日本語 (1 文字 1〜2 トークン) の双対特性を吸収し、
/// 最悪ケースとして `chars.len()` をベースとした安全側概算を行う。
#[inline]
pub fn estimate_tokens_fast(text: &str) -> usize {
    estimate_tokens_from_len(text.chars().count(), text.len())
}

/// 文字数と UTF-8 バイト数から、`estimate_tokens_fast` と同一規則で上限トークン数を見積もる。
///
/// 本文を持たずに長さだけが分かっている場合(構造化 State のシリアライズ長など)に用いる。
#[inline]
pub fn estimate_tokens_from_len(char_count: usize, byte_len: usize) -> usize {
    // 空文字は 0 トークン
    if byte_len == 0 {
        return 0;
    }
    // 日本語混じりでも 1 文字あたり最大 2 トークン程度に収まる安全側バウンド
    // 最低でも 1 トークン、文字数とバイト数から過大推定 (保守的バジェット)
    char_count.max(byte_len / 3).max(1)
}

/// リクエスト全体の文字数および質問数を検証する。
///
/// # 引数
/// - `req`: Jev 推論リクエスト。
/// - `config`: リソース制限設定。
///
/// # 戻り値
/// 検証成功時は `(推定総文字数, 推定総トークン数)` のタプルを返却し、上限超過時は `ServerError::PayloadTooLarge` を返却する。
pub fn validate_limits(
    req: &SystemOneRequest,
    config: &LimitsConfig,
) -> Result<(usize, usize), ServerError> {
    validate_limits_core(&req.state, req.questions.iter(), config)
}

/// 任意の質問イテレータおよび State の文字数・リソース制限を検証する。
///
/// 通常の `SystemOneRequest` に加え、DAG 内の推論ノード群に対するリソース事前検証にも共用される。
/// 質問数はイテレータの `len()` から求めるため、呼び出し側が別途件数を渡す必要はない。
/// `filter_map` のように長さが確定しないイテレータは、呼び出し側で `Vec` 等に集めてから渡す。
///
/// # 引数
/// - `state`: 入力 State JSON 値。
/// - `questions`: 質問 ID と質問構造体参照のイテレータ。`IndexMap::iter()` の戻り値をそのまま渡せる。
/// - `config`: リソース制限設定。
///
/// # 戻り値
/// 検証成功時は `(推定総文字数, 推定総トークン数)` のタプルを返却し、上限超過時は `ServerError::PayloadTooLarge` を返却する。
pub fn validate_limits_core<'a, K, I>(
    state: &Value,
    questions: I,
    config: &LimitsConfig,
) -> Result<(usize, usize), ServerError>
where
    K: AsRef<str> + 'a,
    I: IntoIterator<Item = (&'a K, &'a Question)>,
    I::IntoIter: ExactSizeIterator,
{
    let questions = questions.into_iter();
    let question_count = questions.len();

    // 1. 質問数上限チェック (L1 Fast-Fail)
    if question_count > config.max_questions {
        return Err(ServerError::PayloadTooLarge(format!(
            "リクエストに含まれる質問数 ({question_count}) が許容上限 ({}) を超過しています。",
            config.max_questions
        )));
    }

    // 2. State の文字数チェック (L1 Fast-Fail)
    // 本文は不要なため、構造化 State も文字列化せずシリアライズ長だけを数える。
    let (state_chars, state_bytes) = state.state_text_len();
    if state_chars > config.max_state_chars {
        return Err(ServerError::PayloadTooLarge(format!(
            "State の文字数 ({state_chars}) が許容上限 ({}) を超過しています。",
            config.max_state_chars
        )));
    }

    // 3. 各質問の文字数および全体のトークン見積もり (L2 チェック)
    let mut total_chars = state_chars;
    let mut total_estimated_tokens = estimate_tokens_from_len(state_chars, state_bytes);

    for (q_key, question) in questions {
        let q_key = q_key.as_ref();
        let mut q_chars = question.instructions.chars().count();
        let mut q_tokens = estimate_tokens_fast(&question.instructions);

        if let Some(ref criteria) = question.criteria {
            if let Some(map) = criteria.as_map() {
                for (k, v) in map {
                    q_chars += k.chars().count() + v.chars().count();
                    q_tokens += estimate_tokens_fast(k) + estimate_tokens_fast(v);
                }
            } else if let Some(list) = criteria.as_list() {
                for item in list {
                    q_chars += item.chars().count();
                    q_tokens += estimate_tokens_fast(item);
                }
            }
        }

        if q_chars > config.max_question_chars {
            return Err(ServerError::PayloadTooLarge(format!(
                "質問 '{q_key}' の文字数 ({q_chars}) が許容上限 ({}) を超過しています。",
                config.max_question_chars
            )));
        }

        total_chars += q_chars;
        total_estimated_tokens += q_tokens.max(1);
    }

    if total_estimated_tokens > config.max_estimated_tokens {
        return Err(ServerError::PayloadTooLarge(format!(
            "リクエスト全体の推定トークン数 ({total_estimated_tokens}) が許容上限 ({}) を超過しています。",
            config.max_estimated_tokens
        )));
    }

    Ok((total_chars, total_estimated_tokens))
}

/// DAG の総ノード数が上限以内であることを検証する。
///
/// DAG の静的検証 (`compile_dag`) は、ノード数 `n` に対して `n^2` のメモリ確保と
/// ノード数に比例する深さの再帰を伴う。検証の前にノード数を制限し、
/// 大量ノードの DAG によるメモリ枯渇やスタックオーバーフローを未然に遮断する。
///
/// # 引数
/// - `node_count`: DAG の総ノード数 (推論ノード以外を含む)。
/// - `config`: リソース制限設定。
///
/// # 戻り値
/// 上限以内なら `Ok(())`、超過時は `ServerError::PayloadTooLarge` を返却する。
pub fn validate_dag_node_count(
    node_count: usize,
    config: &LimitsConfig,
) -> Result<(), ServerError> {
    if node_count > config.max_dag_nodes {
        return Err(ServerError::PayloadTooLarge(format!(
            "DAG の総ノード数 ({node_count}) が許容上限 ({}) を超過しています。",
            config.max_dag_nodes
        )));
    }
    Ok(())
}

/// State-Offloading 時に、キャッシュ済み State のトークン数を加えた総トークン数を検証する。
///
/// 空 State のリクエストでは `validate_limits` が State 分を 0 として数えるため、
/// キャッシュ済み長文 State のトークン数が `max_estimated_tokens` に反映されない。
/// 本関数は質問側の見積もりにキャッシュ済み State の実トークン数を加算し、
/// State を本文で送る場合と同一の総量上限を適用する。
///
/// # 引数
/// - `question_tokens`: `validate_limits` が算出した質問側の推定トークン数。
/// - `state_tokens`: キャッシュ済み State の実トークン数 (`CachedStateFeatures::seq_len`)。
/// - `config`: リソース制限設定。
///
/// # 戻り値
/// 検証成功時は加算後の推定総トークン数を返却し、上限超過時は `ServerError::PayloadTooLarge` を返却する。
pub fn validate_offloaded_state_tokens(
    question_tokens: usize,
    state_tokens: usize,
    config: &LimitsConfig,
) -> Result<usize, ServerError> {
    let total_estimated_tokens = question_tokens.saturating_add(state_tokens);
    if total_estimated_tokens > config.max_estimated_tokens {
        return Err(ServerError::PayloadTooLarge(format!(
            "キャッシュ済み State ({state_tokens} トークン) を含むリクエスト全体の推定トークン数 ({total_estimated_tokens}) が許容上限 ({}) を超過しています。",
            config.max_estimated_tokens
        )));
    }
    Ok(total_estimated_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use sokuto_core::schema::Question;

    #[test]
    fn test_validate_limits_normal() {
        let mut questions = IndexMap::new();
        questions.insert(
            "q1".to_string(),
            Question::new_choice("test".to_string(), IndexMap::new()),
        );
        let req = SystemOneRequest::new(Value::String("hello world".to_string()), questions);
        let config = LimitsConfig::default();

        let res = validate_limits(&req, &config);
        assert!(res.is_ok());
    }

    #[test]
    fn test_validate_limits_exceed_questions() {
        let mut questions = IndexMap::new();
        for i in 0..10 {
            questions.insert(
                format!("q{i}"),
                Question::new_choice("test".to_string(), IndexMap::new()),
            );
        }
        let req = SystemOneRequest::new(Value::String("hello".to_string()), questions);
        let config = LimitsConfig {
            max_questions: 5,
            ..Default::default()
        };

        let res = validate_limits(&req, &config);
        assert!(matches!(res, Err(ServerError::PayloadTooLarge(_))));
    }

    #[test]
    fn test_validate_limits_exceed_state_chars() {
        let req = SystemOneRequest::new(
            Value::String("A".repeat(100)),
            IndexMap::from([(
                "q1".to_string(),
                Question::new_choice("test".to_string(), IndexMap::new()),
            )]),
        );
        let config = LimitsConfig {
            max_state_chars: 50,
            ..Default::default()
        };

        let res = validate_limits(&req, &config);
        assert!(matches!(res, Err(ServerError::PayloadTooLarge(_))));
    }

    #[test]
    fn test_validate_dag_node_count_boundary() {
        let config = LimitsConfig {
            max_dag_nodes: 3,
            ..Default::default()
        };

        assert!(validate_dag_node_count(3, &config).is_ok());
        assert!(matches!(
            validate_dag_node_count(4, &config),
            Err(ServerError::PayloadTooLarge(_))
        ));
    }

    #[test]
    fn test_validate_offloaded_state_tokens_adds_state_tokens() {
        let config = LimitsConfig {
            max_estimated_tokens: 1_000,
            ..Default::default()
        };

        // 質問側のみでは上限内でも、キャッシュ済み State を加算すると超過するケース。
        assert!(matches!(
            validate_offloaded_state_tokens(600, 500, &config),
            Err(ServerError::PayloadTooLarge(_))
        ));
        // 合計が上限ちょうどの場合は許容する。
        assert_eq!(
            validate_offloaded_state_tokens(600, 400, &config).unwrap(),
            1_000
        );
    }
}
