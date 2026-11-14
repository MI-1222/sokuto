//! # 共通推論サービスモジュール
//!
//! 単一リクエストおよび一括バッチリクエスト双方から利用される
//! コア推論ディスパッチ、粗密 2 段階ルーティング、キャッシュ制御、
//! ガードレール適用、およびメトリクス収集を集約する。

use std::sync::Arc;
use std::time::Instant;

use axum::http::{HeaderMap, HeaderValue};
use indexmap::IndexMap;
use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::gating::{GatingConfig, SystemRoutingSummary, evaluate_response_routing};
use sokuto_core::schema::{Answer, Question, QuestionType, SystemOneRequest, Usage};
use sokuto_runtime::engine::{
    BatchInferenceOptions, CachedStateFeatures, DualSessionEngine, StateCacheManager, StateHash,
};
use sokuto_runtime::hierarchical::mapping::HierarchicalMapping;
use sokuto_runtime::hierarchical::{
    CoarseToFineRouter, HierarchicalPredictor, HierarchicalRouterConfig,
};
use sokuto_runtime::tokenizer::JevTokenizer;

use crate::error::ServerError;
use crate::metrics::{
    record_confidence, record_gating_route, record_hierarchical_early_exit,
    record_hierarchical_soft_beam, record_inference_metrics, record_question_type,
};
use crate::state::AppState;
use crate::state_text::StateValueExt;

/// State キャッシュの利用状況。
///
/// レスポンスヘッダー (`X-Cache-Status` 等) では `HIT` / `MISS` / `BYPASS` として表現される。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheStatus {
    /// キャッシュ済み State 特徴量を再利用した。
    Hit,
    /// キャッシュに存在せず、State をエンコードして新規登録した。
    Miss,
    /// デュアルエンジン構成でない、またはキーなしのためキャッシュを経由しなかった。
    Bypass,
}

impl CacheStatus {
    /// レスポンスヘッダー値と一致する静的文字列を返す。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "HIT",
            Self::Miss => "MISS",
            Self::Bypass => "BYPASS",
        }
    }
}

impl From<CacheStatus> for HeaderValue {
    fn from(status: CacheStatus) -> Self {
        HeaderValue::from_static(status.as_str())
    }
}

/// コア推論パイプラインの実行結果サマリー。
#[derive(Debug, Clone)]
pub struct InferenceOutput {
    /// 各質問に対応する判定結果マップ。
    pub answers: IndexMap<String, Answer>,
    /// トークン消費統計。
    pub usage: Usage,
    /// 確信度ゲーティングサマリー (有効時のみ)。
    pub routing_summary: Option<SystemRoutingSummary>,
    /// State キャッシュの利用状況。
    pub cache_status: CacheStatus,
    /// キャッシュがヒットしたかどうかのフラグ。
    pub cache_hit: bool,
    /// 対象 State のキャッシュキー (任意)。
    pub state_key: Option<StateHash>,
}

impl InferenceOutput {
    /// 共通レスポンスヘッダー群 (キャッシュ状態および State ハッシュ) を生成する。
    pub fn to_headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(key) = self.state_key
            && let Ok(hv) = HeaderValue::from_str(&key.to_string())
        {
            headers.insert("X-State-Hash", hv);
        }
        let cache_status_val = HeaderValue::from(self.cache_status);
        headers.insert("X-Cache-Status", cache_status_val.clone());
        headers.insert("X-State-Cache", cache_status_val.clone());
        headers.insert("X-Cache", cache_status_val);
        headers
    }
}

/// 解決済みの State 入力およびキャッシュ情報。
///
/// 推論バックエンドの構成と State キャッシュキーの有無を型で対応づける。
/// デュアルエンジン構成のバリアントは、必要なエンジンとキャッシュマネージャーを自身で保持するため、
/// 推論タスク側でバックエンド構成を再判定する必要がなく、不整合な組み合わせは構築できない。
#[derive(Clone)]
enum ResolvedStateInput {
    /// 単一モデル構成で State 本文がインラインで渡された場合 (キャッシュは経由しない)。
    SingleInline { text: String },
    /// デュアルエンジン構成で State 本文がインラインで渡された場合。
    DualInline {
        text: String,
        key: StateHash,
        dual_engine: Arc<DualSessionEngine>,
        cache_manager: Arc<StateCacheManager>,
    },
    /// State 本文が省略され、キャッシュ済み特徴量が確保された場合 (State-Offloading)。
    DualOffloaded {
        key: StateHash,
        cached: Arc<CachedStateFeatures>,
        dual_engine: Arc<DualSessionEngine>,
    },
}

impl ResolvedStateInput {
    /// 対象 State のハッシュキーを取得する。単一モデル構成では `None`。
    fn state_key(&self) -> Option<StateHash> {
        match self {
            Self::SingleInline { .. } => None,
            Self::DualInline { key, .. } | Self::DualOffloaded { key, .. } => Some(*key),
        }
    }
}

/// State キャッシュキーの算出元となる文字列を返す。
///
/// 前処理で末尾に付加される基準時刻メタデータ (`[Reference Time: ...]`) は
/// 秒単位で変動するため、キーに含めると同一本文の再送でもキャッシュがヒットしない。
/// `body_len` が有効な文字境界を指す場合は先頭 `body_len` バイト (メタデータ除外済みの本文) を、
/// `None` または不正な位置の場合は `state_text` 全体を返す。
///
/// # 引数
/// - `state_text`: 前処理後の State 全文。
/// - `body_len`: `PreprocessReport::state_body_len` の値。
fn cache_key_source(state_text: &str, body_len: Option<usize>) -> &str {
    body_len
        .and_then(|len| state_text.get(..len))
        .unwrap_or(state_text)
}

/// 共通推論ディスパッチおよび実行制御サービス。
#[derive(Clone)]
pub struct InferenceService {
    state: Arc<AppState>,
}

impl InferenceService {
    /// 新規推論サービスを生成する。
    pub fn new(state: Arc<AppState>) -> Self {
        Self { state }
    }

    /// 推論リクエストを実行し、結果およびキャッシュ・ゲーティングメタデータを返却する。
    ///
    /// # 処理フロー
    /// 1. ガードレールパイプラインによる前処理 (無毒化、特殊トークン除去等)。
    /// 2. 質問プリミティブ種別ごとのメトリクス集計。
    /// 3. State テキスト展開とキャッシュキー (ハッシュ) の検証および解決。
    /// 4. `tokio::task::spawn_blocking` による非同期ワーカースレッド分離。
    /// 5. デュアルエンジン中間特徴量キャッシュまたは通常粗密エンジンの透過的ディスパッチ。
    /// 6. 後処理ガードレール (二峰性分布補正、キー復元等) の適用。
    /// 7. 確信度ゲーティング判定と集約サマリーの算出。
    /// 8. 推論遅延、確信度分布、ゲーティングルーティングメトリクスの一括記録。
    pub async fn execute(
        &self,
        mut req: SystemOneRequest,
        client_hash_str: Option<String>,
    ) -> Result<InferenceOutput, ServerError> {
        let original_questions = req.questions.clone();

        // 1. ガードレール適用前に空 State オフロード判定を実施
        let is_raw_state_empty = req.state.is_state_blank();

        let mut offload_report = None;
        let state_body_len = if is_raw_state_empty {
            // 空 State 時はメタデータ追記をバイパスし、質問側のガードレール検証のみ実行
            offload_report = Some(
                self.state
                    .guardrail_pipeline
                    .process_questions_only(&mut req, None)?,
            );
            None
        } else {
            self.state
                .guardrail_pipeline
                .process(&mut req, None)?
                .state_body_len
        };

        let question_count = req.questions.len();

        // 2. 質問タイプ別メトリクスの記録
        for question in req.questions.values() {
            match question.question_type {
                QuestionType::Choice => record_question_type("choice"),
                QuestionType::Score => record_question_type("score"),
                QuestionType::Noul => record_question_type("noul"),
            }
        }

        // 3. State 本文の展開とキャッシュ検証
        // 以降 `req.state` は参照されないため、文字列バッファを複製せず移動する。
        let state_text = req.state.into_state_text();

        let is_state_empty = state_text.trim().is_empty();

        let resolved_state = if is_state_empty {
            // State-Offloading 経路: デュアルエンジン構成(キャッシュマネージャー込み)が必須
            let (dual_engine, cm) = self.state.backend.dual().ok_or_else(|| {
                ServerError::StateCacheMiss(
                    "デュアルセッションエンジンおよび State キャッシュが無効化されているため、State オフロード推論を実行できません。State 本文を含めて再送してください。".to_string(),
                )
            })?;

            if let Some(ref h_str) = client_hash_str {
                let key = h_str.parse::<StateHash>().map_err(|e| {
                    ServerError::BadRequest(format!("無効な State ハッシュです: {e}。"))
                })?;
                let cached = cm.get(key).ok_or_else(|| {
                    ServerError::StateCacheMiss(
                        "指定された State ハッシュのキャッシュが見つかりません。State 本文を含めて再送してください。".to_string(),
                    )
                })?;
                // 空 State では質問側のみが検証済みのため、キャッシュ済み State 分のトークン数を加算して再検証する。
                if let Some(ref report) = offload_report {
                    self.state
                        .guardrail_pipeline
                        .validate_offloaded_state(report, cached.seq_len())?;
                }
                ResolvedStateInput::DualOffloaded {
                    key,
                    cached,
                    dual_engine: Arc::clone(dual_engine),
                }
            } else {
                return Err(ServerError::BadRequest(
                    "State 本文が空で、有効な State ハッシュも指定されていません。".to_string(),
                ));
            }
        } else {
            match self.state.backend.dual() {
                Some((dual_engine, cache_manager)) => ResolvedStateInput::DualInline {
                    key: StateCacheManager::compute_key(cache_key_source(
                        &state_text,
                        state_body_len,
                    )),
                    text: state_text,
                    dual_engine: Arc::clone(dual_engine),
                    cache_manager: Arc::clone(cache_manager),
                },
                None => ResolvedStateInput::SingleInline { text: state_text },
            }
        };

        let state_key = resolved_state.state_key();

        let backend = self.state.backend.clone();
        let tokenizer = Arc::clone(&self.state.tokenizer);
        let calib_config = Arc::clone(&self.state.calib_config);
        let coarse_config = self.state.coarse_config.clone();
        let guardrail_pipeline = self.state.guardrail_pipeline.clone();
        let chunk_size = self.state.chunk_size;
        let questions = req.questions;
        let gating_config = match req.gating.as_ref() {
            Some(patch) => self.state.gating_config.apply_patch(patch)?,
            None => self.state.gating_config.clone(),
        };
        let auto_hierarchical = req
            .auto_hierarchical
            .unwrap_or(self.state.auto_hierarchical);
        let hierarchical_mapping = self.state.hierarchical_mapping.clone();
        let hierarchical_config = self.state.hierarchical_config.clone();

        let inference_start = Instant::now();

        // 4. ブロッキング推論タスクの隔離実行
        let (answers, prompt_tokens, routing_summary, route_records, cache_hit, cache_status) =
            tokio::task::spawn_blocking(move || {
                let engine = backend.engine();
                // 透過的粗密ルーティング対象質問が 1 つでもある場合のみマッピングを有効化する。
                let active_mapping = hierarchical_mapping.as_deref().filter(|mapping| {
                    questions
                        .values()
                        .any(|q| is_hierarchical_question(q, mapping, auto_hierarchical))
                });

                let (mut answers, cache_hit, status, state_tokens) = match resolved_state {
                    ResolvedStateInput::DualOffloaded {
                        cached,
                        dual_engine,
                        ..
                    } => {
                        let ans = execute_dual_engine(
                            &dual_engine,
                            &cached,
                            None,
                            &tokenizer,
                            &questions,
                            &calib_config,
                            &gating_config,
                            chunk_size,
                            active_mapping,
                            hierarchical_config,
                            auto_hierarchical,
                        )?;
                        (ans, true, CacheStatus::Hit, cached.seq_len())
                    }
                    ResolvedStateInput::DualInline {
                        text,
                        key,
                        dual_engine,
                        cache_manager,
                    } => {
                        let (cached_state, hit, status) =
                            if let Some(cached) = cache_manager.get(key) {
                                (cached, true, CacheStatus::Hit)
                            } else {
                                let state_ids = tokenizer.encode_state(&text)?;
                                let (s_ids, s_mask) = tokenizer.encode_state_tensor_from_ids(
                                    &state_ids,
                                    tokenizer.max_sequence_length(),
                                )?;
                                let cached = dual_engine.encode_and_cache_state_with_key(
                                    key,
                                    &text,
                                    &s_ids,
                                    &s_mask,
                                    [1, s_ids.len()],
                                )?;
                                (cached, false, CacheStatus::Miss)
                            };
                        let state_tokens = cached_state.seq_len();

                        let ans = execute_dual_engine(
                            &dual_engine,
                            &cached_state,
                            Some(&text),
                            &tokenizer,
                            &questions,
                            &calib_config,
                            &gating_config,
                            chunk_size,
                            active_mapping,
                            hierarchical_config,
                            auto_hierarchical,
                        )?;
                        (ans, hit, status, state_tokens)
                    }
                    ResolvedStateInput::SingleInline { text } => {
                        if let Some(mapping) = active_mapping {
                            let state_ids = tokenizer.encode_state(&text)?;
                            let state_tokens = tokenizer.state_sequence_len(state_ids.len());
                            let router = CoarseToFineRouter::new_with_pretokenized_state(
                                engine,
                                &tokenizer,
                                &state_ids,
                                mapping,
                                &calib_config,
                                hierarchical_config,
                            )?;

                            let combined_answers = route_with_fallback(
                                &router,
                                &text,
                                &questions,
                                mapping,
                                &gating_config,
                                auto_hierarchical,
                                |fallback_questions| {
                                    Ok(engine.evaluate_batch_questions_with_options(
                                        &tokenizer,
                                        &text,
                                        fallback_questions,
                                        &calib_config,
                                        BatchInferenceOptions::default()
                                            .with_coarse_to_fine(&coarse_config)
                                            .with_chunk_size(chunk_size)
                                            .with_gating(Some(&gating_config))
                                            .with_pretokenized_state(&state_ids),
                                    )?)
                                },
                            )?;

                            (combined_answers, false, CacheStatus::Bypass, state_tokens)
                        } else {
                            let state_ids = tokenizer.encode_state(&text)?;
                            let state_tokens = tokenizer.state_sequence_len(state_ids.len());
                            let ans = engine.evaluate_batch_questions_with_options(
                                &tokenizer,
                                &text,
                                &questions,
                                &calib_config,
                                BatchInferenceOptions::default()
                                    .with_coarse_to_fine(&coarse_config)
                                    .with_chunk_size(chunk_size)
                                    .with_gating(Some(&gating_config))
                                    .with_pretokenized_state(&state_ids),
                            )?;
                            (ans, false, CacheStatus::Bypass, state_tokens)
                        }
                    }
                };

                // 6. 後処理ガードレール
                guardrail_pipeline.post_process(&mut answers, &original_questions);

                // 7. 確信度ゲーティングサマリーおよびルーティングレコードの収集
                let (routing_summary, route_records) = if gating_config.enabled {
                    let mut records = Vec::with_capacity(answers.len());
                    for (qid, answer) in answers.iter() {
                        let q_def = questions.get(qid);
                        let q_type_str = q_def
                            .map(|q| match q.question_type {
                                QuestionType::Choice => "choice",
                                QuestionType::Score => "score",
                                QuestionType::Noul => "noul",
                            })
                            .unwrap_or("unknown");

                        if let Some(ref meta) = answer.gating {
                            records.push((
                                meta.route.as_str(),
                                q_type_str,
                                qid.clone(),
                                meta.route,
                                meta.confidence,
                                meta.reason.clone(),
                            ));
                        }
                    }
                    let summary = evaluate_response_routing(&answers);
                    (Some(summary), records)
                } else {
                    (None, Vec::new())
                };

                // プロンプト総トークン数の集計 (State は各経路で確定済みの実長を 1 回のみ計上)。
                let mut total_prompt_tokens = state_tokens;
                for question in questions.values() {
                    total_prompt_tokens += tokenizer.count_question_tokens(question)?;
                }

                Ok::<_, ServerError>((
                    answers,
                    total_prompt_tokens,
                    routing_summary,
                    route_records,
                    cache_hit,
                    status,
                ))
            })
            .await
            .map_err(|join_err| {
                ServerError::Internal(format!(
                    "ブロッキング推論タスクが異常終了しました: {join_err}。"
                ))
            })??;

        let inference_duration = inference_start.elapsed().as_secs_f64();

        // 8. メトリクスの一括記録
        record_inference_metrics(inference_duration, question_count);

        for answer in answers.values() {
            record_confidence(answer.effective_confidence());
        }

        for (route_str, q_type_str, qid, route, confidence, reason) in route_records {
            record_gating_route(route_str, q_type_str);
            tracing::info!(
                question_id = %qid,
                route = %route,
                confidence = confidence,
                reason = %reason,
                "確信度ゲーティング判定を適用しました。"
            );
        }

        let usage = Usage::new(prompt_tokens);

        Ok(InferenceOutput {
            answers,
            usage,
            routing_summary,
            cache_status,
            cache_hit,
            state_key,
        })
    }
}

/// 質問が透過的粗密ルーティングの対象かどうかを判定する。
///
/// 次の条件をすべて満たす `Choice` 質問のみが対象となる。
/// - 候補数が閾値を超える (`auto_hierarchical` 有効時は 8 超、無効時は 16 超)。
/// - 全候補キーが `mapping` の細分類体系に含まれる。未登録キーが 1 つでもあれば、
///   粗密ルーティングで候補がサイレントに脱落することを避けるため通常推論へ回す。
fn is_hierarchical_question(
    question: &Question,
    mapping: &HierarchicalMapping,
    auto_hierarchical: bool,
) -> bool {
    question.question_type == QuestionType::Choice
        && question
            .criteria
            .as_ref()
            .and_then(|c| c.as_map())
            .is_some_and(|m| {
                let k = m.len();
                (if auto_hierarchical { k > 8 } else { k > 16 })
                    && m.keys().all(|key| mapping.fine_to_coarse.contains_key(key))
            })
}

/// 粗密ルーティングによる評価結果と、通常推論へ回す質問の組。
struct HierarchicalSplit {
    /// 粗密ルーティングで評価済みの回答。
    routed_answers: IndexMap<String, Answer>,
    /// 粗密ルーティング対象外で、通常推論が必要な質問。
    fallback_questions: IndexMap<String, Question>,
}

/// 粗密ルーティング対象の質問をルーターで評価し、対象外の質問を分離して返す。
///
/// 推論バックエンド (単一・デュアル等) は `P` で抽象化され、本関数は共通のループを担う。
/// 早期離脱およびソフトビーム発動時はメトリクスを記録する。
///
/// # 引数
/// - `router`: 構築済みの粗密ルーター。
/// - `state`: ルーターへ渡す State 本文。
/// - `questions`: 評価対象の全質問。
/// - `mapping`: 対象判定に用いる階層マッピング。
/// - `gating_config`: 確信度ゲーティング設定。
/// - `auto_hierarchical`: 候補数閾値の緩和 (8 超) を有効にするか。
///
/// # 戻り値
/// 評価済み回答と通常推論が必要な質問を保持する [`HierarchicalSplit`]。
fn route_hierarchical_questions<P: HierarchicalPredictor>(
    router: &CoarseToFineRouter<'_, P>,
    state: &str,
    questions: &IndexMap<String, Question>,
    mapping: &HierarchicalMapping,
    gating_config: &GatingConfig,
    auto_hierarchical: bool,
) -> Result<HierarchicalSplit, ServerError> {
    let mut routed_answers = IndexMap::with_capacity(questions.len());
    let mut fallback_questions = IndexMap::new();

    for (qid, question) in questions {
        if !is_hierarchical_question(question, mapping, auto_hierarchical) {
            fallback_questions.insert(qid.clone(), question.clone());
            continue;
        }
        let res = router.route_with_allowed_candidates_and_id(
            state,
            Some(qid.as_str()),
            &question.instructions,
            question.criteria.as_ref().and_then(|c| c.as_map()),
            Some(gating_config),
        )?;
        if res.trace().soft_beam_triggered {
            record_hierarchical_soft_beam();
        }
        if res.trace().early_exit_triggered {
            record_hierarchical_early_exit();
        }
        routed_answers.insert(qid.clone(), res.into_answer());
    }

    Ok(HierarchicalSplit {
        routed_answers,
        fallback_questions,
    })
}

/// 粗密ルーティングと、対象外質問の通常バッチ推論を合成し、入力順の回答を返す。
///
/// 粗密ルーティング対象の質問を [`route_hierarchical_questions`] で評価し、
/// 対象外の質問が残る場合のみ `run_fallback` で通常推論を実行する。
/// 両者の結果は `questions` の挿入順へ並べ直して返す。
/// 通常推論の実体 (単一・デュアルエンジン) は `run_fallback` として呼び出し側が注入する。
///
/// # 引数
/// - `router`: 構築済みの粗密ルーター。
/// - `state`: ルーターへ渡す State 本文。
/// - `questions`: 評価対象の全質問。
/// - `mapping`: 対象判定に用いる階層マッピング。
/// - `gating_config`: 確信度ゲーティング設定。
/// - `auto_hierarchical`: 候補数閾値の緩和 (8 超) を有効にするか。
/// - `run_fallback`: 粗密ルーティング対象外の質問群を通常推論するクロージャ。対象外が空の場合は呼ばれない。
///
/// # 戻り値
/// `questions` と同一順序の回答マップ。
fn route_with_fallback<P, F>(
    router: &CoarseToFineRouter<'_, P>,
    state: &str,
    questions: &IndexMap<String, Question>,
    mapping: &HierarchicalMapping,
    gating_config: &GatingConfig,
    auto_hierarchical: bool,
    run_fallback: F,
) -> Result<IndexMap<String, Answer>, ServerError>
where
    P: HierarchicalPredictor,
    F: FnOnce(&IndexMap<String, Question>) -> Result<IndexMap<String, Answer>, ServerError>,
{
    let HierarchicalSplit {
        routed_answers: mut combined_answers,
        fallback_questions,
    } = route_hierarchical_questions(
        router,
        state,
        questions,
        mapping,
        gating_config,
        auto_hierarchical,
    )?;

    if !fallback_questions.is_empty() {
        combined_answers.extend(run_fallback(&fallback_questions)?);
    }

    Ok(restore_question_order(questions, combined_answers))
}

/// 回答マップを `questions` のキー順へ並べ直す。
///
/// `questions` に存在しないキーの回答が混入していた場合は、末尾へ元の相対順で残す。
fn restore_question_order(
    questions: &IndexMap<String, Question>,
    mut answers: IndexMap<String, Answer>,
) -> IndexMap<String, Answer> {
    let mut ordered = IndexMap::with_capacity(answers.len());
    for qid in questions.keys() {
        if let Some(answer) = answers.swap_remove(qid) {
            ordered.insert(qid.clone(), answer);
        }
    }
    ordered.extend(answers);
    ordered
}

/// デュアルセッションエンジンを用いた質問バッチ推論を実行する。
///
/// `hierarchical_mapping` が `Some` の場合のみ粗密ルーティングを適用し、
/// 対象外の質問は通常のキャッシュ付きバッチ推論へフォールバックする。
#[allow(clippy::too_many_arguments)]
fn execute_dual_engine(
    de: &DualSessionEngine,
    cached_state: &CachedStateFeatures,
    state_text_opt: Option<&str>,
    tokenizer: &JevTokenizer,
    questions: &IndexMap<String, Question>,
    calib_config: &CalibrationConfig,
    gating_config: &GatingConfig,
    chunk_size: usize,
    hierarchical_mapping: Option<&HierarchicalMapping>,
    hierarchical_config: HierarchicalRouterConfig,
    auto_hierarchical: bool,
) -> Result<IndexMap<String, Answer>, ServerError> {
    let Some(mapping) = hierarchical_mapping else {
        return Ok(de.evaluate_batch_questions_with_cache(
            tokenizer,
            cached_state,
            state_text_opt,
            questions,
            calib_config,
            Some(gating_config),
            chunk_size,
        )?);
    };

    let router = CoarseToFineRouter::new_dual(
        de,
        cached_state,
        tokenizer,
        mapping,
        calib_config,
        hierarchical_config,
    )?;
    let effective_state = state_text_opt
        .or(cached_state.state_text.as_deref())
        .unwrap_or("");

    route_with_fallback(
        &router,
        effective_state,
        questions,
        mapping,
        gating_config,
        auto_hierarchical,
        |fallback_questions| {
            Ok(de.evaluate_batch_questions_with_cache(
                tokenizer,
                cached_state,
                state_text_opt,
                fallback_questions,
                calib_config,
                Some(gating_config),
                chunk_size,
            )?)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sokuto_core::schema::Criteria;

    /// `CacheStatus` が 3 種類のキャッシュヘッダーへ同一の文字列で出力されることの検証。
    #[test]
    fn test_cache_status_headers_use_uppercase_labels() {
        for (status, label) in [
            (CacheStatus::Hit, "HIT"),
            (CacheStatus::Miss, "MISS"),
            (CacheStatus::Bypass, "BYPASS"),
        ] {
            let output = InferenceOutput {
                answers: IndexMap::new(),
                usage: Usage::new(0),
                routing_summary: None,
                cache_status: status,
                cache_hit: status == CacheStatus::Hit,
                state_key: None,
            };
            let headers = output.to_headers();
            for name in ["X-Cache-Status", "X-State-Cache", "X-Cache"] {
                assert_eq!(headers.get(name).unwrap(), label);
            }
        }
    }

    /// `n` 個の細分類 (`fine_0`...) を 1 つの大分類へ持つマッピングを生成する。
    fn build_mapping(n: usize) -> HierarchicalMapping {
        let fine_items = (0..n)
            .map(|i| (format!("fine_{i}"), format!("細分類 {i}")))
            .collect::<Vec<_>>();
        let mut builder = HierarchicalMapping::builder("test");
        builder.add_category("coarse", "大分類", fine_items);
        builder.build().expect("マッピングの構築に成功。")
    }

    /// 指定キー群を候補に持つ質問を生成する。
    fn build_question(question_type: QuestionType, keys: &[String]) -> Question {
        Question {
            question_type,
            instructions: "判定せよ。".to_string(),
            criteria: Some(Criteria::Map(
                keys.iter()
                    .map(|k| (k.clone(), "説明".to_string()))
                    .collect(),
            )),
        }
    }

    #[test]
    fn test_is_hierarchical_question_thresholds() {
        let mapping = build_mapping(20);
        let keys = |n: usize| (0..n).map(|i| format!("fine_{i}")).collect::<Vec<_>>();

        // 自動有効時は 8 超、無効時は 16 超が対象となること
        let q9 = build_question(QuestionType::Choice, &keys(9));
        assert!(is_hierarchical_question(&q9, &mapping, true));
        assert!(!is_hierarchical_question(&q9, &mapping, false));
        let q17 = build_question(QuestionType::Choice, &keys(17));
        assert!(is_hierarchical_question(&q17, &mapping, false));
        let q8 = build_question(QuestionType::Choice, &keys(8));
        assert!(!is_hierarchical_question(&q8, &mapping, true));
    }

    #[test]
    fn test_is_hierarchical_question_rejects_unknown_key_and_non_choice() {
        let mapping = build_mapping(20);
        let mut keys = (0..10).map(|i| format!("fine_{i}")).collect::<Vec<_>>();

        // 非 Choice は対象外であること
        let score = build_question(QuestionType::Score, &keys);
        assert!(!is_hierarchical_question(&score, &mapping, true));

        // 未登録キーを含む場合は通常推論へフォールバックすること
        keys.push("unknown".to_string());
        let unknown = build_question(QuestionType::Choice, &keys);
        assert!(!is_hierarchical_question(&unknown, &mapping, true));
    }

    /// 真実確率 `probability` を持つ Noul 型の回答を生成する。
    fn build_noul_answer(probability: f64) -> Answer {
        Answer {
            payload: sokuto_core::schema::AnswerPayload::Noul { probability },
            gating: None,
        }
    }

    #[test]
    fn test_restore_question_order_follows_question_keys() {
        let keys = ["q1", "q2", "q3", "q4"].map(String::from);
        let questions: IndexMap<String, Question> = keys
            .iter()
            .map(|k| (k.clone(), build_question(QuestionType::Noul, &[])))
            .collect();

        // 粗密ルーティング済み (q3, q1) の後に通常推論 (q4, q2) が連結された状態を再現する。
        let mut shuffled = IndexMap::new();
        for (qid, p) in [("q3", 0.3), ("q1", 0.1), ("q4", 0.4), ("q2", 0.2)] {
            shuffled.insert(qid.to_string(), build_noul_answer(p));
        }

        let ordered = restore_question_order(&questions, shuffled);

        assert_eq!(ordered.keys().cloned().collect::<Vec<_>>(), keys);
        assert_eq!(ordered["q2"].payload.as_noul(), Some(0.2));
        assert_eq!(ordered["q3"].payload.as_noul(), Some(0.3));
    }

    #[test]
    fn test_restore_question_order_keeps_unknown_keys_at_tail() {
        let questions: IndexMap<String, Question> =
            std::iter::once(("q1".to_string(), build_question(QuestionType::Noul, &[]))).collect();
        let mut answers = IndexMap::new();
        answers.insert("extra".to_string(), build_noul_answer(0.9));
        answers.insert("q1".to_string(), build_noul_answer(0.1));

        let ordered = restore_question_order(&questions, answers);

        assert_eq!(
            ordered.keys().map(String::as_str).collect::<Vec<_>>(),
            ["q1", "extra"]
        );
    }

    #[test]
    fn test_cache_key_source_excludes_metadata() {
        let body = "在庫が不足している。";
        let state_a = format!("{body}\n[Reference Time: 2026-09-22T10:00:00Z]");
        let state_b = format!("{body}\n[Reference Time: 2026-09-22T10:00:01Z]");

        // 本文長を指定した場合、メタデータ差異に関わらず同一キーとなること
        let key_a = StateCacheManager::compute_key(cache_key_source(&state_a, Some(body.len())));
        let key_b = StateCacheManager::compute_key(cache_key_source(&state_b, Some(body.len())));
        assert_eq!(key_a, key_b);
        assert_eq!(key_a, StateCacheManager::compute_key(body));

        // 本文長が未指定の場合は全文が対象となること
        assert_eq!(cache_key_source(&state_a, None), state_a);

        // 文字境界を跨ぐ不正な本文長は全文へフォールバックすること
        assert_eq!(cache_key_source(body, Some(1)), body);
        assert_eq!(cache_key_source(body, Some(body.len() + 1)), body);
    }

    #[test]
    fn test_single_inline_state_has_no_cache_key() {
        // デュアルエンジン構成のバリアントは実モデルのセッションを要するため、
        // ここでは単一モデル構成がキャッシュキーを持たないことのみ検証する。
        let single_inline = ResolvedStateInput::SingleInline {
            text: "テスト状態".to_string(),
        };
        assert_eq!(single_inline.state_key(), None);
    }
}
