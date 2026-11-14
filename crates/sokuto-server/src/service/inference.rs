//! # 共通推論サービスモジュール
//!
//! 単一リクエストおよび一括バッチリクエスト双方から利用される
//! コア推論ディスパッチ、粗密 2 段階ルーティング、キャッシュ制御、
//! ガードレール適用、およびメトリクス収集を集約する。

use std::sync::Arc;
use std::time::Instant;

use axum::http::{HeaderMap, HeaderValue};
use indexmap::IndexMap;
use serde_json::Value;
use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::gating::{GatingConfig, SystemRoutingSummary, evaluate_response_routing};
use sokuto_core::schema::{Answer, Question, QuestionType, SystemOneRequest, Usage};
use sokuto_runtime::engine::{
    CachedStateFeatures, DualSessionEngine, StateCacheManager, StateHash,
};
use sokuto_runtime::hierarchical::mapping::HierarchicalMapping;
use sokuto_runtime::hierarchical::{CoarseToFineRouter, HierarchicalRouterConfig};
use sokuto_runtime::tokenizer::JevTokenizer;

use crate::error::ServerError;
use crate::metrics::{
    record_confidence, record_gating_route, record_hierarchical_early_exit,
    record_hierarchical_soft_beam, record_inference_metrics, record_question_type,
};
use crate::state::AppState;

/// コア推論パイプラインの実行結果サマリー。
#[derive(Debug, Clone)]
pub struct InferenceOutput {
    /// 各質問に対応する判定結果マップ。
    pub answers: IndexMap<String, Answer>,
    /// トークン消費統計。
    pub usage: Usage,
    /// 確信度ゲーティングサマリー (有効時のみ)。
    pub routing_summary: Option<SystemRoutingSummary>,
    /// State キャッシュステータス文字列 ("HIT", "MISS", "BYPASS")。
    pub cache_status: &'static str,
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
        let cache_status_val = HeaderValue::from_static(self.cache_status);
        headers.insert("X-Cache-Status", cache_status_val.clone());
        headers.insert("X-State-Cache", cache_status_val.clone());
        headers.insert("X-Cache", cache_status_val);
        headers
    }
}

/// 解決済みの State 入力およびキャッシュ情報。
#[derive(Debug, Clone)]
enum ResolvedStateInput {
    /// State 本文がインラインで渡された場合。
    Inline {
        text: String,
        key: Option<StateHash>,
    },
    /// State 本文が省略され、キャッシュ済み特徴量が確保された場合 (State-Offloading)。
    Offloaded {
        key: StateHash,
        cached: Arc<CachedStateFeatures>,
    },
}

impl ResolvedStateInput {
    /// 対象 State のハッシュキーを取得する。
    fn state_key(&self) -> Option<StateHash> {
        match self {
            Self::Inline { key, .. } => *key,
            Self::Offloaded { key, .. } => Some(*key),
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
        let is_raw_state_empty = match &req.state {
            Value::Null => true,
            Value::String(s) => s.trim().is_empty(),
            _ => false,
        };

        let state_body_len = if is_raw_state_empty {
            // 空 State 時はメタデータ追記をバイパスし、質問側のガードレール検証のみ実行
            self.state
                .guardrail_pipeline
                .process_questions_only(&mut req, None)?;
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
        let state_text = match &req.state {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        };

        let is_state_empty = state_text.trim().is_empty();

        let resolved_state = if is_state_empty {
            // State-Offloading 経路: デュアルエンジンおよびキャッシュマネージャーが必須
            let cm = self.state.cache_manager.as_ref().ok_or_else(|| {
                ServerError::StateCacheMiss(
                    "State キャッシュマネージャーが無効化されているため、State オフロード推論を実行できません。State 本文を含めて再送してください。".to_string(),
                )
            })?;
            if self.state.dual_engine.is_none() {
                return Err(ServerError::StateCacheMiss(
                    "デュアルセッションエンジンが無効化されているため、State オフロード推論を実行できません。State 本文を含めて再送してください。".to_string(),
                ));
            }

            if let Some(ref h_str) = client_hash_str {
                let key = h_str.parse::<StateHash>().map_err(|e| {
                    ServerError::BadRequest(format!("無効な State ハッシュです: {e}。"))
                })?;
                let cached = cm.get(key).ok_or_else(|| {
                    ServerError::StateCacheMiss(
                        "指定された State ハッシュのキャッシュが見つかりません。State 本文を含めて再送してください。".to_string(),
                    )
                })?;
                ResolvedStateInput::Offloaded { key, cached }
            } else {
                return Err(ServerError::BadRequest(
                    "State 本文が空で、有効な State ハッシュも指定されていません。".to_string(),
                ));
            }
        } else {
            let key = self.state.cache_manager.as_ref().map(|_| {
                StateCacheManager::compute_key(cache_key_source(&state_text, state_body_len))
            });
            ResolvedStateInput::Inline {
                text: state_text,
                key,
            }
        };

        let state_key = resolved_state.state_key();

        let engine = Arc::clone(&self.state.engine);
        let dual_engine = self.state.dual_engine.clone();
        let cache_manager = self.state.cache_manager.clone();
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
        let (answers, prompt_tokens, routing_summary, route_records, cache_hit, cache_status_str) =
            tokio::task::spawn_blocking(move || {
                let state_tokens = match &resolved_state {
                    ResolvedStateInput::Inline { text, .. } => tokenizer
                        .encode_state(text)
                        .map(|toks| toks.len())
                        .unwrap_or(0),
                    ResolvedStateInput::Offloaded { .. } => 0,
                };
                let questions_tokens: usize = questions
                    .values()
                    .map(|q| {
                        sokuto_runtime::tokenizer::prompt::format_prompt(q)
                            .and_then(|f| {
                                tokenizer
                                    .inner()
                                    .encode(f.suffix.as_str(), false)
                                    .map_err(|e| {
                                        sokuto_runtime::error::RuntimeError::TokenizerEncodeError(
                                            e.to_string(),
                                        )
                                    })
                            })
                            .map(|toks| toks.len())
                            .unwrap_or(0)
                    })
                    .sum();
                let total_prompt_tokens = state_tokens + questions_tokens;

                // 透過的粗密ルーティング対象質問の有無を判定 (マッピング適合性および候補数閾値ガード)
                let has_hierarchical_target = if let Some(ref mapping) = hierarchical_mapping {
                    questions.values().any(|q| {
                        q.question_type == QuestionType::Choice
                            && q.criteria
                                .as_ref()
                                .and_then(|c| c.as_map())
                                .map(|m| {
                                    let k = m.len();
                                    (auto_hierarchical && k > 8 || k > 16)
                                        && m.keys()
                                            .all(|key| mapping.fine_to_coarse.contains_key(key))
                                })
                                .unwrap_or(false)
                    })
                } else {
                    false
                };

                let (mut answers, cache_hit, status_str) = match resolved_state {
                    ResolvedStateInput::Offloaded { cached, .. } => {
                        let de = dual_engine.as_ref().expect(
                            "Offloaded 選択時に dual_engine が存在することは検証済みであること。",
                        );
                        let ans = execute_dual_engine(
                            de,
                            &cached,
                            None,
                            &tokenizer,
                            &questions,
                            &calib_config,
                            &gating_config,
                            chunk_size,
                            has_hierarchical_target,
                            hierarchical_mapping.as_ref(),
                            hierarchical_config,
                            auto_hierarchical,
                        )?;
                        (ans, true, "HIT")
                    }
                    ResolvedStateInput::Inline { text, key } => {
                        if let (Some(de), Some(cm), Some(key)) = (&dual_engine, &cache_manager, key)
                        {
                            let (cached_state, hit, status) = if let Some(cached) = cm.get(key) {
                                (cached, true, "HIT")
                            } else {
                                let (s_ids, s_mask) = tokenizer.encode_state_tensor(&text)?;
                                let cached = de.encode_and_cache_state(
                                    &text,
                                    &s_ids,
                                    &s_mask,
                                    [1, s_ids.len()],
                                )?;
                                (cached, false, "MISS")
                            };

                            let ans = execute_dual_engine(
                                de,
                                &cached_state,
                                Some(&text),
                                &tokenizer,
                                &questions,
                                &calib_config,
                                &gating_config,
                                chunk_size,
                                has_hierarchical_target,
                                hierarchical_mapping.as_ref(),
                                hierarchical_config,
                                auto_hierarchical,
                            )?;
                            (ans, hit, status)
                        } else if has_hierarchical_target {
                            let mapping = hierarchical_mapping
                                .as_ref()
                                .expect("マッピングが存在すること。");
                            let state_ids = tokenizer.encode_state(&text)?;
                            let router = CoarseToFineRouter::new_with_pretokenized_state(
                                &engine,
                                &tokenizer,
                                &state_ids,
                                mapping.as_ref(),
                                &calib_config,
                                hierarchical_config,
                            )?;

                            let mut combined_answers =
                                indexmap::IndexMap::with_capacity(questions.len());
                            let mut fallback_questions = indexmap::IndexMap::new();

                            for (qid, question) in &questions {
                                let is_hierarchical = question.question_type
                                    == QuestionType::Choice
                                    && question
                                        .criteria
                                        .as_ref()
                                        .and_then(|c| c.as_map())
                                        .map(|m| {
                                            let k = m.len();
                                            (auto_hierarchical && k > 8 || k > 16)
                                                && m.keys().all(|key| {
                                                    mapping.fine_to_coarse.contains_key(key)
                                                })
                                        })
                                        .unwrap_or(false);

                                if is_hierarchical {
                                    let allowed_criteria =
                                        question.criteria.as_ref().and_then(|c| c.as_map());
                                    let res = router.route_with_allowed_candidates_and_id(
                                        &text,
                                        Some(qid.as_str()),
                                        &question.instructions,
                                        allowed_criteria,
                                        Some(&gating_config),
                                    )?;
                                    if res.trace().soft_beam_triggered {
                                        record_hierarchical_soft_beam();
                                    }
                                    if res.trace().early_exit_triggered {
                                        record_hierarchical_early_exit();
                                    }
                                    combined_answers.insert(qid.clone(), res.into_answer());
                                } else {
                                    fallback_questions.insert(qid.clone(), question.clone());
                                }
                            }

                            if !fallback_questions.is_empty() {
                                let fallback_answers = engine
                                    .evaluate_batch_questions_coarse_to_fine_chunked_with_gating(
                                        &tokenizer,
                                        &text,
                                        &fallback_questions,
                                        &calib_config,
                                        &coarse_config,
                                        chunk_size,
                                        Some(&gating_config),
                                    )?;
                                for (qid, answer) in fallback_answers {
                                    combined_answers.insert(qid, answer);
                                }
                            }

                            (combined_answers, false, "BYPASS")
                        } else {
                            let ans = engine
                                .evaluate_batch_questions_coarse_to_fine_chunked_with_gating(
                                    &tokenizer,
                                    &text,
                                    &questions,
                                    &calib_config,
                                    &coarse_config,
                                    chunk_size,
                                    Some(&gating_config),
                                )?;
                            (ans, false, "BYPASS")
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

                Ok::<_, ServerError>((
                    answers,
                    total_prompt_tokens,
                    routing_summary,
                    route_records,
                    cache_hit,
                    status_str,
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
            cache_status: cache_status_str,
            cache_hit,
            state_key,
        })
    }
}

/// デュアルセッションエンジンを用いた質問バッチ推論を実行する。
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
    has_hierarchical_target: bool,
    hierarchical_mapping: Option<&Arc<HierarchicalMapping>>,
    hierarchical_config: HierarchicalRouterConfig,
    auto_hierarchical: bool,
) -> Result<IndexMap<String, Answer>, ServerError> {
    if has_hierarchical_target {
        let mapping = hierarchical_mapping
            .as_ref()
            .expect("マッピングが存在すること。");
        let router = CoarseToFineRouter::new_dual(
            de,
            cached_state,
            tokenizer,
            mapping.as_ref(),
            calib_config,
            hierarchical_config,
        )?;

        let mut combined_answers = IndexMap::with_capacity(questions.len());
        let mut fallback_questions = IndexMap::new();

        let effective_state = state_text_opt
            .or(cached_state.state_text.as_deref())
            .unwrap_or("");

        for (qid, question) in questions {
            let is_hierarchical = question.question_type == QuestionType::Choice
                && question
                    .criteria
                    .as_ref()
                    .and_then(|c| c.as_map())
                    .map(|m| {
                        let k = m.len();
                        (auto_hierarchical && k > 8 || k > 16)
                            && m.keys().all(|key| mapping.fine_to_coarse.contains_key(key))
                    })
                    .unwrap_or(false);

            if is_hierarchical {
                let allowed_criteria = question.criteria.as_ref().and_then(|c| c.as_map());
                let res = router.route_with_allowed_candidates_and_id(
                    effective_state,
                    Some(qid.as_str()),
                    &question.instructions,
                    allowed_criteria,
                    Some(gating_config),
                )?;
                if res.trace().soft_beam_triggered {
                    record_hierarchical_soft_beam();
                }
                if res.trace().early_exit_triggered {
                    record_hierarchical_early_exit();
                }
                combined_answers.insert(qid.clone(), res.into_answer());
            } else {
                fallback_questions.insert(qid.clone(), question.clone());
            }
        }

        if !fallback_questions.is_empty() {
            let fallback_answers = de.evaluate_batch_questions_with_cache(
                tokenizer,
                cached_state,
                state_text_opt,
                &fallback_questions,
                calib_config,
                Some(gating_config),
                chunk_size,
            )?;
            for (qid, answer) in fallback_answers {
                combined_answers.insert(qid, answer);
            }
        }

        Ok(combined_answers)
    } else {
        let ans = de.evaluate_batch_questions_with_cache(
            tokenizer,
            cached_state,
            state_text_opt,
            questions,
            calib_config,
            Some(gating_config),
            chunk_size,
        )?;
        Ok(ans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sokuto_runtime::engine::CacheCompressionMode;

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
    fn test_resolved_state_input_state_key() {
        let key = StateHash::from(42u64);
        let inline_with_key = ResolvedStateInput::Inline {
            text: "テスト状態".to_string(),
            key: Some(key),
        };
        assert_eq!(inline_with_key.state_key(), Some(key));

        let inline_without_key = ResolvedStateInput::Inline {
            text: "テスト状態".to_string(),
            key: None,
        };
        assert_eq!(inline_without_key.state_key(), None);

        let cached = Arc::new(
            CachedStateFeatures::new_compressed(
                key,
                vec![1, 4, 8],
                &[0.0f32; 32],
                CacheCompressionMode::Fp16,
                vec![1i64; 4],
            )
            .expect("CachedStateFeatures の生成に成功。"),
        );
        let offloaded = ResolvedStateInput::Offloaded { key, cached };
        assert_eq!(offloaded.state_key(), Some(key));
    }
}
