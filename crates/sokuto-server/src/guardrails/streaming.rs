//! # 投機的ストリーミング検証モジュール (SSE Realtime Interceptor)
//!
//! System 2 (上位 LLM) からの SSE (Server-Sent Events) ストリーミングレスポンスに対し、
//! 句読点 (「。」「\n」「！」「？」) 単位でリアルタイムに文境界をバッファリングし、
//! 投機的 NLI ハルシネーション検証を並行して実行する。
//!
//! 未検証の文を含む SSE イベントはダウンストリームへ送出せず保留し、
//! 検証を通過した文に属するイベントだけを入力順に解放する。
//! 不整合を検知した瞬間、保留中のイベントを破棄してダウンストリームへの送信を即時切断し、
//! 安全なエラー・置換メッセージを注入して安全にコネクションをクローズする。

use std::collections::VecDeque;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::stream::BoxStream;
use futures_util::{Stream, StreamExt};

use crate::guardrails::nli::{
    HallucinationVerificationResult, HallucinationVerifierConfig, NliInferer, disabled_result,
    fail_closed_result, verify_claim_with_inferer,
};
use crate::guardrails::validation::ensure_at_least_one;

/// 文境界区切り文字。
pub const SENTENCE_DELIMITERS: &[char] = &['。', '\n', '！', '？', '!', '?'];

/// ストリーミング遮断時の置換メッセージ。
pub const TERMINATION_REPLACEMENT_MESSAGE: &str =
    "\n[安全基準に基づき生成を中断しました。事実整合性エラーを検知しました]";

/// SSE の JSON ペイロードから本文として抽出する文字列値のキー名。
///
/// OpenAI 互換 (`choices[].delta.content`, `choices[].text`), Anthropic (`delta.text`),
/// OpenAI Responses (`delta`), Ollama (`message.content`, `response`) などを横断して拾う。
const CONTENT_KEYS: &[&str] = &[
    "content",
    "text",
    "delta",
    "completion",
    "response",
    "output_text",
    "reasoning_content",
];

/// ストリーミング検証設定。
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingVerifierConfig {
    /// ストリーミング検証を有効にするか。
    ///
    /// `false` の場合、[`intercept_sse_stream`] は上流のストリームを検証せずそのまま流し、
    /// [`SpeculativeStreamInterceptor::verify_sentence`] は常に通過と判定する。
    pub enabled: bool,
    /// 文境界の最小文字数 (極端に短い助詞などの細切れ分割を抑止、デフォルト: 6)。
    ///
    /// 最小文字数に満たない短文は境界とならず、後続の文と結合して検証する。
    pub min_sentence_chars: usize,
    /// 文境界が現れなくても強制的に検証する、未検証テキストの最大文字数 (デフォルト: 200)。
    ///
    /// 句読点のない長大な出力で、送出の保留が際限なく続くことを防ぐ。
    pub max_hold_chars: usize,
    /// エラー置換メッセージ。
    pub replacement_message: String,
    /// ハルシネーション検証設定。
    pub verifier_config: HallucinationVerifierConfig,
}

impl Default for StreamingVerifierConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_sentence_chars: 6,
            max_hold_chars: 200,
            replacement_message: TERMINATION_REPLACEMENT_MESSAGE.to_string(),
            verifier_config: HallucinationVerifierConfig::default(),
        }
    }
}

impl StreamingVerifierConfig {
    /// 設定値の整合性を検証する。
    ///
    /// `max_hold_chars` が 0 だと文境界を待たずに毎回強制検証となるため、1 以上を要求する。
    /// 内包する `verifier_config` は、その検証エラーに `verifier_config.` を前置して返す。
    ///
    /// # エラー
    /// 不正なフィールドと理由を含む文字列を返す。
    pub fn validate(&self) -> Result<(), String> {
        ensure_at_least_one("max_hold_chars", self.max_hold_chars)?;
        self.verifier_config
            .validate()
            .map_err(|e| format!("verifier_config.{e}"))
    }
}

/// 文境界バッファ。
#[derive(Debug, Default)]
pub struct SentenceChunkBuffer {
    buffer: String,
}

impl SentenceChunkBuffer {
    /// 新規バッファを生成する。
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
        }
    }

    /// チャンク文字列を追加し、文境界に達した完結文を取り出す。
    ///
    /// # 引数
    /// - `chunk`: 受信した文字列スライスのチャンク。
    /// - `min_chars`: 最小文文字数。
    ///
    /// # 戻り値
    /// 境界に達した完結文のベクタ (未完結の末尾は内部バッファに残る)。
    pub fn push_and_drain_sentences(&mut self, chunk: &str, min_chars: usize) -> Vec<String> {
        self.buffer.push_str(chunk);
        let mut sentences = Vec::new();

        while let Some(idx) = self.find_delimiter_index(min_chars) {
            // 区切り文字の次のバイトインデックス
            let delim_char = self.buffer[idx..].chars().next().unwrap();
            let split_byte_idx = idx + delim_char.len_utf8();

            let sentence = self.buffer[..split_byte_idx].to_string();
            self.buffer = self.buffer[split_byte_idx..].to_string();
            sentences.push(sentence);
        }

        sentences
    }

    /// バッファ内に残存する全テキストをフラッシュして取り出す。
    pub fn flush(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            None
        } else {
            let remaining = std::mem::take(&mut self.buffer);
            Some(remaining)
        }
    }

    /// バッファ内に残存する未完結テキストの文字数を返す。
    pub fn char_len(&self) -> usize {
        self.buffer.chars().count()
    }

    #[inline]
    fn find_delimiter_index(&self, min_chars: usize) -> Option<usize> {
        let mut char_count = 0;
        for (byte_idx, c) in self.buffer.char_indices() {
            char_count += 1;
            if char_count >= min_chars && SENTENCE_DELIMITERS.contains(&c) {
                return Some(byte_idx);
            }
        }
        None
    }
}

/// SSE の 1 行が終端マーカー (`data: [DONE]` / `data:[DONE]`) かを判定する。
fn is_done_line(line: &str) -> bool {
    line.trim()
        .strip_prefix("data:")
        .is_some_and(|body| body.trim() == "[DONE]")
}

/// JSON 値を再帰的に走査し、[`CONTENT_KEYS`] に該当する文字列値を連結して `out` へ追記する。
///
/// 本文を 1 つでも見つけた場合は `true` を返す。
fn collect_text_values(value: &serde_json::Value, out: &mut String) -> bool {
    let mut found = false;
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                match child {
                    serde_json::Value::String(text) if CONTENT_KEYS.contains(&key.as_str()) => {
                        out.push_str(text);
                        found = true;
                    }
                    _ => found |= collect_text_values(child, out),
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                found |= collect_text_values(item, out);
            }
        }
        _ => {}
    }
    found
}

/// SSE の data ペイロードからテキスト本文を抽出する簡易ヘルパー。
///
/// JSON ペイロードは [`CONTENT_KEYS`] に該当する文字列値を再帰的に収集して連結する。
/// JSON でない場合は、プレーンテキスト形式の SSE とみなして本文をそのまま返す。
/// 本文を持たない行 (`event:` 行, 空行, `[DONE]`, role や usage のみのメタデータ) は `None`。
///
/// 形式例: `data: {"choices":[{"delta":{"content":"こんにちは"}}]}\n\n`
pub fn extract_content_from_sse_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if !trimmed.starts_with("data:") {
        return None;
    }
    let data_body = trimmed.strip_prefix("data:")?.trim();
    if data_body == "[DONE]" {
        return None;
    }

    match serde_json::from_str::<serde_json::Value>(data_body) {
        Ok(serde_json::Value::String(text)) => Some(text),
        Ok(value @ (serde_json::Value::Object(_) | serde_json::Value::Array(_))) => {
            let mut text = String::new();
            collect_text_values(&value, &mut text).then_some(text)
        }
        // 数値・真偽値・null、または JSON でないペイロードはプレーンテキストとして扱う。
        _ => Some(data_body.to_string()),
    }
}

/// バイト列バッファから UTF-8 として有効なプレフィックスを取り出し文字列化する。
///
/// マルチバイト UTF-8 文字の途中でチャンクが分断されている場合、
/// 未完了の末尾バイトは `byte_buffer` に残し、次チャンクへ繰り越す。
fn drain_valid_utf8(byte_buffer: &mut Vec<u8>) -> String {
    if byte_buffer.is_empty() {
        return String::new();
    }
    match std::str::from_utf8(byte_buffer) {
        Ok(_) => {
            let bytes = std::mem::take(byte_buffer);
            String::from_utf8(bytes).expect("UTF-8検証済みバイト列です。")
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if valid_up_to > 0 {
                let valid_bytes: Vec<u8> = byte_buffer.drain(..valid_up_to).collect();
                String::from_utf8(valid_bytes).expect("UTF-8検証済みバイト列です。")
            } else if let Some(error_len) = e.error_len() {
                // 不完全ではなく不正なバイト列の場合は該当バイトを読み飛ばす
                byte_buffer.drain(..error_len);
                String::new()
            } else {
                // 有効長 0 かつ error_len が None の場合、先頭から不完全なマルチバイト文字のため次チャンクを待機する
                String::new()
            }
        }
    }
}

/// 投機的ストリーム検証インターセプター。
pub struct SpeculativeStreamInterceptor {
    config: Arc<StreamingVerifierConfig>,
    state_context: Arc<String>,
    nli_inferer: Arc<dyn NliInferer>,
}

impl SpeculativeStreamInterceptor {
    /// 新規インターセプターを構築する。
    ///
    /// # 引数
    /// - `config`: ストリーミング検証設定。
    /// - `state_context`: 前提コンテキスト文字列。
    /// - `nli_inferer`: 文単位の検証に用いる NLI 推論器。
    pub fn new(
        config: StreamingVerifierConfig,
        state_context: String,
        nli_inferer: Arc<dyn NliInferer>,
    ) -> Self {
        Self {
            config: Arc::new(config),
            state_context: Arc::new(state_context),
            nli_inferer,
        }
    }

    /// 文がハルシネーションであるかを同期または投機的に検査する。
    ///
    /// 注入済みの NLI 推論器でロジットを取得して判定する。推論に失敗した場合は遮断扱いとなる。
    pub fn verify_sentence(&self, sentence: &str) -> HallucinationVerificationResult {
        if !self.config.enabled {
            return disabled_result(&self.config.verifier_config);
        }
        verify_claim_with_inferer(
            self.nli_inferer.as_ref(),
            &self.state_context,
            sentence,
            &self.config.verifier_config,
        )
    }

    /// 文を `spawn_blocking` 上で検証する。
    ///
    /// 実モデル接続時の NLI 推論は CPU を占有するため、Tokio ワーカーを塞がないよう隔離して実行する。
    /// 検証タスクが異常終了した場合は、検証できなかった文を通さないようフェイルクローズで遮断扱いとする。
    pub async fn verify_sentence_async(
        self: &Arc<Self>,
        sentence: String,
    ) -> HallucinationVerificationResult {
        let this = Arc::clone(self);
        match tokio::task::spawn_blocking(move || this.verify_sentence(&sentence)).await {
            Ok(result) => result,
            Err(err) => fail_closed_result(
                &self.config.verifier_config,
                format!("文単位の検証タスクが異常終了したため遮断しました: {err}"),
            ),
        }
    }

    /// 遮断用 SSE エラーチャンクバイト列を構築する。
    pub fn build_error_event_bytes(&self, reason: &str) -> Bytes {
        let payload = serde_json::json!({
            "error": "guardrail_violation",
            "rule": "outbound_hallucination",
            "message": self.config.replacement_message,
            "reason": reason
        });
        let sse = format!(
            "event: guardrail_violation\ndata: {}\n\ndata: [DONE]\n\n",
            payload
        );
        Bytes::from(sse)
    }

    /// 設定への参照を取得する。
    pub fn config(&self) -> &StreamingVerifierConfig {
        &self.config
    }

    /// 前提コンテキスト文字列への参照を取得する。
    pub fn state_context(&self) -> &str {
        &self.state_context
    }
}

/// 送出を保留している SSE イベント。
struct HeldFrame {
    /// 上流から受信したイベントの生テキスト (終端の空行を含む)。
    raw: Bytes,
    /// このイベントまでに受信した本文の累計文字数。
    ///
    /// 検証済みの累計文字数がこの値以上になった時点で解放できる。
    end_offset: usize,
}

/// [`intercept_sse_stream`] の内部状態。
struct StreamState<E> {
    stream: BoxStream<'static, Result<Bytes, E>>,
    byte_buffer: Vec<u8>,
    line_buffer: String,
    /// 組み立て中の SSE イベント (空行に達するまでの行を保持)。
    current_event: String,
    /// 組み立て中のイベントが `[DONE]` 行を含むか。
    current_event_is_done: bool,
    sentence_buffer: SentenceChunkBuffer,
    /// 文境界に達し、検証を待っている文。
    pending_sentences: Vec<String>,
    /// 未検証の本文を含み、送出を保留しているイベント。
    held: VecDeque<HeldFrame>,
    /// 検証を通過し、ダウンストリームへ送出する順番を待つバイト列。
    out: VecDeque<Bytes>,
    /// 受信した本文の累計文字数。
    total_chars: usize,
    /// 検証を通過した本文の累計文字数。
    verified_chars: usize,
    interceptor: Arc<SpeculativeStreamInterceptor>,
    finished: bool,
}

impl<E> StreamState<E> {
    /// 受信バイト列を行単位に分解して取り込む。
    fn ingest_bytes(&mut self, bytes: &[u8]) {
        self.byte_buffer.extend_from_slice(bytes);
        let decoded_text = drain_valid_utf8(&mut self.byte_buffer);
        self.line_buffer.push_str(&decoded_text);

        while let Some(idx) = self.line_buffer.find('\n') {
            let line: String = self.line_buffer.drain(..=idx).collect();
            self.ingest_line(&line);
        }
    }

    /// 改行を含む 1 行を取り込み、空行に達したらイベントを確定する。
    fn ingest_line(&mut self, line: &str) {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        self.current_event.push_str(line);

        if is_done_line(trimmed) {
            self.current_event_is_done = true;
        } else if let Some(content) = extract_content_from_sse_line(trimmed) {
            self.total_chars += content.chars().count();
            let config = &self.interceptor.config;
            let drained = self
                .sentence_buffer
                .push_and_drain_sentences(&content, config.min_sentence_chars);
            self.pending_sentences.extend(drained);

            if self.sentence_buffer.char_len() >= config.max_hold_chars
                && let Some(forced) = self.sentence_buffer.flush()
            {
                self.pending_sentences.push(forced);
            }
        }

        if trimmed.trim().is_empty() {
            self.close_event();
        }
    }

    /// 組み立て中のイベントを保留キューへ確定する。
    ///
    /// 終端 `[DONE]` を含む場合は、未完結の末尾も検証対象へ回す。
    fn close_event(&mut self) {
        if self.current_event.is_empty() {
            return;
        }
        if self.current_event_is_done
            && let Some(remaining) = self.sentence_buffer.flush()
        {
            self.pending_sentences.push(remaining);
        }
        self.current_event_is_done = false;
        self.held.push_back(HeldFrame {
            raw: Bytes::from(std::mem::take(&mut self.current_event)),
            end_offset: self.total_chars,
        });
    }

    /// 上流の終端に達した際の後始末。未確定のバイト列・行・文をすべて検証対象へ回す。
    fn finish_at_eof(&mut self) {
        if !self.byte_buffer.is_empty() {
            let remaining_bytes = std::mem::take(&mut self.byte_buffer);
            self.line_buffer
                .push_str(&String::from_utf8_lossy(&remaining_bytes));
        }
        if !self.line_buffer.is_empty() {
            let line = std::mem::take(&mut self.line_buffer);
            self.ingest_line(&line);
        }
        self.close_event();
        if let Some(remaining) = self.sentence_buffer.flush() {
            self.pending_sentences.push(remaining);
        }
    }

    /// 待機中の文を順に検証し、通過した文に属するイベントを解放する。
    ///
    /// 不整合を検知した場合は、保留中のイベントを破棄して遮断イベントを送出キューへ積み、ストリームを終了する。
    async fn verify_and_release(&mut self) {
        let sentences = std::mem::take(&mut self.pending_sentences);
        let mut violation_reason = None;

        for sentence in sentences {
            let char_count = sentence.chars().count();
            let verification = self.interceptor.verify_sentence_async(sentence).await;
            if verification.is_hallucination {
                violation_reason = Some(
                    verification
                        .reason
                        .unwrap_or_else(|| "事実不整合".to_string()),
                );
                break;
            }
            self.verified_chars += char_count;
        }

        while self
            .held
            .front()
            .is_some_and(|frame| frame.end_offset <= self.verified_chars)
        {
            if let Some(frame) = self.held.pop_front() {
                self.out.push_back(frame.raw);
            }
        }

        if let Some(reason) = violation_reason {
            self.held.clear();
            self.out
                .push_back(self.interceptor.build_error_event_bytes(&reason));
            self.finished = true;
        }
    }
}

/// [`intercept_sse_stream`] の 1 要素分を生成する。
async fn next_item<E>(mut state: StreamState<E>) -> Option<(Result<Bytes, E>, StreamState<E>)>
where
    E: Send + 'static,
{
    loop {
        if let Some(bytes) = state.out.pop_front() {
            return Some((Ok(bytes), state));
        }
        if state.finished {
            return None;
        }

        match state.stream.next().await {
            Some(Ok(bytes)) => {
                state.ingest_bytes(&bytes);
                state.verify_and_release().await;
            }
            Some(Err(e)) => {
                state.finished = true;
                state.held.clear();
                return Some((Err(e), state));
            }
            None => {
                state.finish_at_eof();
                state.verify_and_release().await;
                state.finished = true;
            }
        }
    }
}

/// SSE ストリームをインターセプトし、文境界ごとの投機的ハルシネーション検証とサーキットブレークを行う。
///
/// 本文を含む SSE イベントは、属する文の検証を通過するまでダウンストリームへ送出せず保留する。
/// 検証を通過したイベントは入力順に解放し、本文を持たないイベントも順序を保つため先行する保留分の後ろで解放する。
/// ハルシネーションを検知した場合は、保留中のイベントを破棄し、安全な置換エラーイベントを注入してストリームを遮断する。
/// 検証は `spawn_blocking` で隔離するため、Tokio ランタイム上で呼び出すこと。
///
/// 上流が不正な UTF-8 を送出した場合、該当バイトは読み飛ばして送出する。
///
/// `StreamingVerifierConfig::enabled` が `false` の場合は、検証も保留も行わず上流をそのまま返す。
pub fn intercept_sse_stream<S, E>(
    stream: S,
    interceptor: Arc<SpeculativeStreamInterceptor>,
) -> BoxStream<'static, Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    if !interceptor.config().enabled {
        return stream.boxed();
    }

    let init_state = StreamState {
        stream: Box::pin(stream),
        byte_buffer: Vec::new(),
        line_buffer: String::new(),
        current_event: String::new(),
        current_event_is_done: false,
        sentence_buffer: SentenceChunkBuffer::new(),
        pending_sentences: Vec::new(),
        held: VecDeque::new(),
        out: VecDeque::new(),
        total_chars: 0,
        verified_chars: 0,
        interceptor,
        finished: false,
    };

    futures_util::stream::unfold(init_state, next_item).boxed()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::guardrails::nli::FixedLogitsInferer;

    /// 含意と判定する固定ロジット推論器を生成する。
    fn entailing_inferer() -> Arc<dyn NliInferer> {
        Arc::new(FixedLogitsInferer([3.0, -1.0, -3.0]))
    }

    #[test]
    fn test_sentence_chunk_buffer_drain() {
        let mut buf = SentenceChunkBuffer::new();
        let chunks = vec![
            "本日の",
            "契約金額は",
            "1,000万円です。",
            "次回は",
            "来月です。",
        ];

        let mut sentences = Vec::new();
        for c in chunks {
            let drained = buf.push_and_drain_sentences(c, 5);
            sentences.extend(drained);
        }
        assert_eq!(sentences.len(), 2);
        assert_eq!(sentences[0], "本日の契約金額は1,000万円です。");
        assert_eq!(sentences[1], "次回は来月です。");
    }

    #[test]
    fn test_extract_content_from_sse() {
        let line = r#"data: {"choices":[{"delta":{"content":"認証完了。"}}]}"#;
        let content = extract_content_from_sse_line(line);
        assert_eq!(content.as_deref(), Some("認証完了。"));
    }

    #[test]
    fn test_interceptor_error_generation() {
        let config = StreamingVerifierConfig::default();
        let interceptor = SpeculativeStreamInterceptor::new(
            config,
            "前提コンテキスト".to_string(),
            entailing_inferer(),
        );
        let err_bytes = interceptor.build_error_event_bytes("テスト理由");
        let s = String::from_utf8_lossy(&err_bytes);
        assert!(s.contains("event: guardrail_violation"));
        assert!(s.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_circuit_breaker() {
        use futures_util::StreamExt;

        let config = StreamingVerifierConfig::default();
        // 前提: 契約金は 1,000万円
        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            config,
            "前提: 契約金額は 1,000万円です。".to_string(),
            entailing_inferer(),
        ));

        // 正常文のあとにハルシネーション文 (1,000億円) を流す
        let chunks = vec![
            Ok::<_, std::io::Error>(Bytes::from("data: 本件の確認を開始します。\n\n")),
            Ok(Bytes::from(
                "data: 契約金額は 1,000億円に確定しました。\n\n",
            )),
            Ok(Bytes::from("data: 完了しました。\n\n")),
        ];
        let raw_stream = futures_util::stream::iter(chunks);

        let verified_stream = intercept_sse_stream(raw_stream, interceptor);
        let items: Vec<Result<Bytes, std::io::Error>> = verified_stream.collect().await;

        let texts: Vec<String> = items
            .into_iter()
            .map(|r| String::from_utf8_lossy(&r.unwrap()).to_string())
            .collect();

        // 1つ目は通過
        assert!(texts[0].contains("本件の確認を開始します。"));
        // 2つ目でハルシネーション (Entity Mismatch) を検知して遮断イベントへ置換
        assert!(texts[1].contains("event: guardrail_violation"));
        assert!(texts[1].contains("[安全基準に基づき生成を中断しました"));
        // 3つ目以降はストリームが終了して送出されない
        assert_eq!(texts.len(), 2);
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_disabled_passes_through() {
        use crate::guardrails::nli::UnavailableNliInferer;
        use futures_util::StreamExt;

        let config = StreamingVerifierConfig {
            enabled: false,
            ..Default::default()
        };
        // 推論器が未接続かつ前提と矛盾する文でも、無効化時はそのまま流れる
        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            config,
            "前提: 契約金額は 1,000万円です。".to_string(),
            Arc::new(UnavailableNliInferer),
        ));
        let chunks = vec![
            Ok::<_, std::io::Error>(Bytes::from(
                "data: 契約金額は 1,000億円に確定しました。\n\n",
            )),
            Ok(Bytes::from("data: 完了しました。\n\n")),
        ];
        let items: Vec<_> = intercept_sse_stream(futures_util::stream::iter(chunks), interceptor)
            .collect()
            .await;
        assert_eq!(items.len(), 2);
        assert!(String::from_utf8_lossy(items[0].as_ref().unwrap()).contains("1,000億円"));
        assert!(
            !String::from_utf8_lossy(items[1].as_ref().unwrap()).contains("guardrail_violation")
        );
    }

    #[test]
    fn test_verify_sentence_disabled_passes() {
        use crate::guardrails::nli::UnavailableNliInferer;

        let interceptor = SpeculativeStreamInterceptor::new(
            StreamingVerifierConfig {
                enabled: false,
                ..Default::default()
            },
            "前提コンテキスト".to_string(),
            Arc::new(UnavailableNliInferer),
        );
        assert!(
            !interceptor
                .verify_sentence("検証対象の文です。")
                .is_hallucination
        );
    }

    #[test]
    fn test_verify_sentence_without_inferer_fails_closed() {
        use crate::guardrails::nli::UnavailableNliInferer;

        let interceptor = SpeculativeStreamInterceptor::new(
            StreamingVerifierConfig::default(),
            "前提コンテキスト".to_string(),
            Arc::new(UnavailableNliInferer),
        );
        assert!(
            interceptor
                .verify_sentence("検証対象の文です。")
                .is_hallucination
        );
    }

    #[test]
    fn test_drain_valid_utf8_split_bytes() {
        let mut buf = Vec::new();
        // 「あ」は 3 バイト: 0xE3, 0x81, 0x82
        buf.push(0xE3);
        let s1 = drain_valid_utf8(&mut buf);
        assert_eq!(s1, "");
        assert_eq!(buf, vec![0xE3]);

        buf.extend_from_slice(&[0x81, 0x82]);
        let s2 = drain_valid_utf8(&mut buf);
        assert_eq!(s2, "あ");
        assert!(buf.is_empty());
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_openai_json_format() {
        use futures_util::StreamExt;

        let config = StreamingVerifierConfig::default();
        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            config,
            "前提: 契約金額は 1,000万円です。".to_string(),
            entailing_inferer(),
        ));

        // JSON メタデータ ("index": 0 等) が含まれていても誤遮断されず、ハルシネーション部分で遮断されること
        let chunks = vec![
            Ok::<_, std::io::Error>(Bytes::from(
                "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"契約金額は\"}}]}\n\n",
            )),
            Ok(Bytes::from(
                "data: {\"id\":\"2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"1,000万円です。\"}}]}\n\n",
            )),
            Ok(Bytes::from(
                "data: {\"id\":\"3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"次回支払いは1,000億円です。\"}}]}\n\n",
            )),
            Ok(Bytes::from("data: [DONE]\n\n")),
        ];
        let raw_stream = futures_util::stream::iter(chunks);

        let verified_stream = intercept_sse_stream(raw_stream, interceptor);
        let items: Vec<Result<Bytes, std::io::Error>> = verified_stream.collect().await;

        let texts: Vec<String> = items
            .into_iter()
            .map(|r| String::from_utf8_lossy(&r.unwrap()).to_string())
            .collect();

        // 1つ目と2つ目は正常通過
        assert!(texts[0].contains("契約金額は"));
        assert!(texts[1].contains("1,000万円です。"));
        // 3つ目でハルシネーション遮断イベント
        assert!(texts[2].contains("event: guardrail_violation"));
        assert_eq!(texts.len(), 3);
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_eof_flush_without_trailing_delimiter() {
        use futures_util::StreamExt;

        let config = StreamingVerifierConfig::default();
        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            config,
            "前提: 契約金額は 1,000万円です。".to_string(),
            entailing_inferer(),
        ));

        // 末尾に句読点（「。」など）がないまま EOF に到達するストリーム
        let chunks = vec![Ok::<_, std::io::Error>(Bytes::from(
            "data: {\"choices\":[{\"delta\":{\"content\":\"契約金額は1,000億円\"}}]}\n\n",
        ))];
        let raw_stream = futures_util::stream::iter(chunks);

        let verified_stream = intercept_sse_stream(raw_stream, interceptor);
        let items: Vec<Result<Bytes, std::io::Error>> = verified_stream.collect().await;

        let texts: Vec<String> = items
            .into_iter()
            .map(|r| String::from_utf8_lossy(&r.unwrap()).to_string())
            .collect();

        // 終端 flush でハルシネーションが検知され、未検証の本文を送出せずエラーイベントだけが返却されること
        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("event: guardrail_violation"));
        assert!(!texts[0].contains("契約金額は1,000億円"));
    }

    /// 前提を `state_context` とするインターセプターを生成する。
    fn interceptor_for(state_context: &str) -> Arc<SpeculativeStreamInterceptor> {
        Arc::new(SpeculativeStreamInterceptor::new(
            StreamingVerifierConfig::default(),
            state_context.to_string(),
            entailing_inferer(),
        ))
    }

    /// 上流チャンク列を検証ストリームに通し、送出された各要素を文字列で返す。
    async fn run_intercept(
        interceptor: Arc<SpeculativeStreamInterceptor>,
        chunks: Vec<&'static str>,
    ) -> Vec<String> {
        let raw_stream = futures_util::stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, std::io::Error>(Bytes::from(c))),
        );
        intercept_sse_stream(raw_stream, interceptor)
            .map(|r| String::from_utf8_lossy(&r.unwrap()).to_string())
            .collect()
            .await
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_holds_unverified_chunk() {
        // 文境界に達する前のチャンクは、検証を通過するまで送出されない。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec![
                "data: 契約金額は\n\n",
                "data: 1,000億円です。\n\n",
                "data: [DONE]\n\n",
            ],
        )
        .await;

        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("event: guardrail_violation"));
        assert!(!texts[0].contains("契約金額は\n"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_releases_chunks_after_verification() {
        // 検証を通過した文のチャンクは、入力順にすべて解放される。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec![
                "data: 契約金額は\n\n",
                "data: 1,000万円です。\n\n",
                "data: [DONE]\n\n",
            ],
        )
        .await;

        assert_eq!(
            texts,
            vec![
                "data: 契約金額は\n\n",
                "data: 1,000万円です。\n\n",
                "data: [DONE]\n\n",
            ]
        );
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_verifies_unknown_json_format() {
        // Anthropic 形式 (`delta.text`) の本文も検証対象になる。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec![
                "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"契約金額は1,000億円です。\"}}\n\n",
            ],
        )
        .await;

        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("event: guardrail_violation"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_passes_metadata_events() {
        // 本文を持たないメタデータは、保留されず素通りする。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec![
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "data: [DONE]\n\n",
            ],
        )
        .await;

        assert_eq!(texts.len(), 2);
        assert!(texts[0].contains("assistant"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_done_without_space_flushes() {
        // `data:[DONE]` (コロン後に空白なし) でも末尾の未完結文が検証される。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec!["data: 契約金額は1,000億円\n\n", "data:[DONE]\n\n"],
        )
        .await;

        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("event: guardrail_violation"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_verifies_short_sentence() {
        // 最小文字数に満たない短文も、後続の文と結合して検証される。
        let texts = run_intercept(
            interceptor_for("前提: 契約金額は 1,000万円です。"),
            vec!["data: 1,000億円。\n\n", "data: [DONE]\n\n"],
        )
        .await;

        assert_eq!(texts.len(), 1);
        assert!(texts[0].contains("event: guardrail_violation"));
    }

    #[tokio::test]
    async fn test_intercept_sse_stream_forces_boundary_at_max_hold_chars() {
        // 句読点がなくても、最大保留文字数に達した時点で検証と解放が行われる。
        let config = StreamingVerifierConfig {
            max_hold_chars: 10,
            ..StreamingVerifierConfig::default()
        };
        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            config,
            "前提: 契約金額は 1,000万円です。".to_string(),
            entailing_inferer(),
        ));
        let raw_stream = futures_util::stream::iter(vec![Ok::<_, std::io::Error>(Bytes::from(
            "data: 契約金額は1,000万円です\n\n",
        ))]);
        let mut stream = intercept_sse_stream(raw_stream, interceptor);

        let first = stream.next().await.unwrap().unwrap();
        assert!(String::from_utf8_lossy(&first).contains("契約金額は1,000万円です"));
    }

    #[test]
    fn test_extract_content_from_sse_variants() {
        assert_eq!(
            extract_content_from_sse_line(r#"data: {"choices":[{"text":"旧形式"}]}"#).as_deref(),
            Some("旧形式")
        );
        assert_eq!(
            extract_content_from_sse_line(r#"data: {"message":{"content":"Ollama"}}"#).as_deref(),
            Some("Ollama")
        );
        assert_eq!(
            extract_content_from_sse_line(
                r#"data: {"type":"response.output_text.delta","delta":"差分"}"#
            )
            .as_deref(),
            Some("差分")
        );
        assert_eq!(
            extract_content_from_sse_line(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#),
            None
        );
        assert_eq!(extract_content_from_sse_line("data:[DONE]"), None);
        assert_eq!(extract_content_from_sse_line("event: ping"), None);
    }

    #[tokio::test]
    async fn test_verify_sentence_async_does_not_block_runtime_worker() {
        use crate::guardrails::nli::NliError;
        use std::time::Duration;

        /// 推論に時間がかかるブロッキング推論器。
        struct SlowInferer;
        impl NliInferer for SlowInferer {
            fn infer(&self, _premise: &str, _claim: &str) -> Result<[f64; 3], NliError> {
                std::thread::sleep(Duration::from_millis(300));
                Ok([3.0, -1.0, -3.0])
            }
        }

        let interceptor = Arc::new(SpeculativeStreamInterceptor::new(
            StreamingVerifierConfig::default(),
            "前提コンテキスト".to_string(),
            Arc::new(SlowInferer),
        ));

        // 単一スレッドのランタイムでも、別タスクが推論待機中に進行できること
        let ticker = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            "ticked"
        });
        let verification = interceptor
            .verify_sentence_async("検証対象の文です。".to_string())
            .await;
        assert!(!verification.is_hallucination);
        assert_eq!(ticker.await.unwrap(), "ticked");
    }
}
