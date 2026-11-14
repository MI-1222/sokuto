//! # 投機的ストリーミング検証モジュール (SSE Realtime Interceptor)
//!
//! System 2 (上位 LLM) からの SSE (Server-Sent Events) ストリーミングレスポンスに対し、
//! 句読点 (「。」「\n」「！」「？」) 単位でリアルタイムに文境界をバッファリングし、
//! 投機的 NLI ハルシネーション検証を並行して実行する。
//! 不整合を検知した瞬間、ダウンストリームへの送信を即時切断し、安全なエラー・置換メッセージを
//! 注入して安全にコネクションをクローズする。

use std::sync::Arc;

use bytes::Bytes;
use futures_util::Stream;
use futures_util::stream::BoxStream;

use crate::guardrails::nli::{
    HallucinationVerificationResult, HallucinationVerifierConfig, NliInferer,
    verify_claim_with_inferer,
};

/// 文境界区切り文字。
pub const SENTENCE_DELIMITERS: &[char] = &['。', '\n', '！', '？', '!', '?'];

/// ストリーミング遮断時の置換メッセージ。
pub const TERMINATION_REPLACEMENT_MESSAGE: &str =
    "\n[安全基準に基づき生成を中断しました。事実整合性エラーを検知しました]";

/// ストリーミング検証設定。
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingVerifierConfig {
    /// ストリーミング検証を有効にするか。
    pub enabled: bool,
    /// 文境界の最小文字数 (極端に短い助詞などの細切れ分割を抑止、デフォルト: 6)。
    pub min_sentence_chars: usize,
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
            replacement_message: TERMINATION_REPLACEMENT_MESSAGE.to_string(),
            verifier_config: HallucinationVerifierConfig::default(),
        }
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

/// SSE の data ペイロードからテキスト本文を抽出する簡易ヘルパー。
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

    if let Ok(v) = serde_json::from_str::<serde_json::Value>(data_body) {
        if let Some(content) = v
            .pointer("/choices/0/delta/content")
            .and_then(|c| c.as_str())
        {
            return Some(content.to_string());
        }
        if let Some(text) = v.get("text").and_then(|t| t.as_str()) {
            return Some(text.to_string());
        }
        return None;
    }

    // JSON 形式でない場合は、プレーンテキスト形式の SSE とみなして本文を返却する。
    Some(data_body.to_string())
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
        verify_claim_with_inferer(
            self.nli_inferer.as_ref(),
            &self.state_context,
            sentence,
            &self.config.verifier_config,
        )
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

/// SSE ストリームをインターセプトし、文境界ごとの投機的ハルシネーション検証とサーキットブレークを行う。
///
/// ハルシネーションを検知した場合は、安全な置換エラーイベントを注入してストリームを遮断する。
pub fn intercept_sse_stream<S, E>(
    stream: S,
    interceptor: Arc<SpeculativeStreamInterceptor>,
) -> BoxStream<'static, Result<Bytes, E>>
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    use futures_util::StreamExt;

    struct StreamState<E> {
        stream: BoxStream<'static, Result<Bytes, E>>,
        byte_buffer: Vec<u8>,
        line_buffer: String,
        sentence_buffer: SentenceChunkBuffer,
        interceptor: Arc<SpeculativeStreamInterceptor>,
        terminated: bool,
        eof_reached: bool,
    }

    let init_state = StreamState {
        stream: Box::pin(stream),
        byte_buffer: Vec::new(),
        line_buffer: String::new(),
        sentence_buffer: SentenceChunkBuffer::new(),
        interceptor,
        terminated: false,
        eof_reached: false,
    };

    futures_util::stream::unfold(init_state, |mut state| async move {
        if state.terminated || state.eof_reached {
            return None;
        }

        match state.stream.next().await {
            Some(Ok(bytes)) => {
                state.byte_buffer.extend_from_slice(&bytes);
                let decoded_text = drain_valid_utf8(&mut state.byte_buffer);
                state.line_buffer.push_str(&decoded_text);

                let mut sentences_to_verify = Vec::new();
                while let Some(idx) = state.line_buffer.find('\n') {
                    let line = state.line_buffer[..idx].trim_end_matches('\r').to_string();
                    state.line_buffer.drain(..=idx);

                    if let Some(content) = extract_content_from_sse_line(&line) {
                        let drained = state.sentence_buffer.push_and_drain_sentences(
                            &content,
                            state.interceptor.config.min_sentence_chars,
                        );
                        sentences_to_verify.extend(drained);
                    } else if line.trim() == "data: [DONE]"
                        && let Some(remaining) = state.sentence_buffer.flush()
                    {
                        sentences_to_verify.push(remaining);
                    }
                }

                for sentence in sentences_to_verify {
                    let verification = state.interceptor.verify_sentence(&sentence);
                    if verification.is_hallucination {
                        state.terminated = true;
                        let err_reason = verification
                            .reason
                            .unwrap_or_else(|| "事実不整合".to_string());
                        let err_bytes = state.interceptor.build_error_event_bytes(&err_reason);
                        return Some((Ok(err_bytes), state));
                    }
                }

                Some((Ok(bytes), state))
            }
            Some(Err(e)) => {
                state.terminated = true;
                Some((Err(e), state))
            }
            None => {
                state.eof_reached = true;

                // 未完了バイト列があれば可能な限り回収
                if !state.byte_buffer.is_empty() {
                    let remaining_bytes = std::mem::take(&mut state.byte_buffer);
                    state
                        .line_buffer
                        .push_str(&String::from_utf8_lossy(&remaining_bytes));
                }

                let mut sentences_to_verify = Vec::new();
                if !state.line_buffer.is_empty() {
                    let line = std::mem::take(&mut state.line_buffer);
                    let trimmed_line = line.trim_end_matches('\r');
                    if let Some(content) = extract_content_from_sse_line(trimmed_line) {
                        let drained = state.sentence_buffer.push_and_drain_sentences(
                            &content,
                            state.interceptor.config.min_sentence_chars,
                        );
                        sentences_to_verify.extend(drained);
                    }
                }

                if let Some(remaining) = state.sentence_buffer.flush() {
                    sentences_to_verify.push(remaining);
                }

                for sentence in sentences_to_verify {
                    let verification = state.interceptor.verify_sentence(&sentence);
                    if verification.is_hallucination {
                        state.terminated = true;
                        let err_reason = verification
                            .reason
                            .unwrap_or_else(|| "事実不整合".to_string());
                        let err_bytes = state.interceptor.build_error_event_bytes(&err_reason);
                        return Some((Ok(err_bytes), state));
                    }
                }

                None
            }
        }
    })
    .boxed()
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

        // 終端 flush でハルシネーションが検知され、エラーイベントが返却されること
        assert_eq!(texts.len(), 2);
        assert!(texts[0].contains("契約金額は1,000億円"));
        assert!(texts[1].contains("event: guardrail_violation"));
    }
}
