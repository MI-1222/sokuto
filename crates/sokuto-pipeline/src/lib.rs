//! # sokuto-pipeline
//!
//! ONNX Runtime に依存しない、推論の前後処理を提供するクレート。
//!
//! ## Overview
//!
//! - プロンプトの組み立てとトークナイズ ([`tokenizer`])。
//! - モデルに渡す系列長の補正 ([`padding`])。
//! - ロジットからの判定結果の算出と、確信度ゲーティング ([`gating`])。
//! - System 2 へ委ねる場合のプロンプトの構築 ([`escalation`])。
//!
//! ## Separation of Responsibilities
//!
//! モデルのフォワードパスは含まない。ネイティブでは `sokuto-runtime` が ONNX Runtime で実行する。
//! `wasm32-unknown-unknown` 向けにもビルドできるように、`ort` と非同期ランタイムには依存しない。

pub mod error;
pub mod escalation;
pub mod gating;
pub mod padding;
pub mod tokenizer;

pub use error::{PipelineError, Result};
pub use tokenizer::{
    BatchTokenizedQuestions, JevTokenizer, PackedTokenizedBatch, TokenizedQuestion,
};
