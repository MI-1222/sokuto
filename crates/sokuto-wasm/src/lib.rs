//! # sokuto-wasm
//!
//! ブラウザで推論するための、前処理と後処理の API を提供するクレート。
//!
//! ## Overview
//!
//! 呼び出し側の JavaScript は、次の順に使う。モデルのフォワードパスは、onnxruntime-web などで JavaScript が実行する。
//!
//! 1. `tokenizer.json` と `calibration.json` の内容から、[`SokutoPipeline`] を 1 回だけ作る。
//! 2. [`SokutoPipeline::prepare`] で、質問ごとのモデル入力を得る。
//! 3. 質問ごとにフォワードパスを実行し、`logits` を質問の順に連結する。
//! 4. [`SokutoPipeline::finish`] で、判定結果を得る。
//!
//! ## Separation of Responsibilities
//!
//! 判定の計算は `sokuto-pipeline` と `sokuto-core` が持つ。本クレートは、入力の検査と受け渡しだけを担う。
//! `wasm-bindgen` の公開層は `wasm32` 向けのビルドにだけ含め、本体はネイティブのテストで確かめる。
//!
//! ## Compatibility
//!
//! 判定の基準は、前処理ガードレールを無効にし、単一モデルで推論する構成の `sokuto-server` とする。
//! `sokuto serve` にはガードレールを無効にする指定が無く、この構成はライブラリの API で組み立てた場合にだけ得られる。
//! 本クレートは次の処理を持たないため、`sokuto serve` とは結果が変わることがある。
//!
//! - ガードレール。State の書き換え (構造化 State の整形、計算の注記の追加)、基準時刻の付加、特殊トークンの無害化、
//!   禁止語と上限の検査、二峰性分布の検査など。
//! - 階層ルーティング。モデルのディレクトリに `hierarchical_mapping.json` がある場合、サーバーは条件を満たす
//!   候補の多い Choice を 2 段階で推論する。
//! - リクエストの `gating`。

pub mod error;
pub mod pipeline;

#[cfg(target_arch = "wasm32")]
mod bindings;

pub use error::{Result, WasmError};
pub use pipeline::{
    JudgeOutput, MAX_CHOICE_CANDIDATES, PreparedRequest, QuestionInput, SokutoPipeline,
};
