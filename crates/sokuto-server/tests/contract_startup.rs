//! # サーバー起動時の契約判定テスト
//!
//! 最小の ONNX モデルとトークナイザーを置いたモデルディレクトリから `AppState` を構築し、
//! 旧構成 (契約 v1) のモデルの拒否と、分離構成だけが拒否された場合の起動構成を検証する。
//! 実モデルは使わない。

#[path = "../../sokuto-runtime/tests/support/minimal_onnx.rs"]
mod minimal_onnx;

use std::path::{Path, PathBuf};

use minimal_onnx::build_model;
use sokuto_core::error::CoreError;
use sokuto_runtime::engine::SessionConfig;
use sokuto_runtime::error::RuntimeError;
use sokuto_server::bootstrap::{BootstrapError, ServerBootstrapConfig};
use sokuto_server::state::AppState;

/// 旧構成の入力テンソル名一覧。
const V1_INPUTS: [&str; 3] = ["input_ids", "attention_mask", "op_indices"];

/// 質問の型の入力を持つ構成の入力テンソル名一覧。
const V2_INPUTS: [&str; 4] = ["input_ids", "attention_mask", "op_indices", "question_type"];

/// 分離構成の質問側モデルが持つ、質問の型を除いた入力テンソル名一覧。
const QUERY_INPUTS: [&str; 5] = [
    "state_hidden_states",
    "state_mask",
    "query_ids",
    "query_mask",
    "op_indices",
];

/// `[OP]` マーカーだけを特殊トークンに持つ、最小のトークナイザー定義。
const MINIMAL_TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 1, "content": "[OP]", "single_word": false, "lstrip": false, "rstrip": false,
     "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[OP]": 1}, "unk_token": "[UNK]"}
}"#;

/// テストごとに使い捨てるモデルディレクトリ。破棄するときに削除する。
struct ModelDir(PathBuf);

impl ModelDir {
    /// 単一モデルとトークナイザーを置いたディレクトリを作る。
    fn new(label: &str, single_model: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "sokuto_startup_contract_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("モデルディレクトリの作成に成功すること。");
        let dir = Self(path);
        dir.write("model.onnx", single_model);
        dir.write("tokenizer.json", MINIMAL_TOKENIZER.as_bytes());
        dir
    }

    /// ディレクトリにファイルを書き込む。
    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).expect("ファイルの書き込みに成功すること。");
    }

    /// 質問側が旧構成の分離モデルを追加する。
    fn with_v1_dual_models(self) -> Self {
        self.write("state_encoder.onnx", &build_model(&V1_INPUTS, None));
        self.write("query_evaluator.onnx", &build_model(&QUERY_INPUTS, None));
        self
    }

    /// ディレクトリのパス。
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 互換フラグを指定して、CPU だけを使う起動設定で `AppState` を構築する。
fn load_state(dir: &ModelDir, allow_contract_v1: bool) -> Result<AppState, BootstrapError> {
    let mut config = ServerBootstrapConfig::new(dir.path());
    config.session_config = SessionConfig::cpu_only().with_allow_contract_v1(allow_contract_v1);
    AppState::from_model_dir(&config)
}

#[test]
fn test_from_model_dir_rejects_v1_model_without_compat_flag() {
    let dir = ModelDir::new("single_v1", &build_model(&V1_INPUTS, None));

    match load_state(&dir, false) {
        Err(BootstrapError::Runtime(RuntimeError::Core(CoreError::ContractV1NotAllowed))) => {}
        Err(other) => panic!("契約以外のエラーで失敗: {other}"),
        Ok(_) => panic!("旧構成のモデルの拒否に失敗。"),
    }

    let state = load_state(&dir, true).expect("互換フラグでの起動に成功すること。");
    assert!(state.backend.dual().is_none());
}

/// 分離モデルだけが旧構成の場合は、単一モデル構成で起動する。互換フラグがあれば分離モデルも使う。
#[test]
fn test_from_model_dir_falls_back_to_single_when_only_dual_model_is_v1() {
    let dir = ModelDir::new("dual_v1", &build_model(&V2_INPUTS, Some("2.0"))).with_v1_dual_models();

    let rejected = load_state(&dir, false).expect("単一モデル構成での起動に成功すること。");
    assert!(
        rejected.backend.dual().is_none(),
        "旧構成の分離モデルの除外に失敗。"
    );

    let allowed = load_state(&dir, true).expect("互換フラグでの起動に成功すること。");
    assert!(
        allowed.backend.dual().is_some(),
        "旧構成の分離モデルの読み込みに失敗。"
    );
}
