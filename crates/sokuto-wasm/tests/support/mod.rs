//! # テスト共通の定義

use sokuto_wasm::SokutoPipeline;

/// `[OP]` マーカーだけを特殊トークンに持つ、最小のトークナイザー定義。
pub const MINIMAL_TOKENIZER: &str = r#"{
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

/// 全ての温度が 1 の較正設定。
pub const CALIBRATION: &str =
    r#"{"version": "1.0", "default_temperature": 1.0, "temperature_map": {}}"#;

/// 最小のトークナイザーを持つ実行器を作る。
// このファイルを取り込むテストのうち、別の較正設定を使うものは呼ばない。
#[allow(dead_code)]
pub fn pipeline() -> SokutoPipeline {
    SokutoPipeline::new(MINIMAL_TOKENIZER, CALIBRATION).expect("実行器の作成に失敗。")
}
