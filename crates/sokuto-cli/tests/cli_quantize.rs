//! # CLI 量子化統合テスト
//!
//! `sokuto quantize` による動的 INT8 PTQ 量子化と
//! 成果物バンドルの生成、および Rust ランタイムでのロード可能性を検証する。
//!
//! 実モデルの量子化は、`models/default` と、そのエクスポート元のチェックポイントが必要である。
//! チェックポイントのディレクトリを環境変数 `SOKUTO_QUANTIZE_CHECKPOINT` で指定した場合だけ実行する。

use std::fs;
use std::path::PathBuf;

use sokuto_cli::commands::quantize::{QuantizeArgs, run_quantize};
use sokuto_runtime::engine::{InferenceEngine, SessionConfig};

/// 実モデルの量子化に使うチェックポイントのディレクトリを指定する環境変数名。
const CHECKPOINT_ENV: &str = "SOKUTO_QUANTIZE_CHECKPOINT";

#[test]
fn test_run_quantize_bundle_generation() {
    let Some(checkpoint) = std::env::var_os(CHECKPOINT_ENV).map(PathBuf::from) else {
        eprintln!(
            "スキップ: 環境変数 {CHECKPOINT_ENV} が未指定のため、実モデルの量子化を行いません。"
        );
        return;
    };

    let project_root = {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(parent) = manifest_dir.parent() {
            if let Some(root) = parent.parent() {
                root.to_path_buf()
            } else {
                manifest_dir.clone()
            }
        } else {
            manifest_dir.clone()
        }
    };
    let model_dir = if PathBuf::from("models/default").exists() {
        PathBuf::from("models/default")
    } else if project_root.join("models/default").exists() {
        project_root.join("models/default")
    } else {
        PathBuf::from("models/default")
    };

    if !model_dir.exists() || !model_dir.join("model.onnx").exists() {
        eprintln!(
            "スキップ: models/default/model.onnx が存在しません (検索パス: {}).",
            model_dir.display()
        );
        return;
    }

    let temp_output_dir = std::env::temp_dir().join("sokuto_test_quantized_bundle");
    if temp_output_dir.exists() {
        let _ = fs::remove_dir_all(&temp_output_dir);
    }

    let args = QuantizeArgs {
        model_dir,
        output_dir: temp_output_dir.clone(),
        checkpoint,
        per_channel: true,
        verify: true,
        script_path: None,
    };

    let result = run_quantize(args);
    assert!(result.is_ok(), "量子化処理が正常に完了すること。");

    // 成果物ファイルの存在検証
    let quant_model = temp_output_dir.join("model.onnx");
    let quant_tok = temp_output_dir.join("tokenizer.json");
    let quant_meta = temp_output_dir.join("quantize_metadata.json");

    assert!(quant_model.exists(), "量子化後 model.onnx が存在すること。");
    assert!(quant_tok.exists(), "tokenizer.json が複製されていること。");
    assert!(
        quant_meta.exists(),
        "quantize_metadata.json が生成されていること。"
    );

    // Rust 推論エンジンでのロード可能性スモークテスト (互換フラグ無し)
    let engine = InferenceEngine::new(&quant_model, SessionConfig::cpu_only());
    assert!(
        engine.is_ok(),
        "量子化モデルが InferenceEngine で初期化可能であること。"
    );

    // テスト後クリーンアップ (一時ディレクトリの削除)
    let _ = fs::remove_dir_all(&temp_output_dir);
}

#[test]
fn test_run_quantize_with_invalid_custom_script_path() {
    let temp_base = std::env::temp_dir().join("sokuto_test_invalid_script_env");
    let dummy_model_dir = temp_base.join("dummy_model");
    let temp_output_dir = temp_base.join("output");

    let _ = fs::create_dir_all(&dummy_model_dir);
    let _ = fs::write(dummy_model_dir.join("model.onnx"), b"dummy_onnx");
    let _ = fs::write(dummy_model_dir.join("tokenizer.json"), b"dummy_tok");

    let args = QuantizeArgs {
        model_dir: dummy_model_dir,
        output_dir: temp_output_dir,
        checkpoint: PathBuf::from("dummy_checkpoint"),
        per_channel: true,
        verify: true,
        script_path: Some(PathBuf::from("invalid/path/to/quantize.py")),
    };

    let result = run_quantize(args);
    let _ = fs::remove_dir_all(&temp_base);

    assert!(
        result.is_err(),
        "存在しないスクリプトパスを指定した場合はエラーとなること。"
    );
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("指定された量子化スクリプトが見つかりません"),
        "適切なエラーメッセージが返されること。"
    );
}

#[test]
fn test_run_quantize_with_missing_checkpoint_directory() {
    let temp_base = std::env::temp_dir().join("sokuto_test_missing_checkpoint_env");
    let dummy_model_dir = temp_base.join("dummy_model");
    let temp_output_dir = temp_base.join("output");
    let missing_checkpoint = temp_base.join("no_such_checkpoint");

    let _ = fs::create_dir_all(&dummy_model_dir);
    let _ = fs::write(dummy_model_dir.join("model.onnx"), b"dummy_onnx");
    let _ = fs::write(dummy_model_dir.join("tokenizer.json"), b"dummy_tok");

    let args = QuantizeArgs {
        model_dir: dummy_model_dir,
        output_dir: temp_output_dir,
        checkpoint: missing_checkpoint,
        per_channel: true,
        verify: true,
        script_path: None,
    };

    let result = run_quantize(args);
    let output_dir_created = temp_base.join("output").exists();
    let _ = fs::remove_dir_all(&temp_base);

    assert!(
        !output_dir_created,
        "チェックポイントを開けない場合は、出力先のディレクトリを作らないこと。"
    );
    let err_msg = result
        .expect_err("存在しないチェックポイントを指定した場合はエラーとなること。")
        .to_string();
    assert!(
        err_msg.contains("チェックポイントのディレクトリを開けません"),
        "チェックポイントの不在を示すエラーメッセージが返されること: {err_msg}"
    );
}
