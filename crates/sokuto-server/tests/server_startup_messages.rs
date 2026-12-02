//! # `sokuto-server` の起動時の表示のテスト
//!
//! 実行ファイルを子プロセスとして起動し、利用者が見る出力を確かめる。
//! 起動に失敗した場合はエラーの説明 (`Display`) が出て、型の名前 (`Debug`) が出ないこと、
//! 互換フラグで旧構成のモデルを読み込んだ場合は、既定のログの設定で警告が見えることを検証する。
//! 実モデルは使わない。

#[path = "../../sokuto-runtime/tests/support/minimal_onnx.rs"]
mod minimal_onnx;
#[path = "support/startup_process.rs"]
mod startup_process;

use std::process::Command;

use startup_process::{
    CONTRACT_V1_WARNING, ModelDir, assert_failure_exit, combined_output, fatal_error_lines,
    isolated_command, lines_until_server_starts, missing_model_dir, run_to_end,
};

/// `sokuto-server` を、ポートを自動で選ぶ設定で起動するコマンドを作る。
fn server_command(model_dir: &std::path::Path) -> Command {
    let mut command = isolated_command(env!("CARGO_BIN_EXE_sokuto-server"));
    command
        .env("SOKUTO_MODEL_DIR", model_dir)
        .env("SOKUTO_HOST", "127.0.0.1")
        .env("SOKUTO_PORT", "0")
        .env("SOKUTO_PROVIDER", "cpu");
    command
}

#[test]
fn test_server_rejecting_v1_model_shows_compat_flag_guidance() {
    let dir = ModelDir::v1("server_reject");

    let output = run_to_end(server_command(dir.path()));
    let text = combined_output(&output);
    let errors = fatal_error_lines(&output);

    assert_failure_exit(&output);
    assert!(
        errors.iter().any(|line| {
            line.contains("--allow-contract-v1") && line.contains("SOKUTO_ALLOW_CONTRACT_V1=1")
        }),
        "標準エラー出力への互換フラグの案内の表示に失敗。出力:\n{text}"
    );
    assert!(
        !text.contains("ContractV1NotAllowed"),
        "エラーが型の名前で表示された。出力:\n{text}"
    );
}

#[test]
fn test_server_missing_model_dir_shows_readable_error() {
    let missing = missing_model_dir("server");

    let output = run_to_end(server_command(&missing));
    let text = combined_output(&output);
    let errors = fatal_error_lines(&output);

    assert_failure_exit(&output);
    assert!(
        errors
            .iter()
            .any(|line| line.contains(&missing.display().to_string())),
        "標準エラー出力へのモデルディレクトリのパスの表示に失敗。出力:\n{text}"
    );
    assert!(
        !text.contains("InvalidModelDir("),
        "エラーが型の名前で表示された。出力:\n{text}"
    );
}

#[test]
fn test_server_loading_v1_model_with_compat_flag_shows_warning_by_default() {
    let dir = ModelDir::v1("server_allow");
    let mut command = server_command(dir.path());
    command.env("SOKUTO_ALLOW_CONTRACT_V1", "1");

    let lines = lines_until_server_starts(command);

    assert!(
        lines.iter().any(|line| line.contains(CONTRACT_V1_WARNING)),
        "既定のログの設定での警告の表示に失敗。出力:\n{}",
        lines.join("\n")
    );
}
