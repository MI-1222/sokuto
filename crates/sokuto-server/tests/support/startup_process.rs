//! # 起動の失敗と起動時のログを、実行ファイルを動かして確かめるための補助
//!
//! 最小の ONNX モデルとトークナイザーを置いたモデルディレクトリを作り、サーバーの実行ファイルを
//! 子プロセスとして起動する。`sokuto-server` と `sokuto` (CLI) の統合テストから `#[path]` で取り込む。
//! `minimal_onnx` モジュールを、取り込む側で `mod minimal_onnx;` として宣言しておく。

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use super::minimal_onnx::build_model;

/// 旧構成 (契約 v1) の入力テンソル名一覧。
pub const V1_INPUTS: [&str; 3] = ["input_ids", "attention_mask", "op_indices"];

/// 互換フラグで旧構成を読み込んだときに、ランタイムが出す警告の文言。
pub const CONTRACT_V1_WARNING: &str = "互換フラグにより、契約 v1 (旧構成) のモデルを読み込みます。";

/// HTTP サーバーが待ち受けを始める直前に出るログの文言。
pub const SERVER_STARTING_LOG: &str = "HTTP サーバーを起動します";

/// 処理を止めたエラーを書いた行の先頭。
pub const FATAL_ERROR_PREFIX: &str = "エラー: ";

/// 失敗で終わったときの終了コード (`std::process::ExitCode::FAILURE`)。
pub const FAILURE_EXIT_CODE: i32 = 1;

/// 起動完了のログを待つ時間の上限。
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);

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
pub struct ModelDir(PathBuf);

impl ModelDir {
    /// 旧構成の単一モデルとトークナイザーを置いたディレクトリを作る。
    pub fn v1(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "sokuto_startup_process_{label}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("モデルディレクトリの作成に成功すること。");
        std::fs::write(path.join("model.onnx"), build_model(&V1_INPUTS, None))
            .expect("モデルの書き込みに成功すること。");
        std::fs::write(path.join("tokenizer.json"), MINIMAL_TOKENIZER)
            .expect("トークナイザーの書き込みに成功すること。");
        Self(path)
    }

    /// ディレクトリのパス。
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 存在しないモデルディレクトリのパスを返す。
pub fn missing_model_dir(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "sokuto_startup_process_missing_{label}_{}",
        std::process::id()
    ))
}

/// 実行ファイルのコマンドを、テストの環境に左右されない形で作る。
///
/// 親プロセスの `SOKUTO_` で始まる環境変数と `RUST_LOG` を外し、ONNX Runtime の送信を止める。
pub fn isolated_command(program: &str) -> Command {
    let mut command = Command::new(program);
    for (name, _) in std::env::vars() {
        if name.starts_with("SOKUTO_") || name == "RUST_LOG" {
            command.env_remove(name);
        }
    }
    command.env("ORT_DISABLE_TELEMETRY", "1");
    command
}

/// コマンドを最後まで実行し、出力を返す。
pub fn run_to_end(mut command: Command) -> Output {
    command
        .stdin(Stdio::null())
        .output()
        .expect("実行ファイルの起動に成功すること。")
}

/// 標準出力と標準エラー出力を 1 つの文字列にする。
pub fn combined_output(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// 処理を止めたエラーとして、標準エラー出力に書かれた行 (`エラー: ` で始まる行) を返す。
pub fn fatal_error_lines(output: &Output) -> Vec<String> {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter(|line| line.starts_with(FATAL_ERROR_PREFIX))
        .map(str::to_owned)
        .collect()
}

/// 失敗で終わったことを確かめる。パニック (終了コード 101) やシグナルによる終了と区別する。
pub fn assert_failure_exit(output: &Output) {
    assert_eq!(
        output.status.code(),
        Some(FAILURE_EXIT_CODE),
        "失敗の終了コードでの終了に失敗。出力:\n{}",
        combined_output(output)
    );
}

/// サーバーを起動し、待ち受けの直前のログが出るまでの標準出力の行を集めてから止める。
///
/// 起動完了のログが出ないまま終了するか、上限の時間を過ぎた場合は、集めた行を添えて失敗する。
pub fn lines_until_server_starts(mut command: Command) -> Vec<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("実行ファイルの起動に成功すること。");
    let (sender, receiver) = mpsc::channel();
    forward_lines(&mut child, sender);

    let mut lines = Vec::new();
    let result = loop {
        match receiver.recv_timeout(STARTUP_TIMEOUT) {
            Ok(line) => {
                let started = line.contains(SERVER_STARTING_LOG);
                lines.push(line);
                if started {
                    break Ok(());
                }
            }
            Err(error) => break Err(error),
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    if let Err(error) = result {
        panic!(
            "起動完了のログを待てずに失敗 ({error})。出力:\n{}",
            lines.join("\n")
        );
    }
    lines
}

/// 子プロセスの標準出力と標準エラー出力を、行ごとに送り手へ流す。
fn forward_lines(child: &mut Child, sender: mpsc::Sender<String>) {
    let stdout = child.stdout.take().expect("標準出力を受け取れること。");
    let stderr = child
        .stderr
        .take()
        .expect("標準エラー出力を受け取れること。");
    let stderr_sender = sender.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if stderr_sender.send(line).is_err() {
                break;
            }
        }
    });
}
