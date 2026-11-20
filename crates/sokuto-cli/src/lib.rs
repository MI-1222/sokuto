//! # sokuto-cli ライブラリクレート
//!
//! Sokuto CLI のコマンド実装および構成パラメータを提供する。

pub mod commands;
pub mod error;

pub use commands::benchmark::{BenchmarkArgs, BenchmarkScenario};
pub use commands::healthcheck::HealthcheckArgs;
pub use commands::quantize::QuantizeArgs;
pub use commands::serve::ServeArgs;
pub use commands::session_config::{ExecutionProviderArg, SessionArgs, SessionConfigArgs};
pub use error::CliError;

use clap::{Parser, Subcommand};
use std::path::PathBuf;

/// Sokuto CLI 管理ツールのコマンドライン引数定義。
#[derive(Debug, Parser)]
#[command(
    name = "sokuto",
    version,
    about = "TypeSafe AI の Jev を参考にした、非自己回帰型判断特化モデルの CLI ツール。"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// 利用可能なサブコマンド一覧。
#[derive(Debug, Subcommand, PartialEq, Eq)]
pub enum Commands {
    /// OpenAPI 3.1 仕様書を JSON 形式で出力する。
    ExportOpenapi {
        /// 出力先ファイルパス (省略時は標準出力)。
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Jev を参考にした形式の HTTP API サーバーを起動する。
    Serve(ServeArgs),

    /// サーバーエンドポイントの死活監視・準備状態確認を実行する。
    Healthcheck(HealthcheckArgs),

    /// インプロセスでの推論レイテンシおよびスループットを計測する。
    Benchmark(BenchmarkArgs),

    /// FP32 ONNX モデルに対して動的 INT8 PTQ 量子化を実行する。
    Quantize(QuantizeArgs),
}

/// 構造化ログトレーシング (`tracing_subscriber`) を初期化する。
///
/// 環境変数 `RUST_LOG` が設定されている場合はそのディレクティブを優先し、
/// 未指定の場合は sokuto 関連クレートおよび HTTP サーバーの標準ログレベル (info) を適用する。
/// すでにトレーサーが初期化されている場合は何もしない。
pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "sokuto=info,sokuto_cli=info,sokuto_core=info,sokuto_runtime=info,sokuto_server=info,tower_http=info".into()
            }),
        )
        .try_init();
}
