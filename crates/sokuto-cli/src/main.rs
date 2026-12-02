//! # sokuto-cli
//!
//! Sokuto のコマンドライン運用・管理・性能検証ツール。
//!
//! ## 概要
//! - HTTP API サーバーの起動 (`serve`)。
//! - インプロセス推論レイテンシ・スループット測定 (`benchmark`)。
//! - ONNX INT8 PTQ (Post-Training Quantization) 量子化 (`quantize`)。
//! - OpenAPI 3.1 仕様書の静的エクスポート (`export-openapi`)。

use std::process::ExitCode;

use clap::Parser;
use sokuto_cli::commands::benchmark::run_benchmark;
use sokuto_cli::commands::export_openapi::run_export_openapi;
use sokuto_cli::commands::healthcheck::run_healthcheck;
use sokuto_cli::commands::quantize::run_quantize;
use sokuto_cli::commands::serve::run_serve;
use sokuto_cli::{Cli, CliError, Commands, init_tracing};
use sokuto_server::bootstrap::write_fatal_error;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();

    let cli = Cli::parse();

    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // 標準エラー出力に書けない場合も、終了コードで失敗を伝える。
            let _ = write_fatal_error(&mut std::io::stderr(), &error);
            ExitCode::FAILURE
        }
    }
}

/// サブコマンドを実行する。
///
/// # Errors
/// - サブコマンドが失敗した場合は、その [`CliError`] を返す。`main` が説明を標準エラー出力に書く。
async fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Commands::ExportOpenapi { output } => {
            run_export_openapi(output)?;
        }
        Commands::Healthcheck(args) => {
            run_healthcheck(args).await?;
        }
        Commands::Serve(args) => {
            run_serve(args).await?;
        }
        Commands::Benchmark(args) => {
            // CPU バウンドな計算ループをワーカースレッドのブロッキングから分離
            tokio::task::spawn_blocking(move || run_benchmark(args)).await??;
        }
        Commands::Quantize(args) => {
            tokio::task::spawn_blocking(move || run_quantize(args)).await??;
        }
    }

    Ok(())
}
