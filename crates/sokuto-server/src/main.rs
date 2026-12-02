//! # sokuto-server スタンドアロン実行バイナリ
//!
//! Jev を参考にした形式の HTTP API サーバーを起動するためのエントリーポイント。
//! 設定は環境変数から読み取り、起動処理は [`sokuto_server::bootstrap`] に委ねる。
//! 起動に失敗した場合は、エラーの説明を標準エラー出力に書き、失敗の終了コードで終わる。

use std::process::ExitCode;

use sokuto_server::bootstrap::{
    DEFAULT_SERVER_LOG_FILTER, ServerBootstrapConfig, serve, write_fatal_error,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> ExitCode {
    // 構造化ログトレーシングの初期化
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| DEFAULT_SERVER_LOG_FILTER.into()),
        )
        .init();

    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // 標準エラー出力に書けない場合も、終了コードで失敗を伝える。
            let _ = write_fatal_error(&mut std::io::stderr(), error.as_ref());
            ExitCode::FAILURE
        }
    }
}

/// 環境変数から起動設定を読み、サーバーを起動する。
async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing::info!(
        "sokuto-server v{} の起動準備を開始します...",
        sokuto_server::version()
    );

    let config = ServerBootstrapConfig::from_env()?;
    serve(config).await?;

    Ok(())
}
