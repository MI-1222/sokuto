//! # sokuto-server スタンドアロン実行バイナリ
//!
//! Jev を参考にした形式の HTTP API サーバーを起動するためのエントリーポイント。
//! 設定は環境変数から読み取り、起動処理は [`sokuto_server::bootstrap`] に委ねる。

use sokuto_server::bootstrap::{ServerBootstrapConfig, serve};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // 構造化ログトレーシングの初期化
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "sokuto_server=info,tower_http=info".into()),
        )
        .init();

    tracing::info!(
        "sokuto-server v{} の起動準備を開始します...",
        sokuto_server::version()
    );

    let config = ServerBootstrapConfig::from_env()?;
    serve(config).await?;

    Ok(())
}
