//! # HTTP API サーバー起動コマンド
//!
//! TypeSafe AI Jev 互換 HTTP API サーバーを初期化し、
//! 指定されたモデルと Execution Provider でエンドポイントを提供する。

use std::path::PathBuf;

use crate::commands::session_config::SessionArgs;
use crate::error::CliError;
use sokuto_server::bootstrap::{
    ServerBootstrapConfig, StateCacheConfig, resolve_model_name, serve,
};
use sokuto_server::cors::CorsConfig;
use sokuto_server::env::parse_env_bool;
use sokuto_server::state::DEFAULT_MODEL_NAME;

/// サーバー起動オプション構造体。
#[derive(Debug, Clone, clap::Args, PartialEq, Eq)]
pub struct ServeArgs {
    /// バインド先ホストアドレス。
    #[arg(short = 'H', long, env = "SOKUTO_HOST", default_value = "0.0.0.0")]
    pub host: String,

    /// バインド先ポート番号。
    #[arg(short, long, env = "SOKUTO_PORT", default_value_t = 3000)]
    pub port: u16,

    /// モデルファイル格納ディレクトリ。
    #[arg(
        short,
        long,
        env = "SOKUTO_MODEL_DIR",
        default_value = "models/default"
    )]
    pub model_dir: PathBuf,

    /// 応答の `model` に返すモデル名。
    ///
    /// モデルディレクトリのパスとは独立に指定する。空白のみの場合は既定値を使う。
    #[arg(long, env = "SOKUTO_MODEL_NAME", default_value = DEFAULT_MODEL_NAME)]
    pub model_name: String,

    /// CORS で許可するオリジン(カンマ区切りまたは複数回指定、`*` で全許可)。
    ///
    /// 未指定の場合は CORS ヘッダを付与せず、同一オリジンからのアクセスのみを許す。
    #[arg(
        long = "cors-allowed-origin",
        env = "SOKUTO_CORS_ALLOWED_ORIGINS",
        value_delimiter = ','
    )]
    pub cors_allowed_origins: Vec<String>,

    /// ONNX Runtime セッション構成引数。
    #[command(flatten)]
    pub session: SessionArgs,
}

/// 起動オプションからサーバー起動設定を構築する。
///
/// CLI 引数で表現できない `SOKUTO_AUTO_HIERARCHICAL` と `SOKUTO_STATE_CACHE_*` は環境変数から読む。
///
/// # 引数
/// - `args`: サーバー起動構成パラメータ。
///
/// # エラー
/// - CORS 許可オリジンの形式が不正な場合に [`CliError::Config`] を返す。
fn build_bootstrap_config(args: &ServeArgs) -> Result<ServerBootstrapConfig, CliError> {
    let cors_config = CorsConfig::new(&args.cors_allowed_origins)
        .map_err(|err| CliError::Config(err.to_string()))?;

    let mut config = ServerBootstrapConfig::new(&args.model_dir);
    config.model_name = resolve_model_name(Some(&args.model_name));
    config.host = args.host.clone();
    config.port = args.port;
    config.session_config = args.session.build_config();
    config.cors_config = cors_config;
    config.auto_hierarchical = parse_env_bool(
        "SOKUTO_AUTO_HIERARCHICAL",
        std::env::var("SOKUTO_AUTO_HIERARCHICAL").ok().as_deref(),
    )
    .unwrap_or(false);
    config.state_cache = StateCacheConfig::from_env();
    Ok(config)
}

/// HTTP サーバー起動処理を実行する。
///
/// モデルのロードからバインド先の解決、サーバー実行までは [`sokuto_server::bootstrap::serve`] に委ねる。
///
/// # 引数
/// - `args`: サーバー起動構成パラメータ。
pub async fn run_serve(args: ServeArgs) -> Result<(), CliError> {
    let config = build_bootstrap_config(&args)?;

    tracing::info!(
        "sokuto サーバーを起動します (モデル: {}, アドレス: {}:{}, セッションプール数: {})...",
        args.model_dir.display(),
        args.host,
        args.port,
        args.session.pool_size
    );

    serve(config).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serve_args_enable_mem_arena() {
        let args_default = ServeArgs {
            host: "0.0.0.0".to_string(),
            port: 3000,
            model_dir: PathBuf::from("models/default"),
            model_name: DEFAULT_MODEL_NAME.to_string(),
            cors_allowed_origins: Vec::new(),
            session: SessionArgs {
                pool_size: 1,
                provider: None,
                intra_threads: None,
                inter_threads: None,
                no_mem_arena: false,
            },
        };
        assert!(
            args_default.session.enable_mem_arena(),
            "デフォルトでメモリアリーナが有効であることの検証に成功。"
        );

        let args_no_arena = ServeArgs {
            session: SessionArgs {
                no_mem_arena: true,
                ..args_default.session
            },
            ..args_default
        };
        assert!(
            !args_no_arena.session.enable_mem_arena(),
            "no_mem_arena 有効時にメモリアリーナが無効化されることの検証に成功。"
        );

        let session_config = args_no_arena.session.build_config();
        assert!(
            !session_config.enable_mem_arena,
            "SessionConfig にメモリアリーナ無効化が正しく伝播することの検証に成功。"
        );
    }

    #[test]
    fn test_build_bootstrap_config_モデル名の反映と空白のみの値の既定値への補正に成功() {
        let args = ServeArgs {
            host: "127.0.0.1".to_string(),
            port: 3000,
            model_dir: PathBuf::from("models/custom"),
            model_name: " sokuto-ja-310m-int8 ".to_string(),
            cors_allowed_origins: Vec::new(),
            session: SessionArgs {
                pool_size: 1,
                provider: None,
                intra_threads: None,
                inter_threads: None,
                no_mem_arena: false,
            },
        };
        let config = build_bootstrap_config(&args).unwrap();
        // モデルディレクトリのパスは名前に使わない。
        assert_eq!(config.model_name, "sokuto-ja-310m-int8");

        let blank = ServeArgs {
            model_name: "  ".to_string(),
            ..args
        };
        let config = build_bootstrap_config(&blank).unwrap();
        assert_eq!(config.model_name, DEFAULT_MODEL_NAME);
    }
}
