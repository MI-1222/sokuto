//! # sokuto-server スタンドアロン実行バイナリ
//!
//! Jev 互換 HTTP API サーバーを起動するためのエントリーポイント。

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_runtime::engine::{InferenceEngine, SessionConfig};
use sokuto_runtime::tokenizer::JevTokenizer;
use sokuto_server::cors::{CORS_ALLOWED_ORIGINS_ENV, CorsConfig};
use sokuto_server::metrics::setup_metrics_recorder;
use sokuto_server::state::AppState;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// セッションプール数の既定値。
const DEFAULT_POOL_SIZE: usize = 2;

/// 環境変数の文字列を `T` として解釈する。
///
/// 未設定の場合は `None` を返す。解釈できない値が指定された場合は、
/// 設定ミスに気づけるよう警告ログを出力したうえで `None` を返す。
/// 呼び出し側は `None` を既定値へのフォールバックとして扱う。
///
/// # 引数
/// - `name`: 環境変数名。警告ログに使用する。
/// - `raw`: 環境変数の値。未設定の場合は `None`。
fn parse_env_value<T: FromStr>(name: &str, raw: Option<&str>) -> Option<T> {
    let raw = raw?;
    match raw.parse::<T>() {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!("環境変数 {name} の値 `{raw}` を解釈できないため、既定値を使用します。");
            None
        }
    }
}

/// 環境変数 `name` を読み取り、`T` として解釈する。
///
/// 解釈の挙動は [`parse_env_value`] に従う。
fn read_env_parsed<T: FromStr>(name: &str) -> Option<T> {
    parse_env_value(name, std::env::var(name).ok().as_deref())
}

/// 環境変数 `SOKUTO_POOL_SIZE` の文字列からセッションプール数を決定する。
///
/// 未設定またはパース不能な場合は [`DEFAULT_POOL_SIZE`] を返す。
/// `0` が指定された場合は、セッションを 1 つも持てなくなるため `1` に補正する。
///
/// # 引数
/// - `raw`: 環境変数の値。未設定の場合は `None`。
fn resolve_pool_size(raw: Option<&str>) -> usize {
    parse_env_value("SOKUTO_POOL_SIZE", raw)
        .unwrap_or(DEFAULT_POOL_SIZE)
        .max(1)
}

/// モデルディレクトリと必須成果物 (`model.onnx`, `tokenizer.json`) の存在を検証する。
///
/// ONNX セッションプールの構築は高コストなため、構築前に欠落を検知して Fast-Fail する。
///
/// # 引数
/// - `model_dir`: モデルディレクトリのパス。
///
/// # エラー
/// - ディレクトリまたは必須ファイルが存在しない場合に、対象パスを含むメッセージを返す。
fn validate_model_files(model_dir: &Path) -> Result<(), String> {
    if !model_dir.is_dir() {
        return Err(format!(
            "モデルディレクトリが存在しません: {}。",
            model_dir.display()
        ));
    }
    for file_name in ["model.onnx", "tokenizer.json"] {
        let path = model_dir.join(file_name);
        if !path.is_file() {
            return Err(format!(
                "必須モデルファイルが見つかりません: {}。",
                path.display()
            ));
        }
    }
    Ok(())
}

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

    // Prometheus レコーダーのセットアップ
    let prometheus_handle = match setup_metrics_recorder() {
        Ok(handle) => {
            tracing::info!("Prometheus メトリクスレコーダーを初期化しました。");
            Some(handle)
        }
        Err(err) => {
            tracing::warn!("Prometheus メトリクス初期化をスキップしました: {err}");
            None
        }
    };

    // モデルディレクトリの解決
    let model_dir = std::env::var("SOKUTO_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models/default"));

    tracing::info!("モデル格納ディレクトリ: {}", model_dir.display());

    validate_model_files(&model_dir)?;

    let onnx_path = model_dir.join("model.onnx");
    let tok_path = model_dir.join("tokenizer.json");
    let calib_path = model_dir.join("calibration.json");

    let pool_size = resolve_pool_size(std::env::var("SOKUTO_POOL_SIZE").ok().as_deref());

    let intra_threads = read_env_parsed::<usize>("SOKUTO_INTRA_THREADS");
    let inter_threads = read_env_parsed::<usize>("SOKUTO_INTER_THREADS").or(Some(1));

    let session_config = SessionConfig {
        pool_size,
        intra_threads,
        inter_threads,
        ..Default::default()
    };

    tracing::info!("ONNX Runtime セッションプールを構築中 (プール数: {pool_size})...");
    let engine = Arc::new(InferenceEngine::new(&onnx_path, session_config.clone())?);

    tracing::info!("高速トークナイザーを読み込み中...");
    let tokenizer = Arc::new(JevTokenizer::from_file(&tok_path)?);

    let calib_config = if calib_path.exists() {
        tracing::info!("事後較正パラメータを読み込み中: {}", calib_path.display());
        let calib_json = std::fs::read_to_string(&calib_path)?;
        Arc::new(CalibrationConfig::from_json_str(&calib_json)?)
    } else {
        tracing::warn!("calibration.json が見つからないため、デフォルト較正値を使用します。");
        Arc::new(CalibrationConfig::default())
    };

    let gating_config = calib_config.gating_config();

    // 未設定なら同一オリジンのみ。形式不正は設定ミスに気づけるよう起動時に失敗させる。
    let cors_config = match std::env::var(CORS_ALLOWED_ORIGINS_ENV) {
        Ok(raw) => CorsConfig::from_csv(&raw)?,
        Err(_) => CorsConfig::default(),
    };
    if cors_config.is_enabled() {
        tracing::info!("CORS 許可オリジン: {:?}", cors_config.allowed_origins());
    }

    let state = AppState::new(engine, tokenizer, calib_config)
        .with_cors_config(cors_config)
        .with_gating_config(gating_config)
        .load_hierarchical_mapping_from_dir(&model_dir)
        .init_dual_engine_from_dir(&model_dir, session_config);

    let state = Arc::new(state);

    let host = std::env::var("SOKUTO_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let port = read_env_parsed::<u16>("SOKUTO_PORT").unwrap_or(3000);

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    sokuto_server::run_server(addr, state, prometheus_handle).await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_env_value_未設定と不正値はnone() {
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", None), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("abc")), None);
        assert_eq!(parse_env_value::<u16>("SOKUTO_PORT", Some("70000")), None);
    }

    #[test]
    fn test_parse_env_value_正常値の解釈に成功() {
        assert_eq!(
            parse_env_value::<u16>("SOKUTO_PORT", Some("8080")),
            Some(8080)
        );
    }

    #[test]
    fn test_resolve_pool_size_未設定は既定値() {
        assert_eq!(resolve_pool_size(None), DEFAULT_POOL_SIZE);
    }

    #[test]
    fn test_resolve_pool_size_ゼロは1に補正() {
        assert_eq!(resolve_pool_size(Some("0")), 1);
    }

    #[test]
    fn test_resolve_pool_size_不正値は既定値() {
        assert_eq!(resolve_pool_size(Some("abc")), DEFAULT_POOL_SIZE);
        assert_eq!(resolve_pool_size(Some("-1")), DEFAULT_POOL_SIZE);
    }

    #[test]
    fn test_resolve_pool_size_正常値はそのまま採用() {
        assert_eq!(resolve_pool_size(Some("4")), 4);
    }

    #[test]
    fn test_validate_model_files_ディレクトリ欠落の検知に成功() {
        let dir = std::env::temp_dir().join("sokuto_main_test_missing_dir_xyz");
        let err = validate_model_files(&dir).unwrap_err();
        assert!(err.contains("モデルディレクトリが存在しません"), "{err}");
    }

    #[test]
    fn test_validate_model_files_必須ファイル欠落の検知と充足時の通過に成功() {
        let dir =
            std::env::temp_dir().join(format!("sokuto_main_test_files_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let err = validate_model_files(&dir).unwrap_err();
        assert!(err.contains("model.onnx"), "{err}");

        std::fs::write(dir.join("model.onnx"), b"").unwrap();
        let err = validate_model_files(&dir).unwrap_err();
        assert!(err.contains("tokenizer.json"), "{err}");

        std::fs::write(dir.join("tokenizer.json"), b"").unwrap();
        assert!(validate_model_files(&dir).is_ok());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
