//! # サーバー起動設定モジュール
//!
//! モデルディレクトリからの [`AppState`] 構築、環境変数の解釈、バインド先アドレスの解決、
//! サーバー起動までの手順を集約する。`sokuto-server` バイナリと `sokuto serve` コマンドが共用する。
//!
//! ## 責務の分離
//! - 環境変数の参照は [`ServerBootstrapConfig::from_env`] と [`StateCacheConfig::from_env`] に限る。
//!   [`AppState`] は設定値のみを受け取り、環境変数を直接読まない。
//! - 環境変数の解釈は、参照関数を差し替えられる `from_lookup` に実装する。
//!   テストは `std::env::set_var` を使わずに済み、並列実行時にも干渉しない。

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::error::CoreError;
use sokuto_runtime::engine::{
    CacheCompressionMode, ExecutionProvider, InferenceEngine, SessionConfig,
};
use sokuto_runtime::error::RuntimeError;
use sokuto_runtime::tokenizer::JevTokenizer;

use crate::cors::{CORS_ALLOWED_ORIGINS_ENV, CorsConfig, CorsConfigError};
use crate::env::{parse_env_bool, parse_env_value};
use crate::metrics::setup_metrics_recorder;
use crate::net::{NetError, resolve_single_socket_addr};
use crate::state::{AppState, DEFAULT_MODEL_DESCRIPTION, DEFAULT_MODEL_NAME};

/// バインド先ホストの既定値。
pub const DEFAULT_HOST: &str = "0.0.0.0";

/// バインド先ポートの既定値。
pub const DEFAULT_PORT: u16 = 3000;

/// モデルディレクトリの既定値。
pub const DEFAULT_MODEL_DIR: &str = "models/default";

/// State キャッシュ上限バイト数の既定値 (512MiB)。
pub const DEFAULT_STATE_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// State キャッシュ TTL 秒数の既定値。
pub const DEFAULT_STATE_CACHE_TTL_SECS: u64 = 600;

/// 起動設定の構築およびサーバー起動で発生するエラー型。
#[derive(Debug, thiserror::Error)]
pub enum BootstrapError {
    /// モデルディレクトリまたは必須モデルファイルが存在しない。
    #[error("{0}")]
    InvalidModelDir(String),

    /// CORS 許可オリジンの形式が不正。
    #[error(transparent)]
    Cors(#[from] CorsConfigError),

    /// バインド先ホストの名前解決に失敗。
    #[error(transparent)]
    Net(#[from] NetError),

    /// 推論エンジンまたはトークナイザーの構築に失敗。
    #[error(transparent)]
    Runtime(#[from] RuntimeError),

    /// 較正設定 (`calibration.json`) の解釈に失敗。
    #[error(transparent)]
    Core(#[from] CoreError),

    /// 成果物ファイルの読み込みに失敗。
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// HTTP サーバーの実行中に発生したエラー。
    #[error("HTTP サーバーの実行に失敗しました: {0}")]
    Server(String),
}

/// State 中間特徴量キャッシュの設定。
///
/// 2 セッション分割型モデル (`state_encoder.onnx` と `query_evaluator.onnx`) の構成でのみ使われる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCacheConfig {
    /// キャッシュの合計バイト数の上限。
    pub max_bytes: u64,
    /// エントリの生存期間 (秒)。
    pub ttl_secs: u64,
    /// 中間特徴量の保持時の圧縮方式。
    pub compression: CacheCompressionMode,
}

impl Default for StateCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_STATE_CACHE_MAX_BYTES,
            ttl_secs: DEFAULT_STATE_CACHE_TTL_SECS,
            compression: CacheCompressionMode::Fp16,
        }
    }
}

impl StateCacheConfig {
    /// 環境変数 `SOKUTO_STATE_CACHE_MAX_BYTES`, `SOKUTO_STATE_CACHE_TTL_SECS`,
    /// `SOKUTO_STATE_CACHE_COMPRESSION` から設定を構築する。
    ///
    /// 未設定の項目は既定値となる。解釈できない値は警告ログを出して既定値となる。
    pub fn from_env() -> Self {
        Self::from_lookup(env_lookup)
    }

    /// 参照関数 `lookup` から設定を構築する。
    ///
    /// # 引数
    /// - `lookup`: 環境変数名から値を引く関数。未設定の場合は `None` を返す。
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let default = Self::default();
        Self {
            max_bytes: lookup_parsed(&lookup, "SOKUTO_STATE_CACHE_MAX_BYTES")
                .unwrap_or(default.max_bytes),
            ttl_secs: lookup_parsed(&lookup, "SOKUTO_STATE_CACHE_TTL_SECS")
                .unwrap_or(default.ttl_secs),
            compression: lookup_parsed(&lookup, "SOKUTO_STATE_CACHE_COMPRESSION")
                .unwrap_or(default.compression),
        }
    }
}

/// サーバー起動に必要な設定一式。
///
/// [`ServerBootstrapConfig::from_env`] で環境変数から構築するか、
/// [`ServerBootstrapConfig::new`] で既定値を得てフィールドを上書きする。
#[derive(Debug, Clone)]
pub struct ServerBootstrapConfig {
    /// モデルディレクトリ。`model.onnx` と `tokenizer.json` を必須とする。
    pub model_dir: PathBuf,
    /// 応答の `model` に返すモデル名。モデルディレクトリのパスとは独立に指定する。
    pub model_name: String,
    /// `GET /v1/models` の `description` に返す説明文。
    pub model_description: String,
    /// `GET /v1/models` の `release_date` に返す公開日(`YYYY-MM-DD`)。未指定の場合は省略する。
    pub model_release_date: Option<String>,
    /// バインド先ホスト。IP リテラル (角括弧付き IPv6 を含む) またはホスト名。
    pub host: String,
    /// バインド先ポート。
    pub port: u16,
    /// ONNX Runtime のセッション構築設定。
    pub session_config: SessionConfig,
    /// CORS の許可設定。
    pub cors_config: CorsConfig,
    /// 透過的粗密ルーティングの有効フラグ。
    pub auto_hierarchical: bool,
    /// State 中間特徴量キャッシュの設定。
    pub state_cache: StateCacheConfig,
}

impl ServerBootstrapConfig {
    /// モデルディレクトリを指定し、その他は既定値で設定を構築する。
    ///
    /// # 引数
    /// - `model_dir`: モデルディレクトリのパス。
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            model_name: DEFAULT_MODEL_NAME.to_string(),
            model_description: DEFAULT_MODEL_DESCRIPTION.to_string(),
            model_release_date: None,
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            session_config: SessionConfig::default(),
            cors_config: CorsConfig::default(),
            auto_hierarchical: false,
            state_cache: StateCacheConfig::default(),
        }
    }

    /// 環境変数から設定を構築する。
    ///
    /// 参照する環境変数は次のとおり。未設定の項目は既定値となる。
    ///
    /// | 環境変数 | 内容 |
    /// | :-- | :-- |
    /// | `SOKUTO_MODEL_DIR` | モデルディレクトリ |
    /// | `SOKUTO_MODEL_NAME` | 応答の `model` に返すモデル名 (未設定または空白のみの場合は `sokuto`) |
    /// | `SOKUTO_MODEL_DESCRIPTION` | `GET /v1/models` の `description` (未設定または空白のみの場合は固定の説明文) |
    /// | `SOKUTO_MODEL_RELEASE_DATE` | `GET /v1/models` の `release_date` (`YYYY-MM-DD`。未設定または不正な場合は省略) |
    /// | `SOKUTO_HOST`, `SOKUTO_PORT` | バインド先 |
    /// | `SOKUTO_POOL_SIZE` | セッションプール数 (0 は 1 に補正) |
    /// | `SOKUTO_INTRA_THREADS`, `SOKUTO_INTER_THREADS` | ONNX Runtime のスレッド数 |
    /// | `SOKUTO_PROVIDER` | 優先 Execution Provider |
    /// | `SOKUTO_NO_MEM_ARENA` | 真でメモリアリーナを無効化 |
    /// | `SOKUTO_CORS_ALLOWED_ORIGINS` | CORS 許可オリジン (カンマ区切り) |
    /// | `SOKUTO_AUTO_HIERARCHICAL` | 透過的粗密ルーティングの有効化 |
    /// | `SOKUTO_STATE_CACHE_*` | [`StateCacheConfig::from_env`] を参照 |
    ///
    /// 数値や真偽値として解釈できない値は、警告ログを出して既定値を使う。
    ///
    /// # エラー
    /// - `SOKUTO_CORS_ALLOWED_ORIGINS` の形式が不正な場合。許可範囲の誤設定を見逃さないよう失敗させる。
    pub fn from_env() -> Result<Self, BootstrapError> {
        Self::from_lookup(env_lookup)
    }

    /// 参照関数 `lookup` から設定を構築する。解釈は [`ServerBootstrapConfig::from_env`] と同じ。
    ///
    /// # 引数
    /// - `lookup`: 環境変数名から値を引く関数。未設定の場合は `None` を返す。
    ///
    /// # エラー
    /// - CORS 許可オリジンの形式が不正な場合。
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, BootstrapError> {
        let model_dir = lookup("SOKUTO_MODEL_DIR").unwrap_or_else(|| DEFAULT_MODEL_DIR.to_string());
        let cors_config = match lookup(CORS_ALLOWED_ORIGINS_ENV) {
            Some(raw) => CorsConfig::from_csv(&raw)?,
            None => CorsConfig::default(),
        };

        Ok(Self {
            model_dir: PathBuf::from(model_dir),
            model_name: resolve_model_name(lookup("SOKUTO_MODEL_NAME").as_deref()),
            model_description: resolve_model_description(
                lookup("SOKUTO_MODEL_DESCRIPTION").as_deref(),
            ),
            model_release_date: resolve_model_release_date(
                lookup("SOKUTO_MODEL_RELEASE_DATE").as_deref(),
            ),
            host: lookup("SOKUTO_HOST").unwrap_or_else(|| DEFAULT_HOST.to_string()),
            port: lookup_parsed(&lookup, "SOKUTO_PORT").unwrap_or(DEFAULT_PORT),
            session_config: session_config_from_lookup(&lookup),
            cors_config,
            auto_hierarchical: parse_env_bool(
                "SOKUTO_AUTO_HIERARCHICAL",
                lookup("SOKUTO_AUTO_HIERARCHICAL").as_deref(),
            )
            .unwrap_or(false),
            state_cache: StateCacheConfig::from_lookup(&lookup),
        })
    }

    /// `host` と `port` からバインド先ソケットアドレスを解決する。
    ///
    /// IP リテラル (角括弧の有無を問わない IPv6 を含む) はそのまま、ホスト名は名前解決して最初のアドレスを返す。
    ///
    /// # エラー
    /// - 名前解決に失敗した場合、または対応アドレスが存在しない場合。
    pub async fn resolve_bind_addr(&self) -> Result<SocketAddr, BootstrapError> {
        Ok(resolve_single_socket_addr(&self.host, self.port).await?)
    }
}

/// 優先 Execution Provider から、セッションに登録するプロバイダの優先順位を決定する。
///
/// - `Auto`: [`SessionConfig::default`] の優先リスト。
/// - `CPU`: 重複登録を避けて `[CPU]` のみ。
/// - それ以外: 指定プロバイダが使えない環境向けに `[指定プロバイダ, CPU]`。
pub fn preferred_providers_for(provider: ExecutionProvider) -> Vec<ExecutionProvider> {
    match provider {
        ExecutionProvider::Auto => SessionConfig::default().preferred_providers,
        ExecutionProvider::CPU => vec![ExecutionProvider::CPU],
        other => vec![other, ExecutionProvider::CPU],
    }
}

/// 応答の `model` に返すモデル名を決める。
///
/// 前後の空白を除いた値を返す。未指定または空白のみの場合は [`DEFAULT_MODEL_NAME`] を返す。
///
/// # 引数
/// - `raw`: 指定されたモデル名。未指定の場合は `None`。
pub fn resolve_model_name(raw: Option<&str>) -> String {
    raw.map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(DEFAULT_MODEL_NAME)
        .to_string()
}

/// `GET /v1/models` の `description` に返す説明文を決める。
///
/// 前後の空白を除いた値を返す。未指定または空白のみの場合は [`DEFAULT_MODEL_DESCRIPTION`] を返す。
///
/// # 引数
/// - `raw`: 指定された説明文。未指定の場合は `None`。
pub fn resolve_model_description(raw: Option<&str>) -> String {
    raw.map(str::trim)
        .filter(|description| !description.is_empty())
        .unwrap_or(DEFAULT_MODEL_DESCRIPTION)
        .to_string()
}

/// `GET /v1/models` の `release_date` に返す公開日を決める。
///
/// 前後の空白を除いた値が実在する日付の `YYYY-MM-DD` 形式であれば、その値を返す。
/// 未指定または空白のみの場合は `None` を返す。形式が不正な場合は、警告ログを出して `None` を返す。
///
/// # 引数
/// - `raw`: 指定された公開日。未指定の場合は `None`。
pub fn resolve_model_release_date(raw: Option<&str>) -> Option<String> {
    let trimmed = raw.map(str::trim).filter(|date| !date.is_empty())?;
    // `%Y-%m-%d` は `2026-9-5` のような桁数の足りない表記も受け付けるため、長さも確認する。
    let is_valid =
        trimmed.len() == 10 && chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d").is_ok();
    if is_valid {
        Some(trimmed.to_string())
    } else {
        tracing::warn!(
            "モデルの公開日 `{trimmed}` を `YYYY-MM-DD` 形式の日付として解釈できないため、応答から省略します。"
        );
        None
    }
}

/// モデルディレクトリと必須成果物 (`model.onnx`, `tokenizer.json`) の存在を検証する。
///
/// ONNX セッションプールの構築は高コストなため、構築前に欠落を検知して Fast-Fail する。
///
/// # 引数
/// - `model_dir`: モデルディレクトリのパス。
///
/// # エラー
/// - ディレクトリまたは必須ファイルが存在しない場合に、対象パスを含む [`BootstrapError::InvalidModelDir`] を返す。
pub fn validate_model_files(model_dir: &Path) -> Result<(), BootstrapError> {
    if !model_dir.is_dir() {
        return Err(BootstrapError::InvalidModelDir(format!(
            "モデルディレクトリが存在しません: {}。",
            model_dir.display()
        )));
    }
    for file_name in ["model.onnx", "tokenizer.json"] {
        let path = model_dir.join(file_name);
        if !path.is_file() {
            return Err(BootstrapError::InvalidModelDir(format!(
                "必須モデルファイルが見つかりません: {}。",
                path.display()
            )));
        }
    }
    Ok(())
}

impl AppState {
    /// 起動設定に従い、モデルディレクトリから `AppState` を構築する。
    ///
    /// 次の順で処理する。ONNX セッションプールの構築は高コストなため、ブロッキングで実行される。
    /// 1. 必須成果物の存在検証。
    /// 2. 推論エンジンとトークナイザーのロード。
    /// 3. `calibration.json` のロード (無ければ既定値で警告)。
    /// 4. CORS・ゲーティング・粗密ルーティング・階層マッピング・デュアルセッションの設定。
    ///
    /// # 引数
    /// - `config`: 起動設定。`host` と `port` は参照しない。
    ///
    /// # エラー
    /// - 必須成果物の欠落、エンジンやトークナイザーの構築失敗、`calibration.json` の不正。
    pub fn from_model_dir(config: &ServerBootstrapConfig) -> Result<Self, BootstrapError> {
        let model_dir = config.model_dir.as_path();
        validate_model_files(model_dir)?;

        let onnx_path = model_dir.join("model.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let calibration_path = model_dir.join("calibration.json");

        tracing::info!(
            "ONNX Runtime セッションプールを構築中 (プール数: {})...",
            config.session_config.pool_size
        );
        let engine = Arc::new(InferenceEngine::new(
            &onnx_path,
            config.session_config.clone(),
        )?);

        tracing::info!("高速トークナイザーを読み込み中...");
        let tokenizer = Arc::new(JevTokenizer::from_file(&tokenizer_path)?);

        let calib_config = if calibration_path.exists() {
            tracing::info!(
                "事後較正パラメータを読み込み中: {}",
                calibration_path.display()
            );
            let json = std::fs::read_to_string(&calibration_path)?;
            Arc::new(CalibrationConfig::from_json_str(&json)?)
        } else {
            tracing::warn!("calibration.json が見つからないため、デフォルト較正値を使用します。");
            Arc::new(CalibrationConfig::default())
        };
        let gating_config = calib_config.gating_config();

        if config.cors_config.is_enabled() {
            tracing::info!(
                "CORS 許可オリジン: {:?}",
                config.cors_config.allowed_origins()
            );
        }

        Ok(AppState::new(engine, tokenizer, calib_config)
            .with_cors_config(config.cors_config.clone())
            .with_model_name(config.model_name.clone())
            .with_model_metadata(
                config.model_description.clone(),
                config.model_release_date.clone(),
            )
            .with_gating_config(gating_config)
            .with_auto_hierarchical(config.auto_hierarchical)
            .load_hierarchical_mapping_from_dir(model_dir)
            .init_dual_engine_from_dir(
                model_dir,
                config.session_config.clone(),
                config.state_cache,
            ))
    }
}

/// 起動設定に従って HTTP サーバーを起動し、シャットダウンシグナルを受けるまで待機する。
///
/// 必須成果物の検証とバインド先の名前解決を先に行い、設定ミスを高コストなモデルロードの前に検知する。
///
/// # 引数
/// - `config`: 起動設定。
///
/// # エラー
/// - 設定の検証・モデルのロード・アドレス解決・サーバー実行のいずれかが失敗した場合。
pub async fn serve(config: ServerBootstrapConfig) -> Result<(), BootstrapError> {
    validate_model_files(&config.model_dir)?;
    let addr = config.resolve_bind_addr().await?;

    tracing::info!(
        "モデル格納ディレクトリ: {} (バインド先: {addr})",
        config.model_dir.display()
    );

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

    let state = Arc::new(AppState::from_model_dir(&config)?);

    crate::run_server(addr, state, prometheus_handle)
        .await
        .map_err(|err| BootstrapError::Server(err.to_string()))
}

/// プロセスの環境変数を引く参照関数。
fn env_lookup(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `lookup` から `name` の値を引き、`T` として解釈する。解釈の挙動は [`parse_env_value`] に従う。
fn lookup_parsed<T: std::str::FromStr>(
    lookup: &impl Fn(&str) -> Option<String>,
    name: &str,
) -> Option<T> {
    parse_env_value(name, lookup(name).as_deref())
}

/// `lookup` からセッション構築設定を組み立てる。
///
/// プール数は 0 が指定されてもセッションを 1 つ持てるよう 1 に補正する。
/// `inter_threads` は未指定の場合に 1 とする。
fn session_config_from_lookup(lookup: &impl Fn(&str) -> Option<String>) -> SessionConfig {
    let mut config = SessionConfig::default();

    if let Some(pool_size) = lookup_parsed::<usize>(lookup, "SOKUTO_POOL_SIZE") {
        config.pool_size = pool_size.max(1);
    }
    config.intra_threads = lookup_parsed(lookup, "SOKUTO_INTRA_THREADS");
    if let Some(inter_threads) = lookup_parsed(lookup, "SOKUTO_INTER_THREADS") {
        config.inter_threads = Some(inter_threads);
    }
    if let Some(provider) = lookup_parsed::<ExecutionProvider>(lookup, "SOKUTO_PROVIDER") {
        config.preferred_providers = preferred_providers_for(provider);
    }
    if parse_env_bool(
        "SOKUTO_NO_MEM_ARENA",
        lookup("SOKUTO_NO_MEM_ARENA").as_deref(),
    )
    .unwrap_or(false)
    {
        config.enable_mem_arena = false;
    }

    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// 固定の連想配列を参照する `lookup` を生成する。
    fn lookup_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&str, &str> = pairs.iter().copied().collect();
        move |name| map.get(name).map(|value| value.to_string())
    }

    #[test]
    fn test_from_lookup_unset_uses_defaults() {
        let config = ServerBootstrapConfig::from_lookup(lookup_from(&[])).unwrap();
        assert_eq!(config.model_dir, PathBuf::from(DEFAULT_MODEL_DIR));
        assert_eq!(config.model_name, DEFAULT_MODEL_NAME);
        assert_eq!(config.host, DEFAULT_HOST);
        assert_eq!(config.port, DEFAULT_PORT);
        assert_eq!(
            config.session_config.pool_size,
            SessionConfig::default().pool_size
        );
        assert!(config.session_config.enable_mem_arena);
        assert!(!config.cors_config.is_enabled());
        assert!(!config.auto_hierarchical);
        assert_eq!(config.state_cache, StateCacheConfig::default());
    }

    #[test]
    fn test_from_lookup_applies_model_name_and_defaults_blank() {
        let named = ServerBootstrapConfig::from_lookup(lookup_from(&[
            ("SOKUTO_MODEL_DIR", "/models/x"),
            ("SOKUTO_MODEL_NAME", " sokuto-ja-310m-int8 "),
        ]))
        .unwrap();
        // モデルディレクトリのパスは名前に使わない。
        assert_eq!(named.model_name, "sokuto-ja-310m-int8");

        let blank =
            ServerBootstrapConfig::from_lookup(lookup_from(&[("SOKUTO_MODEL_NAME", "   ")]))
                .unwrap();
        assert_eq!(blank.model_name, DEFAULT_MODEL_NAME);
    }

    #[test]
    fn test_from_lookup_applies_model_description_and_release_date() {
        let config = ServerBootstrapConfig::from_lookup(lookup_from(&[
            ("SOKUTO_MODEL_DESCRIPTION", " 社内向けの判定モデル。 "),
            ("SOKUTO_MODEL_RELEASE_DATE", " 2026-09-15 "),
        ]))
        .unwrap();
        assert_eq!(config.model_description, "社内向けの判定モデル。");
        assert_eq!(config.model_release_date.as_deref(), Some("2026-09-15"));

        let unset = ServerBootstrapConfig::from_lookup(lookup_from(&[])).unwrap();
        assert_eq!(unset.model_description, DEFAULT_MODEL_DESCRIPTION);
        assert_eq!(unset.model_release_date, None);
    }

    #[test]
    fn test_resolve_model_release_date_invalid_format_returns_none() {
        assert_eq!(resolve_model_release_date(None), None);
        assert_eq!(resolve_model_release_date(Some("   ")), None);
        // 実在しない日付。
        assert_eq!(resolve_model_release_date(Some("2026-02-30")), None);
        // 桁数の不足、区切り文字違い、日付以外。
        assert_eq!(resolve_model_release_date(Some("2026-9-5")), None);
        assert_eq!(resolve_model_release_date(Some("2026/09/15")), None);
        assert_eq!(resolve_model_release_date(Some("昨日")), None);
        assert_eq!(
            resolve_model_release_date(Some("2024-02-29")).as_deref(),
            Some("2024-02-29")
        );
    }

    #[test]
    fn test_from_lookup_applies_specified_values() {
        let config = ServerBootstrapConfig::from_lookup(lookup_from(&[
            ("SOKUTO_MODEL_DIR", "/models/x"),
            ("SOKUTO_HOST", "localhost"),
            ("SOKUTO_PORT", "8080"),
            ("SOKUTO_POOL_SIZE", "4"),
            ("SOKUTO_INTRA_THREADS", "2"),
            ("SOKUTO_INTER_THREADS", "3"),
            ("SOKUTO_PROVIDER", "cpu"),
            ("SOKUTO_NO_MEM_ARENA", "true"),
            ("SOKUTO_CORS_ALLOWED_ORIGINS", "https://a.example"),
            ("SOKUTO_AUTO_HIERARCHICAL", "1"),
        ]))
        .unwrap();
        assert_eq!(config.model_dir, PathBuf::from("/models/x"));
        assert_eq!(config.host, "localhost");
        assert_eq!(config.port, 8080);
        assert_eq!(config.session_config.pool_size, 4);
        assert_eq!(config.session_config.intra_threads, Some(2));
        assert_eq!(config.session_config.inter_threads, Some(3));
        assert_eq!(
            config.session_config.preferred_providers,
            vec![ExecutionProvider::CPU]
        );
        assert!(!config.session_config.enable_mem_arena);
        assert_eq!(config.cors_config.allowed_origins(), ["https://a.example"]);
        assert!(config.auto_hierarchical);
    }

    #[test]
    fn test_from_lookup_corrects_zero_pool_size_to_one() {
        let config =
            ServerBootstrapConfig::from_lookup(lookup_from(&[("SOKUTO_POOL_SIZE", "0")])).unwrap();
        assert_eq!(config.session_config.pool_size, 1);
    }

    #[test]
    fn test_from_lookup_invalid_values_fall_back_to_defaults() {
        let config = ServerBootstrapConfig::from_lookup(lookup_from(&[
            ("SOKUTO_PORT", "70000"),
            ("SOKUTO_POOL_SIZE", "-1"),
            ("SOKUTO_PROVIDER", "unknown"),
            ("SOKUTO_NO_MEM_ARENA", "maybe"),
            ("SOKUTO_AUTO_HIERARCHICAL", "maybe"),
        ]))
        .unwrap();
        let default = SessionConfig::default();
        assert_eq!(config.port, DEFAULT_PORT);
        assert_eq!(config.session_config.pool_size, default.pool_size);
        assert_eq!(
            config.session_config.preferred_providers,
            default.preferred_providers
        );
        assert!(config.session_config.enable_mem_arena);
        assert!(!config.auto_hierarchical);
    }

    #[test]
    fn test_from_lookup_invalid_cors_fails() {
        let result = ServerBootstrapConfig::from_lookup(lookup_from(&[(
            "SOKUTO_CORS_ALLOWED_ORIGINS",
            "https://a.example/",
        )]));
        assert!(matches!(result, Err(BootstrapError::Cors(_))));
    }

    #[test]
    fn test_state_cache_config_parses_specified_and_invalid_values() {
        let config = StateCacheConfig::from_lookup(lookup_from(&[
            ("SOKUTO_STATE_CACHE_MAX_BYTES", "1024"),
            ("SOKUTO_STATE_CACHE_TTL_SECS", "abc"),
            ("SOKUTO_STATE_CACHE_COMPRESSION", "int8"),
        ]));
        assert_eq!(config.max_bytes, 1024);
        assert_eq!(config.ttl_secs, DEFAULT_STATE_CACHE_TTL_SECS);
        assert_eq!(config.compression, CacheCompressionMode::Int8Symmetric);
    }

    #[test]
    fn test_preferred_providers_for_orders_per_selection() {
        assert_eq!(
            preferred_providers_for(ExecutionProvider::Auto),
            SessionConfig::default().preferred_providers
        );
        assert_eq!(
            preferred_providers_for(ExecutionProvider::CPU),
            vec![ExecutionProvider::CPU]
        );
        assert_eq!(
            preferred_providers_for(ExecutionProvider::CUDA),
            vec![ExecutionProvider::CUDA, ExecutionProvider::CPU]
        );
    }

    #[tokio::test]
    async fn test_resolve_bind_addr_resolves_hostname_and_ipv6() {
        let mut config = ServerBootstrapConfig::new(DEFAULT_MODEL_DIR);
        config.port = 8080;

        config.host = "localhost".to_string();
        let addr = config.resolve_bind_addr().await.unwrap();
        assert_eq!(addr.port(), 8080);
        assert!(addr.ip().is_loopback());

        config.host = "::1".to_string();
        assert_eq!(
            config.resolve_bind_addr().await.unwrap(),
            "[::1]:8080".parse::<SocketAddr>().unwrap()
        );

        config.host = "[::1]".to_string();
        assert_eq!(
            config.resolve_bind_addr().await.unwrap(),
            "[::1]:8080".parse::<SocketAddr>().unwrap()
        );
    }

    #[test]
    fn test_validate_model_files_detects_missing_directory() {
        let dir = std::env::temp_dir().join("sokuto_bootstrap_test_missing_dir_xyz");
        let err = validate_model_files(&dir).unwrap_err().to_string();
        assert!(err.contains("モデルディレクトリが存在しません"), "{err}");
    }

    #[test]
    fn test_validate_model_files_detects_missing_files_and_passes_when_complete() {
        let dir = std::env::temp_dir().join(format!(
            "sokuto_bootstrap_test_files_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let err = validate_model_files(&dir).unwrap_err().to_string();
        assert!(err.contains("model.onnx"), "{err}");

        std::fs::write(dir.join("model.onnx"), b"").unwrap();
        let err = validate_model_files(&dir).unwrap_err().to_string();
        assert!(err.contains("tokenizer.json"), "{err}");

        std::fs::write(dir.join("tokenizer.json"), b"").unwrap();
        assert!(validate_model_files(&dir).is_ok());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
