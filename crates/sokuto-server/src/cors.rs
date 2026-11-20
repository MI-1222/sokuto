//! # CORS (Cross-Origin Resource Sharing) 設定モジュール
//!
//! 推論 API を呼び出してよいブラウザ上のオリジンを制限する。
//! 本サーバーは認証機構を持たないため、任意のオリジンを許可すると、
//! 利用者のブラウザを経由して任意の Web ページからオンプレミス内の API を叩ける。
//! このため既定では CORS ヘッダを一切付与せず、同一オリジンからのアクセスのみを許す。
//!
//! 許可オリジンは [`CorsConfig`] で明示する。環境変数 `SOKUTO_CORS_ALLOWED_ORIGINS` や
//! CLI オプションからは、カンマ区切り文字列を [`CorsConfig::from_csv`] で解釈して得る。

use axum::http::{HeaderName, HeaderValue, Method, header};
use thiserror::Error;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

/// 許可オリジン一覧を渡す環境変数名。
pub const CORS_ALLOWED_ORIGINS_ENV: &str = "SOKUTO_CORS_ALLOWED_ORIGINS";

/// 全オリジンの許可を表すワイルドカード指定。
const WILDCARD_ORIGIN: &str = "*";

/// ブラウザのプリフライト結果をキャッシュする秒数。
const PREFLIGHT_MAX_AGE_SECS: u64 = 600;

/// CORS 設定の解釈で発生するエラー型。
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CorsConfigError {
    /// オリジンの形式が `scheme://host[:port]` ではない。
    #[error(
        "許可オリジン '{origin}' は `scheme://host[:port]` の形式(パスや末尾スラッシュなし)で指定してください。"
    )]
    InvalidOrigin {
        /// 不正と判定された指定値。
        origin: String,
    },
}

/// CORS の許可設定。
///
/// 既定値は許可オリジンなしで、CORS ヘッダを付与しない(同一オリジンのみ)。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CorsConfig {
    /// 許可するオリジン。`"*"` を含む場合は全オリジンを許可する。
    allowed_origins: Vec<String>,
}

impl CorsConfig {
    /// 許可オリジンを列挙して設定を構築する。
    ///
    /// `"*"` は全オリジンの許可を表す。それ以外は `scheme://host[:port]` の形式で、
    /// 末尾スラッシュやパスを含められない(ブラウザが送る `Origin` ヘッダと完全一致させるため)。
    ///
    /// # 引数
    /// - `origins`: 許可するオリジンの一覧。空の場合は同一オリジンのみの既定設定になる。
    ///
    /// # エラー
    /// - 形式が不正なオリジンが含まれる場合に [`CorsConfigError::InvalidOrigin`] を返す。
    pub fn new<I, S>(origins: I) -> Result<Self, CorsConfigError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut allowed_origins: Vec<String> = Vec::new();
        for origin in origins {
            let origin = origin.as_ref().trim();
            if origin.is_empty() {
                continue;
            }
            validate_origin(origin)?;
            if !allowed_origins.iter().any(|existing| existing == origin) {
                allowed_origins.push(origin.to_string());
            }
        }
        Ok(Self { allowed_origins })
    }

    /// カンマ区切りの文字列から設定を構築する。
    ///
    /// 空要素と前後の空白は無視する。環境変数やCLIオプションの値を想定している。
    ///
    /// # 引数
    /// - `raw`: `https://a.example,https://b.example` 形式の文字列。
    ///
    /// # エラー
    /// - [`CorsConfig::new`] と同様。
    pub fn from_csv(raw: &str) -> Result<Self, CorsConfigError> {
        Self::new(raw.split(','))
    }

    /// 許可オリジンの一覧を返す。
    pub fn allowed_origins(&self) -> &[String] {
        &self.allowed_origins
    }

    /// 許可オリジンが 1 つ以上設定されているかを返す。
    pub fn is_enabled(&self) -> bool {
        !self.allowed_origins.is_empty()
    }

    /// 全オリジンの許可(`"*"`)が設定されているかを返す。
    pub fn allows_any_origin(&self) -> bool {
        self.allowed_origins
            .iter()
            .any(|origin| origin == WILDCARD_ORIGIN)
    }

    /// 設定に対応する `CorsLayer` を構築する。
    ///
    /// 許可オリジンが無い場合は `None` を返し、ルーターには CORS ヘッダが付与されない。
    /// 許可するメソッドは `GET`, `POST`, `OPTIONS`、リクエストヘッダは `Content-Type` と
    /// `X-State-Hash` に限定する。キャッシュ関連のレスポンスヘッダはブラウザから読めるよう公開する。
    pub fn build_layer(&self) -> Option<CorsLayer> {
        if !self.is_enabled() {
            return None;
        }

        let allow_origin = if self.allows_any_origin() {
            AllowOrigin::from(Any)
        } else {
            // `new` で `HeaderValue` として妥当であることを検証済みのため、変換失敗は起こらない。
            AllowOrigin::list(
                self.allowed_origins
                    .iter()
                    .filter_map(|origin| HeaderValue::from_str(origin).ok()),
            )
        };

        Some(
            CorsLayer::new()
                .allow_origin(allow_origin)
                .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
                .allow_headers([
                    header::CONTENT_TYPE,
                    HeaderName::from_static("x-state-hash"),
                ])
                .expose_headers([
                    HeaderName::from_static("x-state-hash"),
                    HeaderName::from_static("x-cache-status"),
                    HeaderName::from_static("x-state-cache"),
                    HeaderName::from_static("x-cache"),
                ])
                .max_age(std::time::Duration::from_secs(PREFLIGHT_MAX_AGE_SECS)),
        )
    }
}

/// オリジン指定の形式を検証する。
///
/// `"*"` または `scheme://host[:port]` のみを受理する。
fn validate_origin(origin: &str) -> Result<(), CorsConfigError> {
    if origin == WILDCARD_ORIGIN {
        return Ok(());
    }
    let invalid = || CorsConfigError::InvalidOrigin {
        origin: origin.to_string(),
    };

    let (scheme, authority) = origin.split_once("://").ok_or_else(invalid)?;
    if scheme.is_empty() || authority.is_empty() || authority.contains(['/', '?', '#', '*']) {
        return Err(invalid());
    }
    HeaderValue::from_str(origin).map_err(|_| invalid())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::routing::post;
    use tower::ServiceExt;

    /// 指定設定の CORS レイヤーを適用したダミールーターを構築する。
    fn router_with(config: &CorsConfig) -> Router {
        let router = Router::new().route("/v1/systemone", post(|| async { "ok" }));
        match config.build_layer() {
            Some(layer) => router.layer(layer),
            None => router,
        }
    }

    /// 指定オリジンからのプリフライトを送り、`Access-Control-Allow-Origin` を返す。
    async fn preflight_allow_origin(config: &CorsConfig, origin: &str) -> Option<String> {
        let res = router_with(config)
            .oneshot(
                Request::builder()
                    .method("OPTIONS")
                    .uri("/v1/systemone")
                    .header("origin", origin)
                    .header("access-control-request-method", "POST")
                    .header("access-control-request-headers", "content-type")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        res.headers()
            .get("access-control-allow-origin")
            .map(|v| v.to_str().unwrap().to_string())
    }

    #[tokio::test]
    async fn test_default_config_adds_no_cors_headers() {
        let allow = preflight_allow_origin(&CorsConfig::default(), "https://evil.example").await;
        assert_eq!(allow, None);
    }

    #[tokio::test]
    async fn test_allowed_origin_only_gets_cors_headers() {
        let config = CorsConfig::from_csv("https://app.example").unwrap();
        assert_eq!(
            preflight_allow_origin(&config, "https://app.example").await,
            Some("https://app.example".to_string())
        );
        assert_eq!(
            preflight_allow_origin(&config, "https://evil.example").await,
            None
        );
    }

    #[tokio::test]
    async fn test_wildcard_allows_any_origin() {
        let config = CorsConfig::from_csv("*").unwrap();
        assert_eq!(
            preflight_allow_origin(&config, "https://any.example").await,
            Some("*".to_string())
        );
    }

    #[tokio::test]
    async fn test_actual_request_from_allowed_origin_succeeds() {
        let config = CorsConfig::from_csv("https://app.example").unwrap();
        let res = router_with(&config)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("origin", "https://app.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            res.headers().get("access-control-allow-origin").unwrap(),
            "https://app.example"
        );
    }

    #[test]
    fn test_default_config_is_same_origin_without_layer() {
        let config = CorsConfig::default();
        assert!(!config.is_enabled());
        assert!(config.build_layer().is_none());
    }

    #[test]
    fn test_csv_parsing_removes_whitespace_empty_and_duplicates() {
        let config =
            CorsConfig::from_csv(" https://a.example , ,https://a.example,http://localhost:5173")
                .unwrap();
        assert_eq!(
            config.allowed_origins(),
            ["https://a.example", "http://localhost:5173"]
        );
        assert!(config.build_layer().is_some());
    }

    #[test]
    fn test_empty_string_is_parsed_as_disabled() {
        let config = CorsConfig::from_csv("").unwrap();
        assert!(!config.is_enabled());
    }

    #[test]
    fn test_wildcard_is_parsed_as_allow_all() {
        let config = CorsConfig::from_csv("*").unwrap();
        assert!(config.allows_any_origin());
        assert!(config.build_layer().is_some());
    }

    #[test]
    fn test_invalid_origin_is_rejected() {
        for raw in [
            "example.com",
            "https://",
            "://a.example",
            "https://a.example/",
            "https://a.example/path",
            "https://*.example",
        ] {
            assert_eq!(
                CorsConfig::from_csv(raw),
                Err(CorsConfigError::InvalidOrigin {
                    origin: raw.to_string()
                }),
                "{raw} の拒否に失敗。"
            );
        }
    }
}
