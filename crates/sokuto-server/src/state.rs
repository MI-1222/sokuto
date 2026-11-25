//! # アプリケーション共有状態管理モジュール
//!
//! 推論エンジン、トークナイザー、較正設定、およびサーバー運用パラメータをスレッドセーフに保持する。

use std::sync::Arc;

use sokuto_core::contract::calibration::CalibrationConfig;
use sokuto_core::gating::GatingConfig;
use sokuto_runtime::dag::InProcessDagExecutor;
use sokuto_runtime::engine::{
    CoarseToFineConfig, DualSessionEngine, InferenceEngine, SessionConfig, StateCacheManager,
};
use sokuto_runtime::hierarchical::HierarchicalRouterConfig;
use sokuto_runtime::hierarchical::mapping::HierarchicalMapping;
use sokuto_runtime::tokenizer::JevTokenizer;

use crate::bootstrap::StateCacheConfig;
use crate::cors::CorsConfig;
use crate::error::ServerError;
use crate::guardrails::{GuardrailConfig, GuardrailPipeline};

/// デフォルトのバッチチャンクサイズ。
pub const DEFAULT_CHUNK_SIZE: usize = 16;

/// 推論バックエンドの構成。
///
/// 単一モデル構成と、2 セッション分割型モデル(State エンコーダー + Query 評価器)構成を区別する。
/// デュアルエンジンと State キャッシュマネージャーは常に対で存在するため、
/// 片方だけが有効という不正状態は型レベルで構築できない。
#[derive(Clone)]
pub enum InferenceBackend {
    /// 単一モデルのみで推論する構成(State 中間特徴量キャッシュは無効)。
    Single {
        /// ONNX Runtime 推論エンジン(内部でセッションプールと同期制御を保持)。
        engine: Arc<InferenceEngine>,
    },
    /// 2 セッション分割型の長文推論と State キャッシュを併用する構成。
    Dual {
        /// 単一モデル推論エンジン(DAG 実行器および Readiness 判定で併用する)。
        engine: Arc<InferenceEngine>,
        /// 2 セッション分割型長文推論エンジン。
        dual_engine: Arc<DualSessionEngine>,
        /// State 中間特徴量キャッシュマネージャー。
        cache_manager: Arc<StateCacheManager>,
    },
}

impl InferenceBackend {
    /// 単一モデル推論エンジンを返す。どちらの構成でも常に存在する。
    pub fn engine(&self) -> &Arc<InferenceEngine> {
        match self {
            Self::Single { engine } | Self::Dual { engine, .. } => engine,
        }
    }

    /// デュアルエンジンと State キャッシュマネージャーの組を返す。
    ///
    /// 単一モデル構成の場合は `None`。
    pub fn dual(&self) -> Option<(&Arc<DualSessionEngine>, &Arc<StateCacheManager>)> {
        match self {
            Self::Single { .. } => None,
            Self::Dual {
                dual_engine,
                cache_manager,
                ..
            } => Some((dual_engine, cache_manager)),
        }
    }

    /// State キャッシュマネージャーを返す。単一モデル構成の場合は `None`。
    pub fn cache_manager(&self) -> Option<&Arc<StateCacheManager>> {
        self.dual().map(|(_, cache_manager)| cache_manager)
    }

    /// デュアルエンジン構成へ切り替えた新しいバックエンドを返す。
    ///
    /// 既存の単一モデル推論エンジンは引き継ぐ。
    fn into_dual(
        self,
        dual_engine: Arc<DualSessionEngine>,
        cache_manager: Arc<StateCacheManager>,
    ) -> Self {
        let (Self::Single { engine } | Self::Dual { engine, .. }) = self;
        Self::Dual {
            engine,
            dual_engine,
            cache_manager,
        }
    }
}

/// 応答の `model` に返すモデル名の既定値。
pub const DEFAULT_MODEL_NAME: &str = "sokuto";

/// `GET /v1/models` の `description` に返す説明文の既定値。
pub const DEFAULT_MODEL_DESCRIPTION: &str =
    "日本語特化の非自己回帰型判断モデル。文章を生成せず、型付きの確率的判定を返す。";

/// サーバー全体で共有されるアプリケーション状態。
#[derive(Clone)]
pub struct AppState {
    /// 推論バックエンド(単一モデル構成またはデュアルエンジン構成)。
    pub backend: InferenceBackend,
    /// Jev 高速トークナイザー。
    pub tokenizer: Arc<JevTokenizer>,
    /// 事後較正温度設定。
    pub calib_config: Arc<CalibrationConfig>,
    /// 大規模候補数向けの粗密 2 段階探索設定。
    pub coarse_config: CoarseToFineConfig,
    /// マイクロバッチ分割時のチャンクサイズ。
    pub chunk_size: usize,
    /// 前処理ガードレールパイプライン。
    pub guardrail_pipeline: GuardrailPipeline,
    /// 確信度ゲーティング処理設定。
    pub gating_config: GatingConfig,
    /// インプロセス DAG 実行器(反事実・マイクロ決定グラフ向け)。
    pub dag_executor: Arc<InProcessDagExecutor>,
    /// 大分類・細分類オントロジー定義(存在する場合)。
    pub hierarchical_mapping: Option<Arc<HierarchicalMapping>>,
    /// 粗密二段階階層ルーティング設定。
    pub hierarchical_config: HierarchicalRouterConfig,
    /// 透過的粗密ルーティングモードの有効フラグ。
    pub auto_hierarchical: bool,
    /// CORS の許可オリジン設定(既定は同一オリジンのみ)。
    pub cors_config: CorsConfig,
    /// 応答の `model` に返すモデル名。
    pub model_name: String,
    /// `GET /v1/models` の `description` に返す説明文。
    pub model_description: String,
    /// `GET /v1/models` の `release_date` に返す公開日(`YYYY-MM-DD`)。未指定の場合は省略する。
    pub model_release_date: Option<String>,
}

impl AppState {
    /// 新規 `AppState` を構築する。
    ///
    /// 粗密探索設定・チャンクサイズ・ガードレール設定はいずれも既定値を用いる。
    /// 既定のガードレール設定は検証を必ず通るため、この関数は失敗しない。
    ///
    /// # 引数
    /// - `engine`: 推論エンジン。
    /// - `tokenizer`: 高速トークナイザー。
    /// - `calib_config`: 較正設定。
    pub fn new(
        engine: Arc<InferenceEngine>,
        tokenizer: Arc<JevTokenizer>,
        calib_config: Arc<CalibrationConfig>,
    ) -> Self {
        Self::from_parts(
            engine,
            tokenizer,
            calib_config,
            CoarseToFineConfig::default(),
            DEFAULT_CHUNK_SIZE,
            GuardrailPipeline::default(),
        )
    }

    /// 設定値をカスタマイズして `AppState` を構築する。
    ///
    /// `max_questions_per_request` はガードレールの `LimitsConfig::max_questions` に反映される。
    ///
    /// # エラー
    /// `max_questions_per_request` が 0 の場合に `ServerError::InvalidConfig` を返す。
    pub fn with_options(
        engine: Arc<InferenceEngine>,
        tokenizer: Arc<JevTokenizer>,
        calib_config: Arc<CalibrationConfig>,
        coarse_config: CoarseToFineConfig,
        max_questions_per_request: usize,
        chunk_size: usize,
    ) -> Result<Self, ServerError> {
        let mut guardrail_config = GuardrailConfig::default();
        guardrail_config.limits.max_questions = max_questions_per_request;
        Self::with_guardrails(
            engine,
            tokenizer,
            calib_config,
            coarse_config,
            chunk_size,
            guardrail_config,
        )
    }

    /// ガードレール設定も含めてフルカスタマイズした `AppState` を構築する。
    ///
    /// 1 リクエストあたりの最大質問数は `guardrail_config.limits.max_questions` で指定する。
    /// `chunk_size` は 1 未満の場合 1 に切り上げる。
    ///
    /// # エラー
    /// `guardrail_config` が [`GuardrailConfig::validate`] を満たさない場合に
    /// `ServerError::InvalidConfig` を返す。
    pub fn with_guardrails(
        engine: Arc<InferenceEngine>,
        tokenizer: Arc<JevTokenizer>,
        calib_config: Arc<CalibrationConfig>,
        coarse_config: CoarseToFineConfig,
        chunk_size: usize,
        guardrail_config: GuardrailConfig,
    ) -> Result<Self, ServerError> {
        let guardrail_pipeline = GuardrailPipeline::try_new(guardrail_config)?;
        Ok(Self::from_parts(
            engine,
            tokenizer,
            calib_config,
            coarse_config,
            chunk_size,
            guardrail_pipeline,
        ))
    }

    /// 構築済みのガードレールパイプラインから `AppState` を組み立てる。
    ///
    /// 設定の検証は呼び出し側の責務である。
    fn from_parts(
        engine: Arc<InferenceEngine>,
        tokenizer: Arc<JevTokenizer>,
        calib_config: Arc<CalibrationConfig>,
        coarse_config: CoarseToFineConfig,
        chunk_size: usize,
        guardrail_pipeline: GuardrailPipeline,
    ) -> Self {
        let dag_executor = Arc::new(InProcessDagExecutor::new(
            Arc::clone(&engine),
            Arc::clone(&tokenizer),
            (*calib_config).clone(),
        ));

        Self {
            backend: InferenceBackend::Single { engine },
            tokenizer,
            calib_config,
            coarse_config,
            chunk_size: chunk_size.max(1),
            guardrail_pipeline,
            gating_config: GatingConfig {
                enabled: false,
                ..Default::default()
            },
            dag_executor,
            hierarchical_mapping: None,
            hierarchical_config: HierarchicalRouterConfig::default(),
            auto_hierarchical: false,
            cors_config: CorsConfig::default(),
            model_name: DEFAULT_MODEL_NAME.to_string(),
            model_description: DEFAULT_MODEL_DESCRIPTION.to_string(),
            model_release_date: None,
        }
    }

    /// 応答の `model` に返すモデル名を指定する。
    ///
    /// 既定(未指定)では [`DEFAULT_MODEL_NAME`] を返す。
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// `GET /v1/models` に返す説明文と公開日を指定する。
    ///
    /// 既定(未指定)では説明文に [`DEFAULT_MODEL_DESCRIPTION`] を返し、公開日は省略する。
    ///
    /// # 引数
    /// - `description`: モデルの説明文。
    /// - `release_date`: 公開日(`YYYY-MM-DD`)。形式の検証は呼び出し側で行う。
    pub fn with_model_metadata(
        mut self,
        description: impl Into<String>,
        release_date: Option<String>,
    ) -> Self {
        self.model_description = description.into();
        self.model_release_date = release_date;
        self
    }

    /// デュアルセッション推論エンジンおよびキャッシュマネージャーを設定する。
    ///
    /// 両者は対で登録され、バックエンドはデュアルエンジン構成へ切り替わる。
    pub fn with_dual_engine(
        mut self,
        dual_engine: Arc<DualSessionEngine>,
        cache_manager: Arc<StateCacheManager>,
    ) -> Self {
        self.backend = self.backend.into_dual(dual_engine, cache_manager);
        self
    }

    /// CORS の許可オリジン設定を指定する。
    ///
    /// 既定(未指定)では CORS ヘッダを付与せず、同一オリジンからのアクセスのみを許す。
    pub fn with_cors_config(mut self, cors_config: CorsConfig) -> Self {
        self.cors_config = cors_config;
        self
    }

    /// 前処理ガードレールパイプラインを差し替える。
    ///
    /// 設定の検証は呼び出し側の責務である。外部入力に由来する設定は
    /// [`GuardrailPipeline::try_new`] で生成して渡す。
    pub fn with_guardrail_pipeline(mut self, guardrail_pipeline: GuardrailPipeline) -> Self {
        self.guardrail_pipeline = guardrail_pipeline;
        self
    }

    /// ゲーティング設定をカスタマイズして設定する。
    pub fn with_gating_config(mut self, gating_config: GatingConfig) -> Self {
        self.gating_config = gating_config;
        self
    }

    /// 階層オントロジーマッピングを設定する。
    pub fn with_hierarchical_mapping(mut self, mapping: Arc<HierarchicalMapping>) -> Self {
        self.hierarchical_mapping = Some(mapping);
        self
    }

    /// 粗密階層ルーティング設定をカスタマイズして設定する。
    pub fn with_hierarchical_config(mut self, config: HierarchicalRouterConfig) -> Self {
        self.hierarchical_config = config;
        self
    }

    /// 透過的粗密ルーティングモードの有効化を設定する。
    pub fn with_auto_hierarchical(mut self, enabled: bool) -> Self {
        self.auto_hierarchical = enabled;
        self
    }

    /// カスタム DAG 実行器を設定する。
    pub fn with_dag_executor(mut self, executor: Arc<InProcessDagExecutor>) -> Self {
        self.dag_executor = executor;
        self
    }

    /// 指定ディレクトリ内の `hierarchical_mapping.json` を読み込み、存在すれば登録する。
    pub fn load_hierarchical_mapping_from_dir<P: AsRef<std::path::Path>>(mut self, dir: P) -> Self {
        let mapping_path = dir.as_ref().join("hierarchical_mapping.json");
        if mapping_path.exists()
            && let Ok(content) = std::fs::read_to_string(&mapping_path)
        {
            if let Ok(mapping) = serde_json::from_str::<HierarchicalMapping>(&content) {
                if mapping.validate().is_ok() {
                    tracing::info!("粗密階層マッピングをロードしました: {}", mapping.name);
                    self.hierarchical_mapping = Some(Arc::new(mapping));
                } else {
                    tracing::warn!("階層マッピングの検証に失敗しました: {:?}", mapping_path);
                }
            } else {
                tracing::warn!(
                    "階層マッピング JSON のパースに失敗しました: {:?}",
                    mapping_path
                );
            }
        }

        self
    }

    /// モデルディレクトリ内のデュアルセッションモデル(`state_encoder.onnx`, `query_evaluator.onnx`)を検出し、
    /// 存在すれば `cache_config` に基づいて `DualSessionEngine` と `StateCacheManager` を初期化して登録する。
    ///
    /// 環境変数は参照しない。環境変数からの構築は [`StateCacheConfig::from_env`] で行う。
    ///
    /// # 引数
    /// - `dir`: モデルファイルが配置されているディレクトリ。
    /// - `session_config`: ONNX Runtime セッション構築設定。
    /// - `cache_config`: State 中間特徴量キャッシュの設定。
    pub fn init_dual_engine_from_dir<P: AsRef<std::path::Path>>(
        mut self,
        dir: P,
        session_config: SessionConfig,
        cache_config: StateCacheConfig,
    ) -> Self {
        let dir = dir.as_ref();
        let state_model_path = dir.join("state_encoder.onnx");
        let query_model_path = dir.join("query_evaluator.onnx");

        if state_model_path.exists() && query_model_path.exists() {
            tracing::info!(
                "2 セッション分割型モデルを検出しました: State={}, Query={}",
                state_model_path.display(),
                query_model_path.display()
            );

            let cache_manager = Arc::new(StateCacheManager::new(
                cache_config.max_bytes,
                cache_config.ttl_secs,
                cache_config.compression,
            ));

            match DualSessionEngine::new(
                &state_model_path,
                &query_model_path,
                session_config,
                Arc::clone(&cache_manager),
            ) {
                Ok(dual_engine) => {
                    tracing::info!(
                        "DualSessionEngine を初期化しました (キャッシュ上限: {}MB, 圧縮: {:?})。",
                        cache_config.max_bytes / (1024 * 1024),
                        cache_config.compression
                    );
                    self = self.with_dual_engine(Arc::new(dual_engine), cache_manager);
                }
                Err(err) => {
                    tracing::warn!(
                        "DualSessionEngine の構築に失敗したため、単一モデルモードで運用します: {err}"
                    );
                }
            }
        } else {
            tracing::warn!(
                "デュアルセッションモデル (state_encoder.onnx / query_evaluator.onnx) が '{}' に存在しないため、単一モデルフォールバックモードで起動します（State 中間特徴量キャッシュは無効化されます）。",
                dir.display()
            );
        }

        self
    }

    /// サーバーがリクエストを安全に処理可能(Readiness)であるかを検査する。
    pub fn is_ready(&self) -> bool {
        self.backend.engine().pool_size() > 0 && self.tokenizer.max_sequence_length() > 0
    }
}
