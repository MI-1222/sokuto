//! # API スキーマおよび型定義モジュール
//!
//! TypeSafe AI の `POST /v1/systemone` リクエストおよびレスポンスを参考にしたデータ構造を定義する。
//! 主要なフィールドは Jev と揃えているが、完全な互換ではない
//! (`box` と `assets` は未対応で、`gating` など sokuto 独自のフィールドを持つ)。

use std::fmt;

use indexmap::IndexMap;
use serde::de::Deserializer;
use serde::ser::{SerializeStruct, Serializer};
use serde::{Deserialize, Serialize};

use crate::contract::model_spec::{
    MAX_NUM_OPTIONS, MAX_SCORE_LEVELS, MIN_NUM_OPTIONS, MIN_SCORE_LEVELS,
};
use crate::error::{CoreError, Result};
use crate::gating::{DecisionRoute, GatingMetadata, GatingPatch, SystemRoutingSummary};

/// 質問の決定プリミティブ種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(rename_all = "lowercase"))]
pub enum QuestionType {
    /// 候補選択(離散選択肢から最適な1つを選択)。
    Choice,
    /// 順序尺度評価(2〜10段階の評価尺度から期待実数値を算出)。
    Score,
    /// 真偽確率判定(言明が真である確率を直接算出)。
    Noul,
}

impl fmt::Display for QuestionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Choice => write!(f, "choice"),
            Self::Score => write!(f, "score"),
            Self::Noul => write!(f, "noul"),
        }
    }
}

/// 柔軟な評価基準(Criteria)データ構造。
///
/// 質問タイプに応じて Map または List のいずれかをとる。
/// 評価基準が存在しない状態(Noul 型など)は `Option<Criteria>::None` で表現する。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum Criteria {
    /// Choice 型向け: 候補識別子(キー)と説明文(値)の順序付きマップ。
    ///
    /// 説明文には、文字列、オブジェクト、配列、`null` を指定できる。
    /// オブジェクトと配列は、キーを辞書順に整列した JSON 文字列に直して保持する。
    /// `null` は空文字として保持し、説明が無い候補は識別子だけで解釈される。
    #[serde(deserialize_with = "deserialize_choice_map")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = std::collections::HashMap<String, CriteriaElement>)
    )]
    Map(IndexMap<String, String>),
    /// Score 型向け: 順序付けられた評価段階基準の配列(2〜10段階)。
    ///
    /// 要素には、文字列、オブジェクト、配列、`null` を指定できる。
    /// オブジェクトと配列は、キーを辞書順に整列した JSON 文字列に直して保持する。
    /// `null`、空文字、空白のみの要素は、0 から始まる段階の添字(`"0"`, `"1"`, ...)を
    /// 説明文として補って保持する。
    #[cfg_attr(feature = "openapi", schema(value_type = Vec<CriteriaElement>))]
    List(#[serde(deserialize_with = "deserialize_score_list")] Vec<String>),
}

/// OpenAPI 仕様書で、`Criteria` の候補の説明文と評価段階に指定できる型を表す。
///
/// 読み込みで受け付ける型は、`text_from_value` と一致させる。
#[cfg(feature = "openapi")]
struct CriteriaElement;

#[cfg(feature = "openapi")]
impl utoipa::PartialSchema for CriteriaElement {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        use utoipa::openapi::schema::{
            ArrayBuilder, ObjectBuilder, OneOfBuilder, SchemaType, Type,
        };

        let typed = |schema_type: Type| ObjectBuilder::new().schema_type(schema_type);
        let any = ObjectBuilder::new().schema_type(SchemaType::AnyValue);
        OneOfBuilder::new()
            .item(typed(Type::String))
            .item(typed(Type::Object))
            .item(ArrayBuilder::new().items(any))
            .item(typed(Type::Null))
            .description(Some(
                "候補の説明文、または評価段階。数値と真偽値は指定できない。",
            ))
            .into()
    }
}

#[cfg(feature = "openapi")]
impl utoipa::ToSchema for CriteriaElement {
    fn name() -> std::borrow::Cow<'static, str> {
        "CriteriaElement".into()
    }
}

/// 自然言語の入力として受け付ける JSON 値を、プロンプトに埋め込む文字列へ直す。
///
/// 文字列はそのまま返し、オブジェクトと配列は JSON 文字列に直す。
/// `null` は空文字とする。数値と真偽値は受け付けない。
fn text_from_value(value: serde_json::Value) -> std::result::Result<String, String> {
    match value {
        serde_json::Value::String(text) => Ok(text),
        serde_json::Value::Null => Ok(String::new()),
        other @ (serde_json::Value::Object(_) | serde_json::Value::Array(_)) => {
            Ok(other.to_string())
        }
        other => Err(format!(
            "文字列、オブジェクト、配列のいずれかが必要ですが、{other} が指定されました。"
        )),
    }
}

/// `Question::instructions` を読み込む。オブジェクトと配列は JSON 文字列に直す。
///
/// `null` は指示文の欠落であるため受け付けない。
fn deserialize_instructions<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Err(serde::de::Error::custom(
            "instructions に null は指定できません。",
        ));
    }
    text_from_value(value).map_err(serde::de::Error::custom)
}

/// Choice 型の候補マップを読み込む。
///
/// 説明文のオブジェクトと配列は JSON 文字列に直し、`null` は空文字に直す。
fn deserialize_choice_map<'de, D>(
    deserializer: D,
) -> std::result::Result<IndexMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = IndexMap::<String, serde_json::Value>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|(key, value)| {
            text_from_value(value)
                .map(|text| (key, text))
                .map_err(serde::de::Error::custom)
        })
        .collect()
}

/// Score 型の段階配列を読み込む。
///
/// オブジェクトと配列は JSON 文字列に直し、`null`、空文字、空白のみの要素は、
/// 0 から始まる段階の添字の文字列に置き換える。
/// それ以外の文字列は変えない。数値と真偽値の要素は受け付けない。
fn deserialize_score_list<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let levels = Vec::<serde_json::Value>::deserialize(deserializer)?;
    levels
        .into_iter()
        .enumerate()
        .map(|(index, level)| {
            let text = text_from_value(level).map_err(serde::de::Error::custom)?;
            Ok(if text.trim().is_empty() {
                index.to_string()
            } else {
                text
            })
        })
        .collect()
}

/// Choice 型の候補を、人や大型の言語モデルに提示する説明として解決する。
///
/// 説明文が空文字または空白のみの場合は、候補識別子をそのまま説明として返す。
/// 推論モデルの入力は識別子を語に区切るため、
/// [`resolve_choice_criteria`](crate::identifier::resolve_choice_criteria) で解決する。
pub fn choice_description<'a>(key: &'a str, description: &'a str) -> &'a str {
    if description.trim().is_empty() {
        key
    } else {
        description
    }
}

/// 段階の説明文が、`levels` の中で重複しているかを判定する。
///
/// 前後の空白を除いて一致する要素が 2 件以上ある場合に重複とする。
///
/// # 引数
/// - `levels`: 判定対象を含む、全段階の説明文。
/// - `label`: 判定する説明文。
pub fn is_duplicated_level<'a>(levels: impl IntoIterator<Item = &'a str>, label: &str) -> bool {
    let label = label.trim();
    levels
        .into_iter()
        .filter(|level| level.trim() == label)
        .nth(1)
        .is_some()
}

/// 説明文だけでは段階を区別できない場合に、候補名へ添える注記を返す。
///
/// # 引数
/// - `levels`: 対象を含む、全段階の説明文。
/// - `label`: 対象の段階の説明文。
/// - `index`: 対象の段階の添字 (0 起点)。
///
/// # 戻り値
/// 説明文が重複する場合は `(段階 <添字>)`、重複しない場合は `None`。
pub fn duplicated_level_note<'a>(
    levels: impl IntoIterator<Item = &'a str>,
    label: &str,
    index: &str,
) -> Option<String> {
    is_duplicated_level(levels, label).then(|| format!("(段階 {index})"))
}

impl Criteria {
    /// Map 形式の参照を取得する。
    pub fn as_map(&self) -> Option<&IndexMap<String, String>> {
        match self {
            Self::Map(map) => Some(map),
            Self::List(_) => None,
        }
    }

    /// Map 形式の参照を取得する。不一致時は質問種別に応じたエラーを返却する。
    ///
    /// # 引数
    /// - `question_type`: 対象の質問タイプ。
    /// - `question_id`: 質問識別子(任意)。
    ///
    /// # エラー
    /// - `Criteria::List` の場合は `CoreError::InvalidCriteriaType` を返却する。
    pub fn as_map_or_err(
        &self,
        question_type: QuestionType,
        question_id: Option<&str>,
    ) -> Result<&IndexMap<String, String>> {
        match self {
            Self::Map(map) => Ok(map),
            Self::List(_) => Err(CoreError::InvalidCriteriaType {
                question_id: question_id.map(str::to_string),
                question_type,
                expected: "Map (オブジェクト)",
                actual: "List (配列)",
            }),
        }
    }

    /// List 形式の参照を取得する。
    pub fn as_list(&self) -> Option<&[String]> {
        match self {
            Self::List(list) => Some(list),
            Self::Map(_) => None,
        }
    }

    /// List 形式の参照を取得する。不一致時は質問種別に応じたエラーを返却する。
    ///
    /// # 引数
    /// - `question_type`: 対象の質問タイプ。
    /// - `question_id`: 質問識別子(任意)。
    ///
    /// # エラー
    /// - `Criteria::Map` の場合は `CoreError::InvalidCriteriaType` を返却する。
    pub fn as_list_or_err(
        &self,
        question_type: QuestionType,
        question_id: Option<&str>,
    ) -> Result<&[String]> {
        match self {
            Self::List(list) => Ok(list),
            Self::Map(_) => Err(CoreError::InvalidCriteriaType {
                question_id: question_id.map(str::to_string),
                question_type,
                expected: "List (配列)",
                actual: "Map (オブジェクト)",
            }),
        }
    }

    /// Map 形式の参照を取得し、Choice 型の候補数境界 (`MIN_NUM_OPTIONS..=MAX_NUM_OPTIONS`)、
    /// 空文字・空白のみの候補識別子の禁止、および候補識別子の重複検査を検証する。
    ///
    /// 説明文は検査しない。空文字は説明の省略として扱い、説明文どうしが重複していてもよい。
    ///
    /// # 引数
    /// - `question_id`: 質問識別子(任意)。エラー発生時に診断メッセージへ反映される。
    ///
    /// # エラー
    /// - `Criteria::List` の場合は [`CoreError::InvalidCriteriaType`] を返却する。
    /// - 候補数が仕様範囲外の場合は [`CoreError::InvalidChoiceCount`] を返却する。
    /// - キーが空文字・空白のみの場合は [`CoreError::EmptyCriteriaLabel`] を返却する。
    /// - キーに重複が存在する場合は [`CoreError::DuplicateCriteriaLabel`] を返却する。
    pub fn validate_choice_map(
        &self,
        question_id: Option<&str>,
    ) -> Result<&IndexMap<String, String>> {
        let map = self.as_map_or_err(QuestionType::Choice, question_id)?;
        let count = map.len();
        if !(MIN_NUM_OPTIONS..=MAX_NUM_OPTIONS).contains(&count) {
            return Err(CoreError::InvalidChoiceCount {
                question_id: question_id.map(str::to_string),
                count,
            });
        }
        for (i, key) in map.keys().enumerate() {
            let trimmed_key = key.trim();
            if trimmed_key.is_empty() {
                return Err(CoreError::EmptyCriteriaLabel {
                    question_id: question_id.map(str::to_string),
                });
            }
            if map
                .keys()
                .skip(i + 1)
                .any(|other_key| trimmed_key == other_key.trim())
            {
                return Err(CoreError::DuplicateCriteriaLabel {
                    question_id: question_id.map(str::to_string),
                    label: key.clone(),
                });
            }
        }
        Ok(map)
    }

    /// List 形式の参照を取得し、Score 型の段階数境界 (`MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS`) を
    /// 検証する。
    ///
    /// 段階の説明文は検査しない。段階は添字で区別するため、説明文どうしが重複していてもよい。
    /// JSON から読み込んだ空の要素は添字に置き換わる。コードで直接組み立てた配列の空の要素は、
    /// そのまま受け付ける。
    ///
    /// # 引数
    /// - `question_id`: 質問識別子(任意)。エラー発生時に診断メッセージへ反映される。
    ///
    /// # エラー
    /// - `Criteria::Map` の場合は [`CoreError::InvalidCriteriaType`] を返却する。
    /// - 段階数が仕様範囲外の場合は [`CoreError::InvalidScoreLevelCount`] を返却する。
    pub fn validate_score_list(&self, question_id: Option<&str>) -> Result<&[String]> {
        let list = self.as_list_or_err(QuestionType::Score, question_id)?;
        let count = list.len();
        if !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&count) {
            return Err(CoreError::InvalidScoreLevelCount {
                question_id: question_id.map(str::to_string),
                count,
            });
        }
        Ok(list)
    }

    /// 候補数または段階数を取得する。
    pub fn len(&self) -> usize {
        match self {
            Self::Map(map) => map.len(),
            Self::List(list) => list.len(),
        }
    }

    /// 要素が空であるかどうかを判定する。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 単一の質問定義。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Question {
    /// 質問プリミティブ種別(`choice`, `score`, `noul`)。
    #[serde(rename = "type")]
    #[cfg_attr(feature = "openapi", schema(rename = "type"))]
    pub question_type: QuestionType,

    /// 評価内容に関する自然言語の指示文。
    ///
    /// 文字列のほか、質問と参照データを別々のフィールドに持つオブジェクトや配列を指定できる。
    /// オブジェクトと配列は JSON 文字列に直して保持する。オブジェクトのキーは辞書順に整列され、
    /// 再シリアライズでは文字列で出力される。
    #[serde(deserialize_with = "deserialize_instructions")]
    #[cfg_attr(feature = "openapi", schema(value_type = Object))]
    pub instructions: String,

    /// 型依存の評価基準(Choice 時は Map、Score 時は List、Noul 時は省略可能)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<Criteria>,
}

impl Question {
    /// 新しい Choice 質問を作成する。
    pub fn new_choice(instructions: impl Into<String>, criteria: IndexMap<String, String>) -> Self {
        Self {
            question_type: QuestionType::Choice,
            instructions: instructions.into(),
            criteria: Some(Criteria::Map(criteria)),
        }
    }

    /// 新しい Score 質問を作成する。
    pub fn new_score(instructions: impl Into<String>, criteria: Vec<String>) -> Self {
        Self {
            question_type: QuestionType::Score,
            instructions: instructions.into(),
            criteria: Some(Criteria::List(criteria)),
        }
    }

    /// 新しい Noul 質問を作成する。
    pub fn new_noul(instructions: impl Into<String>) -> Self {
        Self {
            question_type: QuestionType::Noul,
            instructions: instructions.into(),
            criteria: None,
        }
    }

    /// Choice 型質問の `criteria` 存在、型整合性、および候補数境界を検証し、候補マップへの参照を取得する。
    ///
    /// # 引数
    /// - `question_id`: 質問識別子(任意)。エラー発生時に診断メッセージへ反映される。
    pub fn validate_choice_map(
        &self,
        question_id: Option<&str>,
    ) -> Result<&IndexMap<String, String>> {
        let criteria = self
            .criteria
            .as_ref()
            .ok_or_else(|| CoreError::MissingCriteria {
                question_id: question_id.map(str::to_string),
                question_type: QuestionType::Choice,
            })?;
        criteria.validate_choice_map(question_id)
    }

    /// Score 型質問の `criteria` 存在、型整合性、および段階数境界を検証し、段階配列への参照を取得する。
    ///
    /// # 引数
    /// - `question_id`: 質問識別子(任意)。エラー発生時に診断メッセージへ反映される。
    pub fn validate_score_list(&self, question_id: Option<&str>) -> Result<&[String]> {
        let criteria = self
            .criteria
            .as_ref()
            .ok_or_else(|| CoreError::MissingCriteria {
                question_id: question_id.map(str::to_string),
                question_type: QuestionType::Score,
            })?;
        criteria.validate_score_list(question_id)
    }

    /// 質問スキーマの整合性を検証する。
    ///
    /// # 引数
    /// - `question_id`: 質問識別子 (任意)。エラー発生時に診断メッセージへ付与される。
    pub fn validate(&self, question_id: Option<&str>) -> Result<()> {
        match self.question_type {
            QuestionType::Choice => {
                self.validate_choice_map(question_id)?;
            }
            QuestionType::Score => {
                self.validate_score_list(question_id)?;
            }
            QuestionType::Noul => {
                // Noul 型は criteria を要求しない。指定されている場合でも無視または許容する。
            }
        }
        Ok(())
    }
}

/// 質問群マップおよび任意のゲーティング設定パッチの整合性を検証する共通バリデータ。
///
/// # 概要
/// - 質問群が空配列の場合は [`CoreError::EmptyQuestions`] を返却する。
/// - 含まれる各質問について、種別ごとの基準定義 ([`Question::validate`]) を検証する。
/// - 確信度ゲーティングパッチが存在する場合は、指定項目の妥当性 ([`GatingPatch::validate_partial`]) を検証する。
///
/// # 引数
/// - `questions`: 質問群マップ。
/// - `gating`: 任意のゲーティング設定パッチ。
///
/// # 戻り値
/// - 成功時は `Ok(())`、不整合検出時は [`CoreError`]。
pub fn validate_request_payload(
    questions: &IndexMap<String, Question>,
    gating: Option<&GatingPatch>,
) -> Result<()> {
    if questions.is_empty() {
        return Err(CoreError::EmptyQuestions);
    }
    for (question_id, question) in questions {
        question.validate(Some(question_id))?;
    }
    if let Some(gating) = gating {
        gating.validate_partial()?;
    }
    Ok(())
}

/// 決定プリミティブ質問群とゲーティング設定パッチを保持するリクエストペイロードの共通トレイト。
pub trait DecisionRequest {
    /// 評価対象となる質問群のマップへの参照を取得する。
    fn questions(&self) -> &IndexMap<String, Question>;

    /// 確信度ゲーティング処理の設定パッチへの参照を取得する。
    fn gating(&self) -> Option<&GatingPatch>;

    /// リクエスト全体の整合性を検証する。
    fn validate(&self) -> Result<()> {
        validate_request_payload(self.questions(), self.gating())
    }
}

/// `POST /v1/systemone` リクエストペイロード(Jev を参考にした形式)。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct SystemOneRequest {
    /// 使用するローカルモデル識別子(任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// 判断の材料となる非構造化コンテキストデータ(文字列、オブジェクト、配列など)。
    ///
    /// # 備考
    /// サーバー側の前処理ガードレールパイプライン通過後は、推論バックボーンへ供給するために
    /// 常に自然言語文字列 (`Value::String`) として標準化および注釈付加が行われる。
    #[cfg_attr(feature = "openapi", schema(value_type = Object))]
    pub state: serde_json::Value,

    /// 評価対象となる質問群のマップ(キーは質問識別子)。
    pub questions: IndexMap<String, Question>,

    /// 確信度ゲーティング処理の設定パラメータパッチ(任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gating: Option<GatingPatch>,

    /// 候補数 K > 16 の Choice 質問に対する透過的粗密階層ルーティングの制御フラグ (任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_hierarchical: Option<bool>,

    /// `State` 中間特徴量キャッシュのキー識別子 (`xxHash3` 16進文字列、任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_hash: Option<String>,

    /// 各回答に、温度適用前の生ロジット (`logits`) を含めるかどうか (任意、既定は含めない)。
    ///
    /// # 備考
    /// 較正や評価のために、モデルの生の出力を取り出す用途である。
    /// 候補の粗密絞り込み (階層ルーティング) を経た回答と、`State` キャッシュを使う構成の回答には含まれない。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_logits: Option<bool>,
}

impl SystemOneRequest {
    /// 新規リクエストを作成する。
    pub fn new(state: impl Into<serde_json::Value>, questions: IndexMap<String, Question>) -> Self {
        Self {
            model: None,
            state: state.into(),
            questions,
            gating: None,
            auto_hierarchical: None,
            state_hash: None,
            include_logits: None,
        }
    }

    /// モデル名を指定してリクエストを作成する。
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// 透過的粗密階層ルーティングの有効/無効を指定してリクエストを作成する。
    pub fn with_auto_hierarchical(mut self, auto_hierarchical: bool) -> Self {
        self.auto_hierarchical = Some(auto_hierarchical);
        self
    }

    /// ゲーティング設定を指定してリクエストを作成する。
    pub fn with_gating(mut self, gating: impl Into<GatingPatch>) -> Self {
        self.gating = Some(gating.into());
        self
    }

    /// `State` キャッシュキーを指定してリクエストを作成する。
    pub fn with_state_hash(mut self, state_hash: impl Into<String>) -> Self {
        self.state_hash = Some(state_hash.into());
        self
    }

    /// 生ロジットを回答に含めるかどうかを指定してリクエストを作成する。
    pub fn with_include_logits(mut self, include_logits: bool) -> Self {
        self.include_logits = Some(include_logits);
        self
    }

    /// リクエスト全体の整合性を検証する。
    pub fn validate(&self) -> Result<()> {
        DecisionRequest::validate(self)
    }
}

impl DecisionRequest for SystemOneRequest {
    fn questions(&self) -> &IndexMap<String, Question> {
        &self.questions
    }

    fn gating(&self) -> Option<&GatingPatch> {
        self.gating.as_ref()
    }
}

/// 単一の質問に対する判定結果ペイロード。
///
/// Jev の3大プリミティブ(Choice / Score / Noul)に対応する排他的な直和型である。
/// 不正な状態(排他フィールドの競合や必須データの欠落)を型レベルで排除する。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnswerPayload {
    /// Choice 型: 採択候補ラベル、確率分布マップ、および正規化確信度。
    Choice {
        /// 採択候補ラベル。
        selected: String,
        /// 候補ごとの確率分布マップ。
        probabilities: IndexMap<String, f64>,
        /// 分布の尖り度に基づく正規化確信度(0.0 <= C <= 1.0)。
        confidence: f64,
    },
    /// Score 型: 加重平均スコア値、評価段階の説明文と確率分布、および正規化確信度。
    Score {
        /// 加重平均スコア値。段階の添字は 0 から数えるため、値域は 0 以上、段階数から 1 を引いた値以下である。
        value: f64,
        /// 評価段階の添字 (`"0"`, `"1"`, ...) から段階の説明文への対応。段階の順に並ぶ。
        legend: IndexMap<String, String>,
        /// 各評価段階の確率分布マップ。キーは `legend` と同じ評価段階の添字。
        probabilities: IndexMap<String, f64>,
        /// 分布の尖り度に基づく正規化確信度(0.0 <= C <= 1.0)。
        confidence: f64,
    },
    /// Noul 型: 言明真実確率値。
    Noul {
        /// 言明真実確率値(0.0 <= P <= 1.0)。
        probability: f64,
    },
}

impl AnswerPayload {
    /// 対応する質問種別 (`QuestionType`) を取得する。
    pub fn question_type(&self) -> QuestionType {
        match self {
            Self::Choice { .. } => QuestionType::Choice,
            Self::Score { .. } => QuestionType::Score,
            Self::Noul { .. } => QuestionType::Noul,
        }
    }

    /// Choice の採択候補ラベルを取得する。
    pub fn as_choice(&self) -> Option<&str> {
        match self {
            Self::Choice { selected, .. } => Some(selected.as_str()),
            _ => None,
        }
    }

    /// Score の加重平均値を取得する。
    pub fn as_score(&self) -> Option<f64> {
        match self {
            Self::Score { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Noul の真実確率値を取得する。
    pub fn as_noul(&self) -> Option<f64> {
        match self {
            Self::Noul { probability } => Some(*probability),
            _ => None,
        }
    }

    /// Choice 判定であるかどうか。
    pub fn is_choice(&self) -> bool {
        matches!(self, Self::Choice { .. })
    }

    /// Score 判定であるかどうか。
    pub fn is_score(&self) -> bool {
        matches!(self, Self::Score { .. })
    }

    /// Noul 判定であるかどうか。
    pub fn is_noul(&self) -> bool {
        matches!(self, Self::Noul { .. })
    }

    /// Score の評価段階の添字から説明文への対応を取得する。Score 型以外は `None`。
    pub fn legend(&self) -> Option<&IndexMap<String, String>> {
        match self {
            Self::Score { legend, .. } => Some(legend),
            _ => None,
        }
    }

    /// 確率分布マップの参照を取得する。
    pub fn probabilities(&self) -> Option<&IndexMap<String, f64>> {
        match self {
            Self::Choice { probabilities, .. } | Self::Score { probabilities, .. } => {
                Some(probabilities)
            }
            Self::Noul { .. } => None,
        }
    }

    /// 確率分布マップの可変参照を取得する。
    pub fn probabilities_mut(&mut self) -> Option<&mut IndexMap<String, f64>> {
        match self {
            Self::Choice { probabilities, .. } | Self::Score { probabilities, .. } => {
                Some(probabilities)
            }
            Self::Noul { .. } => None,
        }
    }

    /// 確率分布マップを更新する。Choice / Score 型の場合に適用される。
    ///
    /// Score 型のキーは、`legend` と同じ評価段階の添字にする。
    pub fn set_probabilities(&mut self, new_probabilities: IndexMap<String, f64>) {
        match self {
            Self::Choice { probabilities, .. } | Self::Score { probabilities, .. } => {
                *probabilities = new_probabilities;
            }
            Self::Noul { .. } => {}
        }
    }

    /// 正規化確信度を取得する。
    pub fn confidence(&self) -> Option<f64> {
        match self {
            Self::Choice { confidence, .. } | Self::Score { confidence, .. } => Some(*confidence),
            Self::Noul { .. } => None,
        }
    }

    /// 実効確信度(Effective Confidence)を取得する。
    ///
    /// Choice / Score は `confidence` をそのまま返し、Noul は真偽の尖り度 $|2P - 1.0|$ を算出する。
    pub fn effective_confidence(&self) -> f64 {
        match self {
            Self::Choice { confidence, .. } | Self::Score { confidence, .. } => *confidence,
            Self::Noul { probability } => (2.0 * probability - 1.0).abs().clamp(0.0, 1.0),
        }
    }
}

/// 単一の質問に対する判定結果。
///
/// Jev と揃えたフラット JSON 表現(`type`, `choice`, `score`, `noul`, `legend`, `probabilities`,
/// `confidence`, `gating`)と型安全な直和型表現(`AnswerPayload`)を透過的に相互変換する。
///
/// # 備考
/// Score 型の確率分布は、Jev に合わせて段階の添字 (`"0"`, `"1"`, ...) をキーとし、
/// 添字から段階の説明文への対応を `legend` に持つ。説明文はキーに使わないため、重複しても段階は区別される。
/// `legend` を持たない JSON は、確率分布のキーをそのまま保持する。
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// 判定ペイロード(Choice / Score / Noul の直和型)。
    pub payload: AnswerPayload,

    /// 確信度ゲーティングによるルーティングおよび監査メタデータ(任意)。
    pub gating: Option<GatingMetadata>,

    /// 温度適用前の生ロジット(任意)。リクエストで要求された場合に限り、候補の出現順に格納される。
    pub logits: Option<Vec<f64>>,
}

/// OpenAPI 仕様書向け `Answer` フラットスキーマ定義ヘルパー。
///
/// Jev と揃えたフラット JSON レスポンス表現(`type`, `choice`, `score`, `noul`, `legend`, `probabilities`,
/// `confidence`, `gating`)を OpenAPI ドキュメントへ正確に反映するための内部スキーマ構造体である。
#[cfg(feature = "openapi")]
#[derive(utoipa::ToSchema)]
#[schema(as = Answer)]
#[allow(dead_code)]
struct AnswerFlatSchema {
    /// 回答の種別(`choice`, `score`, `noul`)。質問の `type` と一致する。
    #[schema(rename = "type")]
    question_type: QuestionType,

    /// Choice 型: 採択候補ラベル。
    #[schema(example = "candidate_a")]
    choice: Option<String>,

    /// Score 型: 加重平均スコア値。
    #[schema(example = 4.2)]
    score: Option<f64>,

    /// Noul 型: 言明真実確率値(0.0 <= P <= 1.0)。
    #[schema(example = 0.95)]
    noul: Option<f64>,

    /// Score 型: 評価段階の添字(`"0"`, `"1"`, ...)から、`criteria` で指定した段階の説明文への対応。
    legend: Option<IndexMap<String, String>>,

    /// Choice / Score 型: 確率分布マップ。
    /// キーは、Choice 型では候補ラベル、Score 型では `legend` と同じ評価段階の添字。
    probabilities: Option<IndexMap<String, f64>>,

    /// Choice / Score 型: 分布の尖り度に基づく正規化確信度(0.0 <= C <= 1.0)。
    #[schema(example = 0.88)]
    confidence: Option<f64>,

    /// 確信度ゲーティングによるルーティングおよび監査メタデータ(任意)。
    gating: Option<GatingMetadata>,

    /// 温度適用前の生ロジット(任意)。リクエストで `include_logits` を指定した場合に限り、候補の出現順に出力される。
    logits: Option<Vec<f64>>,
}

#[cfg(feature = "openapi")]
impl utoipa::__dev::ComposeSchema for Answer {
    fn compose(
        generics: Vec<utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>>,
    ) -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnswerFlatSchema::compose(generics)
    }
}

#[cfg(feature = "openapi")]
impl utoipa::ToSchema for Answer {
    fn name() -> std::borrow::Cow<'static, str> {
        AnswerFlatSchema::name()
    }

    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        AnswerFlatSchema::schemas(schemas);
    }
}

impl Serialize for Answer {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("Answer", 8)?;
        state.serialize_field("type", &self.payload.question_type())?;
        match &self.payload {
            AnswerPayload::Choice {
                selected,
                probabilities,
                confidence,
            } => {
                state.serialize_field("choice", selected)?;
                state.serialize_field("probabilities", probabilities)?;
                state.serialize_field("confidence", confidence)?;
            }
            AnswerPayload::Score {
                value,
                legend,
                probabilities,
                confidence,
            } => {
                state.serialize_field("score", value)?;
                if !legend.is_empty() {
                    state.serialize_field("legend", legend)?;
                }
                state.serialize_field("probabilities", probabilities)?;
                state.serialize_field("confidence", confidence)?;
            }
            AnswerPayload::Noul { probability } => {
                state.serialize_field("noul", probability)?;
            }
        }
        if let Some(ref gating) = self.gating {
            state.serialize_field("gating", gating)?;
        }
        if let Some(ref logits) = self.logits {
            state.serialize_field("logits", logits)?;
        }
        state.end()
    }
}

#[derive(Deserialize)]
struct AnswerFlatHelper {
    #[serde(default, rename = "type")]
    question_type: Option<QuestionType>,
    #[serde(default)]
    choice: Option<String>,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    noul: Option<f64>,
    #[serde(default)]
    legend: Option<IndexMap<String, String>>,
    #[serde(default)]
    probabilities: Option<IndexMap<String, f64>>,
    #[serde(default)]
    confidence: Option<f64>,
    #[serde(default)]
    gating: Option<GatingMetadata>,
    #[serde(default)]
    logits: Option<Vec<f64>>,
}

impl<'de> Deserialize<'de> for Answer {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let helper = AnswerFlatHelper::deserialize(deserializer)?;
        let payload = match (helper.choice, helper.score, helper.noul) {
            (Some(selected), None, None) => AnswerPayload::Choice {
                selected,
                probabilities: helper.probabilities.unwrap_or_default(),
                confidence: helper.confidence.unwrap_or(0.0),
            },
            (None, Some(value), None) => {
                let probabilities = helper.probabilities.unwrap_or_default();
                if let Some(ref legend) = helper.legend
                    && let Some(key) = probabilities.keys().find(|key| !legend.contains_key(*key))
                {
                    return Err(serde::de::Error::custom(format!(
                        "Answer 'probabilities' contains key '{key}' that is missing from 'legend'."
                    )));
                }
                AnswerPayload::Score {
                    value,
                    legend: helper.legend.unwrap_or_default(),
                    probabilities,
                    confidence: helper.confidence.unwrap_or(0.0),
                }
            }
            (None, None, Some(probability)) => AnswerPayload::Noul { probability },
            (None, None, None) => {
                return Err(serde::de::Error::custom(
                    "Answer must contain exactly one of 'choice', 'score', or 'noul'.",
                ));
            }
            _ => {
                return Err(serde::de::Error::custom(
                    "Answer contains conflicting fields: 'choice', 'score', and 'noul' are mutually exclusive.",
                ));
            }
        };

        if let Some(declared) = helper.question_type
            && declared != payload.question_type()
        {
            return Err(serde::de::Error::custom(format!(
                "Answer 'type' is '{declared}' but the payload is '{actual}'.",
                actual = payload.question_type()
            )));
        }

        Ok(Answer {
            payload,
            gating: helper.gating,
            logits: helper.logits,
        })
    }
}

impl Answer {
    /// Choice 判定結果を生成する。
    pub fn choice(
        selected: impl Into<String>,
        probabilities: IndexMap<String, f64>,
        confidence: f64,
    ) -> Self {
        Self {
            payload: AnswerPayload::Choice {
                selected: selected.into(),
                probabilities,
                confidence,
            },
            gating: None,
            logits: None,
        }
    }

    /// Score 判定結果を生成する。
    ///
    /// # 引数
    /// - `value`: 加重平均スコア値。
    /// - `stages`: 段階の順に並べた、説明文と確率値の組。並び順が段階の添字になる。
    /// - `confidence`: 正規化確信度。
    pub fn score(
        value: f64,
        stages: impl IntoIterator<Item = (String, f64)>,
        confidence: f64,
    ) -> Self {
        let (legend, probabilities) = stages
            .into_iter()
            .enumerate()
            .map(|(index, (label, probability))| {
                let key = index.to_string();
                ((key.clone(), label), (key, probability))
            })
            .unzip();
        Self {
            payload: AnswerPayload::Score {
                value,
                legend,
                probabilities,
                confidence,
            },
            gating: None,
            logits: None,
        }
    }

    /// Noul 判定結果を生成する。
    pub fn noul(probability: f64) -> Self {
        Self {
            payload: AnswerPayload::Noul { probability },
            gating: None,
            logits: None,
        }
    }

    /// ゲーティングメタデータを付与して自身を返却する。
    pub fn with_gating(mut self, gating: GatingMetadata) -> Self {
        self.gating = Some(gating);
        self
    }

    /// 温度適用前の生ロジットを付与して自身を返却する。
    pub fn with_logits(mut self, logits: Vec<f64>) -> Self {
        self.logits = Some(logits);
        self
    }

    /// 割り当てられたルーティング種別を取得する。
    pub fn route(&self) -> Option<DecisionRoute> {
        self.gating.as_ref().map(|g| g.route)
    }

    /// ゲーティング処理等に向けた実効確信度(Effective Confidence)を取得する。
    ///
    /// # 概要
    /// - Choice / Score 型の場合は、構造体に保持されている `confidence` 値をそのまま返却する。
    /// - Noul 型の場合は、真実確率 $P(\text{true})$ から尖り度 $|2P - 1.0|$ を即座に算出して返却する。
    ///
    /// # 戻り値
    /// - 判定結果に対応する 0.0〜1.0 の確信度実数値。
    pub fn effective_confidence(&self) -> f64 {
        self.payload.effective_confidence()
    }

    /// 判定ペイロードへの不変参照を取得する。
    pub fn payload(&self) -> &AnswerPayload {
        &self.payload
    }

    /// 判定ペイロードへの可変参照を取得する。
    pub fn payload_mut(&mut self) -> &mut AnswerPayload {
        &mut self.payload
    }

    /// 対応する質問種別 (`QuestionType`) を取得する。
    pub fn question_type(&self) -> QuestionType {
        self.payload.question_type()
    }

    /// Choice 型の採択候補ラベルを取得する。
    pub fn as_choice(&self) -> Option<&str> {
        self.payload.as_choice()
    }

    /// Score 型の加重平均値を取得する。
    pub fn as_score(&self) -> Option<f64> {
        self.payload.as_score()
    }

    /// Noul 型の真実確率値を取得する。
    pub fn as_noul(&self) -> Option<f64> {
        self.payload.as_noul()
    }

    /// Choice 判定であるかどうかを判定する。
    pub fn is_choice(&self) -> bool {
        self.payload.is_choice()
    }

    /// Score 判定であるかどうかを判定する。
    pub fn is_score(&self) -> bool {
        self.payload.is_score()
    }

    /// Noul 判定であるかどうかを判定する。
    pub fn is_noul(&self) -> bool {
        self.payload.is_noul()
    }

    /// Score の評価段階の添字から説明文への対応を取得する。Score 型以外は `None`。
    pub fn legend(&self) -> Option<&IndexMap<String, String>> {
        self.payload.legend()
    }

    /// 確率分布マップの参照を取得する。
    pub fn probabilities(&self) -> Option<&IndexMap<String, f64>> {
        self.payload.probabilities()
    }

    /// 確率分布マップの可変参照を取得する。
    pub fn probabilities_mut(&mut self) -> Option<&mut IndexMap<String, f64>> {
        self.payload.probabilities_mut()
    }

    /// 確率分布マップを更新する。Choice / Score 型の場合に適用される。
    pub fn set_probabilities(&mut self, new_probabilities: IndexMap<String, f64>) {
        self.payload.set_probabilities(new_probabilities);
    }

    /// 正規化確信度を取得する。
    pub fn confidence(&self) -> Option<f64> {
        self.payload.confidence()
    }
}

/// トークン消費量メタデータ。
///
/// System One モデルは文章生成を行わないため、`output_tokens` は常に 0 となる。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Usage {
    /// 入力コンテキスト(State + Questions)のトークン総数。
    pub input_tokens: usize,

    /// 生成トークン数(常に 0)。
    pub output_tokens: usize,
}

impl Usage {
    /// 新規 Usage メタデータを生成する。
    ///
    /// # 引数
    /// - `input_tokens`: 入力コンテキストのトークン総数。
    pub fn new(input_tokens: usize) -> Self {
        Self {
            input_tokens,
            output_tokens: 0,
        }
    }
}

/// `POST /v1/systemone` レスポンスペイロード(Jev を参考にした形式)。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct SystemOneResponse {
    /// 判定に使用したモデルの名前。
    pub model: String,

    /// 各 question_id に対応する判定結果マップ。
    pub answers: IndexMap<String, Answer>,

    /// トークン使用統計情報。
    pub usage: Usage,

    /// リクエスト全体の集約ルーティングサマリー(任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<SystemRoutingSummary>,
}

impl SystemOneResponse {
    /// 新規レスポンスを生成する。
    ///
    /// # 引数
    /// - `model`: 判定に使用したモデルの名前。
    /// - `answers`: 各 question_id に対応する判定結果マップ。
    /// - `usage`: トークン使用統計情報。
    pub fn new(model: impl Into<String>, answers: IndexMap<String, Answer>, usage: Usage) -> Self {
        Self {
            model: model.into(),
            answers,
            usage,
            routing: None,
        }
    }

    /// 集約ルーティングサマリーを付与して新規レスポンスを生成する。
    pub fn with_routing(mut self, routing: SystemRoutingSummary) -> Self {
        self.routing = Some(routing);
        self
    }
}

/// 単一 `State` に対する一括バッチ質問リクエストペイロード (`POST /v1/systemone/state-batch`)。
///
/// `SystemOneRequest` と同一の構造・振る舞いを持つ型エイリアスである。
pub type StateBatchRequest = SystemOneRequest;

/// 単一 `State` に対する一括バッチ質問レスポンスペイロード (`POST /v1/systemone/state-batch`)。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct StateBatchResponse {
    /// 判定に使用したモデルの名前。
    pub model: String,

    /// 各 `question_id` に対応する判定結果マップ。
    pub answers: IndexMap<String, Answer>,

    /// トークン使用統計情報。
    pub usage: Usage,

    /// リクエスト全体の集約ルーティングサマリー (任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<SystemRoutingSummary>,

    /// `State` 特徴量キャッシュがヒットしたかどうかのフラグ。
    pub cache_hit: bool,

    /// 処理対象となった `State` のキャッシュハッシュ値 (16進文字列、任意)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_hash: Option<String>,
}

impl StateBatchResponse {
    /// 新規バッチレスポンスを生成する。
    ///
    /// # 引数
    /// - `model`: 判定に使用したモデルの名前。
    /// - `answers`: 各 `question_id` に対応する判定結果マップ。
    /// - `usage`: トークン使用統計情報。
    /// - `cache_hit`: `State` 特徴量キャッシュがヒットしたかどうか。
    pub fn new(
        model: impl Into<String>,
        answers: IndexMap<String, Answer>,
        usage: Usage,
        cache_hit: bool,
    ) -> Self {
        Self {
            model: model.into(),
            answers,
            usage,
            routing: None,
            cache_hit,
            state_hash: None,
        }
    }

    /// 集約ルーティングサマリーを付与する。
    pub fn with_routing(mut self, routing: SystemRoutingSummary) -> Self {
        self.routing = Some(routing);
        self
    }

    /// `State` ハッシュを付与する。
    pub fn with_state_hash(mut self, state_hash: impl Into<String>) -> Self {
        self.state_hash = Some(state_hash.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_criteria_as_map_or_err() {
        let mut map = IndexMap::new();
        map.insert("k1".to_string(), "v1".to_string());
        let criteria_map = Criteria::Map(map);
        let criteria_list = Criteria::List(vec!["item1".to_string()]);

        assert!(
            criteria_map
                .as_map_or_err(QuestionType::Choice, Some("q1"))
                .is_ok()
        );

        let err_list = criteria_list
            .as_map_or_err(QuestionType::Choice, Some("q1"))
            .unwrap_err();
        match err_list {
            CoreError::InvalidCriteriaType {
                question_id,
                question_type,
                expected,
                actual,
            } => {
                assert_eq!(question_id, Some("q1".to_string()));
                assert_eq!(question_type, QuestionType::Choice);
                assert_eq!(expected, "Map (オブジェクト)");
                assert_eq!(actual, "List (配列)");
            }
            _ => panic!("予期しないエラー型です: {err_list:?}。"),
        }
    }

    #[test]
    fn test_criteria_as_list_or_err() {
        let mut map = IndexMap::new();
        map.insert("k1".to_string(), "v1".to_string());
        let criteria_map = Criteria::Map(map);
        let criteria_list = Criteria::List(vec!["item1".to_string()]);

        assert!(
            criteria_list
                .as_list_or_err(QuestionType::Score, Some("q2"))
                .is_ok()
        );

        let err_map = criteria_map
            .as_list_or_err(QuestionType::Score, Some("q2"))
            .unwrap_err();
        match err_map {
            CoreError::InvalidCriteriaType {
                question_id,
                question_type,
                expected,
                actual,
            } => {
                assert_eq!(question_id, Some("q2".to_string()));
                assert_eq!(question_type, QuestionType::Score);
                assert_eq!(expected, "List (配列)");
                assert_eq!(actual, "Map (オブジェクト)");
            }
            _ => panic!("予期しないエラー型です: {err_map:?}。"),
        }
    }

    #[test]
    fn test_validate_choice_map_empty_and_duplicate() {
        // 1. 正常系
        let valid_map = IndexMap::from([
            ("opt1".to_string(), "説明 1".to_string()),
            ("opt2".to_string(), "説明 2".to_string()),
        ]);
        let crit_valid = Criteria::Map(valid_map);
        assert!(crit_valid.validate_choice_map(Some("q")).is_ok());

        // 2. 空白のみのキー
        let ws_key_map = IndexMap::from([
            ("   ".to_string(), "説明 1".to_string()),
            ("opt2".to_string(), "説明 2".to_string()),
        ]);
        let crit_ws_key = Criteria::Map(ws_key_map);
        assert!(matches!(
            crit_ws_key.validate_choice_map(Some("q")),
            Err(CoreError::EmptyCriteriaLabel { .. })
        ));

        // 3. 空文字・空白のみの説明文は、説明の省略として受け付ける。
        let ws_desc_map = IndexMap::from([
            ("opt1".to_string(), "  \t  ".to_string()),
            ("opt2".to_string(), String::new()),
        ]);
        let crit_ws_desc = Criteria::Map(ws_desc_map);
        assert!(crit_ws_desc.validate_choice_map(Some("q")).is_ok());

        // 4. 重複キー (トリム後一致)
        let dup_key_map = IndexMap::from([
            ("opt1".to_string(), "説明 1".to_string()),
            (" opt1 ".to_string(), "説明 2".to_string()),
        ]);
        let crit_dup_key = Criteria::Map(dup_key_map);
        assert!(matches!(
            crit_dup_key.validate_choice_map(Some("q")),
            Err(CoreError::DuplicateCriteriaLabel { .. })
        ));

        // 5. 説明文どうしの重複は受け付ける。
        let dup_desc_map = IndexMap::from([
            ("opt1".to_string(), "同じ説明".to_string()),
            ("opt2".to_string(), " 同じ説明 ".to_string()),
        ]);
        let crit_dup_desc = Criteria::Map(dup_desc_map);
        assert!(crit_dup_desc.validate_choice_map(Some("q")).is_ok());
    }

    #[test]
    fn test_criteria_map_reads_null_description_as_empty_string() {
        let criteria: Criteria =
            serde_json::from_str(r#"{"a": null, "b": "説明B", "c": ""}"#).unwrap();
        let map = criteria.validate_choice_map(None).unwrap();
        assert_eq!(map["a"], "");
        assert_eq!(map["b"], "説明B");
        assert_eq!(map["c"], "");
    }

    #[test]
    fn test_criteria_map_reads_object_and_array_descriptions_as_json_string() {
        let criteria: Criteria =
            serde_json::from_str(r#"{"a": {"対象": "解約"}, "b": ["x", 1], "c": "説明C"}"#)
                .unwrap();
        let map = criteria.validate_choice_map(None).unwrap();
        assert_eq!(map["a"], r#"{"対象":"解約"}"#);
        assert_eq!(map["b"], r#"["x",1]"#);
        assert_eq!(map["c"], "説明C");
    }

    #[test]
    fn test_criteria_map_rejects_number_and_bool_descriptions() {
        assert!(serde_json::from_str::<Criteria>(r#"{"a": 1, "b": "説明B"}"#).is_err());
        assert!(serde_json::from_str::<Criteria>(r#"{"a": true, "b": "説明B"}"#).is_err());
    }

    #[test]
    fn test_criteria_list_fills_blank_levels_with_zero_origin_index() {
        let cases: [(&str, &str, &[&str]); 7] = [
            ("全要素が null", "[null, null, null]", &["0", "1", "2"]),
            (
                "一部が null",
                r#"["低い", null, "高い"]"#,
                &["低い", "1", "高い"],
            ),
            ("空文字", r#"["", "中", ""]"#, &["0", "中", "2"]),
            (
                "半角空白、タブ、改行、全角空白のみ",
                r#"["  ", "\t\n", "\u3000"]"#,
                &["0", "1", "2"],
            ),
            (
                "上限の 10 段階",
                "[null, null, null, null, null, null, null, null, null, null]",
                &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            ),
            // 前後に空白を持つ文字列と、利用者が書いた数字は変えない。
            (
                "空でない文字列",
                r#"[" 低い ", "5", "null"]"#,
                &[" 低い ", "5", "null"],
            ),
            // ゼロ幅スペースは空白とみなさない。
            ("ゼロ幅スペース", r#"["\u200b", "高"]"#, &["\u{200b}", "高"]),
        ];

        for (name, json, expected) in cases {
            let criteria: Criteria =
                serde_json::from_str(json).unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(criteria.as_list().unwrap(), expected, "{name}");
            assert!(criteria.validate_score_list(None).is_ok(), "{name}");
        }
    }

    /// 質問やリクエストの一部として読み込む場合も、同じ補完がかかる。
    #[test]
    fn test_question_fills_blank_score_levels_with_index() {
        let request: SystemOneRequest = serde_json::from_value(serde_json::json!({
            "state": "入力",
            "questions": {
                "q": {"type": "score", "instructions": "評価せよ。", "criteria": [null, "高"]}
            },
        }))
        .unwrap();

        let list = request.questions["q"]
            .validate_score_list(Some("q"))
            .unwrap();
        assert_eq!(list, ["0", "高"]);
        // 再シリアライズでは、補った後の文字列を出力する。
        assert_eq!(
            serde_json::to_value(&request.questions["q"]).unwrap()["criteria"],
            serde_json::json!(["0", "高"])
        );
    }

    #[test]
    fn test_criteria_list_reads_object_and_array_levels_as_json_string() {
        let criteria: Criteria =
            serde_json::from_str(r#"[{"b": 1, "a": 2}, ["x", 1, null, true], {}, [], null, "高"]"#)
                .unwrap();

        // 空のオブジェクトと配列は、空の要素とみなさない。
        assert_eq!(
            criteria.as_list().unwrap(),
            [
                r#"{"a":2,"b":1}"#,
                r#"["x",1,null,true]"#,
                "{}",
                "[]",
                "4",
                "高"
            ]
        );
        assert!(criteria.validate_score_list(None).is_ok());
    }

    /// 質問やリクエストの一部として読み込む場合も、同じ文字列に直る。
    #[test]
    fn test_question_reads_object_score_levels_as_json_string() {
        let request: SystemOneRequest = serde_json::from_value(serde_json::json!({
            "state": "入力",
            "questions": {
                "q": {
                    "type": "score",
                    "instructions": "評価せよ。",
                    "criteria": [{"label": "低", "level": 1}, {"label": "高", "level": 2}]
                }
            },
        }))
        .unwrap();

        let list = request.questions["q"]
            .validate_score_list(Some("q"))
            .unwrap();
        assert_eq!(
            list,
            [r#"{"label":"低","level":1}"#, r#"{"label":"高","level":2}"#]
        );
        // 再シリアライズでは、直した後の文字列を出力する。
        assert_eq!(
            serde_json::to_value(&request.questions["q"]).unwrap()["criteria"],
            serde_json::json!([r#"{"label":"低","level":1}"#, r#"{"label":"高","level":2}"#])
        );
    }

    #[test]
    fn test_criteria_list_rejects_number_and_bool_levels() {
        for invalid in ["1", "-1", "1.5", "true", "false"] {
            let json = format!(r#"[null, {invalid}]"#);
            assert!(
                serde_json::from_str::<Criteria>(&json).is_err(),
                "要素: {invalid}"
            );
        }
    }

    #[test]
    fn test_question_instructions_deserialization() {
        let text: Question =
            serde_json::from_str(r#"{"type": "noul", "instructions": "解約するか。"}"#).unwrap();
        assert_eq!(text.instructions, "解約するか。");

        let object: Question = serde_json::from_str(
            r#"{"type": "noul", "instructions": {"question": "解約するか。", "plan": "A"}}"#,
        )
        .unwrap();
        // オブジェクトのキーは辞書順に整列される。
        assert_eq!(
            object.instructions,
            r#"{"plan":"A","question":"解約するか。"}"#
        );

        let array: Question =
            serde_json::from_str(r#"{"type": "noul", "instructions": ["解約するか。", 1]}"#)
                .unwrap();
        assert_eq!(array.instructions, r#"["解約するか。",1]"#);

        for invalid in ["null", "1", "true"] {
            let json = format!(r#"{{"type": "noul", "instructions": {invalid}}}"#);
            assert!(
                serde_json::from_str::<Question>(&json).is_err(),
                "instructions: {invalid}"
            );
        }
    }

    #[test]
    fn test_choice_description_falls_back_to_key_when_empty() {
        assert_eq!(choice_description("key", "説明"), "説明");
        assert_eq!(choice_description("key", ""), "key");
        assert_eq!(choice_description("key", "  \t"), "key");
    }

    #[test]
    fn test_answer_score_json_roundtrips_index_keys_and_legend() {
        let stages = [("低", 0.1), ("中", 0.3), ("高", 0.6)]
            .map(|(label, probability)| (label.to_string(), probability));
        let answer = Answer::score(1.5, stages, 0.7);

        let value = serde_json::to_value(&answer).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "type": "score",
                "score": 1.5,
                "legend": {"0": "低", "1": "中", "2": "高"},
                "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
                "confidence": 0.7,
            })
        );

        let restored: Answer = serde_json::from_value(value).unwrap();
        assert_eq!(restored, answer);
    }

    /// 説明文が重複しても、段階は添字で区別される。
    #[test]
    fn test_answer_score_keeps_stages_with_duplicate_labels() {
        let stages = [("同じ", 0.25), ("同じ", 0.75)]
            .map(|(label, probability)| (label.to_string(), probability));
        let answer = Answer::score(0.75, stages, 0.25);

        let value = serde_json::to_value(&answer).unwrap();
        assert_eq!(
            value["legend"],
            serde_json::json!({"0": "同じ", "1": "同じ"})
        );
        assert_eq!(
            value["probabilities"],
            serde_json::json!({"0": 0.25, "1": 0.75})
        );

        let restored: Answer = serde_json::from_value(value).unwrap();
        assert_eq!(restored, answer);
    }

    #[test]
    fn test_answer_logits_roundtrip_through_json() {
        // 生ロジットを持たない回答は、`logits` を出力しない。
        let plain = Answer::noul(0.9);
        assert!(
            serde_json::to_value(&plain)
                .unwrap()
                .get("logits")
                .is_none()
        );

        let with_logits = Answer::noul(0.9).with_logits(vec![2.5, -1.0]);
        let value = serde_json::to_value(&with_logits).unwrap();
        assert_eq!(value["logits"], serde_json::json!([2.5, -1.0]));

        let restored: Answer = serde_json::from_value(value).unwrap();
        assert_eq!(restored, with_logits);
    }

    #[test]
    fn test_system_one_request_include_logits_default_and_explicit() {
        let questions = IndexMap::from([("q".to_string(), Question::new_noul("真か。"))]);
        let request = SystemOneRequest::new("入力", questions);
        assert_eq!(request.include_logits, None);
        assert!(
            serde_json::to_value(&request)
                .unwrap()
                .get("include_logits")
                .is_none()
        );

        let enabled = request.with_include_logits(true);
        let value = serde_json::to_value(&enabled).unwrap();
        assert_eq!(value["include_logits"], serde_json::json!(true));
        let restored: SystemOneRequest = serde_json::from_value(value).unwrap();
        assert_eq!(restored.include_logits, Some(true));
    }

    #[test]
    fn test_answer_deserializes_json_without_type_and_legend() {
        let score: Answer = serde_json::from_value(serde_json::json!({
            "score": 0.8,
            "probabilities": {"低": 0.2, "高": 0.8},
            "confidence": 0.6,
        }))
        .unwrap();
        // legend が無い場合は、キーをそのまま保持し、legend を出力しない。
        let keys: Vec<_> = score.probabilities().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["低", "高"]);
        assert!(
            serde_json::to_value(&score)
                .unwrap()
                .get("legend")
                .is_none()
        );

        let noul: Answer = serde_json::from_value(serde_json::json!({"noul": 0.9})).unwrap();
        assert_eq!(noul.as_noul(), Some(0.9));
        assert_eq!(
            serde_json::to_value(&noul).unwrap(),
            serde_json::json!({"type": "noul", "noul": 0.9})
        );
    }

    #[test]
    fn test_answer_rejects_type_mismatch_and_key_missing_from_legend() {
        let mismatched = serde_json::from_value::<Answer>(serde_json::json!({
            "type": "choice",
            "noul": 0.9,
        }));
        assert!(mismatched.unwrap_err().to_string().contains("'type'"));

        let missing_key = serde_json::from_value::<Answer>(serde_json::json!({
            "type": "score",
            "score": 0.8,
            "legend": {"0": "低"},
            "probabilities": {"0": 0.2, "1": 0.8},
            "confidence": 0.6,
        }));
        assert!(missing_key.unwrap_err().to_string().contains("'legend'"));
    }

    #[test]
    fn test_validate_score_list_accepts_duplicate_and_empty_levels() {
        let cases: [(&str, &[&str]); 5] = [
            ("重複なし", &["低", "中", "高"]),
            ("完全一致の重複", &["同じ", "同じ", "同じ"]),
            ("前後の空白を除くと一致する重複", &["低", "中", " 低 "]),
            // 空の要素は JSON の読み込みで添字に置き換わる。コードで組み立てた配列は拒否しない。
            ("空文字", &["", "中", "高"]),
            ("空白のみ", &["低", "  \n  ", "高"]),
        ];
        for (name, levels) in cases {
            let criteria = Criteria::List(levels.iter().map(|s| s.to_string()).collect());
            let list = criteria
                .validate_score_list(Some("q"))
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(list, levels, "{name}");
        }
    }

    /// 読み込み時の変換で同じ文字列になる段階も、受け付ける。
    #[test]
    fn test_validate_score_list_accepts_levels_merged_by_deserialization() {
        let cases: [(&str, &str, &[&str]); 3] = [
            ("補った添字と利用者の数字", r#"["1", null]"#, &["1", "1"]),
            (
                "キーの順序だけが違うオブジェクト",
                r#"[{"a": 1, "b": 2}, {"b": 2, "a": 1}]"#,
                &[r#"{"a":1,"b":2}"#, r#"{"a":1,"b":2}"#],
            ),
            (
                "配列と同じ内容の文字列",
                r#"[["x"], "[\"x\"]"]"#,
                &[r#"["x"]"#, r#"["x"]"#],
            ),
        ];
        for (name, json, expected) in cases {
            let criteria: Criteria =
                serde_json::from_str(json).unwrap_or_else(|err| panic!("{name}: {err}"));
            let list = criteria
                .validate_score_list(None)
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(list, expected, "{name}");
        }
    }

    #[test]
    fn test_is_duplicated_level_compares_trimmed_text() {
        let cases: [(&str, &[&str], &str, bool); 7] = [
            ("重複なし", &["低", "高"], "高", false),
            ("完全一致", &["高", "低", "高"], "高", true),
            ("前後の空白の違い", &["高", " 高\u{3000}"], "高", true),
            ("重複しない側の段階", &["高", "低", "高"], "低", false),
            ("部分一致", &["高", "最高"], "高", false),
            ("大文字と小文字の違い", &["High", "high"], "High", false),
            ("空の一覧", &[], "高", false),
        ];
        for (name, levels, label, expected) in cases {
            assert_eq!(
                is_duplicated_level(levels.iter().copied(), label),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn test_duplicated_level_note_adds_index_only_to_duplicates() {
        let levels = ["低", "高", "高"];
        assert_eq!(
            duplicated_level_note(levels, "高", "2").as_deref(),
            Some("(段階 2)")
        );
        assert_eq!(duplicated_level_note(levels, "低", "0"), None);
    }
}
