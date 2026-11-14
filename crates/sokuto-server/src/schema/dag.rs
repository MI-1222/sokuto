//! # DAG 実行エンドポイント向け DTO スキーマモジュール
//!
//! 非同期グラフ巡回、反事実ルール、および多段階条件分岐判定を処理する
//! 宣言的 DAG 定義のリクエスト・レスポンス構造体を定義する。

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use sokuto_core::gating::GatingMetadata;
use sokuto_core::schema::{Answer, Question};
use sokuto_runtime::dag::schema::{
    DagDefinition, DagExecutionResult, DagNode, DagNodeType, NodeCondition, NodeConditionOp,
    StepExecutionResult,
};
use utoipa::ToSchema;

/// DAG 実行リクエスト構造体。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagRequest {
    /// 判断の材料となる非構造化コンテキストデータ(文字列、オブジェクト、配列など)。
    #[schema(value_type = Object)]
    pub state: serde_json::Value,

    /// 実行対象の宣言的 DAG 定義。
    pub dag: DagDefinitionDto,

    /// クライアント指定のハードタイムアウト(ミリ秒、任意)。DAG 定義内の timeout_ms より優先される。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// 宣言的 DAG 定義 DTO 構造体。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagDefinitionDto {
    /// DAG の一意識別子。
    pub dag_id: String,

    /// 全体タイムアウト時間(ミリ秒)。
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,

    /// 実行開始ノードの識別子。
    pub entry_node: String,

    /// DAG を構成するノードマップ。
    pub nodes: IndexMap<String, DagNodeDto>,
}

fn default_timeout_ms() -> u64 {
    100
}

/// DAG ノード種別 DTO。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DagNodeTypeDto {
    /// 単一質問のモデル推論を実行するノード。
    Inference,
    /// 先行ノードの判定値・確信度のみに基づいて遷移先を決定する純粋な条件分岐ノード。
    Branch,
    /// 独立した複数の質問を並行実行し合流するノード。
    Parallel,
    /// 確信度不足や例外検知時に上位 LLM または人手へ委ねるエスカレーションノード。
    Escalate,
}

/// DAG を構成する個々のノード定義 DTO。
///
/// `sokuto-runtime` の `DagNode` と同じく、`node_type` をタグとする直和型で表現する。
/// 種別ごとに必要なフィールドのみを持つため、種別に合わないフィールドの指定や
/// 必須フィールドの欠落はデシリアライズ時点で拒否され、不正な組み合わせを型で排除できる。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
#[serde(tag = "node_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DagNodeDto {
    /// 単一質問のモデル推論を実行するノード。
    Inference {
        /// 推論で実行する質問仕様。
        question: Question,

        /// ノード完了後の条件付き遷移規則リスト。先頭から順に評価される。
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        conditions: Vec<NodeConditionDto>,

        /// 推論の理由説明文。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// 先行ノードの判定値・確信度のみに基づいて遷移先を決定する純粋な条件分岐ノード。
    Branch {
        /// ノード完了後の条件付き遷移規則リスト。先頭から順に評価される。
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        conditions: Vec<NodeConditionDto>,

        /// 分岐の理由説明文。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// 独立した複数の質問を並行実行し合流するノード。独自の遷移条件は持てない。
    Parallel {
        /// 並行実行対象となるノード ID 一覧。
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        parallel_nodes: Vec<String>,

        /// 並行実行完了後の合流先ノード ID。
        join_node: String,

        /// 並行実行の理由説明文。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    /// 確信度不足や例外検知時に上位 LLM または人手へ委ねるエスカレーションノード。終端であり遷移条件は持てない。
    Escalate {
        /// エスカレーションの理由説明文。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

/// 条件付き遷移規則 DTO。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct NodeConditionDto {
    /// 評価対象フィールド (`"answer"`, `"confidence"`, `"route"` など)。
    pub field: String,

    /// 比較演算子。
    pub op: NodeConditionOpDto,

    /// 比較対象の値。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub value: Option<serde_json::Value>,

    /// 条件合致時の遷移先ノード ID。
    pub target_node: String,
}

/// 条件評価演算子 DTO。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum NodeConditionOpDto {
    /// 等価 (`==`)。
    Eq,
    /// 不等価 (`!=`)。
    Neq,
    /// より大きい (`>`)。
    Gt,
    /// 以上 (`>=`)。
    Gte,
    /// より小さい (`<`)。
    Lt,
    /// 以下 (`<=`)。
    Lte,
    /// 配列に含まれる (`in`)。
    In,
    /// 確信度が指定値以上。
    ConfidenceGte,
    /// 確信度が指定値未満。
    ConfidenceLt,
}

/// DAG 実行の終了ステータス。
///
/// JSON 上では `"completed"` / `"escalated"` の文字列として表現される。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DagExecutionStatus {
    /// 全ノードの巡回が完了し、エスカレーションなしで終了した。
    Completed,
    /// エスカレーションノードへ到達し、上位判断へ委ねる形で終了した。
    Escalated,
}

impl DagExecutionStatus {
    /// エスカレーション発生有無から終了ステータスを決定する。
    pub fn from_escalated(escalated: bool) -> Self {
        if escalated {
            Self::Escalated
        } else {
            Self::Completed
        }
    }

    /// シリアライズ表現と一致する静的文字列 (メトリクスラベル・ログ用) を返す。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Escalated => "escalated",
        }
    }
}

/// DAG 実行レスポンス構造体。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagResponse {
    /// 実行された DAG の識別子。
    pub dag_id: String,

    /// 実行終了ステータス。
    pub status: DagExecutionStatus,

    /// 最終到達ノード ID。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_node: Option<String>,

    /// 最終推論ノードの決定結果(推論ノードを通過した場合)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_decision: Option<Answer>,

    /// 辿ったノード ID の実行経路。
    pub execution_path: Vec<String>,

    /// 各ノードの実行詳細マップ(ノード ID -> 実行記録)。
    pub steps: IndexMap<String, DagStepResultDto>,

    /// エスカレーション発生時の診断情報(該当する場合)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation: Option<DagEscalationDetailDto>,

    /// リソース消費サマリー(`completion_tokens: 0` を含む)。
    pub usage: DagUsageDto,
}

/// 単一ステップの実行結果 DTO。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagStepResultDto {
    /// 実行ノード ID。
    pub node_id: String,

    /// ノード種別。
    pub node_type: DagNodeTypeDto,

    /// 推論ノードの場合の判定結果。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<Answer>,

    /// ステップ実行所要時間(ミリ秒)。
    pub duration_ms: f64,

    /// 次に遷移したノード ID。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_node: Option<String>,

    /// ノードの理由または補足メッセージ。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// エスカレーション発生時の詳細診断情報 DTO。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagEscalationDetailDto {
    /// エスカレーション理由。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,

    /// エスカレーションをトリガーしたノード ID。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,

    /// 上位 LLM (System 2) 向け Guided CoT プロンプト案。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,

    /// ゲーティング詳細メタデータ。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gating: Option<GatingMetadata>,
}

/// DAG 実行のリソース消費サマリー DTO。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct DagUsageDto {
    /// DAG 全体の実行所要時間(ミリ秒)。
    pub total_duration_ms: f64,

    /// 実行されたステップ数。
    pub steps_executed: usize,

    /// 自己回帰生成トークン数(常に 0)。
    pub completion_tokens: usize,
}

// ---------------------------------------------------------------------------
// sokuto-runtime 型との相互変換 (From / Into) 実装
// ---------------------------------------------------------------------------

impl From<DagNodeTypeDto> for DagNodeType {
    fn from(dto: DagNodeTypeDto) -> Self {
        match dto {
            DagNodeTypeDto::Inference => DagNodeType::Inference,
            DagNodeTypeDto::Branch => DagNodeType::Branch,
            DagNodeTypeDto::Parallel => DagNodeType::Parallel,
            DagNodeTypeDto::Escalate => DagNodeType::Escalate,
        }
    }
}

impl From<DagNodeType> for DagNodeTypeDto {
    fn from(kind: DagNodeType) -> Self {
        match kind {
            DagNodeType::Inference => DagNodeTypeDto::Inference,
            DagNodeType::Branch => DagNodeTypeDto::Branch,
            DagNodeType::Parallel => DagNodeTypeDto::Parallel,
            DagNodeType::Escalate => DagNodeTypeDto::Escalate,
        }
    }
}

impl From<NodeConditionOpDto> for NodeConditionOp {
    fn from(dto: NodeConditionOpDto) -> Self {
        match dto {
            NodeConditionOpDto::Eq => NodeConditionOp::Eq,
            NodeConditionOpDto::Neq => NodeConditionOp::Neq,
            NodeConditionOpDto::Gt => NodeConditionOp::Gt,
            NodeConditionOpDto::Gte => NodeConditionOp::Gte,
            NodeConditionOpDto::Lt => NodeConditionOp::Lt,
            NodeConditionOpDto::Lte => NodeConditionOp::Lte,
            NodeConditionOpDto::In => NodeConditionOp::In,
            NodeConditionOpDto::ConfidenceGte => NodeConditionOp::ConfidenceGte,
            NodeConditionOpDto::ConfidenceLt => NodeConditionOp::ConfidenceLt,
        }
    }
}

impl From<NodeConditionOp> for NodeConditionOpDto {
    fn from(op: NodeConditionOp) -> Self {
        match op {
            NodeConditionOp::Eq => NodeConditionOpDto::Eq,
            NodeConditionOp::Neq => NodeConditionOpDto::Neq,
            NodeConditionOp::Gt => NodeConditionOpDto::Gt,
            NodeConditionOp::Gte => NodeConditionOpDto::Gte,
            NodeConditionOp::Lt => NodeConditionOpDto::Lt,
            NodeConditionOp::Lte => NodeConditionOpDto::Lte,
            NodeConditionOp::In => NodeConditionOpDto::In,
            NodeConditionOp::ConfidenceGte => NodeConditionOpDto::ConfidenceGte,
            NodeConditionOp::ConfidenceLt => NodeConditionOpDto::ConfidenceLt,
        }
    }
}

impl From<NodeConditionDto> for NodeCondition {
    fn from(dto: NodeConditionDto) -> Self {
        Self {
            field: dto.field,
            op: dto.op.into(),
            value: dto.value,
            target_node: dto.target_node,
        }
    }
}

impl From<NodeCondition> for NodeConditionDto {
    fn from(c: NodeCondition) -> Self {
        Self {
            field: c.field,
            op: c.op.into(),
            value: c.value,
            target_node: c.target_node,
        }
    }
}

impl From<DagNodeDto> for DagNode {
    fn from(dto: DagNodeDto) -> Self {
        match dto {
            DagNodeDto::Inference {
                question,
                conditions,
                reason,
            } => DagNode::Inference {
                question,
                conditions: conditions.into_iter().map(Into::into).collect(),
                reason,
            },
            DagNodeDto::Branch { conditions, reason } => DagNode::Branch {
                conditions: conditions.into_iter().map(Into::into).collect(),
                reason,
            },
            DagNodeDto::Parallel {
                parallel_nodes,
                join_node,
                reason,
            } => DagNode::Parallel {
                parallel_nodes,
                join_node,
                reason,
            },
            DagNodeDto::Escalate { reason } => DagNode::Escalate { reason },
        }
    }
}

impl From<DagNode> for DagNodeDto {
    fn from(node: DagNode) -> Self {
        match node {
            DagNode::Inference {
                question,
                conditions,
                reason,
            } => Self::Inference {
                question,
                conditions: conditions.into_iter().map(Into::into).collect(),
                reason,
            },
            DagNode::Branch { conditions, reason } => Self::Branch {
                conditions: conditions.into_iter().map(Into::into).collect(),
                reason,
            },
            DagNode::Parallel {
                parallel_nodes,
                join_node,
                reason,
            } => Self::Parallel {
                parallel_nodes,
                join_node,
                reason,
            },
            DagNode::Escalate { reason } => Self::Escalate { reason },
        }
    }
}

impl From<DagDefinitionDto> for DagDefinition {
    fn from(dto: DagDefinitionDto) -> Self {
        Self {
            dag_id: dto.dag_id,
            timeout_ms: dto.timeout_ms,
            entry_node: dto.entry_node,
            nodes: dto.nodes.into_iter().map(|(k, v)| (k, v.into())).collect(),
        }
    }
}

impl From<DagDefinition> for DagDefinitionDto {
    fn from(dag: DagDefinition) -> Self {
        let mut nodes = IndexMap::with_capacity(dag.nodes.len());
        for (k, v) in dag.nodes {
            nodes.insert(k, v.into());
        }
        Self {
            dag_id: dag.dag_id,
            timeout_ms: dag.timeout_ms,
            entry_node: dag.entry_node,
            nodes,
        }
    }
}

impl From<StepExecutionResult> for DagStepResultDto {
    fn from(step: StepExecutionResult) -> Self {
        Self {
            node_id: step.node_id,
            node_type: step.node_type.into(),
            answer: step.answer,
            duration_ms: step.duration_ms,
            next_node: step.next_node,
            reason: step.reason,
        }
    }
}

impl From<DagExecutionResult> for DagResponse {
    fn from(res: DagExecutionResult) -> Self {
        let status = DagExecutionStatus::from_escalated(res.escalated);

        let final_node = res.execution_path.last().cloned();
        let steps_executed = res.steps.len();

        let mut steps = IndexMap::with_capacity(res.steps.len());
        for (k, v) in res.steps {
            steps.insert(k, v.into());
        }

        let escalation = if res.escalated {
            Some(DagEscalationDetailDto {
                reason: res.escalation_reason,
                node_id: res.escalation_node_id,
                prompt: res.escalation_prompt,
                gating: res.escalation_gating,
            })
        } else {
            None
        };

        Self {
            dag_id: res.dag_id,
            status,
            final_node,
            final_decision: res.final_answer,
            execution_path: res.execution_path,
            steps,
            escalation,
            usage: DagUsageDto {
                total_duration_ms: res.total_duration_ms,
                steps_executed,
                completion_tokens: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse_node(value: serde_json::Value) -> Result<DagNodeDto, serde_json::Error> {
        serde_json::from_value(value)
    }

    #[test]
    fn test_deserialize_inference_node_with_all_fields_succeeds() {
        let node = parse_node(json!({
            "node_type": "inference",
            "question": {"type": "noul", "instructions": "テスト質問"},
            "conditions": [
                {"field": "answer", "op": "eq", "value": true, "target_node": "next"}
            ],
            "reason": "理由"
        }));
        assert!(matches!(
            node,
            Ok(DagNodeDto::Inference { ref conditions, .. }) if conditions.len() == 1
        ));
    }

    #[test]
    fn test_deserialize_inference_missing_question_fails() {
        let res = parse_node(json!({"node_type": "inference"}));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_parallel_missing_join_node_fails() {
        let res = parse_node(json!({
            "node_type": "parallel",
            "parallel_nodes": ["task1"]
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_parallel_with_conditions_fails() {
        let res = parse_node(json!({
            "node_type": "parallel",
            "parallel_nodes": ["task1"],
            "join_node": "join",
            "conditions": []
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_escalate_with_conditions_fails() {
        let res = parse_node(json!({
            "node_type": "escalate",
            "conditions": [
                {"field": "confidence", "op": "confidence_gte", "value": 0.5, "target_node": "root"}
            ]
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_branch_with_parallel_fields_fails() {
        let res = parse_node(json!({
            "node_type": "branch",
            "join_node": "join"
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_inference_with_parallel_fields_fails() {
        let res = parse_node(json!({
            "node_type": "inference",
            "question": {"type": "noul", "instructions": "テスト質問"},
            "parallel_nodes": []
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_deserialize_unknown_node_type_fails() {
        let res = parse_node(json!({"node_type": "unknown"}));
        assert!(res.is_err());
    }

    #[test]
    fn test_node_dto_runtime_roundtrip_preserves_node() {
        let dto = DagNodeDto::Parallel {
            parallel_nodes: vec!["task1".to_string(), "task2".to_string()],
            join_node: "join".to_string(),
            reason: Some("並行評価".to_string()),
        };
        let node: DagNode = dto.clone().into();
        assert_eq!(DagNodeDto::from(node), dto);
    }
}
