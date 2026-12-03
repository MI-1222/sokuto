"""sokuto System 1 / System 2 カスケード統合 SDK パッケージ。

確信度の高い判定はローカルの非自己回帰判断エンジン (sokuto / System 1) の結果で確定し、
僅差の拮抗や未知ドメイン (OOD) の疑いがある事例だけを、
自己回帰 LLM (System 2) へ中立的対比型 Triage プロンプトによりエスカレーションする。
System 1 で完結する割合は、モデル、閾値、入力の分布によって変わり、測定していない。
"""

from .circuit_breaker import CircuitBreaker, CircuitState
from .client import SokutoCascadeClient, SokutoCascadeClientSync
from .gating import (
    calculate_entropy,
    calculate_score_metrics,
    calculate_top_margin,
    compute_free_energy,
    evaluate_gating,
)
from .providers import (
    CallableSystem2Provider,
    GenericHttpSystem2Provider,
    MockSystem2Provider,
    System2Provider,
    System2Response,
)
from .triage import synthesize_triage_prompt
from .types import (
    CascadeResult,
    CascadeSource,
    Criteria,
    CriteriaElement,
    DecisionRoute,
    GatingConfig,
    GatingDecision,
    TriagePrompt,
)

__all__ = [
    "CallableSystem2Provider",
    "CascadeResult",
    "CascadeSource",
    "CircuitBreaker",
    "CircuitState",
    "Criteria",
    "CriteriaElement",
    "DecisionRoute",
    "GatingConfig",
    "GatingDecision",
    "GenericHttpSystem2Provider",
    "MockSystem2Provider",
    "SokutoCascadeClient",
    "SokutoCascadeClientSync",
    "System2Provider",
    "System2Response",
    "TriagePrompt",
    "calculate_entropy",
    "calculate_score_metrics",
    "calculate_top_margin",
    "compute_free_energy",
    "evaluate_gating",
    "synthesize_triage_prompt",
]
