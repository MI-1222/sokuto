"""カスケード統合 SDK 向け共通型定義モジュール。

System 1 (sokuto) と System 2 (フロンティア LLM) のハイブリッド実行における
3軸ゲーティング判定結果、サーキットブレーカー状態、対比プロンプト定義、
および統合実行結果コンテナを提供する。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

type CriteriaElement = str | Mapping[str, Any] | Sequence[Any] | None
"""Choice の候補の説明文、または Score の評価段階に指定できる値。"""

type Criteria = Mapping[str, CriteriaElement] | Sequence[CriteriaElement]
"""評価基準。Choice は候補ラベルから説明文への対応、Score は低い順に並べた段階の列。"""


class DecisionRoute(StrEnum):
    """ゲーティング判定に基づく意思決定ルート種別。"""

    AUTO_EXECUTE = "auto_execute"
    CONFIRM_OR_ESCALATE = "confirm_or_escalate"
    FALLBACK = "fallback"


class CascadeSource(StrEnum):
    """判定を出力した実行主体。"""

    SYSTEM1 = "system1"
    SYSTEM2 = "system2"


class GatingConfig(BaseModel):
    """3軸 Pareto 最適ゲーティングの閾値設定。

    Attributes:
        margin_threshold (float): Top-Margin 閾値。上位2候補の確率差がこの値未満のときエスカレーションする。
        entropy_threshold (float): 正規化シャノンエントロピー上限。この値を超過したときエスカレーションする。
        energy_threshold (float | None): 正規化自由エネルギーの上限。
            Choice で、サーバーの応答の `gating.energy` がこの値を超えたとき、OOD とみなしエスカレーションする。
            `gating.energy` は、候補数 K の分 (T ln K) を補正した値で、`compute_free_energy` の値とは尺度が違う。
            指定した場合は、サーバーの `gating.is_ood` に加えて常に適用する(どちらかが OOD を示せば OOD)。
            未指定(None)の場合は、サーバーの応答に `gating.is_ood` があればその判定だけを使い、
            無い場合のみ -1.0 (sokuto-core の既定値) で判定する。配布モデルの較正値は、これと異なりうる。
        score_var_threshold (float): Score 型判定の正規化分散上限。
        bimodality_threshold (float): Score 型判定の双峰性係数限界。二極対立を検知したときエスカレーションする。
        energy_temperature (float | None): 自由エネルギーの温度。SDK の判定では使わず、サーバーにも送らない。
            `gating.energy` の温度は、サーバーの設定 (配布モデルの `calibration.json` など) で決まる。
            リクエストごとに変える場合は、`SokutoClient.predict_batch` の引数 `gating` の辞書で
            `energy_temperature` を送る。サーバーは、その値を設定より優先する。
    """

    model_config = ConfigDict(frozen=True)

    margin_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Top-Margin 判定閾値。",
    )
    entropy_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="正規化シャノンエントロピー上限値。",
    )
    energy_threshold: float | None = Field(
        default=None,
        description=(
            "正規化自由エネルギー (サーバーの gating.energy) の上限値 (OOD 安全弁)。"
            "指定するとサーバーの gating.is_ood に加えて常に適用する。"
            "未指定ならサーバーの is_ood を使い、is_ood が無い場合のみ -1.0 で判定する。"
        ),
    )
    score_var_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Score 型における許容正規化分散上限値。",
    )
    bimodality_threshold: float = Field(
        default=0.555,
        ge=0.0,
        le=1.0,
        description="Score 型における双峰性係数 (二極化) 限界値。",
    )
    energy_temperature: float | None = Field(
        default=None,
        gt=0.0,
        description="自由エネルギーの温度。SDK の判定では使わず、サーバーにも送らない。",
    )


class GatingDecision(BaseModel):
    """3軸 Pareto ゲーティングの判定結果および診断メトリクス。

    Attributes:
        route (DecisionRoute): 確定されたルーティング種別。
        escalate (bool): System 2 への委任が必要であるかどうかの真偽値。
        confidence (float): 判定に用いられた較正済み確信度。
        top_margin (float | None): 上位2候補の確率差。
        normalized_entropy (float | None): 確率分布の正規化シャノンエントロピー。
        free_energy (float | None): 正規化自由エネルギー。`evaluate_gating` の引数 `free_energy` か、
            サーバーの応答の `gating.energy` (Choice のみ) の値。Choice の OOD 判定に使う。
        is_ood (bool): 未知カテゴリ・分布外 (OOD) として検知されたか。
        reason (str): ルーティング判定の根拠説明文。
        top_candidates (list[tuple[str, float]]): 確率上位候補のリスト。
    """

    model_config = ConfigDict(frozen=True)

    route: DecisionRoute = Field(description="判定されたルート。")
    escalate: bool = Field(description="エスカレーション要否フラグ。")
    confidence: float = Field(ge=0.0, le=1.0, description="実効確信度。")
    top_margin: float | None = Field(default=None, description="上位2候補差分。")
    normalized_entropy: float | None = Field(default=None, description="正規化エントロピー。")
    free_energy: float | None = Field(default=None, description="自由エネルギー。")
    is_ood: bool = Field(default=False, description="OOD 検知フラグ。")
    reason: str = Field(description="判定理由。")
    top_candidates: list[tuple[str, float]] = Field(
        default_factory=list,
        description="確率上位候補と確率のタプル列。",
    )


class TriagePrompt(BaseModel):
    """アンカリング思考汚染防止ニュートラル対比型プロンプト。

    Attributes:
        system_prompt (str): システムプロンプト。中立性と事前確率無視を義務付ける。
        user_prompt (str): ユーザー入力プロンプト。候補 A と候補 B を対等に提示する。
        structured_schema (dict[str, Any]): System 2 に要求する構造化出力スキーマ。
    """

    model_config = ConfigDict(frozen=True)

    system_prompt: str = Field(description="中立検証を促すシステムプロンプト。")
    user_prompt: str = Field(description="対照形式のユーザープロンプト。")
    structured_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema 仕様。",
    )


class CascadeResult[T](BaseModel):
    """カスケード推論の最終確定結果および監査証跡コンテナ。

    Attributes:
        decision (T): 確定判定結果 (型安全な値または Pydantic モデル)。
        source (CascadeSource): 判定主体 ('system1' または 'system2')。
        gating (GatingDecision): 判定時の 3 軸ゲーティング詳細。
        latency_ms (float): 全体所要時間 (ミリ秒)。
        escalation_reason (str | None): System 2 への委任理由。
        system2_thinking (str | None): System 2 が出力した思考連鎖 (CoT)。
        model_name (str | None): 推論を担当したモデル識別子。System 1 で確定した場合にのみ設定され、
            System 2 へエスカレーションした場合は None となる。
        raw_s1_response (dict[str, Any] | None): System 1 の生レスポンス。
        raw_s2_response (dict[str, Any] | None): System 2 の生レスポンス。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    decision: T = Field(description="確定された判定値。")
    source: CascadeSource = Field(description="判定元システム。")
    gating: GatingDecision = Field(description="ゲーティング評価結果。")
    latency_ms: float = Field(default=0.0, description="処理所要時間 (ms)。")
    escalation_reason: str | None = Field(default=None, description="委任根拠理由。")
    system2_thinking: str | None = Field(default=None, description="System 2 の推論過程。")
    model_name: str | None = Field(
        default=None,
        description="System 1 で確定した場合のモデル識別子。System 2 へエスカレーションした場合は None。",
    )
    triage_prompt: TriagePrompt | None = Field(
        default=None,
        description="エスカレーション時に手元の State で再構成された対比型プロンプト。",
    )
    raw_s1_response: dict[str, Any] | None = Field(default=None, description="S1 生データ。")
    raw_s2_response: dict[str, Any] | None = Field(default=None, description="S2 生データ。")
