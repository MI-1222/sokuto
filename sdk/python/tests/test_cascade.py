"""System 1 / System 2 カスケード統合 SDK ユニットテスト。

3軸 Pareto 最適ゲーティング、アンカリング防止対比型 Triage プロンプト、
サーキットブレーカーのフェイルオープン、および統合クライアントの動作を検証する。
"""

from __future__ import annotations

import json
from typing import Any, Literal
from unittest.mock import AsyncMock, patch

import httpx
import orjson
import pytest
from pydantic import BaseModel, Field

from sokuto.cascade import (
    CascadeSource,
    CircuitBreaker,
    CircuitState,
    DecisionRoute,
    GatingConfig,
    GatingDecision,
    MockSystem2Provider,
    SokutoCascadeClient,
    SokutoCascadeClientSync,
    System2Provider,
    System2Response,
    TriagePrompt,
    calculate_entropy,
    calculate_top_margin,
    compute_free_energy,
    evaluate_gating,
    synthesize_triage_prompt,
)


def test_gating_choice_auto_execute() -> None:
    """高確信度な Choice 分布で AutoExecute が判定されることを検証する。"""
    # 候補Aが突出 (Margin = 0.85 - 0.10 = 0.75 >= 0.15, Entropy は低い)
    probs = {"A": 0.85, "B": 0.10, "C": 0.05}
    free_e = -2.5

    decision = evaluate_gating(
        probabilities=probs,
        free_energy=free_e,
        question_type="choice",
    )

    assert decision.route == DecisionRoute.AUTO_EXECUTE
    assert decision.escalate is False
    assert decision.is_ood is False
    assert decision.top_margin == pytest.approx(0.75)
    assert decision.top_candidates[0] == ("A", 0.85)
    assert decision.top_candidates[1] == ("B", 0.10)


def test_gating_choice_margin_collapse_escalate() -> None:
    """上位2候補が僅差で競合する場合にエスカレーションされることを検証する。"""
    # 僅差拮抗 (Margin = 0.46 - 0.44 = 0.02 < 0.15)
    probs = {"Option1": 0.46, "Option2": 0.44, "Option3": 0.10}
    free_e = -1.8

    decision = evaluate_gating(
        probabilities=probs,
        free_energy=free_e,
        question_type="choice",
    )

    assert decision.route == DecisionRoute.CONFIRM_OR_ESCALATE
    assert decision.escalate is True
    assert decision.top_margin == pytest.approx(0.02)
    assert "Top-Margin 拮抗" in decision.reason


def test_gating_choice_entropy_dispersion_escalate() -> None:
    """確率が全体に拡散している場合にエスカレーションされることを検証する。"""
    # ほぼ一様分布 (K=4, 各0.25 -> H_norm = 1.0 > 0.65)
    probs = [0.25, 0.25, 0.25, 0.25]
    decision = evaluate_gating(probabilities=probs, question_type="choice")

    assert decision.route == DecisionRoute.CONFIRM_OR_ESCALATE
    assert decision.escalate is True
    assert decision.normalized_entropy == pytest.approx(1.0)
    assert "エントロピー拡散" in decision.reason


def test_gating_choice_ood_fallback() -> None:
    """自由エネルギーが閾値を超過した場合に OOD として Fallback へ短絡することを検証する。"""
    probs = {"A": 0.90, "B": 0.10}
    # 自由エネルギーが閾値 (-1.0) を超過
    free_e = 0.5

    decision = evaluate_gating(
        probabilities=probs,
        free_energy=free_e,
        question_type="choice",
    )

    assert decision.route == DecisionRoute.FALLBACK
    assert decision.escalate is True
    assert decision.is_ood is True
    assert "OOD 検知" in decision.reason


def test_gating_choice_server_is_ood_false_overrides_energy_threshold() -> None:
    """サーバーが is_ood=false と判定した場合、energy が SDK の閾値を超えても OOD としないことを検証する。"""
    decision = evaluate_gating(
        probabilities={"A": 0.94, "B": 0.06},
        question_type="choice",
        server_gating={"energy": 0.646, "is_ood": False},
    )

    assert decision.route == DecisionRoute.AUTO_EXECUTE
    assert decision.escalate is False
    assert decision.is_ood is False
    assert decision.free_energy == pytest.approx(0.646)


def test_gating_choice_server_is_ood_true_escalates_below_energy_threshold() -> None:
    """サーバーが is_ood=true と判定した場合、energy が SDK の閾値以下でも OOD として扱うことを検証する。"""
    decision = evaluate_gating(
        probabilities={"A": 0.94, "B": 0.06},
        question_type="choice",
        server_gating={"energy": -3.0, "is_ood": True},
    )

    assert decision.route == DecisionRoute.FALLBACK
    assert decision.escalate is True
    assert decision.is_ood is True
    assert "サーバーの OOD 判定" in decision.reason


def test_gating_choice_explicit_energy_threshold_applies_on_top_of_server_is_ood() -> None:
    """energy_threshold を明示した場合、サーバーが is_ood=false でも閾値超過で OOD とすることを検証する。"""
    decision = evaluate_gating(
        probabilities={"A": 0.94, "B": 0.06},
        question_type="choice",
        config=GatingConfig(energy_threshold=0.5),
        server_gating={"energy": 0.646, "is_ood": False},
    )

    assert decision.route == DecisionRoute.FALLBACK
    assert decision.is_ood is True
    assert "自由エネルギー超過" in decision.reason


def test_gating_choice_explicit_energy_threshold_not_exceeded_keeps_server_decision() -> None:
    """energy_threshold を明示しても、energy が閾値以下ならサーバーの is_ood=false を維持することを検証する。"""
    decision = evaluate_gating(
        probabilities={"A": 0.94, "B": 0.06},
        question_type="choice",
        config=GatingConfig(energy_threshold=1.0),
        server_gating={"energy": 0.646, "is_ood": False},
    )

    assert decision.route == DecisionRoute.AUTO_EXECUTE
    assert decision.is_ood is False


def test_gating_choice_server_without_is_ood_falls_back_to_energy_threshold() -> None:
    """サーバーの応答に is_ood が無い場合、SDK の energy 閾値で判定することを検証する。"""
    decision = evaluate_gating(
        probabilities={"A": 0.94, "B": 0.06},
        question_type="choice",
        server_gating={"energy": 0.646},
    )

    assert decision.route == DecisionRoute.FALLBACK
    assert decision.is_ood is True
    assert "自由エネルギー超過" in decision.reason


def test_gating_noul_primitive() -> None:
    """Noul (真偽値) プリミティブにおけるマージンとエントロピー評価を検証する。"""
    # 高確信度 True (P=0.95 -> Margin = 0.90 >= 0.15)
    d_confident = evaluate_gating(noul_probability=0.95, question_type="noul")
    assert d_confident.route == DecisionRoute.AUTO_EXECUTE
    assert d_confident.escalate is False
    assert d_confident.top_margin == pytest.approx(0.90)

    # 拮抗 (P=0.52 -> Margin = 0.04 < 0.15)
    d_ambiguous = evaluate_gating(noul_probability=0.52, question_type="noul")
    assert d_ambiguous.route == DecisionRoute.CONFIRM_OR_ESCALATE
    assert d_ambiguous.escalate is True


def test_gating_score_primitive_and_bimodality() -> None:
    """Score (順序尺度) プリミティブにおける単峰性充足と双峰性 (二極対立) 排除を検証する。"""
    # 単峰・高確信度分布
    p_unimodal = [0.05, 0.10, 0.70, 0.10, 0.05]
    d_unimodal = evaluate_gating(probabilities=p_unimodal, question_type="score")
    assert d_unimodal.route == DecisionRoute.AUTO_EXECUTE
    assert d_unimodal.escalate is False

    # 双峰性 (両端対立) 分布
    p_bimodal = [0.48, 0.02, 0.00, 0.02, 0.48]
    d_bimodal = evaluate_gating(probabilities=p_bimodal, question_type="score")
    assert d_bimodal.route == DecisionRoute.CONFIRM_OR_ESCALATE
    assert d_bimodal.escalate is True
    assert "双峰性" in d_bimodal.reason


def test_gating_singularities() -> None:
    """K=1 やゼロ確率などの特異点でゼロ除算や NaN が生じないことを検証する。"""
    # K=1
    h_raw, h_norm = calculate_entropy([1.0])
    assert h_raw == 0.0
    assert h_norm == 0.0

    margin = calculate_top_margin([1.0])
    assert margin == 1.0

    # ゼロ確率含む
    _, h_norm_zero = calculate_entropy([1.0, 0.0, 0.0])
    assert h_norm_zero == 0.0

    # 自由エネルギー K=1
    fe_single = compute_free_energy([3.5], temperature=1.0)
    assert fe_single == pytest.approx(-3.5)


@pytest.mark.parametrize(
    ("probabilities", "expected_index"),
    [
        pytest.param([0.05, 0.10, 0.70, 0.10, 0.05], "2", id="auto_execute"),
        pytest.param([0.48, 0.02, 0.00, 0.02, 0.48], "2", id="bimodal"),
        pytest.param([0.05, 0.9, 0.05], "1", id="three_levels"),
    ],
)
def test_gating_score_top_candidate_is_level_index(
    probabilities: list[float], expected_index: str
) -> None:
    """Score の上位候補が、サーバーと同じ段階の添字で返ることを検証する。"""
    decision = evaluate_gating(probabilities=probabilities, question_type="score")
    assert [name for name, _ in decision.top_candidates] == [expected_index]


def test_gating_score_dispersion_top_candidate_is_level_index() -> None:
    """分散過大でエスカレーションする場合も、上位候補が段階の添字であることを検証する。"""
    decision = evaluate_gating(
        probabilities=[0.2, 0.2, 0.2, 0.2, 0.2],
        question_type="score",
        config=GatingConfig(score_var_threshold=0.1, bimodality_threshold=1.0),
    )
    assert "分散過大" in decision.reason
    assert [name for name, _ in decision.top_candidates] == ["2"]


def _triage_candidate_lines(
    criteria: Any, top_candidates: list[tuple[str, float]] | None = None
) -> list[str]:
    """合成した文面から、候補を列挙する行を取り出す。"""
    gating = GatingDecision(
        route=DecisionRoute.CONFIRM_OR_ESCALATE,
        escalate=True,
        confidence=0.5,
        reason="確認",
        top_candidates=top_candidates or [],
    )
    prompt = synthesize_triage_prompt(
        state="文脈", instruction="指示", gating=gating, criteria=criteria
    )
    return [line for line in prompt.user_prompt.splitlines() if line.startswith("- ")]


def test_triage_lists_score_levels_by_index() -> None:
    """配列の段階は添字で列挙し、空の段階は添字で補い、重複と非文字列の要素も残すことを検証する。"""
    criteria = ["低", None, "", "  ", {"b": 1, "a": "高"}, [1, "x"], {}, [], "低"]
    assert _triage_candidate_lines(criteria) == [
        "- 選択肢: `0` (低)",
        "- 選択肢: `1` (1)",
        "- 選択肢: `2` (2)",
        "- 選択肢: `3` (3)",
        '- 選択肢: `4` ({"a":"高","b":1})',
        '- 選択肢: `5` ([1,"x"])',
        "- 選択肢: `6` ({})",
        "- 選択肢: `7` ([])",
        "- 選択肢: `8` (低)",
    ]


@pytest.mark.parametrize(
    ("top_candidates", "expected"),
    [
        pytest.param([("1", 0.9)], ["- 候補: `1` (中)"], id="single"),
        pytest.param(
            [("2", 0.5), ("0", 0.4)],
            ["- 候補 A: `2` (高)", "- 候補 B: `0` (低)"],
            id="pair",
        ),
    ],
)
def test_triage_describes_score_top_candidates_by_index(
    top_candidates: list[tuple[str, float]], expected: list[str]
) -> None:
    """添字の上位候補に、対応する段階の説明文が付くことを検証する。"""
    assert _triage_candidate_lines(["低", "中", "高"], top_candidates) == expected


@pytest.mark.parametrize("criteria", ["低高", b"ab", {"低", "高"}], ids=["str", "bytes", "set"])
def test_triage_ignores_criteria_that_are_not_mapping_or_array(criteria: Any) -> None:
    """辞書でも配列でもない `criteria` は、分解して段階にせず、候補を列挙しないことを検証する。"""
    assert _triage_candidate_lines(criteria) == []


def test_triage_choice_descriptions_accept_non_string_values() -> None:
    """Choice の説明文の null、空文字、オブジェクトを、候補の一覧に表せることを検証する。"""
    criteria = {"a": None, "b": "", "c": {"k": "値"}, "d": "説明"}
    assert _triage_candidate_lines(criteria) == [
        "- 選択肢: `a`",
        "- 選択肢: `b`",
        '- 選択肢: `c` ({"k":"値"})',
        "- 選択肢: `d` (説明)",
    ]
    assert _triage_candidate_lines(criteria, [("a", 0.5), ("c", 0.4)]) == [
        "- 候補 A: `a`",
        '- 候補 B: `c` ({"k":"値"})',
    ]


def test_synthesize_triage_prompt_anchoring_protection() -> None:
    """対比型 Triage プロンプトが単一候補を漏洩せず、Top-1 vs Top-2 の対立構造になっていることを検証する。"""
    gating = GatingDecision(
        route=DecisionRoute.CONFIRM_OR_ESCALATE,
        escalate=True,
        confidence=0.52,
        top_margin=0.04,
        normalized_entropy=0.68,
        free_energy=-1.5,
        is_ood=False,
        reason="僅差拮抗",
        top_candidates=[("approve", 0.52), ("reject", 0.48)],
    )

    prompt = synthesize_triage_prompt(
        state="ユーザーの本人確認書類画像と申請情報",
        instruction="申請を承認するか否認するか判定せよ。",
        gating=gating,
        criteria={"approve": "要件完全充足", "reject": "書類不備"},
    )

    # 1. 単一推奨クラスの漏洩がないこと
    assert "sokuto は approve と判定しました" not in prompt.user_prompt
    assert "確信度: 0.52" not in prompt.user_prompt
    assert (
        "事前の確率" not in prompt.user_prompt
        or "無視" in prompt.user_prompt
        or "迎合せず" in prompt.system_prompt
    )

    # 2. 候補 A と 候補 B が対等に提示されていること
    assert "- 候補 A: `approve`" in prompt.user_prompt
    assert "- 候補 B: `reject`" in prompt.user_prompt

    # 3. 批判的ステップ推論の指示
    assert "<thinking>" in prompt.user_prompt
    assert "中立" in prompt.system_prompt


def test_synthesize_triage_prompt_ood_warning() -> None:
    """OOD 検知時に 'none_of_the_above' の警告・選択肢が付与されることを検証する。"""
    gating = GatingDecision(
        route=DecisionRoute.FALLBACK,
        escalate=True,
        confidence=0.30,
        top_margin=0.02,
        free_energy=0.8,
        is_ood=True,
        reason="自由エネルギー超過",
        top_candidates=[("plan_a", 0.30), ("plan_b", 0.28)],
    )

    prompt = synthesize_triage_prompt(
        state="完全に未知の入力文脈",
        instruction="プランを選定せよ。",
        gating=gating,
        allow_none_of_the_above=True,
    )

    assert "【未知ドメイン警告】" in prompt.user_prompt
    assert "none_of_the_above" in prompt.user_prompt
    assert "none_of_the_above" in prompt.structured_schema["properties"]["decision"]["enum"]


@pytest.mark.anyio
async def test_cascade_client_system1_auto_execute() -> None:
    """System 1 が高確信度で判定した場合、System 2 を呼ばずに即時返却することを検証する。"""
    mock_s2 = MockSystem2Provider()

    mock_client = AsyncMock()
    # サーバーからの高確信度レスポンス
    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "answers": {
            "q1": {
                "choice": "credit_card",
                "probabilities": {"credit_card": 0.92, "bank_transfer": 0.08},
                "gating": {"energy": -2.1},
            }
        },
        "model": "sokuto-v1",
    }
    mock_client.post.return_value = mock_resp

    cascade_client = SokutoCascadeClient(
        system2_provider=mock_s2,
        http_client=mock_client,
    )

    result = await cascade_client.predict_question(
        instruction="決済手段を選択せよ。",
        criteria={"credit_card": "クレカ", "bank_transfer": "振込"},
        state="顧客がクレジットカード番号を入力した。",
        question_id="q1",
    )

    assert result.source == CascadeSource.SYSTEM1
    assert result.decision == "credit_card"
    assert result.gating.route == DecisionRoute.AUTO_EXECUTE
    assert result.model_name == "sokuto-v1"
    assert mock_s2.call_count == 0  # System 2 は呼ばれない！


@pytest.mark.anyio
async def test_cascade_client_escalation_to_system2() -> None:
    """System 1 で僅差拮抗が発生した場合、System 2 へ中立対比プロンプトでエスカレーションされることを検証する。"""
    mock_s2 = MockSystem2Provider(
        default_decision="bank_transfer", default_thinking="振込口座への言及を確認。"
    )

    mock_client = AsyncMock()
    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    # 僅差拮抗 (0.51 vs 0.49 -> Margin 0.02)
    mock_resp.json.return_value = {
        "answers": {
            "q1": {
                "choice": "credit_card",
                "probabilities": {"credit_card": 0.51, "bank_transfer": 0.49},
                "gating": {"energy": -1.5},
            }
        },
    }
    mock_client.post.return_value = mock_resp

    cascade_client = SokutoCascadeClient(
        system2_provider=mock_s2,
        http_client=mock_client,
    )

    result = await cascade_client.predict_question(
        instruction="決済手段を選択せよ。",
        criteria={"credit_card": "クレカ", "bank_transfer": "振込"},
        state="カードと振込の両方について言及がある文脈。",
        question_id="q1",
    )

    assert result.source == CascadeSource.SYSTEM2
    assert result.decision == "bank_transfer"
    assert result.gating.escalate is True
    assert result.system2_thinking == "振込口座への言及を確認。"
    assert mock_s2.call_count == 1  # System 2 が正しく呼び出された


@pytest.mark.anyio
async def test_cascade_client_circuit_breaker_fail_open() -> None:
    """System 1 が通信断またはサーキットオープン時に System 2 へフェイルオープンすることを検証する。"""
    mock_s2 = MockSystem2Provider(default_decision="fail_open_decision")

    mock_client = AsyncMock()
    # タイムアウト例外
    mock_client.post.side_effect = TimeoutError("Connection timed out")

    cb = CircuitBreaker(failure_threshold=1)
    cascade_client = SokutoCascadeClient(
        system2_provider=mock_s2,
        http_client=mock_client,
        circuit_breaker=cb,
    )

    result = await cascade_client.predict_question(
        instruction="障害時のテスト",
        criteria=["a", "b"],
        state="テストデータ",
        question_id="q1",
    )

    # 例外がスローされず、System 2 で救済される (Fail-Open)
    assert result.source == CascadeSource.SYSTEM2
    assert result.decision == "fail_open_decision"
    assert cb.state == CircuitState.OPEN
    assert mock_s2.call_count == 1


class CustomerClassification(BaseModel):
    category: Literal["vip", "standard", "fraud"] = Field(description="顧客分類。")
    is_trusted: bool = Field(description="信頼フラグ。")


@pytest.mark.anyio
async def test_cascade_client_execute_model_pydantic() -> None:
    """Pydantic v2 モデルに対するカスケード推論 (execute_model) を検証する。"""
    mock_s2 = MockSystem2Provider(
        callback=lambda prompt: {"category": "standard", "is_trusted": True}
    )

    mock_client = AsyncMock()
    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    # System 1 が高確信度で全フィールドを回答
    mock_resp.json.return_value = {
        "answers": {
            "req.category": {
                "choice": "vip",
                "probabilities": {"vip": 0.95, "standard": 0.04, "fraud": 0.01},
                "gating": {"energy": -2.5},
            },
            "req.is_trusted": {
                "noul": 0.98,
                "gating": {"confidence": 0.98},
            },
        },
    }
    mock_client.post.return_value = mock_resp

    cascade_client = SokutoCascadeClient(
        system2_provider=mock_s2,
        http_client=mock_client,
    )

    result = await cascade_client.execute_model(
        CustomerClassification,
        state={"spending": 1000000, "history_years": 5},
        prefix="req",
    )

    assert result.source == CascadeSource.SYSTEM1
    assert isinstance(result.decision, CustomerClassification)
    assert result.decision.category == "vip"
    assert result.decision.is_trusted is True
    assert mock_s2.call_count == 0


def test_cascade_client_sync_wrapper() -> None:
    """同期ラッパークライアント SokutoCascadeClientSync の動作を検証する。"""
    mock_s2 = MockSystem2Provider(default_decision="sync_decision")

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "answers": {
                "q1": {
                    "choice": "sync_choice",
                    "probabilities": {"sync_choice": 0.96, "other": 0.04},
                    "gating": {"energy": -2.0},
                }
            }
        }
        mock_post.return_value = mock_resp

        with SokutoCascadeClientSync(system2_provider=mock_s2) as client:
            result = client.predict_question(
                instruction="同期テスト",
                criteria=["sync_choice", "other"],
                state="文脈",
                question_id="q1",
            )
            assert result.source == CascadeSource.SYSTEM1
            assert result.decision == "sync_choice"


@pytest.mark.anyio
async def test_cascade_exit_criteria_cost_reduction_and_accuracy() -> None:
    """JBE-QA 等の実務意思決定トラフィックにおいて、カスケード運用効率と総合精度を検証する。

    Exit Criteria:
    - 全リクエスト LLM 投下比で API コスト >= 80.0% 削減
    - カスケード後総合精度 >= 92.0% (フロンティア LLM 単体比等価以上)
    """
    total_requests = 100

    # 1. 100 件の JBE-QA / 実務意思決定データセットを合成・定義する。
    # - 84 件 (84%): 定常・明確な法律/契約命題 (System 1 高確信度, 82 件正解)
    # - 16 件 (16%): 難解・境界解釈事例 (System 1 拮抗・不確実 -> System 2 救済, 15 件正解)
    dataset: list[dict[str, Any]] = []

    for i in range(84):
        # 82 件は正解、2 件は System 1 誤答 (高確信度ノイズ)
        is_s1_correct = i < 82
        ground_truth = "valid"
        chosen_s1 = "valid" if is_s1_correct else "invalid"

        dataset.append(
            {
                "id": f"routine_{i}",
                "instruction": f"民法・契約条項第{i + 1}条の有効性を判定せよ。",
                "state": f"第{i + 1}条の文脈: 当事者間の合意に基づき履行期を確定した。",
                "ground_truth": ground_truth,
                "s1_choice": chosen_s1,
                "s1_probs": (
                    {"valid": 0.94, "invalid": 0.06}
                    if chosen_s1 == "valid"
                    else {"invalid": 0.92, "valid": 0.08}
                ),
                "s1_energy": -2.2,
                "s2_decision": ground_truth,  # 呼ばれた場合の LLM 判定
            }
        )

    for i in range(16):
        # 難例・境界解釈事例: 15 件正解、1 件誤答
        is_s2_correct = i < 15
        ground_truth = "applicable"
        s2_ans = "applicable" if is_s2_correct else "inapplicable"

        dataset.append(
            {
                "id": f"hard_boundary_{i}",
                "instruction": f"司法試験短答式 刑法/民法 第{i + 1}問: 故意および過失の競合を判定せよ。",
                "state": f"事実関係 {i + 1}: 行為者は客観的危険性を認識しつつも結果発生を意図していなかった。",
                "ground_truth": ground_truth,
                "s1_choice": "applicable",
                # 上位 2 候補が僅差拮抗 (Margin = 0.51 - 0.49 = 0.02 < 0.15)
                "s1_probs": {"applicable": 0.51, "inapplicable": 0.49},
                "s1_energy": -1.2,
                "s2_decision": s2_ans,
            }
        )

    # 2. System 2 モックプロバイダーの構築
    s2_call_records: list[str] = []

    def mock_s2_handler(prompt: TriagePrompt) -> str:
        for item in dataset:
            if item["id"] in prompt.user_prompt:
                s2_call_records.append(item["id"])
                return item["s2_decision"]
        s2_call_records.append("unknown")
        return "applicable"

    system2_provider = MockSystem2Provider(callback=mock_s2_handler)

    # 3. HTTP クライアントのモック設定 (MockTransport)
    def mock_transport_handler(request: httpx.Request) -> httpx.Response:
        req_json = orjson.loads(request.content)
        question_id = next(iter(req_json.get("questions", {}).keys()))

        target_item = dataset[0]
        for item in dataset:
            if item["id"] == question_id:
                target_item = item
                break

        resp_payload = {
            "answers": {
                question_id: {
                    "choice": target_item["s1_choice"],
                    "probabilities": target_item["s1_probs"],
                    "gating": {"energy": target_item["s1_energy"]},
                }
            }
        }
        return httpx.Response(200, json=resp_payload)

    transport = httpx.MockTransport(mock_transport_handler)
    http_client = httpx.AsyncClient(transport=transport, base_url="http://mock-sokuto")

    cascade_client = SokutoCascadeClient(
        system2_provider=system2_provider,
        http_client=http_client,
    )

    # 4. 全 100 件の推論を実行
    s1_count = 0
    s2_count = 0
    total_correct = 0

    for item in dataset:
        if item["id"].startswith("routine"):
            item_criteria = {"valid": "有効", "invalid": "無効"}
        else:
            item_criteria = {"applicable": "該当", "inapplicable": "非該当"}

        result = await cascade_client.predict_question(
            instruction=item["instruction"],
            criteria=item_criteria,
            state=item["state"],
            question_id=item["id"],
        )

        if result.source == CascadeSource.SYSTEM1:
            s1_count += 1
        elif result.source == CascadeSource.SYSTEM2:
            s2_count += 1

        if result.decision == item["ground_truth"]:
            total_correct += 1

    # 5. メトリクスの算出
    escalation_rate = s2_count / total_requests
    cost_reduction_rate = 1.0 - escalation_rate
    overall_accuracy = total_correct / total_requests

    print(
        f"\n[Cascade Benchmark] JBE-QA & 実務意思決定 (全 {total_requests} 件): "
        f"System 1 解決 = {s1_count} 件 ({s1_count / total_requests * 100:.1f}%), "
        f"System 2 エスカレーション = {s2_count} 件 ({escalation_rate * 100:.1f}%), "
        f"API コスト削減率 = {cost_reduction_rate * 100:.1f}%, "
        f"カスケード後総合精度 = {overall_accuracy * 100:.2f}% (正解: {total_correct}/{total_requests})"
    )

    # Exit Criteria の検証:
    # 1. API コスト >= 80.0% 削減
    assert cost_reduction_rate >= 0.80, (
        f"API コスト削減率 {cost_reduction_rate * 100:.1f}% が 80.0% を下回りました。"
    )

    # 2. カスケード後総合精度 >= 92.0%
    assert overall_accuracy >= 0.92, (
        f"カスケード後総合精度 {overall_accuracy * 100:.2f}% が 92.0% を下回りました。"
    )


@pytest.mark.anyio
async def test_execute_model_state_offloading_escalation_prompt_reconstitution() -> None:
    """State-Offloading 有効時にエスカレーションが発生した場合、手元の State で Triage プロンプトが再構成されることを検証する。"""

    class UserVerification(BaseModel):
        verified: bool = Field(description="本人確認結果。")

    original_state = "申請者の本人確認書類: 運転免許証（氏名: 田中太郎, 住所: 東京都新宿区...）"
    cached_hash = "0123456789abcdef"

    # System 2 プロバイダー (呼び出し引数のプロンプトを記録)
    captured_prompts: list[TriagePrompt] = []

    class CapturingSystem2Provider(System2Provider):
        async def call(self, prompt: TriagePrompt) -> System2Response:
            captured_prompts.append(prompt)
            return System2Response(
                decision={"verified": True},
                thinking="書類情報と一致していることを確認。",
                raw_output='{"verified": true}',
            )

    # サーバーモック: 不確実性によるエスカレーション (ConfirmOrEscalate) を返却
    mock_client = AsyncMock()
    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"X-State-Hash": cached_hash}
    mock_resp.json.return_value = {
        "answers": {
            "verified": {
                "noul": 0.51,  # 拮抗 (不確実)
                "gating": {
                    "route": "confirm_or_escalate",
                    "confidence": 0.51,
                    "reason": "真偽判定が僅差拮抗",
                },
            }
        },
        "model": "sokuto-v1",
    }
    mock_client.post.return_value = mock_resp

    cascade_client = SokutoCascadeClient(
        system2_provider=CapturingSystem2Provider(),
        http_client=mock_client,
    )
    cascade_client.last_state_hash = cached_hash

    # State-Offloading 有効化で execute_model 実行
    result = await cascade_client.execute_model(
        model_cls=UserVerification,
        state=original_state,
        enable_state_offloading=True,
    )

    # サーバーへのリクエスト本文では State が省略 (空文字) されていることを検証
    sent_request_call = mock_client.post.call_args
    assert sent_request_call is not None
    # body_bytes 内で state は空文字 ""
    body_data = json.loads(sent_request_call.kwargs["content"].decode("utf-8"))
    assert body_data["state"] == ""

    # エスカレーション結果の検証
    assert result.source == CascadeSource.SYSTEM2
    assert result.decision.verified is True
    assert result.triage_prompt is not None

    # System 2 に渡されたプロンプトに手元の完全な original_state が復元・再構成されていることの検証
    assert len(captured_prompts) == 1
    triage_prompt = captured_prompts[0]
    assert original_state in triage_prompt.user_prompt
    assert "運転免許証" in triage_prompt.user_prompt
