"""E2E パリティのフィクスチャ生成における、ルーティング判定のテスト。"""

from typing import Any, cast

import numpy as np
import onnxruntime as ort
from transformers import PreTrainedTokenizerFast

from contract import CalibrationConfig
from export.generate_parity_fixtures import run_inference_for_question

OP_TOKEN_ID = 99
"""代用トークナイザーが `[OP]` に割り当てるトークン ID。"""


class FakeTokenizer:
    """`[OP]` の個数だけを再現する代用トークナイザー。"""

    cls_token_id = None
    sep_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """`[OP]` ごとに 1 トークンを返し、末尾に本文を表すトークンを足す。"""
        return [OP_TOKEN_ID] * text.count("[OP]") + [1]


class FakeSession:
    """指定したロジットを返す代用の推論セッション。"""

    def __init__(self, logits: list[float]) -> None:
        self.logits = logits

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        """入力によらず、固定のロジットを返す。"""
        return [np.array([self.logits], dtype=np.float32)]


def run_with_logits(
    question_type: str,
    criteria: dict[str, str] | list[str],
    logits: list[float],
    gating_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """代用のセッションとトークナイザーで、1 問の期待値を作る。"""
    return run_inference_for_question(
        session=cast(ort.InferenceSession, FakeSession(logits)),
        tokenizer=cast(PreTrainedTokenizerFast, FakeTokenizer()),
        op_token_id=OP_TOKEN_ID,
        state="本文。",
        instructions="判定せよ。",
        question_type=question_type,
        criteria_data=criteria,
        calib_config=CalibrationConfig(),
        gating_config=gating_config,
    )


def test_score_route_ignores_top_margin_guard() -> None:
    """上位 2 段階が拮抗しても、確信度が高い Score は自動実行になる。"""
    # 確率は (約 0.00002, 0.498, 0.502) で、分散の確信度は高く、マージンは小さい。
    answer = run_with_logits("score", ["低", "中", "高"], [-10.0, 0.0, 0.008])

    gating = answer["gating"]
    assert gating["confidence"] >= 0.70
    assert gating["top_margin"] < 0.15
    assert gating["route"] == "auto_execute"
    assert gating["degradation_reason"] is None


def test_choice_route_keeps_top_margin_guard() -> None:
    """Choice は、確信度の下限を満たしても、拮抗していれば自動実行にしない。"""
    # 拮抗した候補の確信度はほぼ 0 になるため、下限を 0 にしてマージン検査だけを効かせる。
    answer = run_with_logits(
        "choice",
        {"a": "A", "b": "B"},
        [0.0, 0.008],
        gating_config={"high_threshold": 0.0, "low_threshold": 0.0},
    )

    assert answer["gating"]["top_margin"] < 0.15
    assert answer["gating"]["route"] == "confirm_or_escalate"
