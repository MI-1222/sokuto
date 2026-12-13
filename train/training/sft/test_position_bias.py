"""位置バイアスの測定 (`training/sft/position_bias.py`) のテスト。"""

from typing import Any, cast

import pytest
import torch
from torch import nn
from transformers import PreTrainedTokenizerFast

from data.schema import QuestionType, UnifiedSample
from training.sft import position_bias
from training.sft.position_bias import measure_position_bias


def test_measure_position_bias_without_choice_samples_returns_neutral_values() -> None:
    """Choice (候補が 2 つ以上) のサンプルが無ければ、モデルを呼ばずに既定の値を返す。"""
    noul = UnifiedSample(
        sample_id="noul_01",
        dataset_name="test_dataset",
        question_type=QuestionType.NOUL,
        state="入力文。",
        instructions="判定せよ。",
        criteria={"true": "真", "false": "偽"},
        target="true",
    )
    single_option = UnifiedSample(
        sample_id="choice_01",
        dataset_name="test_dataset",
        question_type=QuestionType.CHOICE,
        state="入力文。",
        instructions="選択せよ。",
        criteria={"only": "唯一の候補"},
        target="only",
    )

    result = measure_position_bias(
        model=nn.Identity(),
        samples=[noul, single_option],
        tokenizer=cast(PreTrainedTokenizerFast, object()),
        op_token_id=99,
        max_length=128,
        seed=42,
    )

    assert result == {
        "position_bias_max_delta": 0.0,
        "position_bias_mean_delta": 0.0,
        "position_bias_pass_rate": 1.0,
        "position_bias_evaluated_samples": 0,
    }


class _FirstSlotModel(nn.Module):
    """候補の内容によらず、先頭の位置の候補に高いロジットを出すモデル。"""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        op_indices: torch.Tensor,
        question_type: QuestionType,
    ) -> torch.Tensor:
        """先頭の位置だけ 5、ほかは 0 のロジットを返す。"""
        logits = torch.zeros(op_indices.shape)
        logits[:, 0] = 5.0
        return logits


def _choice(sample_id: str) -> UnifiedSample:
    """候補が 3 つの Choice のサンプルを作る。"""
    return UnifiedSample(
        sample_id=sample_id,
        dataset_name="test_dataset",
        question_type=QuestionType.CHOICE,
        state="入力文。",
        instructions="選択せよ。",
        criteria={"a": "候補 A", "b": "候補 B", "c": "候補 C"},
        target="a",
    )


@pytest.fixture
def reversed_permutation(monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
    """並べ替えを「逆順」に固定し、並べ替えに使ったシードを記録する。"""
    seeds: list[int | None] = []

    def fake_format_prompt(
        sample: UnifiedSample, shuffle_options: bool, seed: int | None = None
    ) -> tuple[str, list[str]]:
        keys = list(sample.criteria)
        if shuffle_options:
            seeds.append(seed)
            keys.reverse()
        return "", keys

    def fake_tokenize_sample(sample: UnifiedSample, **_kwargs: object) -> dict:
        num_options = len(sample.criteria)
        return {
            "input_ids": torch.ones(8, dtype=torch.long),
            "attention_mask": torch.ones(8, dtype=torch.long),
            "op_indices": torch.arange(num_options, dtype=torch.long),
        }

    monkeypatch.setattr(position_bias, "format_prompt", fake_format_prompt)
    monkeypatch.setattr(position_bias, "tokenize_sample", fake_tokenize_sample)
    return seeds


def _measure(samples: list[UnifiedSample], **kwargs: Any) -> dict[str, Any]:
    """先頭の位置を好むモデルで、位置バイアスを測る。"""
    return measure_position_bias(
        model=_FirstSlotModel(),
        samples=samples,
        tokenizer=cast(PreTrainedTokenizerFast, object()),
        op_token_id=99,
        max_length=128,
        seed=42,
        **kwargs,
    )


def test_measure_position_bias_compares_probabilities_by_candidate_key(
    reversed_permutation: list[int | None],
) -> None:
    """同じ候補のキーどうしで確率を比べ、最大値、平均、合格の割合を求める。"""
    probs = torch.softmax(torch.tensor([5.0, 0.0, 0.0]), dim=-1)
    # 逆順にすると、a と c は先頭と末尾が入れ替わり、b は中央のまま変わらない。
    delta = float(probs[0].item()) - float(probs[2].item())

    result = _measure([_choice("x"), _choice("y")])

    assert result == {
        "position_bias_max_delta": round(delta, 4),
        "position_bias_mean_delta": round(2 * delta / 3, 4),
        "position_bias_pass_rate": 0.0,
        "position_bias_evaluated_samples": 2,
    }
    # 並べ替えのシードは、サンプルの位置ごとに `seed + 位置 + 1000` である。
    assert reversed_permutation == [1042, 1043]


def test_measure_position_bias_limits_samples_from_the_head(
    reversed_permutation: list[int | None],
) -> None:
    """測るのは、先頭から `max_samples` 件の Choice だけである。"""
    result = _measure([_choice("x"), _choice("y"), _choice("z")], max_samples=2)

    assert result["position_bias_evaluated_samples"] == 2
    assert reversed_permutation == [1042, 1043]


def test_measure_position_bias_passes_samples_at_threshold(
    reversed_permutation: list[int | None],
) -> None:
    """サンプルごとの変化の最大値が、閾値と等しければ合格に数える。"""
    probs = torch.softmax(torch.tensor([5.0, 0.0, 0.0]), dim=-1)
    delta = abs(float(probs[0].item()) - float(probs[2].item()))

    assert _measure([_choice("x")], threshold=delta)["position_bias_pass_rate"] == 1.0
    assert (
        _measure([_choice("x")], threshold=delta * 0.999)["position_bias_pass_rate"]
        == 0.0
    )
