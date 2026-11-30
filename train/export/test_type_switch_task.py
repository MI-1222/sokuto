"""型で正解の規則が変わる人工タスクと、小さなモデルの過学習のテスト。"""

from collections import Counter
from dataclasses import replace
from itertools import groupby
from typing import cast

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from contract import TOKEN_OPTION_MARKER
from data.dataset import jev_collate_fn
from data.formatter import tokenize_sample
from data.schema import QuestionType, UnifiedSample
from export.type_switch_task import (
    OverfitSettings,
    build_parameter_groups,
    build_tiny_decision_model,
    build_type_switch_samples,
    build_type_switch_tokenizer,
    overfit_type_switch,
    permute_question_type_order,
)

QUESTION_TYPES = [QuestionType.CHOICE, QuestionType.SCORE, QuestionType.NOUL]


@pytest.fixture(scope="module")
def samples() -> list[UnifiedSample]:
    """人工タスクのサンプル。"""
    return build_type_switch_samples()


@pytest.fixture(scope="module")
def tokenizer(samples: list[UnifiedSample]) -> PreTrainedTokenizerFast:
    """人工タスクのトークナイザー。"""
    return build_type_switch_tokenizer(samples)


def _label_index(sample: UnifiedSample) -> int:
    """サンプルの正解の候補の添字を返す。"""
    keys = (
        ["true", "false"]
        if sample.question_type == QuestionType.NOUL
        else list(sample.criteria)
    )
    return keys.index(sample.target)


def test_type_switch_samples_hold_three_types_per_state(
    samples: list[UnifiedSample],
) -> None:
    """96 通りの State に、型番号の順の 3 問が連続して並ぶことを確かめる (全 288 件)。"""
    groups = [list(group) for _, group in groupby(samples, key=lambda s: s.state)]

    assert len(samples) == 288
    assert len(groups) == 96
    assert len({sample.state for sample in samples}) == 96
    assert len({sample.sample_id for sample in samples}) == 288
    for group in groups:
        assert [sample.question_type for sample in group] == QUESTION_TYPES


def test_type_switch_samples_share_instructions_and_option_texts(
    samples: list[UnifiedSample],
) -> None:
    """指示文と候補の文が全ての型で同じで、Choice と Score の識別子が決まった形であることを確かめる。"""
    assert {sample.instructions for sample in samples} == {
        "言明「条件を満たす」の真偽を判定せよ。"
    }
    for sample in samples:
        if sample.question_type == QuestionType.NOUL:
            assert sample.criteria == {}
        elif sample.question_type == QuestionType.CHOICE:
            assert list(sample.criteria.items()) == [
                ("c0", "真 (True)"),
                ("c1", "偽 (False)"),
            ]
        else:
            assert list(sample.criteria.items()) == [
                ("0", "真 (True)"),
                ("1", "偽 (False)"),
            ]


def test_type_switch_labels_follow_one_attribute_per_type(
    samples: list[UnifiedSample],
) -> None:
    """Choice は色、Score は形、Noul は大きさの値で正解が決まることを確かめる。"""
    first_values = {
        QuestionType.CHOICE: ("色は赤。", "色は青。"),
        QuestionType.SCORE: ("形は丸。", "形は角。"),
        QuestionType.NOUL: ("大きさは大。", "大きさは小。"),
    }
    for sample in samples:
        values = first_values[sample.question_type]
        label = _label_index(sample)
        assert values[label] in sample.state, sample.sample_id
        assert values[1 - label] not in sample.state, sample.sample_id


def test_type_switch_labels_are_balanced_and_limit_type_blind_accuracy(
    samples: list[UnifiedSample],
) -> None:
    """型ごとの正解が半々で、型を無視した判定の正解率の上限が 75% であることを確かめる。"""
    counts = Counter((sample.question_type, _label_index(sample)) for sample in samples)
    assert set(counts.values()) == {48}
    assert len(counts) == 6

    # 型を無視する判定は、State ごとに 1 つの答えしか返せないため、多数派の件数が上限になる。
    best = 0
    for _, group in groupby(samples, key=lambda s: s.state):
        best += max(Counter(_label_index(sample) for sample in group).values())
    assert best / len(samples) == pytest.approx(0.75)


def test_permuted_type_order_separates_type_from_row_position(
    samples: list[UnifiedSample],
) -> None:
    """型の番号が行の位置と一致しないように、State ごとの 3 問を 6 通りの順に並べ替えることを確かめる。

    State の順と、State ごとの 3 問の内容は変えない。
    """
    original = list(samples)

    permuted = permute_question_type_order(samples)

    assert samples == original
    before = [list(group) for _, group in groupby(samples, key=lambda s: s.state)]
    after = [list(group) for _, group in groupby(permuted, key=lambda s: s.state)]
    assert len(after) == 96
    for expected, actual in zip(before, after, strict=True):
        assert sorted(actual, key=lambda s: s.sample_id) == sorted(
            expected, key=lambda s: s.sample_id
        )
    orders = Counter(tuple(s.question_type for s in group) for group in after)
    assert len(orders) == 6
    assert set(orders.values()) == {16}
    for position in range(3):
        assert Counter(
            group[position].question_type for group in after
        ) == dict.fromkeys(QUESTION_TYPES, 32)


def test_type_switch_tokenizer_gives_identical_inputs_across_types(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """同じ State の 3 問のトークン列が一致し、未知語が無く、`[OP]` が 2 つあることを確かめる。"""
    op_token_id = cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER))
    seen: set[tuple[int, ...]] = set()
    for _, group in groupby(samples, key=lambda s: s.state):
        encoded = [tokenize_sample(sample, tokenizer, op_token_id) for sample in group]
        first = encoded[0]["input_ids"]
        for item in encoded:
            assert torch.equal(item["input_ids"], first)
            assert torch.equal(item["op_indices"], encoded[0]["op_indices"])
            assert item["op_indices"].numel() == 2
        assert tokenizer.unk_token_id not in first.tolist()
        seen.add(tuple(first.tolist()))
    # State が違えば、トークン列も違う。
    assert len(seen) == 96


def test_type_switch_tokenizer_has_fixed_special_token_ids(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    """特殊トークンの番号が固定で、`[OP]` が 1 トークンになることを確かめる。"""
    assert [
        tokenizer.convert_tokens_to_ids(token)
        for token in ("<unk>", "<cls>", "<sep>", "<pad>")
    ] == [0, 1, 2, 3]
    assert tokenizer.pad_token_id == 3
    op_token_id = tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER)
    assert tokenizer.encode(TOKEN_OPTION_MARKER, add_special_tokens=False) == [
        op_token_id
    ]


def test_type_switch_tokenizer_rejects_empty_samples() -> None:
    """サンプルが無い場合は、トークナイザーを作らないことを確かめる。"""
    with pytest.raises(ValueError):
        build_type_switch_tokenizer([])


def test_tiny_decision_model_is_deterministic_and_keeps_global_rng() -> None:
    """同じシードで同じ重みになり、全体の乱数の状態を変えないことを確かめる。"""
    torch.manual_seed(7)
    expected_draw = torch.rand(3)
    torch.manual_seed(7)
    first = build_tiny_decision_model(vocab_size=70, seed=1)
    actual_draw = torch.rand(3)
    second = build_tiny_decision_model(vocab_size=70, seed=1)
    other = build_tiny_decision_model(vocab_size=70, seed=2)

    assert torch.equal(actual_draw, expected_draw)
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name]), name
    assert any(
        not torch.equal(value, other.state_dict()[name])
        for name, value in first.state_dict().items()
    )
    assert first.backbone.config.vocab_size == 70
    assert set(first.backbone.config.layer_types) == {
        "full_attention",
        "sliding_attention",
    }


def test_tiny_decision_model_does_not_seed_other_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """乱数の状態を戻す対象は CPU だけのため、他のデバイスのシードを設定しないことを確かめる。"""
    seeded: list[str] = []
    monkeypatch.setattr(
        torch.cuda, "manual_seed_all", lambda seed: seeded.append("cuda")
    )
    monkeypatch.setattr(torch.mps, "manual_seed", lambda seed: seeded.append("mps"))

    build_tiny_decision_model(vocab_size=70)

    assert seeded == []


def test_tiny_decision_model_rejects_small_vocabulary() -> None:
    """語彙数がパディングの ID 以下の場合は、モデルを作らないことを確かめる。"""
    with pytest.raises(ValueError):
        build_tiny_decision_model(vocab_size=3)


def test_overfit_type_switch_learns_all_samples(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """既定の設定で、全サンプルに正解し、正解の確率が下限以上になることを確かめる。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))

    report = overfit_type_switch(model, tokenizer, samples)

    assert report.converged
    assert report.accuracy == 1.0
    assert report.min_correct_probability >= 0.9
    assert 0 < report.steps <= OverfitSettings().max_steps
    assert not model.training
    # ロジットが大きくなりすぎると、実行系の間の丸め誤差が絶対値の上限を超える。
    batch = jev_collate_fn(
        [
            tokenize_sample(
                sample,
                tokenizer,
                cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER)),
            )
            for sample in samples
        ],
        pad_token_id=3,
    )
    with torch.no_grad():
        logits = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["op_indices"],
            [sample.question_type for sample in samples],
        )
    assert isinstance(logits, torch.Tensor)
    assert logits.abs().max().item() < 33.0


def test_parameter_groups_decay_all_but_film_and_scale_head_learning_rate() -> None:
    """全パラメータを 1 回ずつ含み、FiLM に減衰をかけず、ヘッドの学習率を倍にすることを確かめる。"""
    model = build_tiny_decision_model(vocab_size=70)
    settings = OverfitSettings(
        backbone_learning_rate=0.5, head_lr_multiplier=4.0, weight_decay=0.25
    )

    groups = build_parameter_groups(model, settings)

    assigned: dict[int, tuple[float, float]] = {}
    for group in groups:
        for parameter in group["params"]:
            assert id(parameter) not in assigned
            assigned[id(parameter)] = (group["lr"], group["weight_decay"])
    names = [name for name, _ in model.named_parameters()]
    assert len(assigned) == len(names)
    assert any("type_film" in name for name in names)
    for name, parameter in model.named_parameters():
        rate = 0.5 if name.startswith("backbone.") else 2.0
        decay = 0.0 if "type_film" in name else 0.25
        assert assigned[id(parameter)] == (rate, decay), name


def test_overfit_type_switch_reports_failure_to_converge(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """ステップ数の上限で収束しない場合は、`converged` が偽になることを確かめる。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))
    before = {name: value.clone() for name, value in model.state_dict().items()}

    report = overfit_type_switch(
        model, tokenizer, samples, OverfitSettings(max_steps=2, check_interval=50)
    )

    assert not report.converged
    assert report.steps == 2
    assert report.min_correct_probability < 0.9
    assert any(
        not torch.equal(value, before[name])
        for name, value in model.state_dict().items()
    )


def test_overfit_type_switch_excludes_option_padding_for_mixed_candidate_counts(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """候補数が混ざるサンプルでも、学習と評価で、余りの枠を有効な候補にしないことを確かめる。"""
    three_options = replace(
        samples[0],
        sample_id="three-options",
        criteria={"c0": "真 (True)", "c1": "偽 (False)", "c2": "真 (True)"},
    )
    mixed = [*samples[:3], three_options]
    model = build_tiny_decision_model(vocab_size=len(tokenizer))
    op_token_id = cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER))
    calls: list[tuple[list[int], list[int]]] = []

    def record(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        input_ids, _, op_indices = args[:3]
        op_mask = kwargs.get("op_mask", args[4] if len(args) > 4 else None)
        effective = op_indices != -1 if op_mask is None else op_mask
        calls.append(
            (
                effective.sum(dim=1).tolist(),
                (input_ids == op_token_id).sum(dim=1).tolist(),
            )
        )

    handle = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        overfit_type_switch(
            model, tokenizer, mixed, OverfitSettings(max_steps=1, check_interval=1)
        )
    finally:
        handle.remove()

    # 学習の 1 回と、収束を調べる 1 回。
    assert len(calls) == 2
    for effective, markers in calls:
        assert sorted(markers) == [2, 2, 2, 3]
        assert effective == markers


@pytest.mark.parametrize(
    "settings",
    [
        OverfitSettings(max_steps=0),
        OverfitSettings(batch_size=0),
        OverfitSettings(check_interval=0),
    ],
    ids=["max_steps", "batch_size", "check_interval"],
)
def test_overfit_type_switch_rejects_invalid_settings(
    settings: OverfitSettings,
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    """ステップ数、バッチサイズ、間隔が 1 未満の設定を拒否することを確かめる。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))

    with pytest.raises(ValueError):
        overfit_type_switch(model, tokenizer, samples, settings)


def test_overfit_type_switch_rejects_empty_samples(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    """サンプルが無い場合は学習しないことを確かめる。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))

    with pytest.raises(ValueError):
        overfit_type_switch(model, tokenizer, [])
