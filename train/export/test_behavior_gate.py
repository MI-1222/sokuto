"""データに依存しない振る舞いの確認 (置換同変性、パディングの不変性、型の切り替え) のテスト。"""

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from data.schema import QuestionType, UnifiedSample
from eval.harness.query import QueryFn
from eval.suite.diagnostic_suite import ReferenceTimeSettings, file_sha256
from export import behavior_gate
from export.behavior_gate import (
    LogitsRunner,
    check_padding_invariance,
    check_permutation_equivariance,
    collect_server_logits,
    collect_type_switch_logits,
    judge_type_switch,
    main,
    onnx_logits_runner,
    torch_logits_runner,
)
from export.exporter import export_onnx_model
from export.parity_gate import (
    DEFAULT_MIXED_BATCHES,
    MixedBatchRow,
    build_mixed_type_batch,
)
from export.quantize import QuantizedModel, quantize_onnx_model
from export.type_switch_task import (
    OverfitReport,
    build_tiny_decision_model,
    build_type_switch_samples,
    build_type_switch_tokenizer,
    overfit_type_switch,
)
from models.decision_head import JevDecisionModel

Batch = Mapping[str, np.ndarray]

MASKED = -1.0e4
"""代用の実行系が、無効な候補に返す値。"""


def _batches() -> list[dict[str, np.ndarray]]:
    """型と長さと候補数が混ざる小さなバッチ。Choice の行は 2 つ以上の候補を持つ。"""
    rows = (
        (MixedBatchRow(0, 21, 5),),
        (
            MixedBatchRow(0, 37, 6),
            MixedBatchRow(1, 61, 4),
            MixedBatchRow(2, 14, 2),
            MixedBatchRow(0, 30, 2),
        ),
    )
    return [
        build_mixed_type_batch(batch, vocab_size=1000, seed=index)
        for index, batch in enumerate(rows)
    ]


def _fake_logits(
    batch: Batch, *, reads_tokens: bool = True, compares_options: bool = True
) -> np.ndarray:
    """正しい実装の代用。候補の位置のトークンと、有効なトークンの和と、有効な候補の和からロジットを作る。

    有効な候補の和は並び順によらず、候補どうしを比べるヘッドと同じく、有効な候補が増えると値が変わる。
    値は全て整数で、浮動小数点の誤差が出ない。

    Args:
        batch (Batch): 契約の入力名を持つバッチ。
        reads_tokens (bool): 偽の場合、有効なトークンの和を使わない。
        compares_options (bool): 偽の場合、有効な候補の和を使わない。
    """
    input_ids = batch["input_ids"]
    mask = batch["attention_mask"]
    op_indices = batch["op_indices"]
    tokens = np.take_along_axis(input_ids, np.clip(op_indices, 0, None), axis=1)
    # 位置も値に含めて、トークンが同じ候補も区別する。
    logits = (tokens * 1000 + op_indices).astype(np.float64)
    if reads_tokens:
        logits += (input_ids * mask).sum(axis=1, keepdims=True)
    if compares_options:
        logits += np.where(op_indices == -1, 0, tokens + 1).sum(axis=1, keepdims=True)
    return np.where(op_indices == -1, MASKED, logits)


def _broken(change: Callable[[Batch, np.ndarray], np.ndarray]) -> LogitsRunner:
    """正しい代用の出力を、`change` で崩した実行系を作る。"""

    def run(batch: Batch) -> np.ndarray:
        return change(batch, _fake_logits(batch))

    return run


# --- 置換同変性 ---


def test_permutation_check_passes_for_equivariant_runner() -> None:
    """読み取り順に追従する実行系は合格し、比べた行を数えることを確かめる。"""
    report = check_permutation_equivariance(_fake_logits, _batches())

    assert report.passed
    assert report.failures == ()
    assert report.max_abs_error == 0.0
    # 4 通り × (1 行のバッチの 1 行 + 4 行のバッチの 4 行)。
    assert report.num_comparisons == 20


def test_permutation_check_permutes_only_choice_rows_within_valid_options() -> None:
    """Choice の行の有効な候補だけを並べ替え、ほかの入力は変えないことを確かめる。"""
    batches = _batches()
    calls: list[dict[str, np.ndarray]] = []

    def recording(batch: Batch) -> np.ndarray:
        calls.append({name: value.copy() for name, value in batch.items()})
        return _fake_logits(batch)

    check_permutation_equivariance(recording, batches[1:], num_permutations=3)

    original = batches[1]
    assert len(calls) == 4
    first_permuted = calls[1]["op_indices"]
    for row, question_type in enumerate(original["question_type"]):
        valid = original["op_indices"][row] != -1
        for call in calls[1:]:
            permuted = call["op_indices"][row]
            np.testing.assert_array_equal(permuted == -1, ~valid)
            np.testing.assert_array_equal(
                np.sort(permuted[valid]), np.sort(original["op_indices"][row][valid])
            )
            changed = not np.array_equal(permuted, original["op_indices"][row])
            assert changed == (question_type == 0), row
        if question_type == 0:
            # 1 通り目は逆順。
            np.testing.assert_array_equal(
                first_permuted[row][valid],
                original["op_indices"][row][valid][::-1],
            )
    for call in calls:
        for name in ("input_ids", "attention_mask", "question_type"):
            np.testing.assert_array_equal(call[name], original[name])


@pytest.mark.parametrize(
    "change",
    [
        lambda batch, logits: logits + np.arange(logits.shape[1]),
        lambda batch, logits: (
            logits + (batch["question_type"] == 1)[:, None] * batch["op_indices"][0, 0]
        ),
        lambda batch, logits: logits + (batch["op_indices"][:, :1]),
    ],
    ids=["depends_on_slot", "changes_other_rows", "depends_on_first_option"],
)
def test_permutation_check_fails_for_order_dependent_runner(
    change: Callable[[Batch, np.ndarray], np.ndarray],
) -> None:
    """並びの位置や、ほかの行の並びに依存する実行系は不合格になることを確かめる。"""
    report = check_permutation_equivariance(_broken(change), _batches())

    assert not report.passed
    assert report.max_abs_error > 0.0
    assert report.failures


@pytest.mark.parametrize(
    "change",
    [
        lambda batch, logits: np.where(batch["op_indices"] == -1, MASKED, 1.0),
        lambda batch, logits: logits * 0.0,
    ],
    ids=["constant_valid", "all_zero"],
)
def test_permutation_check_fails_without_detection_power(
    change: Callable[[Batch, np.ndarray], np.ndarray],
) -> None:
    """候補のロジットに差が無く、追従を見分けられない場合は不合格になることを確かめる。"""
    report = check_permutation_equivariance(_broken(change), _batches())

    assert not report.passed
    assert any("見分けられません" in failure for failure in report.failures)


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_permutation_check_fails_on_non_finite_logits(value: float) -> None:
    """非有限値を含むロジットは不合格になり、誤差が inf になることを確かめる。"""

    def change(batch: Batch, logits: np.ndarray) -> np.ndarray:
        logits[0, 0] = value
        return logits

    report = check_permutation_equivariance(_broken(change), _batches())

    assert not report.passed
    assert report.max_abs_error == np.inf


def test_permutation_check_treats_error_equal_to_limit_as_failure() -> None:
    """差が上限とちょうど同じなら不合格、上限未満なら合格になることを確かめる。"""

    def change(batch: Batch, logits: np.ndarray) -> np.ndarray:
        reversed_rows = batch["op_indices"][:, 0] > batch["op_indices"][:, 1]
        return logits + reversed_rows[:, None] * 0.0625

    at_limit = check_permutation_equivariance(
        _broken(change), _batches(), num_permutations=1, max_abs_error=0.0625
    )
    above = check_permutation_equivariance(
        _broken(change), _batches(), num_permutations=1, max_abs_error=0.125
    )

    assert at_limit.max_abs_error == 0.0625
    assert not at_limit.passed
    assert above.passed


@pytest.mark.parametrize(
    "arguments",
    [
        {"batches": []},
        {"num_permutations": 0},
        {"max_abs_error": 0.0},
        {"max_abs_error": float("nan")},
    ],
    ids=["no_batches", "no_permutations", "zero_limit", "nan_limit"],
)
def test_permutation_check_rejects_invalid_arguments(
    arguments: dict[str, Any],
) -> None:
    """空のバッチ、0 通り、正でない上限を拒否することを確かめる。"""
    parameters: dict[str, Any] = {"batches": _batches(), **arguments}

    with pytest.raises(ValueError):
        check_permutation_equivariance(_fake_logits, **parameters)


@pytest.mark.parametrize(
    "row",
    [MixedBatchRow(1, 20, 4), MixedBatchRow(0, 20, 1)],
    ids=["no_choice", "single_option"],
)
def test_permutation_check_rejects_batches_without_target_rows(
    row: MixedBatchRow,
) -> None:
    """候補が 2 つ以上の Choice の行が無い場合は拒否することを確かめる。"""
    batches = [build_mixed_type_batch((row,), vocab_size=100)]

    with pytest.raises(ValueError):
        check_permutation_equivariance(_fake_logits, batches)


@pytest.mark.parametrize(
    "check",
    [check_permutation_equivariance, check_padding_invariance],
    ids=["permutation", "padding"],
)
def test_behavior_checks_reject_wrong_logits_shape(
    check: Callable[..., Any],
) -> None:
    """実行系のロジットの形が `op_indices` と違う場合は拒否することを確かめる。"""
    with pytest.raises(ValueError):
        check(lambda batch: _fake_logits(batch)[:, :1], _batches())


# --- パディングの不変性 ---


def test_padding_check_passes_for_mask_respecting_runner() -> None:
    """マスクを守る実行系は合格し、比べた行を数えることを確かめる。"""
    report = check_padding_invariance(_fake_logits, _batches())

    assert report.passed
    assert report.failures == ()
    assert report.max_abs_error == 0.0
    # 系列 3 通りと候補 3 通りが全 5 行、単独の行は 4 行のバッチの 4 行。
    assert report.num_comparisons == 6 * 5 + 4


def test_padding_check_builds_runtime_shaped_inputs() -> None:
    """足すパディングの形 (ID、マスク、-1、位置) と、単独の行の詰め方を確かめる。"""
    batch = _batches()[1]
    calls: list[dict[str, np.ndarray]] = []

    def recording(inputs: Batch) -> np.ndarray:
        calls.append({name: value.copy() for name, value in inputs.items()})
        return _fake_logits(inputs)

    check_padding_invariance(
        recording, [batch], extra_seq_lengths=(8,), extra_options=(3,)
    )

    rows, seq_len = batch["input_ids"].shape
    options = batch["op_indices"].shape[1]
    # 元、系列の追加、マスクの対照、候補の追加、候補の対照、単独の 4 行。
    assert len(calls) == 9
    longer = [c for c in calls if c["input_ids"].shape == (rows, seq_len + 8)]
    assert len(longer) == 2
    for call in longer:
        np.testing.assert_array_equal(
            call["input_ids"][:, :seq_len], batch["input_ids"]
        )
        assert np.all(call["input_ids"][:, seq_len:] == 3)
    masks = sorted(int(call["attention_mask"][:, seq_len:].sum()) for call in longer)
    assert masks == [0, rows * 8]
    wider = [c for c in calls if c["op_indices"].shape == (rows, options + 3)]
    assert len(wider) == 2
    for call in wider:
        np.testing.assert_array_equal(
            call["op_indices"][:, :options], batch["op_indices"]
        )
    # 一方は -1 のパディング、もう一方は足した枠を位置 0 の有効な候補にした対照。
    appended = sorted(np.unique(c["op_indices"][:, options:]).tolist() for c in wider)
    assert appended == [[-1], [0]]
    singles = [c for c in calls if c["input_ids"].shape[0] == 1]
    # 行の長さ 37、61、14、30 を 4 の倍数にし、候補数は行の値まで詰める。
    assert [c["input_ids"].shape[1] for c in singles] == [40, 64, 16, 32]
    assert [c["op_indices"].shape[1] for c in singles] == [6, 4, 2, 2]
    assert [int(c["question_type"][0]) for c in singles] == [0, 1, 2, 0]


@pytest.mark.parametrize(
    "change",
    [
        lambda batch, logits: logits + batch["input_ids"].shape[1],
        lambda batch, logits: logits + batch["op_indices"].shape[1],
        lambda batch, logits: logits + batch["input_ids"].shape[0],
        lambda batch, logits: (
            logits
            + (batch["input_ids"] * (1 - batch["attention_mask"])).sum(
                axis=1, keepdims=True
            )
        ),
    ],
    ids=["sequence_length", "num_options", "batch_size", "reads_padding"],
)
def test_padding_check_fails_for_padding_dependent_runner(
    change: Callable[[Batch, np.ndarray], np.ndarray],
) -> None:
    """系列長、候補数、バッチ、パディングの中身に依存する実行系は不合格になることを確かめる。"""
    report = check_padding_invariance(_broken(change), _batches())

    assert not report.passed
    assert report.max_abs_error > 0.0
    assert report.failures


def test_padding_check_fails_without_detection_power() -> None:
    """マスクを 1 にしても出力が変わらず、マスクの欠陥を見分けられない場合は不合格になることを確かめる。"""

    def context_free(batch: Batch) -> np.ndarray:
        return np.where(batch["op_indices"] == -1, MASKED, batch["op_indices"] * 1.0)

    report = check_padding_invariance(context_free, _batches())

    assert not report.passed
    assert report.max_abs_error == 0.0
    assert any("見分けられません" in failure for failure in report.failures)


@pytest.mark.parametrize(
    ("insensitive", "message"),
    [("reads_tokens", "attention mask"), ("compares_options", "足した候補")],
    ids=["sequence_mask", "option_mask"],
)
def test_padding_check_fails_when_one_row_cannot_detect_a_mask_defect(
    insensitive: str, message: str
) -> None:
    """ほかの行で見分けられても、1 行でもマスクの欠陥を見分けられなければ不合格になることを確かめる。"""

    def run(batch: Batch) -> np.ndarray:
        options: dict[str, Any] = {insensitive: False}
        logits = _fake_logits(batch)
        flat = _fake_logits(batch, **options)
        # Noul の行だけを、対象のマスクを変えても値が変わらない実装にする。
        return np.where(batch["question_type"][:, None] == 2, flat, logits)

    report = check_padding_invariance(run, _batches())

    assert not report.passed
    assert report.max_abs_error == 0.0
    assert len(report.failures) == 1
    assert report.failures[0].startswith("1 番目のバッチの 2 行目")
    assert message in report.failures[0]


@pytest.mark.parametrize("value", [np.nan, -np.inf], ids=["nan", "negative_inf"])
def test_padding_check_fails_on_non_finite_logits(value: float) -> None:
    """非有限値を含むロジットは不合格になり、誤差が inf になることを確かめる。"""

    def change(batch: Batch, logits: np.ndarray) -> np.ndarray:
        logits[0, 0] = value
        return logits

    report = check_padding_invariance(_broken(change), _batches())

    assert not report.passed
    assert report.max_abs_error == np.inf


def test_padding_check_treats_error_equal_to_limit_as_failure() -> None:
    """差が上限とちょうど同じなら不合格、上限未満なら合格になることを確かめる。"""
    batches = _batches()
    widest = max(batch["op_indices"].shape[1] for batch in batches)

    def change(batch: Batch, logits: np.ndarray) -> np.ndarray:
        return logits + (batch["op_indices"].shape[1] > widest) * 0.0625

    at_limit = check_padding_invariance(_broken(change), batches, max_abs_error=0.0625)
    above = check_padding_invariance(_broken(change), batches, max_abs_error=0.125)

    assert at_limit.max_abs_error == 0.0625
    assert not at_limit.passed
    assert above.passed


@pytest.mark.parametrize(
    "arguments",
    [
        {"batches": []},
        {"extra_seq_lengths": ()},
        {"extra_seq_lengths": (0,)},
        {"extra_seq_lengths": (-4,)},
        {"extra_seq_lengths": (4, 6)},
        {"extra_options": ()},
        {"extra_options": (0,)},
        {"max_abs_error": 0.0},
    ],
    ids=[
        "no_batches",
        "no_seq",
        "zero_seq",
        "negative_seq",
        "unaligned_seq",
        "no_options",
        "zero_options",
        "zero_limit",
    ],
)
def test_padding_check_rejects_invalid_arguments(arguments: dict[str, Any]) -> None:
    """空や正でない追加量、4 の倍数でない系列の追加、正でない上限を拒否することを確かめる。"""
    parameters: dict[str, Any] = {"batches": _batches(), **arguments}

    with pytest.raises(ValueError):
        check_padding_invariance(_fake_logits, **parameters)


def test_padding_check_rejects_unaligned_batch() -> None:
    """系列長が 4 の倍数でないバッチは、ランタイムの条件と違うため拒否することを確かめる。"""
    batch = _batches()[0]
    batch["input_ids"] = batch["input_ids"][:, :-1]
    batch["attention_mask"] = batch["attention_mask"][:, :-1]

    with pytest.raises(ValueError):
        check_padding_invariance(_fake_logits, [batch])


def test_padding_check_rejects_row_without_valid_option() -> None:
    """有効な候補の無い行は、単独の行を作れないため拒否することを確かめる。"""
    batch = _batches()[1]
    batch["op_indices"][2] = -1

    with pytest.raises(ValueError):
        check_padding_invariance(_fake_logits, [batch])


# --- 型の切り替え ---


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


def _ideal_logits(samples: list[UnifiedSample]) -> list[np.ndarray]:
    """全サンプルに正解するロジット。"""
    table = (np.array([5.0, -5.0]), np.array([-5.0, 5.0]))
    return [table[_label_index(sample)].copy() for sample in samples]


def test_type_switch_judge_passes_for_matching_correct_engines(
    samples: list[UnifiedSample],
) -> None:
    """出力が一致して全て正解する実行系は合格し、型で判定が変わる State を数えることを確かめる。"""
    report = judge_type_switch(
        samples,
        {"pytorch": _ideal_logits(samples), "onnx": _ideal_logits(samples)},
    )

    assert report.passed
    assert report.failures == ()
    assert [engine.engine for engine in report.engines] == ["pytorch", "onnx"]
    for engine in report.engines:
        assert engine.accuracy == 1.0
        assert engine.max_abs_error == 0.0
        # 3 つの属性の値の添字が全て同じ 2 通りを除く 6 通り × 番号 12 通り。
        assert engine.type_dependent_states == 72


def test_type_switch_judge_fails_when_engines_disagree(
    samples: list[UnifiedSample],
) -> None:
    """判定が同じでも、ロジットが上限以上に違う実行系は不合格になることを確かめる。"""
    shifted = _ideal_logits(samples)
    shifted[10][1] += 0.0625

    report = judge_type_switch(
        samples,
        {"pytorch": _ideal_logits(samples), "rust": shifted},
        max_abs_error=0.0625,
    )
    loose = judge_type_switch(
        samples,
        {"pytorch": _ideal_logits(samples), "rust": shifted},
        max_abs_error=0.125,
    )

    assert not report.passed
    assert report.engines[1].max_abs_error == 0.0625
    assert report.engines[1].accuracy == 1.0
    assert len(report.failures) == 1
    assert report.failures[0].startswith("rust")
    assert loose.passed


def test_type_switch_judge_fails_when_every_engine_is_wrong(
    samples: list[UnifiedSample],
) -> None:
    """実行系どうしが一致しても、正解しないサンプルがあれば不合格になることを確かめる。"""
    wrong = _ideal_logits(samples)
    wrong[3] = wrong[3][::-1].copy()

    report = judge_type_switch(
        samples, {"pytorch": wrong, "onnx": [row.copy() for row in wrong]}
    )

    assert not report.passed
    assert [engine.accuracy for engine in report.engines] == [287 / 288] * 2
    assert len(report.failures) == 2


def test_type_switch_judge_fails_for_type_blind_engine(
    samples: list[UnifiedSample],
) -> None:
    """型を無視して Choice の判定を返す実行系は、正解率と型の依存の両方で不合格になることを確かめる。"""
    ideal = _ideal_logits(samples)
    blind = [ideal[index - index % 3].copy() for index in range(len(samples))]

    report = judge_type_switch(samples, {"pytorch": ideal, "onnx": blind})

    onnx = report.engines[1]
    assert not report.passed
    assert onnx.type_dependent_states == 0
    assert onnx.accuracy == pytest.approx(2 / 3)
    assert any("型によって判定が変わる" in failure for failure in report.failures)
    assert any("正解率" in failure for failure in report.failures)


@pytest.mark.parametrize("engine", ["pytorch", "onnx"])
def test_type_switch_judge_fails_on_non_finite_logits(
    engine: str, samples: list[UnifiedSample]
) -> None:
    """どちらの実行系でも、非有限値があれば不合格になることを確かめる。"""
    logits = {"pytorch": _ideal_logits(samples), "onnx": _ideal_logits(samples)}
    # 正解の候補を非有限値にしても、正解とは数えない。
    logits[engine][0][_label_index(samples[0])] = np.nan

    report = judge_type_switch(samples, logits)

    assert not report.passed
    assert report.engines[1].max_abs_error == np.inf
    index = ["pytorch", "onnx"].index(engine)
    assert report.engines[index].accuracy == 287 / 288


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no_samples", "サンプルがありません"),
        ("no_reference", "基準の実行系"),
        ("only_reference", "基準の実行系"),
        ("missing_logits", "ロジットの数"),
        ("wrong_shape", "ロジットの形"),
        # 要素が 1 つのロジットは、検査しないと引き算で黙って展開される。
        ("broadcastable_shape", "ロジットの形"),
        ("missing_type", "3 つの型"),
        ("same_labels", "正解が変わる State"),
        ("zero_limit", "差の上限"),
    ],
)
def test_type_switch_judge_rejects_invalid_arguments(
    case: str, message: str, samples: list[UnifiedSample]
) -> None:
    """判定の前提を欠く引数を拒否することを確かめる。"""
    chosen = list(samples)
    engines = {"pytorch": _ideal_logits(samples), "onnx": _ideal_logits(samples)}
    limit = 1.0e-4
    if case == "no_samples":
        chosen, engines = [], {"pytorch": [], "onnx": []}
    elif case == "no_reference":
        engines = {"onnx": engines["onnx"], "rust": engines["pytorch"]}
    elif case == "only_reference":
        engines = {"pytorch": engines["pytorch"]}
    elif case == "missing_logits":
        engines["onnx"] = engines["onnx"][:-1]
    elif case == "wrong_shape":
        engines["onnx"][5] = np.array([1.0, 0.0, -1.0])
    elif case == "broadcastable_shape":
        engines["onnx"][5] = np.array([1.0])
    elif case == "missing_type":
        chosen = chosen[:-1]
        engines = {name: values[:-1] for name, values in engines.items()}
    elif case == "same_labels":
        # 属性の値の添字が全て同じ State は、型によって正解が変わらない。
        chosen = chosen[:3]
        engines = {name: values[:3] for name, values in engines.items()}
    else:
        limit = 0.0

    with pytest.raises(ValueError, match=message):
        judge_type_switch(chosen, engines, max_abs_error=limit)


def test_type_switch_judge_ignores_logit_values_of_decision_only_engine(
    samples: list[UnifiedSample],
) -> None:
    """判定だけを確かめる実行系は、ロジットの値が違っても、正しく型で切り替われば合格になる。"""
    scaled = [row * 0.5 for row in _ideal_logits(samples)]

    report = judge_type_switch(
        samples,
        {
            "pytorch": _ideal_logits(samples),
            "onnx": _ideal_logits(samples),
            "onnx_int8": scaled,
        },
        decision_only_engines=("onnx_int8",),
    )

    assert report.passed, report.failures
    int8 = report.engines[2]
    assert int8.accuracy == 1.0
    assert int8.type_dependent_states == 72
    # 差は合否に使わないが、結果には残す。
    assert int8.max_abs_error == 2.5


@pytest.mark.parametrize(
    ("case", "accuracy", "messages"),
    [
        ("one_wrong", 287 / 288, ["正解率"]),
        ("non_finite", 287 / 288, ["正解率"]),
        ("type_blind", 2 / 3, ["正解率", "型によって判定が変わる"]),
    ],
)
def test_type_switch_judge_fails_for_wrong_decisions_of_decision_only_engine(
    case: str, accuracy: float, messages: list[str], samples: list[UnifiedSample]
) -> None:
    """判定だけを確かめる実行系も、誤りと、型による切り替えの欠落は不合格になることを確かめる。"""
    int8 = _ideal_logits(samples)
    if case == "one_wrong":
        int8[3] = int8[3][::-1].copy()
    elif case == "non_finite":
        int8[0][_label_index(samples[0])] = np.nan
    else:
        int8 = [int8[index - index % 3].copy() for index in range(len(samples))]

    report = judge_type_switch(
        samples,
        {"pytorch": _ideal_logits(samples), "onnx_int8": int8},
        decision_only_engines=("onnx_int8",),
    )

    assert not report.passed
    assert report.engines[1].accuracy == pytest.approx(accuracy)
    assert len(report.failures) == len(messages)
    for failure, message in zip(report.failures, messages, strict=True):
        assert failure.startswith("onnx_int8: ")
        assert message in failure


def test_type_switch_judge_still_compares_other_engines(
    samples: list[UnifiedSample],
) -> None:
    """判定だけの実行系を指定しても、ほかの実行系のロジットの差は合否に使うことを確かめる。"""
    shifted = [row + 1.0 for row in _ideal_logits(samples)]

    report = judge_type_switch(
        samples,
        {
            "pytorch": _ideal_logits(samples),
            "onnx": shifted,
            "onnx_int8": shifted,
        },
        decision_only_engines=("onnx_int8",),
    )

    assert not report.passed
    assert len(report.failures) == 1
    assert report.failures[0].startswith("onnx: ロジットの差")


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (("pytorch",), "基準の実行系は"),
        (("onnx_int8", "typo"), "ロジットの無い実行系"),
    ],
    ids=["reference", "unknown"],
)
def test_type_switch_judge_rejects_invalid_decision_only_engines(
    names: tuple[str, ...], message: str, samples: list[UnifiedSample]
) -> None:
    """基準の実行系と、ロジットの無い名前は、判定だけの実行系に指定できないことを確かめる。"""
    engines = {
        "pytorch": _ideal_logits(samples),
        "onnx_int8": _ideal_logits(samples),
    }

    with pytest.raises(ValueError, match=message):
        judge_type_switch(samples, engines, decision_only_engines=names)


def test_collect_type_switch_logits_sends_mixed_type_batch_per_state(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """State ごとに 3 つの型を 1 つのバッチにし、4 の倍数の系列長で、順に返すことを確かめる。"""
    calls: list[dict[str, np.ndarray]] = []

    def recording(batch: Batch) -> np.ndarray:
        calls.append({name: value.copy() for name, value in batch.items()})
        base = len(calls) * 10
        return np.array([[base + row, -(base + row)] for row in range(3)], float)

    logits = collect_type_switch_logits(recording, tokenizer, samples[:6])

    assert len(calls) == 2
    for call in calls:
        assert call["question_type"].tolist() == [0, 1, 2]
        length = int(call["attention_mask"][0].sum())
        # 切り上げを確かめるため、元の長さは 4 の倍数でない前提である。
        assert length % 4 != 0
        assert call["input_ids"].shape == (3, -(-length // 4) * 4)
        assert np.all(call["input_ids"][:, length:] == 3)
        assert np.all(call["attention_mask"][:, length:] == 0)
        assert call["op_indices"].shape == (3, 2)
        assert all(value.dtype == np.int64 for value in call.values())
    assert [row.tolist() for row in logits] == [
        [10, -10],
        [11, -11],
        [12, -12],
        [20, -20],
        [21, -21],
        [22, -22],
    ]


def test_collect_type_switch_logits_rejects_different_inputs_within_state(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> None:
    """同じ State の中でトークン列が違う場合は、型の切り替えを確かめられないため拒否する。"""
    changed = list(samples[:3])
    changed[1] = replace(changed[1], instructions="言明「条件」の真偽を判定せよ。")

    with pytest.raises(ValueError):
        collect_type_switch_logits(_fake_logits, tokenizer, changed)


def test_collect_type_switch_logits_rejects_empty_samples(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    """サンプルが無い場合は拒否することを確かめる。"""
    with pytest.raises(ValueError):
        collect_type_switch_logits(_fake_logits, tokenizer, [])


def _server_response(
    body: dict[str, Any], state_index: int
) -> tuple[int, dict[str, Any]]:
    """質問ごとに違うロジットを持つ、成功の応答を作る。"""
    answers: dict[str, Any] = {}
    for name, question in body["questions"].items():
        position = int(name.removeprefix("q"))
        logits = [state_index * 10.0 + position, -1.0]
        kind = question["type"]
        answer: dict[str, Any] = {"type": kind, "logits": logits, "confidence": 0.5}
        if kind == "noul":
            answer["noul"] = 0.5
        elif kind == "choice":
            answer["choice"] = "c0"
            answer["probabilities"] = {"c0": 0.5, "c1": 0.5}
        else:
            answer["score"] = 0.5
            answer["probabilities"] = {"0": 0.5, "1": 0.5}
            answer["legend"] = {"0": "真 (True)", "1": "偽 (False)"}
        answers[name] = answer
    return 200, {"answers": answers}


def test_collect_server_logits_requests_all_types_of_a_state_at_once(
    samples: list[UnifiedSample],
) -> None:
    """State ごとに 3 つの型を 1 リクエストで送り、生ロジットを順に返すことを確かめる。"""
    bodies: list[dict[str, Any]] = []

    def query(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        bodies.append(body)
        return _server_response(body, len(bodies))

    logits = collect_server_logits(query, samples[:6])

    assert [body["state"] for body in bodies] == [samples[0].state, samples[3].state]
    for body in bodies:
        assert body["include_logits"] is True
        assert body["auto_hierarchical"] is False
        assert "gating" not in body
        assert list(body["questions"].values()) == [
            {
                "type": "choice",
                "instructions": samples[0].instructions,
                "criteria": {"c0": "真 (True)", "c1": "偽 (False)"},
            },
            {
                "type": "score",
                "instructions": samples[0].instructions,
                "criteria": ["真 (True)", "偽 (False)"],
            },
            {"type": "noul", "instructions": samples[0].instructions},
        ]
        assert list(body["questions"]["q0"]["criteria"]) == ["c0", "c1"]
    assert [row.tolist() for row in logits] == [
        [10.0, -1.0],
        [11.0, -1.0],
        [12.0, -1.0],
        [20.0, -1.0],
        [21.0, -1.0],
        [22.0, -1.0],
    ]


@pytest.mark.parametrize("failure", ["http_error", "no_logits"])
def test_collect_server_logits_raises_on_failed_or_incomplete_answer(
    failure: str, samples: list[UnifiedSample]
) -> None:
    """推論の失敗と、生ロジットの無い回答は例外にすることを確かめる。"""

    def query(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if failure == "http_error":
            return 500, {"error": {"code": "internal", "message": "boom"}}
        status, response = _server_response(body, 1)
        del response["answers"]["q1"]["logits"]
        return status, response

    with pytest.raises(RuntimeError):
        collect_server_logits(query, samples[:3])


def test_collect_server_logits_rejects_empty_samples() -> None:
    """サンプルが無い場合は拒否することを確かめる。"""
    with pytest.raises(ValueError):
        collect_server_logits(lambda body: (200, {}), [])


# --- 過学習させた小さなモデルでの通しの確認 ---


@pytest.fixture(scope="module")
def trained_model(
    samples: list[UnifiedSample], tokenizer: PreTrainedTokenizerFast
) -> JevDecisionModel:
    """人工タスクを過学習させた小さなモデル。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))
    assert overfit_type_switch(model, tokenizer, samples).converged
    return model


@pytest.fixture(scope="module")
def exported_paths(
    trained_model: JevDecisionModel, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """過学習させたモデルの FP32 と量子化後の ONNX。"""
    directory = tmp_path_factory.mktemp("behavior_gate")
    fp32 = export_onnx_model(trained_model, directory / "fp32.onnx")
    int8 = quantize_onnx_model(fp32, directory / "int8.onnx").output_path
    return {"fp32": fp32, "int8": int8}


@pytest.mark.parametrize("engine", ["pytorch", "fp32", "int8"])
@pytest.mark.parametrize(
    "check",
    [check_permutation_equivariance, check_padding_invariance],
    ids=["permutation", "padding"],
)
def test_trained_model_passes_behavior_checks(
    engine: str,
    check: Callable[..., Any],
    trained_model: JevDecisionModel,
    tokenizer: PreTrainedTokenizerFast,
    exported_paths: dict[str, Path],
) -> None:
    """PyTorch、FP32、量子化後のモデルが、置換同変性とパディングの不変性を満たすことを確かめる。"""
    run = (
        torch_logits_runner(trained_model)
        if engine == "pytorch"
        else onnx_logits_runner(exported_paths[engine])
    )
    batches = [
        build_mixed_type_batch(rows, vocab_size=len(tokenizer), seed=index)
        for index, rows in enumerate(DEFAULT_MIXED_BATCHES)
    ]

    report = check(run, batches)

    assert report.passed, report.failures
    assert report.num_comparisons > 0


@pytest.mark.parametrize(
    "defect", ["head_reads_slot_order", "backbone_ignores_mask", "sab_ignores_op_mask"]
)
def test_behavior_checks_detect_defects_injected_into_trained_model(
    defect: str,
    trained_model: JevDecisionModel,
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    """過学習させたモデルに欠陥を入れると、対応する確認が不合格になることを確かめる。"""

    def add_slot_index(
        module: torch.nn.Module, args: object, output: torch.Tensor
    ) -> torch.Tensor:
        slots = torch.arange(output.shape[1], dtype=output.dtype)
        return output + slots[None, :, None]

    def unmask_tokens(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        mask = torch.ones_like(kwargs["attention_mask"])
        return args, {**kwargs, "attention_mask": mask}

    def drop_op_mask(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return args[:1], {}

    if defect == "head_reads_slot_order":
        handle = trained_model.gather_layer.register_forward_hook(add_slot_index)
        check = check_permutation_equivariance
    elif defect == "backbone_ignores_mask":
        handle = trained_model.backbone.register_forward_pre_hook(
            unmask_tokens, with_kwargs=True
        )
        check = check_padding_invariance
    else:
        handle = trained_model.decision_head.sab.register_forward_pre_hook(
            drop_op_mask, with_kwargs=True
        )
        check = check_padding_invariance
    batches = [
        build_mixed_type_batch(rows, vocab_size=len(tokenizer), seed=index)
        for index, rows in enumerate(DEFAULT_MIXED_BATCHES)
    ]
    try:
        report = check(torch_logits_runner(trained_model), batches)
    finally:
        handle.remove()

    assert not report.passed
    assert report.max_abs_error >= behavior_gate.DEFAULT_BEHAVIOR_MAX_ABS_ERROR
    assert check(torch_logits_runner(trained_model), batches).passed


def test_trained_model_switches_decision_by_type_in_pytorch_and_onnx(
    trained_model: JevDecisionModel,
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    exported_paths: dict[str, Path],
) -> None:
    """PyTorch と FP32 ONNX が一致し、型を固定した入力では不合格になることを確かめる。"""
    onnx = onnx_logits_runner(exported_paths["fp32"])

    def type_blind(batch: Batch) -> np.ndarray:
        return onnx({**batch, "question_type": np.zeros_like(batch["question_type"])})

    reference = collect_type_switch_logits(
        torch_logits_runner(trained_model), tokenizer, samples
    )
    report = judge_type_switch(
        samples,
        {
            "pytorch": reference,
            "onnx": collect_type_switch_logits(onnx, tokenizer, samples),
        },
    )
    control = judge_type_switch(
        samples,
        {
            "pytorch": reference,
            "onnx": collect_type_switch_logits(type_blind, tokenizer, samples),
        },
    )

    assert report.passed, report.failures
    assert not control.passed
    assert control.engines[1].type_dependent_states == 0
    assert control.engines[1].accuracy <= 0.75


def test_trained_model_switches_decision_by_type_after_quantization(
    trained_model: JevDecisionModel,
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    exported_paths: dict[str, Path],
) -> None:
    """量子化後のモデルは型に応じて正しく判定し、型を固定した入力では不合格になることを確かめる。"""
    int8 = onnx_logits_runner(exported_paths["int8"])

    def type_blind(batch: Batch) -> np.ndarray:
        return int8({**batch, "question_type": np.zeros_like(batch["question_type"])})

    reference = collect_type_switch_logits(
        torch_logits_runner(trained_model), tokenizer, samples
    )
    reports = [
        judge_type_switch(
            samples,
            {
                "pytorch": reference,
                "onnx_int8": collect_type_switch_logits(run, tokenizer, samples),
            },
            decision_only_engines=("onnx_int8",),
        )
        for run in (int8, type_blind)
    ]

    assert reports[0].passed, reports[0].failures
    # 量子化でロジットの値は変わるため、値の一致を求めると合格しない。
    assert reports[0].engines[1].max_abs_error > 1.0e-4
    assert not reports[1].passed
    assert reports[1].engines[1].type_dependent_states == 0


def test_onnx_logits_runner_requires_existing_file(tmp_path: Path) -> None:
    """存在しない ONNX は拒否することを確かめる。"""
    with pytest.raises(FileNotFoundError):
        onnx_logits_runner(tmp_path / "missing.onnx")


# --- コマンド ---


@pytest.mark.parametrize(
    "extra",
    [[], ["--skip-server", "--server-bin", "sokuto"]],
    ids=["neither", "both"],
)
def test_command_requires_exactly_one_server_option(
    extra: list[str], tmp_path: Path
) -> None:
    """サーバーの指定と省略の、どちらか一方だけを受け付けることを確かめる。"""
    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(tmp_path / "out"), *extra])

    assert raised.value.code == 2
    assert not (tmp_path / "out").exists()


def test_command_refuses_non_empty_output_directory(tmp_path: Path) -> None:
    """中身のある出力先は上書きせずに中断することを確かめる。"""
    marker = tmp_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(tmp_path), "--skip-server"])

    assert raised.value.code not in (0, None)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.iterdir()) == [marker]


def test_command_rejects_missing_server_binary(tmp_path: Path) -> None:
    """存在しないサーバーの実行ファイルは、学習の前に中断することを確かめる。"""
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--server-bin",
                str(tmp_path / "missing"),
            ]
        )

    assert raised.value.code not in (0, None)
    assert not (tmp_path / "out").exists()


def test_command_writes_report_and_succeeds_without_server(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """サーバーを省いた実行が合格し、省いたことを結果に書くことを確かめる。

    FP32 と量子化後のモデルを、それぞれのファイルから読んで確かめることも調べる。
    """
    original = behavior_gate.onnx_logits_runner
    loaded: list[Path] = []

    def recording_runner(path: Path | str) -> LogitsRunner:
        loaded.append(Path(path))
        return original(path)

    monkeypatch.setattr(behavior_gate, "onnx_logits_runner", recording_runner)
    output = tmp_path / "out"

    main(["--output-dir", str(output), "--skip-server"])

    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "総合判定: 合格" in report
    assert "Rust のサーバーは未確認" in report
    for name in (
        "audit/fp32: 合格",
        "audit/int8: 合格",
        "permutation/pytorch",
        "permutation/fp32",
        "permutation/int8",
        "padding/pytorch",
        "padding/fp32",
        "padding/int8",
        "type_switch/pytorch",
        "type_switch/onnx",
    ):
        assert name in report
    assert "type_switch/onnx_int8: 正解率 1.0000" in report
    # ロジットの差を合否に使わない実行系だけに、その旨を書く。
    noted = [line for line in report.splitlines() if "(合否に使わない)" in line]
    assert [line.split(":")[0] for line in noted] == ["type_switch/onnx_int8"]
    assert "type_switch/rust" not in report
    assert report in capsys.readouterr().out
    assert (output / "bundle" / "model.onnx").is_file()
    assert (output / "bundle" / "tokenizer.json").is_file()
    assert (output / "bundle" / "calibration.json").is_file()
    # 量子化後のモデルも、サーバーが読めるバンドルにする。
    assert (output / "int8" / "model.onnx").is_file()
    assert (output / "int8" / "tokenizer.json").is_file()
    calibration = json.loads(
        (output / "int8" / "calibration.json").read_text(encoding="utf-8")
    )
    assert calibration["model_sha256"] == file_sha256(output / "int8" / "model.onnx")
    assert calibration["contract_version"] == "2.0"
    assert loaded == [output / "bundle" / "model.onnx", output / "int8" / "model.onnx"]


@pytest.fixture(scope="module")
def audit_targets(
    tokenizer: PreTrainedTokenizerFast, tmp_path_factory: pytest.TempPathFactory
) -> tuple[JevDecisionModel, Path, QuantizedModel]:
    """監査の対象にする、小さなモデルと FP32、量子化後の ONNX。"""
    model = build_tiny_decision_model(vocab_size=len(tokenizer))
    directory = tmp_path_factory.mktemp("audit_exports")
    fp32 = export_onnx_model(model, directory / "fp32.onnx")
    return model, fp32, quantize_onnx_model(fp32, directory / "int8.onnx")


def _copy_without_metadata(source: Path, destination: Path) -> Path:
    """契約の版を含むメタデータを取り除いた複製を作る。"""
    proto = onnx.load_model(str(source))
    del proto.metadata_props[:]
    onnx.save_model(proto, str(destination))
    return destination


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        ("none", {"fp32": True, "int8": True}),
        ("fp32_without_version", {"fp32": False, "int8": True}),
        ("int8_without_version", {"fp32": True, "int8": False}),
        ("int8_is_not_quantized", {"fp32": True, "int8": False}),
        ("wrong_excluded_record", {"fp32": True, "int8": False}),
        ("wrong_quantized_record", {"fp32": True, "int8": False}),
    ],
)
def test_graph_audits_fail_only_for_the_defective_model(
    defect: str,
    expected: dict[str, bool],
    audit_targets: tuple[JevDecisionModel, Path, QuantizedModel],
    tmp_path: Path,
) -> None:
    """FP32 と量子化後のグラフを別々に監査し、欠陥のある側だけを不合格にする。

    量子化後の監査には、量子化の対象と除外の記録も照合させる。
    """
    model, fp32, quantized = audit_targets
    if defect == "fp32_without_version":
        fp32 = _copy_without_metadata(fp32, tmp_path / "fp32.onnx")
    elif defect == "int8_without_version":
        path = _copy_without_metadata(quantized.output_path, tmp_path / "int8.onnx")
        quantized = replace(quantized, output_path=path)
    elif defect == "int8_is_not_quantized":
        quantized = replace(quantized, output_path=fp32)
    elif defect == "wrong_excluded_record":
        quantized = replace(quantized, excluded_nodes=quantized.excluded_nodes[1:])
    elif defect == "wrong_quantized_record":
        quantized = replace(quantized, quantized_nodes=quantized.quantized_nodes[1:])

    passed, lines = behavior_gate.audit_graphs(model, fp32, quantized)

    assert passed is all(expected.values())
    verdicts = [line for line in lines if line.startswith("audit/")]
    assert verdicts == [
        f"audit/{name}: {'合格' if ok else '不合格'}" for name, ok in expected.items()
    ]
    # 不合格の理由は、対象の行の下に並べる。
    reasons = [line for line in lines if line.startswith("  - ")]
    assert bool(reasons) is not all(expected.values())
    assert len(lines) == len(verdicts) + len(reasons)


def test_command_fails_when_a_graph_audit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """数値の確認が合格でも、グラフの監査が不合格なら、結果に理由を書いて失敗する。"""
    monkeypatch.setattr(
        behavior_gate, "audit_exported_graph", lambda *_: ["代用の違反。"]
    )
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "audit/fp32: 不合格\n  - 代用の違反。" in report
    assert "audit/int8: 不合格" in report
    assert "総合判定: 不合格" in report


def test_command_exits_with_failure_when_a_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """確認が不合格なら、結果を書いて終了コード 1 で終わることを確かめる。"""
    original = behavior_gate.onnx_logits_runner

    def type_blind_runner(path: Path | str) -> LogitsRunner:
        run = original(path)
        return lambda batch: run(
            {**batch, "question_type": np.zeros_like(batch["question_type"])}
        )

    monkeypatch.setattr(behavior_gate, "onnx_logits_runner", type_blind_runner)
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "総合判定: 不合格" in report


@pytest.mark.parametrize(
    "check_name",
    ["check_permutation_equivariance", "check_padding_invariance"],
    ids=["permutation", "padding"],
)
def test_command_fails_when_only_a_behavior_check_fails(
    check_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """型の切り替えが合格でも、置換かパディングの確認が不合格なら失敗にすることを確かめる。"""

    def failing(
        run: LogitsRunner, batches: object
    ) -> behavior_gate.BehaviorCheckReport:
        return behavior_gate.BehaviorCheckReport(
            num_comparisons=1,
            max_abs_error=1.0,
            passed=False,
            failures=("代用の不合格",),
        )

    monkeypatch.setattr(behavior_gate, check_name, failing)
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "代用の不合格" in report
    assert "type_switch: 合格" in report
    assert "総合判定: 不合格" in report


def test_command_fails_when_only_the_quantized_model_ignores_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP32 が合格でも、量子化後のモデルが型で切り替わらなければ不合格にすることを確かめる。"""
    original = behavior_gate.onnx_logits_runner

    def int8_type_blind(path: Path | str) -> LogitsRunner:
        run = original(path)
        if Path(path).parent.name != "int8":
            return run
        return lambda batch: run(
            {**batch, "question_type": np.zeros_like(batch["question_type"])}
        )

    monkeypatch.setattr(behavior_gate, "onnx_logits_runner", int8_type_blind)
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "  - onnx_int8: 型によって判定が変わる State がありません。" in report
    assert "  - onnx: " not in report
    assert "総合判定: 不合格" in report


def test_command_fails_without_export_when_overfit_does_not_converge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """過学習が収束しない場合は、書き出さずに不合格にすることを確かめる。"""

    def not_converged(*args: object) -> OverfitReport:
        return OverfitReport(
            steps=3, accuracy=0.5, min_correct_probability=0.1, converged=False
        )

    monkeypatch.setattr(behavior_gate, "overfit_type_switch", not_converged)
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "overfit: 不合格" in report
    assert "総合判定: 不合格" in report
    assert not (output / "bundle").exists()


@pytest.mark.parametrize(
    ("check_name", "model_dir", "report_only", "expected_success"),
    [
        ("check_padding_invariance", "int8", True, True),
        ("check_padding_invariance", "int8", False, False),
        ("check_padding_invariance", "bundle", True, False),
        ("check_permutation_equivariance", "int8", True, False),
    ],
    ids=["int8_padding", "strict_by_default", "fp32_padding", "int8_permutation"],
)
def test_command_can_exclude_only_the_int8_padding_check_from_the_verdict(
    check_name: str,
    model_dir: str,
    report_only: bool,
    expected_success: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """指定した場合は、量子化後のモデルのパディングの確認だけを合否から外し、結果には残す。

    指定が無ければ不合格にする。FP32 のパディングと、量子化後のモデルの置換は、指定しても合否に使う。
    """
    original_runner = behavior_gate.onnx_logits_runner
    original_check = getattr(behavior_gate, check_name)
    output = tmp_path / "out"
    targets: list[LogitsRunner] = []

    def recording_runner(path: Path | str) -> LogitsRunner:
        run = original_runner(path)
        if Path(path) == output / model_dir / "model.onnx":
            targets.append(run)
        return run

    def failing_for_target(
        run: LogitsRunner, batches: Any
    ) -> behavior_gate.BehaviorCheckReport:
        if run not in targets:
            return original_check(run, batches)
        return behavior_gate.BehaviorCheckReport(
            num_comparisons=1,
            max_abs_error=0.5,
            passed=False,
            failures=("代用の不合格",),
        )

    monkeypatch.setattr(behavior_gate, "onnx_logits_runner", recording_runner)
    monkeypatch.setattr(behavior_gate, check_name, failing_for_target)
    arguments = ["--output-dir", str(output), "--skip-server"]
    if report_only:
        arguments.append("--report-only-int8-padding")

    if expected_success:
        main(arguments)
    else:
        with pytest.raises(SystemExit) as raised:
            main(arguments)
        assert raised.value.code == 1

    assert len(targets) == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert f"総合判定: {'合格' if expected_success else '不合格'}" in report
    # 合否に使わない場合も、測った差と理由を結果に残す。
    assert "代用の不合格" in report
    noted = {
        line.split(":")[0]
        for line in report.splitlines()
        if "(合否に使わない)" in line and not line.startswith("type_switch/")
    }
    assert noted == ({"padding/int8"} if report_only else set())


def test_command_fails_when_nothing_is_quantized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INT8 化されたノードが無い場合は、量子化後のモデルを確かめたことにせず、不合格にする。"""
    original = behavior_gate.quantize_onnx_model

    def nothing_quantized(source: Path, destination: Path) -> QuantizedModel:
        return replace(original(source, destination), quantized_nodes=[])

    monkeypatch.setattr(behavior_gate, "quantize_onnx_model", nothing_quantized)
    output = tmp_path / "out"

    with pytest.raises(SystemExit) as raised:
        main(["--output-dir", str(output), "--skip-server"])

    assert raised.value.code == 1
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "quantize: 不合格 (INT8 化したノード 0)" in report
    assert "総合判定: 不合格" in report


@pytest.mark.parametrize(
    ("case", "expected_failure"),
    [
        ("matching", None),
        ("relative_binary", None),
        # 量子化後のモデルは値の一致を求めないため、ロジットがずれても判定が同じなら合格する。
        ("int8_values_differ", None),
        ("fp32_values_differ", "  - rust: ロジットの差の最大が 1.000e+00"),
        ("int8_decisions_differ", "  - rust_int8: 正解率が"),
        # 型を質問の定義ではなく行の位置から決めるサーバーは、不合格になる。
        ("type_from_row_position", "  - rust: 正解率が"),
    ],
)
def test_command_compares_server_without_reference_time(
    case: str,
    expected_failure: str | None,
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP32 と量子化後のバンドルを順にサーバーに読ませ、時刻の行を付けずに起動して判定する。

    サーバーの代わりに、起動中のバンドルの ONNX から求めたロジットを返し、場合に応じて値を変える。
    実行ファイルを相対パスで指定しても、`PATH` を検索しないように絶対パスで起動する。
    """
    started: list[dict[str, Any]] = []
    running: list[Path] = []

    @contextmanager
    def fake_server(
        sokuto_bin: Path,
        model_dir: Path,
        port: int,
        log_path: Path,
        settings: ReferenceTimeSettings,
    ) -> Iterator[str]:
        # 前のサーバーを止めてから、次を起動する。
        assert not running
        started.append(
            {
                "sokuto_bin": sokuto_bin,
                "model_dir": model_dir,
                "port": port,
                "settings": settings,
            }
        )
        running.append(model_dir)
        try:
            yield "http://fake"
        finally:
            running.pop()

    def fake_query_fn(base_url: str, timeout_sec: float) -> QueryFn:
        assert base_url == "http://fake"
        model_dir = running[-1]
        run = onnx_logits_runner(model_dir / "model.onnx")
        logits = collect_type_switch_logits(run, tokenizer, samples)
        quantized = model_dir.name == "int8"
        # 値をずらす場合の名前と、ずらす対象が量子化後のモデルかどうか。
        shifted_models = {"fp32_values_differ": False, "int8_values_differ": True}
        if shifted_models.get(case) is quantized:
            logits = [row + 1.0 for row in logits]
        elif case == "int8_decisions_differ" and quantized:
            logits = [row[::-1] for row in logits]
        by_question = {
            (sample.state, sample.question_type.value): row
            for sample, row in zip(samples, logits, strict=True)
        }
        # 型番号の順の型の名前。行の位置を型番号とみなすサーバーを模すのに使う。
        type_names = [sample.question_type.value for sample in samples[:3]]

        def query(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            # 停止したサーバーには問い合わせない。
            assert running == [model_dir]
            status, response = _server_response(body, 0)
            for position, (name, question) in enumerate(body["questions"].items()):
                question_type = question["type"]
                if case == "type_from_row_position":
                    question_type = type_names[position]
                row = by_question[body["state"], question_type]
                response["answers"][name]["logits"] = row.tolist()
            return status, response

        return query

    monkeypatch.setattr(behavior_gate, "managed_server", fake_server)
    monkeypatch.setattr(behavior_gate, "http_query_fn", fake_query_fn)
    binary = tmp_path / "sokuto"
    binary.write_bytes(b"")
    output = tmp_path / "out"

    if case == "relative_binary":
        monkeypatch.chdir(tmp_path)
    argument = "sokuto" if case == "relative_binary" else str(binary)
    arguments = ["--output-dir", str(output), "--server-bin", argument]
    arguments += ["--port", "18111"]

    if expected_failure is None:
        main(arguments)
    else:
        with pytest.raises(SystemExit) as raised:
            main(arguments)
        assert raised.value.code == 1

    settings = ReferenceTimeSettings(reference_time=None, attach_reference_time=False)
    assert started == [
        {
            "sokuto_bin": binary,
            "model_dir": output / name,
            "port": 18111,
            "settings": settings,
        }
        for name in ("bundle", "int8")
    ]
    report = (output / "report.txt").read_text(encoding="utf-8")
    # 行の位置を型とすると、位置が型番号と同じ行は正解し、ほかの行は半分が正解する。
    rust_accuracy = "0.6667" if case == "type_from_row_position" else "1.0000"
    assert f"type_switch/rust: 正解率 {rust_accuracy}" in report
    assert "type_switch/rust_int8: 正解率" in report
    assert "未確認" not in report
    if expected_failure is None:
        assert "総合判定: 合格" in report
    else:
        assert expected_failure in report
        assert "総合判定: 不合格" in report


def test_samples_of_each_state_are_contiguous(samples: list[UnifiedSample]) -> None:
    """収集の関数が前提とする、同じ State の連続を確かめる。"""
    assert len([key for key, _ in groupby(samples, key=lambda s: s.state)]) == 96
