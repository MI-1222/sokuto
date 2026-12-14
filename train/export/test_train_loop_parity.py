"""学習ループの検証値と書き出したモデルの比較 (`export/train_loop_parity.py`) のテストスイート。

ONNX の入力の作り方、指標の集計、一致の判定、確率の差、段階ごとの実行、設定の書き換え、
コマンドラインの入口を確かめる。モデルは、層を減らした乱数初期化の小さなものを使い、通信は行わない。
"""

import json
import warnings
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from contract import MAX_SEQUENCE_LENGTH
from export import train_loop_parity
from export.exporter import export_onnx_model
from export.quantize import quantize_onnx_model
from export.train_loop_parity import (
    DEFAULT_TOLERANCE,
    MetricCheck,
    TrainLoopParityReport,
    build_onnx_inputs,
    collect_stage_metrics,
    compare_metrics,
    find_metric_mismatches,
    format_report,
    load_parity_config,
    main,
    probability_differences,
    rebuild_validation_batches,
    run_onnx_logits,
    run_torch_logits,
    run_train_loop_parity,
)
from export.type_switch_task import (
    OverfitSettings,
    build_tiny_decision_model,
    build_type_switch_samples,
    build_type_switch_tokenizer,
    overfit_type_switch,
)
from models.decision_head import JevDecisionModel
from training.sft.config import SFTConfig
from training.sft.sft_data import SFTDataset, sft_collate_fn
from training.sft.trainer import SFTTrainer

CPU = torch.device("cpu")

# ---------------------------------------------------------------------------
# バッチの組み立て
# ---------------------------------------------------------------------------


def make_input_batch(
    seq_len: int = 5,
    op_mask_rows: list[list[bool]] | None = None,
    question_types: list[str] | None = None,
) -> dict[str, Any]:
    """`build_onnx_inputs` に渡す、3 行のバッチを作る。

    行ごとの有効なトークン数は seq_len、seq_len - 1、seq_len - 2 で、末尾は ID 3 の無効な位置である。
    `op_indices` の無効な枠には、-1 ではない値 (0 と 7) を入れる。
    """
    rows = 3
    input_ids = torch.full((rows, seq_len), 3, dtype=torch.long)
    attention_mask = torch.zeros((rows, seq_len), dtype=torch.long)
    for row in range(rows):
        valid = max(seq_len - row, 1)
        input_ids[row, :valid] = torch.arange(10 * (row + 1), 10 * (row + 1) + valid)
        attention_mask[row, :valid] = 1
    masks = op_mask_rows or [
        [True, True, True],
        [True, True, False],
        [True, False, False],
    ]
    op_mask = torch.tensor(masks, dtype=torch.bool)
    op_indices = torch.tensor([[0, 2, 4], [1, 3, 0], [2, 7, 0]], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "op_indices": op_indices,
        "op_mask": op_mask,
        "question_types": question_types or ["noul", "choice", "score"],
    }


def make_probability_batch(
    rows: list[list[float]],
    labels: list[int],
    question_types: list[str],
    width: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """確率の行から、ロジットとバッチを作る。無効な位置のロジットには大きな値を入れる。"""
    columns = width if width is not None else max(len(row) for row in rows)
    logits = np.full((len(rows), columns), 7.0, dtype=np.float32)
    op_mask = torch.zeros((len(rows), columns), dtype=torch.bool)
    for index, row in enumerate(rows):
        logits[index, : len(row)] = np.log(np.asarray(row, dtype=np.float32))
        op_mask[index, : len(row)] = True
    batch = {
        "labels": torch.tensor(labels, dtype=torch.long),
        "op_mask": op_mask,
        "question_types": question_types,
        "is_negatives": torch.zeros(len(rows), dtype=torch.bool),
    }
    return logits, batch


CHOICE_ROWS = [[0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.9, 0.1]]
"""Choice の確率。ラベルが [0, 1, 0, 1] なら、正解は 1 件目と 3 件目 (正解率 0.5、平均確信度 0.75)。"""

CHOICE_LABELS = [0, 1, 0, 1]
NOUL_ROWS = [[0.9, 0.1], [0.3, 0.7]]
"""Noul の確率。先頭が真で、ラベルが [0, 1] なら両方が正解 (真の確率の平均 0.6、真の割合 0.5)。"""

NOUL_LABELS = [0, 1]


# ---------------------------------------------------------------------------
# build_onnx_inputs
# ---------------------------------------------------------------------------


def test_build_onnx_inputs_pads_sequence_to_multiple_of_four() -> None:
    """系列長 5 が 8 に切り上がり、足した位置が ID 3、attention mask 0 になることを確かめる。"""
    feed = build_onnx_inputs(make_input_batch(seq_len=5))
    assert feed["input_ids"].shape == (3, 8)
    assert feed["attention_mask"].shape == (3, 8)
    assert (feed["input_ids"][:, 5:] == 3).all()
    assert (feed["attention_mask"][:, 5:] == 0).all()
    assert feed["input_ids"][0, :5].tolist() == [10, 11, 12, 13, 14]
    assert feed["attention_mask"][1, :5].tolist() == [1, 1, 1, 1, 0]


@pytest.mark.parametrize(
    ("seq_len", "expected"),
    [(1, 4), (3, 4), (4, 4), (5, 8), (8, 8), (9, 12)],
    ids=["1", "3", "4", "5", "8", "9"],
)
def test_build_onnx_inputs_sequence_length_boundaries(
    seq_len: int, expected: int
) -> None:
    """系列長が 4 の倍数ちょうどなら変わらず、それ以外は次の倍数に切り上がることを確かめる。"""
    feed = build_onnx_inputs(make_input_batch(seq_len=seq_len))
    assert feed["input_ids"].shape[1] == expected
    assert feed["attention_mask"].shape[1] == expected


def test_build_onnx_inputs_sets_invalid_option_slots_to_minus_one() -> None:
    """`op_mask` が偽の枠が、記録されていた値によらず -1 になることを確かめる。"""
    feed = build_onnx_inputs(make_input_batch())
    assert feed["op_indices"].tolist() == [[0, 2, 4], [1, 3, -1], [2, -1, -1]]


def test_build_onnx_inputs_question_type_ids_follow_row_types() -> None:
    """型の番号が、行の位置ではなく行ごとの質問種別で決まることを確かめる。"""
    feed = build_onnx_inputs(
        make_input_batch(question_types=["noul", "choice", "score"])
    )
    assert feed["question_type"].tolist() == [2, 0, 1]
    other = build_onnx_inputs(
        make_input_batch(question_types=["score", "score", "noul"])
    )
    assert other["question_type"].tolist() == [1, 1, 2]


def test_build_onnx_inputs_returns_int64_arrays() -> None:
    """全ての入力が int64 の配列であることを確かめる。"""
    feed = build_onnx_inputs(make_input_batch())
    assert set(feed) == {"input_ids", "attention_mask", "op_indices", "question_type"}
    for name, array in feed.items():
        assert isinstance(array, np.ndarray), name
        assert array.dtype == np.int64, name


def test_build_onnx_inputs_does_not_modify_batch() -> None:
    """入力のバッチのテンソルが変更されないことを確かめる。"""
    batch = make_input_batch()
    original = {
        key: value.clone()
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    build_onnx_inputs(batch)
    for key, value in original.items():
        assert torch.equal(batch[key], value), key


@pytest.mark.parametrize(
    "question_types",
    [["noul", "choice", ""], ["noul", "choice", "unknown"], ["noul", "choice"]],
    ids=["empty-type", "unknown-type", "count-mismatch"],
)
def test_build_onnx_inputs_rejects_invalid_question_types(
    question_types: list[str],
) -> None:
    """未知の質問種別と、行数と合わない件数を ValueError にすることを確かめる。"""
    with pytest.raises(ValueError):
        build_onnx_inputs(make_input_batch(question_types=question_types))


def test_build_onnx_inputs_rejects_missing_key() -> None:
    """必要なキーが無いバッチを ValueError にすることを確かめる。"""
    batch = make_input_batch()
    del batch["op_mask"]
    with pytest.raises(ValueError, match="op_mask"):
        build_onnx_inputs(batch)


def test_build_onnx_inputs_rejects_mismatched_shapes() -> None:
    """`op_mask` と `op_indices` の形、`attention_mask` と `input_ids` の形の不一致を ValueError にすることを確かめる。"""
    batch = make_input_batch()
    batch["op_mask"] = batch["op_mask"][:, :1]
    with pytest.raises(ValueError, match="op_mask"):
        build_onnx_inputs(batch)
    batch = make_input_batch()
    batch["attention_mask"] = batch["attention_mask"][:, :4]
    with pytest.raises(ValueError):
        build_onnx_inputs(batch)


def test_build_onnx_inputs_rejects_row_count_mismatch() -> None:
    """`op_indices` と `op_mask` の行数が、`input_ids` の行数と違う場合を ValueError にすることを確かめる。"""
    batch = make_input_batch()
    batch["op_indices"] = batch["op_indices"][:2]
    batch["op_mask"] = batch["op_mask"][:2]
    with pytest.raises(ValueError, match="行数"):
        build_onnx_inputs(batch)


# ---------------------------------------------------------------------------
# collect_stage_metrics
# ---------------------------------------------------------------------------


def test_collect_stage_metrics_choice_matches_hand_calculation() -> None:
    """Choice の正解率、件数、ECE が手計算の値 (0.5、4、0.25) になることを確かめる。

    件数が 40 未満のため、ECE は 1 区間で、平均確信度 0.75 と正解率 0.5 の差になる。
    """
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    metrics = collect_stage_metrics([logits], [batch])
    assert metrics["choice_accuracy"] == pytest.approx(0.5)
    assert metrics["choice_total"] == 4
    assert metrics["choice_ece"] == pytest.approx(0.25, abs=1e-6)
    assert "noul_ece" not in metrics
    assert "score_ece" not in metrics


def test_collect_stage_metrics_excludes_loss() -> None:
    """損失は ONNX の経路では求まらないため、指標に含めないことを確かめる。"""
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    assert "loss" not in collect_stage_metrics([logits], [batch])


def test_collect_stage_metrics_noul_matches_hand_calculation() -> None:
    """Noul の正解率、ECE、AUC が手計算の値 (1.0、0.1、1.0) になることを確かめる。"""
    logits, batch = make_probability_batch(NOUL_ROWS, NOUL_LABELS, ["noul"] * 2)
    metrics = collect_stage_metrics([logits], [batch])
    assert metrics["noul_accuracy"] == pytest.approx(1.0)
    assert metrics["noul_total"] == 2
    assert metrics["noul_ece"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["noul_auc"] == pytest.approx(1.0)


def test_collect_stage_metrics_score_matches_hand_calculation() -> None:
    """Score の期待値の絶対誤差を K - 1 で割った値が 0.05 になり、QWK は定義できず含まれないことを確かめる。

    確率 [0.2, 0.5, 0.3] の期待値は 1.1 で、正解の段階 1 との差 0.1 を 2 で割る。1 行のため QWK は定義できない。
    """
    logits, batch = make_probability_batch([[0.2, 0.5, 0.3]], [1], ["score"])
    metrics = collect_stage_metrics([logits], [batch])
    assert metrics["score_total"] == 1
    assert metrics["score_accuracy"] == pytest.approx(1.0)
    assert metrics["score_mae_normalized"] == pytest.approx(0.05, abs=1e-6)
    assert "score_qwk" not in metrics


def test_collect_stage_metrics_ignores_masked_option_logits() -> None:
    """無効候補のロジットを変えても、指標が変わらないことを確かめる。"""
    logits, batch = make_probability_batch(
        CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4, width=4
    )
    baseline = collect_stage_metrics([logits], [batch])
    changed = logits.copy()
    changed[:, 2:] = -50.0
    assert collect_stage_metrics([changed], [batch]) == baseline


def test_collect_stage_metrics_is_invariant_to_batch_split() -> None:
    """同じ行を 1 バッチにしても、型ごとに別のバッチにしても、指標が同じになることを確かめる。"""
    choice_logits, choice_batch = make_probability_batch(
        CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4
    )
    noul_logits, noul_batch = make_probability_batch(
        NOUL_ROWS, NOUL_LABELS, ["noul"] * 2
    )
    split = collect_stage_metrics(
        [choice_logits, noul_logits], [choice_batch, noul_batch]
    )
    joined_logits, joined_batch = make_probability_batch(
        CHOICE_ROWS + NOUL_ROWS,
        CHOICE_LABELS + NOUL_LABELS,
        ["choice"] * 4 + ["noul"] * 2,
    )
    joined = collect_stage_metrics([joined_logits], [joined_batch])
    assert split.keys() == joined.keys()
    for key, value in split.items():
        assert joined[key] == pytest.approx(value, abs=1e-6), key
    assert split["accuracy"] == pytest.approx(4 / 6, abs=1e-4)


def test_collect_stage_metrics_rejects_empty_input() -> None:
    """バッチが空の場合を ValueError にすることを確かめる。"""
    with pytest.raises(ValueError):
        collect_stage_metrics([], [])


def test_collect_stage_metrics_rejects_count_mismatch() -> None:
    """ロジットとバッチの数が違う場合を ValueError にすることを確かめる。"""
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    with pytest.raises(ValueError):
        collect_stage_metrics([logits, logits], [batch])


def test_collect_stage_metrics_rejects_logits_shape_mismatch() -> None:
    """ロジットの形が `op_mask` と合わない場合を ValueError にすることを確かめる。"""
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    with pytest.raises(ValueError):
        collect_stage_metrics([logits[:, :1]], [batch])


# ---------------------------------------------------------------------------
# compare_metrics
# ---------------------------------------------------------------------------


def test_compare_metrics_returns_differences_for_common_keys() -> None:
    """共通の指標について `other - reference` を返し、片方にしか無い指標を含めないことを確かめる。"""
    result = compare_metrics(
        {"a": 1.0, "b": 2.0, "c": 5.0}, {"a": 1.5, "b": 1.0, "d": 9.0}
    )
    assert result == {"a": 0.5, "b": -1.0}


def test_compare_metrics_of_empty_metrics_is_empty() -> None:
    """どちらかが空なら、差が空になることを確かめる。"""
    assert compare_metrics({}, {"a": 1.0}) == {}
    assert compare_metrics({"a": 1.0}, {}) == {}


# ---------------------------------------------------------------------------
# find_metric_mismatches
# ---------------------------------------------------------------------------


def test_find_metric_mismatches_passes_for_equal_metrics() -> None:
    """同じ指標が一致し、比較した指標の名前が昇順で返ることを確かめる。"""
    check = find_metric_mismatches({"b": 0.5, "a": 1.0}, {"a": 1.0, "b": 0.5})
    assert check.passed
    assert check.compared_keys == ("a", "b")
    assert check.mismatches == ()


def test_find_metric_mismatches_reports_difference_over_tolerance() -> None:
    """許容誤差を超えた指標が不一致として、名前つきで返ることを確かめる。"""
    check = find_metric_mismatches(
        {"choice_accuracy": 1.0, "score_mae": 1.0},
        {"choice_accuracy": 1.3125, "score_mae": 1.0},
        tolerance=0.25,
    )
    assert not check.passed
    assert len(check.mismatches) == 1
    assert "choice_accuracy" in check.mismatches[0]


def test_find_metric_mismatches_accepts_difference_equal_to_tolerance() -> None:
    """差が許容誤差ちょうどの場合は一致とすることを確かめる (2 進数で正確に表せる値)。"""
    assert find_metric_mismatches({"a": 1.0}, {"a": 1.25}, tolerance=0.25).passed
    assert find_metric_mismatches({"a": 1.25}, {"a": 1.0}, tolerance=0.25).passed


def test_find_metric_mismatches_default_tolerance_covers_four_digit_rounding() -> None:
    """既定の許容誤差が、小数点以下 4 桁の丸め (5e-5) を許し、1e-3 の差は許さないことを確かめる。"""
    assert DEFAULT_TOLERANCE > 5.0e-5
    assert find_metric_mismatches({"a": 0.4675}, {"a": 0.46754}).passed
    assert not find_metric_mismatches({"a": 0.4675}, {"a": 0.4685}).passed


def test_find_metric_mismatches_ignores_position_bias_metrics() -> None:
    """位置バイアスの指標は、値が違っても比較しないことを確かめる。"""
    check = find_metric_mismatches(
        {"accuracy": 0.5, "position_bias_max_delta": 0.2},
        {"accuracy": 0.5, "position_bias_max_delta": 0.9},
    )
    assert check.passed
    assert check.compared_keys == ("accuracy",)


def test_find_metric_mismatches_compares_only_common_numeric_keys() -> None:
    """片方にしか無い指標と、数値でない値 (真偽値、文字列) は比較しないことを確かめる。"""
    check = find_metric_mismatches(
        {"a": 1.0, "only_expected": 1.0, "flag": True, "name": "x"},
        {"a": 1.0, "only_actual": 2.0, "flag": False, "name": "y"},
    )
    assert check.passed
    assert check.compared_keys == ("a",)


def test_find_metric_mismatches_fails_without_common_metrics() -> None:
    """比べられる指標が 1 つも無い場合は、一致と見なさないことを確かめる。"""
    for expected, actual in [
        ({}, {}),
        ({"a": 1.0}, {"b": 1.0}),
        ({"flag": True}, {"flag": True}),
    ]:
        check = find_metric_mismatches(expected, actual)
        assert not check.passed
        assert check.compared_keys == ()
        assert len(check.mismatches) == 1


def test_find_metric_mismatches_treats_nan_pairs() -> None:
    """両方が NaN なら一致、片方だけが NaN なら不一致とすることを確かめる。"""
    nan = float("nan")
    assert find_metric_mismatches({"a": nan, "b": 1.0}, {"a": nan, "b": 1.0}).passed
    assert not find_metric_mismatches({"a": nan}, {"a": 1.0}).passed
    assert not find_metric_mismatches({"a": 1.0}, {"a": nan}).passed


def test_find_metric_mismatches_accepts_int_and_float_of_same_value() -> None:
    """件数の整数と浮動小数点が、同じ値なら一致することを確かめる。"""
    assert find_metric_mismatches({"choice_total": 400}, {"choice_total": 400.0}).passed


def test_find_metric_mismatches_rejects_negative_tolerance() -> None:
    """負の許容誤差を ValueError にすることを確かめる。"""
    with pytest.raises(ValueError):
        find_metric_mismatches({"a": 1.0}, {"a": 1.0}, tolerance=-1.0)


def test_metric_check_passed_reflects_mismatches() -> None:
    """`passed` が、不一致の有無で決まることを確かめる。"""
    assert MetricCheck(("a",), ()).passed
    assert not MetricCheck(("a",), ("a が違う",)).passed


# ---------------------------------------------------------------------------
# probability_differences
# ---------------------------------------------------------------------------


def test_probability_differences_matches_hand_calculation() -> None:
    """行ごとの最大差の平均と全体の最大が、手計算の値 (0.05、0.1) になることを確かめる。"""
    reference, batch = make_probability_batch(
        [[0.6, 0.4], [0.7, 0.3]], [0, 0], ["choice", "choice"]
    )
    other, _ = make_probability_batch(
        [[0.5, 0.5], [0.7, 0.3]], [0, 0], ["choice", "choice"]
    )
    result = probability_differences([reference], [other], [batch])
    assert result["max"] == pytest.approx(0.1, abs=1e-6)
    assert result["mean_row_max"] == pytest.approx(0.05, abs=1e-6)


def test_probability_differences_is_zero_for_identical_logits() -> None:
    """同じロジットの差が 0 になることを確かめる。"""
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    result = probability_differences([logits], [logits.copy()], [batch])
    assert result == {"mean_row_max": 0.0, "max": 0.0}


def test_probability_differences_ignores_masked_options() -> None:
    """無効候補のロジットの違いが、差に影響しないことを確かめる。"""
    logits, batch = make_probability_batch(
        CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4, width=4
    )
    changed = logits.copy()
    changed[:, 2:] = -30.0
    assert probability_differences([logits], [changed], [batch])["max"] == 0.0


def test_probability_differences_accumulates_over_batches() -> None:
    """全体の最大が、複数のバッチをまたいで求まることを確かめる。"""
    first, batch_first = make_probability_batch([[0.6, 0.4]], [0], ["choice"])
    second, batch_second = make_probability_batch([[0.7, 0.3]], [0], ["choice"])
    other_first, _ = make_probability_batch([[0.6, 0.4]], [0], ["choice"])
    other_second, _ = make_probability_batch([[0.4, 0.6]], [0], ["choice"])
    result = probability_differences(
        [first, second], [other_first, other_second], [batch_first, batch_second]
    )
    assert result["max"] == pytest.approx(0.3, abs=1e-6)
    assert result["mean_row_max"] == pytest.approx(0.15, abs=1e-6)


def test_probability_differences_uses_largest_option_difference_per_row() -> None:
    """行の差が、候補ごとの差の最大 (平均ではない) になることを確かめる。

    確率 [0.6, 0.3, 0.1] と [0.4, 0.3, 0.3] の候補ごとの差は 0.2、0、0.2 で、最大は 0.2 (平均は約 0.133)。
    """
    reference, batch = make_probability_batch([[0.6, 0.3, 0.1]], [0], ["choice"])
    other, _ = make_probability_batch([[0.4, 0.3, 0.3]], [0], ["choice"])
    result = probability_differences([reference], [other], [batch])
    assert result["max"] == pytest.approx(0.2, abs=1e-6)
    assert result["mean_row_max"] == pytest.approx(0.2, abs=1e-6)


def test_probability_differences_skips_rows_without_valid_options() -> None:
    """有効候補が無い行を除いて求め、警告を出さないことを確かめる。全行が無効なら ValueError にする。"""
    reference, batch = make_probability_batch(
        [[0.6, 0.4], [0.7, 0.3]], [0, 0], ["choice", "choice"]
    )
    other, _ = make_probability_batch(
        [[0.5, 0.5], [0.7, 0.3]], [0, 0], ["choice", "choice"]
    )
    batch["op_mask"][1] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = probability_differences([reference], [other], [batch])
    assert result["max"] == pytest.approx(0.1, abs=1e-6)
    assert result["mean_row_max"] == pytest.approx(0.1, abs=1e-6)
    batch["op_mask"][:] = False
    with pytest.raises(ValueError, match="有効候補"):
        probability_differences([reference], [other], [batch])


def test_probability_differences_rejects_invalid_input() -> None:
    """空の入力、組の数の不一致、形の不一致を ValueError にすることを確かめる。"""
    logits, batch = make_probability_batch(CHOICE_ROWS, CHOICE_LABELS, ["choice"] * 4)
    with pytest.raises(ValueError):
        probability_differences([], [], [])
    with pytest.raises(ValueError):
        probability_differences([logits], [logits, logits], [batch])
    with pytest.raises(ValueError):
        probability_differences([logits], [logits[:, :1]], [batch])


# ---------------------------------------------------------------------------
# 小さなモデルを使う段階の実行
# ---------------------------------------------------------------------------


def _randomize_head(model: JevDecisionModel, seed: int) -> JevDecisionModel:
    """ヘッドの重みを乱数にする。FiLM が 0 のままだと、型が出力に効かない。"""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.decision_head.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return model.eval()


PARTIAL_TRAINING_STEPS = 100
"""小さなモデルの学習ステップ数。収束する (約 350) 手前で止め、正解と誤りの両方を残す。"""


class TinySetup:
    """小さなモデル、トークナイザー、検証のバッチ、FP32 の ONNX の組。"""

    def __init__(self, directory: Path) -> None:
        samples = build_type_switch_samples()[:24]
        self.tokenizer: PreTrainedTokenizerFast = build_type_switch_tokenizer(samples)
        self.op_token_id: int = cast(int, self.tokenizer.convert_tokens_to_ids("[OP]"))
        vocab_size = len(self.tokenizer)
        # ランダム初期化のままでは、2 つの候補のロジットがほぼ同じ値になり、確率が 0.5 に張り付く。
        # 短く学習して、候補の間で確率に差が出るモデルにする。
        self.model = build_tiny_decision_model(vocab_size, seed=1)
        overfit_type_switch(
            self.model,
            self.tokenizer,
            samples,
            OverfitSettings(max_steps=PARTIAL_TRAINING_STEPS, check_interval=10**6),
        )
        self.other_model = _randomize_head(
            build_tiny_decision_model(vocab_size, seed=2), 22
        )
        dataset = SFTDataset(
            samples=samples,
            tokenizer=self.tokenizer,
            op_token_id=self.op_token_id,
            max_length=MAX_SEQUENCE_LENGTH,
            is_train=False,
            base_seed=42,
        )
        loader: DataLoader[dict[str, Any]] = DataLoader(
            dataset,
            batch_size=8,
            shuffle=False,
            collate_fn=lambda items: sft_collate_fn(items, pad_token_id=3),
        )
        self.batches: list[dict[str, Any]] = list(loader)
        self.fp32_path = directory / "fp32" / "model.onnx"
        self.other_path = directory / "other" / "model.onnx"
        for model, path in (
            (self.model, self.fp32_path),
            (self.other_model, self.other_path),
        ):
            path.parent.mkdir(parents=True)
            export_onnx_model(model=model, output_path=path)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> TinySetup:
    """小さなモデルの一式を、モジュールで 1 回だけ作る。"""
    return TinySetup(tmp_path_factory.mktemp("train_loop_parity"))


def make_trainer(tiny_setup: TinySetup, tmp_path: Path) -> SFTTrainer:
    """小さなモデルの `SFTTrainer` を作る。位置バイアスの評価は無効にする。"""
    config = SFTConfig(
        output_dir=str(tmp_path / "trainer"), evaluate_position_bias=False
    )
    return SFTTrainer(
        config=config,
        model=tiny_setup.model,
        tokenizer=tiny_setup.tokenizer,
        op_token_id=tiny_setup.op_token_id,
    )


def recorded_metrics(trainer: SFTTrainer, tiny_setup: TinySetup) -> dict[str, Any]:
    """学習ループの検証値を、`metrics.json` と同じく JSON を通して取り出す。"""
    tiny_setup.model.to(CPU)
    metrics = trainer.evaluate(
        tiny_setup.model, cast("DataLoader[dict[str, Any]]", tiny_setup.batches)
    )
    return json.loads(json.dumps(metrics))


class CountingContext(AbstractContextManager[None]):
    """入った回数を数える文脈。"""

    def __init__(self) -> None:
        self.entered = 0

    def __enter__(self) -> None:
        self.entered += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


def test_run_torch_logits_matches_direct_forward(tiny: TinySetup) -> None:
    """バッチごとのロジットが、モデルを直接呼んだ値と一致し、評価モードで float32 になることを確かめる。"""
    tiny.model.train()
    logits = run_torch_logits(tiny.model, tiny.batches, CPU, lambda: CountingContext())
    assert not tiny.model.training
    assert len(logits) == len(tiny.batches)
    for batch, result in zip(tiny.batches, logits, strict=True):
        assert result.dtype == np.float32
        with torch.no_grad():
            expected = tiny.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                op_indices=batch["op_indices"],
                op_mask=batch["op_mask"],
                question_type=batch["question_types"],
            )
        np.testing.assert_allclose(result, expected.numpy(), rtol=0, atol=1e-6)


def test_run_torch_logits_enters_autocast_context(tiny: TinySetup) -> None:
    """順伝播が、渡した混合精度の文脈の中で行われることを確かめる。"""
    context = CountingContext()
    run_torch_logits(tiny.model, tiny.batches, CPU, lambda: context)
    assert context.entered >= 1


def test_run_onnx_logits_matches_torch_on_valid_options(tiny: TinySetup) -> None:
    """ONNX のロジットが、PyTorch の値と有効候補で一致し、候補の幅が変わらないことを確かめる。"""
    torch_logits = run_torch_logits(
        tiny.model, tiny.batches, CPU, lambda: CountingContext()
    )
    onnx_logits = run_onnx_logits(tiny.fp32_path, tiny.batches)
    assert len(onnx_logits) == len(tiny.batches)
    for batch, expected, actual in zip(
        tiny.batches, torch_logits, onnx_logits, strict=True
    ):
        assert actual.shape == expected.shape
        valid = batch["op_mask"].numpy()
        np.testing.assert_allclose(actual[valid], expected[valid], rtol=0, atol=1e-4)


def test_run_onnx_logits_feeds_runtime_shaped_inputs(
    tiny: TinySetup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ONNX へ、4 の倍数の系列長と、無効な枠が -1 の `op_indices` を渡すことを確かめる。"""
    feeds: list[dict[str, np.ndarray]] = []

    def fake_runner(path: Path | str) -> Any:
        def run(feed: Any) -> np.ndarray:
            feeds.append(dict(feed))
            return np.zeros((feed["op_indices"].shape[0], feed["op_indices"].shape[1]))

        return run

    monkeypatch.setattr(train_loop_parity, "onnx_logits_runner", fake_runner)
    run_onnx_logits(tiny.fp32_path, tiny.batches)
    assert len(feeds) == len(tiny.batches)
    for batch, feed in zip(tiny.batches, feeds, strict=True):
        assert feed["input_ids"].shape[1] % 4 == 0
        assert feed["input_ids"].shape[1] >= batch["input_ids"].shape[1]
        invalid = ~batch["op_mask"].numpy()
        assert (feed["op_indices"][invalid] == -1).all()


def test_run_onnx_logits_rejects_missing_file(tiny: TinySetup, tmp_path: Path) -> None:
    """ONNX のファイルが無い場合を FileNotFoundError にすることを確かめる。"""
    with pytest.raises(FileNotFoundError):
        run_onnx_logits(tmp_path / "missing.onnx", tiny.batches)


def test_run_train_loop_parity_reproduces_loop_and_matches_fp32(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """学習ループの値を再現でき、書き出した FP32 の ONNX が同じ指標と確率になることを確かめる。"""
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    report = run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tiny.fp32_path},
        device=CPU,
    )
    assert report.recorded_check.passed, report.recorded_check.mismatches
    assert report.collection_check.passed, report.collection_check.mismatches
    assert report.reproduced
    assert set(report.stages) == {"torch", "fp32"}
    assert set(report.differences) == {"fp32_vs_torch"}
    assert report.probability_differences["fp32_vs_torch"]["max"] < 1e-4
    differences = report.differences["fp32_vs_torch"]
    assert differences["choice_total"] == 0
    assert differences["choice_accuracy"] == 0
    assert differences["noul_accuracy"] == 0
    assert "choice_ece" in differences
    assert report.stages["torch"]["choice_total"] == 8


def test_run_train_loop_parity_detects_a_different_exported_model(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """重みの違う ONNX を、確率の差として検出し、3 段階目の基準との差も求めることを確かめる。"""
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    report = run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tiny.fp32_path, "other": tiny.other_path},
        device=CPU,
    )
    assert report.reproduced
    assert set(report.differences) == {
        "fp32_vs_torch",
        "other_vs_torch",
        "other_vs_fp32",
    }
    assert report.probability_differences["fp32_vs_torch"]["max"] < 1e-4
    assert report.probability_differences["other_vs_torch"]["max"] > 1e-3
    assert report.probability_differences["other_vs_fp32"]["max"] > 1e-3


def test_run_train_loop_parity_compares_real_int8_model(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """動的量子化した INT8 の ONNX を、FP32 と PyTorch の両方との差として比べられることを確かめる。

    差の大きさは、量子化の誤差であり、ここでは検査しない (有限で、確率の範囲内であることだけを見る)。
    """
    int8_path = tmp_path / "int8" / "model.onnx"
    int8_path.parent.mkdir()
    quantize_onnx_model(tiny.fp32_path, int8_path)
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    report = run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tiny.fp32_path, "int8": int8_path},
        device=CPU,
    )
    assert report.reproduced
    assert set(report.stages) == {"torch", "fp32", "int8"}
    assert set(report.differences) == {"fp32_vs_torch", "int8_vs_torch", "int8_vs_fp32"}
    assert report.probability_differences["fp32_vs_torch"]["max"] < 1e-4
    int8_gap = report.probability_differences["int8_vs_torch"]["max"]
    assert 0.0 < int8_gap <= 1.0
    assert report.stages["int8"]["choice_total"] == 8


def test_run_train_loop_parity_skips_onnx_when_recorded_values_differ(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """記録と再評価が合わない場合に、不一致の指標を示し、ONNX の段階を実行しないことを確かめる。

    存在しない ONNX のパスを渡しても例外にならないことで、実行していないことを確かめる。
    """
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    recorded["choice_accuracy"] = recorded["choice_accuracy"] + 0.25
    report = run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tmp_path / "missing" / "model.onnx"},
        device=CPU,
    )
    assert not report.recorded_check.passed
    assert any("choice_accuracy" in line for line in report.recorded_check.mismatches)
    assert not report.reproduced
    assert set(report.stages) == {"torch"}
    assert report.differences == {}
    assert report.probability_differences == {}


def test_run_train_loop_parity_skips_onnx_when_collection_differs(
    tiny: TinySetup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """共通の集計が、再評価の値と合わない場合に、再現できなかったと判定することを確かめる。"""
    real_collect = train_loop_parity.collect_stage_metrics

    def shifted(logits: Any, batches: Any) -> dict[str, float]:
        metrics = real_collect(logits, batches)
        metrics["noul_accuracy"] = metrics["noul_accuracy"] + 0.25
        return metrics

    monkeypatch.setattr(train_loop_parity, "collect_stage_metrics", shifted)
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    report = run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tmp_path / "missing" / "model.onnx"},
        device=CPU,
    )
    assert report.recorded_check.passed
    assert not report.collection_check.passed
    assert any("noul_accuracy" in line for line in report.collection_check.mismatches)
    assert not report.reproduced
    assert set(report.stages) == {"torch"}


def test_run_train_loop_parity_applies_tolerance_to_recorded_metrics(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """記録との比較に、渡した許容誤差が使われることを確かめる (0.01 の差は、既定では不一致、0.05 なら一致)。"""
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    recorded["choice_accuracy"] = recorded["choice_accuracy"] + 0.01
    paths = {"fp32": tiny.fp32_path}
    strict = run_train_loop_parity(
        trainer, tiny.model, tiny.batches, recorded, paths, device=CPU
    )
    loose = run_train_loop_parity(
        trainer, tiny.model, tiny.batches, recorded, paths, device=CPU, tolerance=0.05
    )
    assert not strict.reproduced
    assert loose.reproduced
    assert "fp32" in loose.stages


def test_run_train_loop_parity_applies_tolerance_to_collection(
    tiny: TinySetup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """再評価と共通の集計の比較にも、渡した許容誤差が使われることを確かめる。"""
    real_collect = train_loop_parity.collect_stage_metrics

    def shifted(logits: Any, batches: Any) -> dict[str, float]:
        metrics = real_collect(logits, batches)
        metrics["noul_accuracy"] += 0.01
        return metrics

    monkeypatch.setattr(train_loop_parity, "collect_stage_metrics", shifted)
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    paths = {"fp32": tiny.fp32_path}
    strict = run_train_loop_parity(
        trainer, tiny.model, tiny.batches, recorded, paths, device=CPU
    )
    loose = run_train_loop_parity(
        trainer, tiny.model, tiny.batches, recorded, paths, device=CPU, tolerance=0.05
    )
    assert not strict.collection_check.passed
    assert loose.reproduced


def test_run_train_loop_parity_evaluates_inside_autocast(
    tiny: TinySetup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """再評価 (`evaluate`) と PyTorch の段階の両方が、混合精度の文脈の中で実行されることを確かめる。

    文脈に入る回数は、再評価で 1 回、PyTorch の段階でバッチごとに 1 回である。
    """
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    context = CountingContext()
    monkeypatch.setattr(trainer.accelerator, "autocast", lambda: context, raising=False)
    run_train_loop_parity(
        trainer,
        tiny.model,
        tiny.batches,
        recorded,
        {"fp32": tiny.fp32_path},
        device=CPU,
    )
    assert context.entered == 1 + len(tiny.batches)


def test_run_train_loop_parity_rejects_missing_onnx_after_reproduction(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """再現できた後の ONNX のパスが無い場合を FileNotFoundError にすることを確かめる。"""
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    with pytest.raises(FileNotFoundError):
        run_train_loop_parity(
            trainer,
            tiny.model,
            tiny.batches,
            recorded,
            {"fp32": tmp_path / "missing" / "model.onnx"},
            device=CPU,
        )


def test_run_train_loop_parity_rejects_invalid_arguments(
    tiny: TinySetup, tmp_path: Path
) -> None:
    """空のバッチと、`torch` と重なる段階の名前を ValueError にすることを確かめる。"""
    trainer = make_trainer(tiny, tmp_path)
    recorded = recorded_metrics(trainer, tiny)
    with pytest.raises(ValueError, match="検証のバッチが空"):
        run_train_loop_parity(
            trainer, tiny.model, [], recorded, {"fp32": tiny.fp32_path}, device=CPU
        )
    with pytest.raises(ValueError, match="torch"):
        run_train_loop_parity(
            trainer,
            tiny.model,
            tiny.batches,
            recorded,
            {"torch": tiny.fp32_path},
            device=CPU,
        )


# ---------------------------------------------------------------------------
# 結果の書き出しと表示
# ---------------------------------------------------------------------------


def make_report(reproduced: bool) -> TrainLoopParityReport:
    """表示と書き出しのテスト用の、手組みの結果を作る。"""
    recorded_check = MetricCheck(
        ("accuracy",), () if reproduced else ("accuracy: 学習時 0.5、再評価 0.9",)
    )
    collection_check = MetricCheck(("accuracy",), ())
    stages = {
        "torch": {"choice_accuracy": 0.5, "choice_ece": 0.25, "total_samples": 800.0}
    }
    differences: dict[str, dict[str, float]] = {}
    probabilities: dict[str, dict[str, float]] = {}
    if reproduced:
        stages["fp32"] = {
            "choice_accuracy": 0.5,
            "choice_ece": 0.2501,
            "total_samples": 800.0,
        }
        differences["fp32_vs_torch"] = {
            "choice_accuracy": 0.0,
            "choice_ece": 0.0001,
            "total_samples": 0.0,
        }
        probabilities["fp32_vs_torch"] = {"mean_row_max": 1e-7, "max": 2e-7}
    return TrainLoopParityReport(
        recorded_check=recorded_check,
        collection_check=collection_check,
        reloaded={"accuracy": 0.5},
        stages=stages,
        differences=differences,
        probability_differences=probabilities,
    )


def test_report_to_dict_is_json_serializable() -> None:
    """結果が JSON に書き出せ、再現の可否と段階の指標を含むことを確かめる。"""
    data = json.loads(json.dumps(make_report(True).to_dict()))
    assert data["reproduced"] is True
    assert data["stages"]["fp32"]["choice_ece"] == pytest.approx(0.2501)
    assert data["differences"]["fp32_vs_torch"]["choice_ece"] == pytest.approx(0.0001)
    assert data["recorded_check"]["mismatches"] == []
    failed = make_report(False).to_dict()
    assert failed["reproduced"] is False
    assert failed["recorded_check"]["mismatches"]


def test_report_to_dict_replaces_non_finite_values_with_none() -> None:
    """NaN と無限大が None になり、厳密な JSON として書き出せることを確かめる。"""
    base = make_report(True)
    report = TrainLoopParityReport(
        recorded_check=base.recorded_check,
        collection_check=base.collection_check,
        reloaded=base.reloaded,
        stages={"torch": {"score_qwk": float("nan"), "choice_ece": float("inf")}},
        differences={},
        probability_differences={},
    )
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert data["stages"]["torch"] == {"score_qwk": None, "choice_ece": None}


def test_report_reproduced_requires_both_checks() -> None:
    """`reproduced` が、記録との比較と集計の比較の両方に合格した場合だけ真になることを確かめる。"""
    base = make_report(True)
    assert base.reproduced
    only_collection_failed = TrainLoopParityReport(
        recorded_check=base.recorded_check,
        collection_check=MetricCheck(("a",), ("a が違う",)),
        reloaded=base.reloaded,
        stages=base.stages,
        differences=base.differences,
        probability_differences=base.probability_differences,
    )
    assert not only_collection_failed.reproduced
    assert not make_report(False).reproduced


def test_format_report_for_reproduced_run() -> None:
    """再現できた場合に、成功と段階ごとの指標が表に出ることを確かめる。"""
    text = format_report(make_report(True))
    assert "再現: 成功" in text
    assert "torch" in text
    assert "fp32" in text
    assert "choice_ece" in text
    assert "0.5000" in text
    assert "0.2501" in text
    assert "800.0000" not in text
    assert any(
        line.split()[:2] == ["total_samples", "800"] for line in text.splitlines()
    )
    assert "+0.0000" in text
    assert not any(
        "total_samples" in line and "+" in line for line in text.splitlines()
    )


def test_format_report_for_failed_reproduction() -> None:
    """再現できなかった場合に、失敗と不一致の指標、ONNX の段階を実行していないことが出ることを確かめる。"""
    text = format_report(make_report(False))
    assert "再現: 失敗" in text
    assert "accuracy: 学習時 0.5、再評価 0.9" in text
    assert "実行していません" in text


# ---------------------------------------------------------------------------
# 設定と検証データの作り直し
# ---------------------------------------------------------------------------


def test_load_parity_config_overrides_only_what_is_needed(tmp_path: Path) -> None:
    """長さ順のバッチ化と位置バイアスの評価を無効にし、出力先を置き換え、ほかの設定は保つことを確かめる。"""
    original = SFTConfig(
        batch_size=7,
        seed=123,
        max_samples_per_dataset=50,
        max_sequence_length=256,
        negative_ratio=0.2,
        length_grouping=True,
        evaluate_position_bias=True,
        output_dir="somewhere/else",
        mixed_precision="bf16",
    )
    config_path = tmp_path / "config.json"
    original.save_json(config_path)
    config = load_parity_config(config_path, tmp_path / "out")
    assert config.length_grouping is False
    assert config.evaluate_position_bias is False
    assert Path(config.output_dir) == tmp_path / "out" / "trainer"
    assert config.batch_size == 7
    assert config.seed == 123
    assert config.max_samples_per_dataset == 50
    assert config.max_sequence_length == 256
    assert config.negative_ratio == 0.2
    assert config.dataset_names == original.dataset_names
    assert config.mixed_precision == "bf16"


def test_load_parity_config_rejects_missing_file(tmp_path: Path) -> None:
    """存在しない設定のファイルを、JSON 文字列として読まず、エラーにすることを確かめる。"""
    with pytest.raises(FileNotFoundError):
        load_parity_config(tmp_path / "missing.json", tmp_path / "out")


class _ExplodingLoader:
    """反復されたら失敗する、訓練の `DataLoader` の代用。"""

    def __iter__(self) -> Iterator[Any]:
        raise AssertionError("訓練の DataLoader を反復してはいけません。")


class _FakePreparingTrainer:
    """`prepare_data` だけを持つ、トレーナーの代用。"""

    def __init__(self, val_batches: list[dict[str, Any]]) -> None:
        self.val_batches = val_batches
        self.calls = 0

    def prepare_data(self) -> tuple[Any, Any, Any]:
        self.calls += 1
        return _ExplodingLoader(), self.val_batches, object()


def test_rebuild_validation_batches_reads_validation_loader_only() -> None:
    """`prepare_data` を 1 回呼び、検証のバッチだけを順に取り出すことを確かめる。"""
    batches = [{"labels": torch.tensor([0])}, {"labels": torch.tensor([1])}]
    trainer = _FakePreparingTrainer(batches)
    result = rebuild_validation_batches(cast(SFTTrainer, trainer))
    assert trainer.calls == 1
    assert result == batches


# ---------------------------------------------------------------------------
# コマンドライン
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_run(
    tiny: TinySetup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """学習の実行ディレクトリの代用を作り、モデルの読み込みと検証データの作り直しを差し替える。

    Returns:
        tuple[Path, Path, Path]: チェックポイントのディレクトリ、FP32 のディレクトリ、出力先 (未作成)。
    """
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "best_checkpoint"
    checkpoint.mkdir(parents=True)
    SFTConfig(output_dir="unused").save_json(run_dir / "config.json")
    (checkpoint / "model.pt").write_bytes(b"")
    trainer = make_trainer(tiny, tmp_path / "recording")
    (checkpoint / "metrics.json").write_text(
        json.dumps(recorded_metrics(trainer, tiny)), encoding="utf-8"
    )
    monkeypatch.setattr(
        train_loop_parity,
        "load_model_from_checkpoint",
        lambda path, backbone_name_or_path="": (tiny.model, tiny.tokenizer),
    )
    monkeypatch.setattr(
        train_loop_parity, "rebuild_validation_batches", lambda trainer: tiny.batches
    )
    return checkpoint, tiny.fp32_path.parent, tmp_path / "out"


def test_main_reproduces_and_writes_report(
    cli_run: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """再現できた場合に、終了コード 0 を返し、結果の JSON を書き、表を標準出力へ出すことを確かめる。"""
    checkpoint, fp32_dir, output = cli_run
    code = main(
        [
            "--checkpoint",
            str(checkpoint),
            "--fp32-dir",
            str(fp32_dir),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    data = json.loads((output / "train_loop_parity.json").read_text(encoding="utf-8"))
    assert data["reproduced"] is True
    assert set(data["stages"]) == {"torch", "fp32"}
    assert "再現: 成功" in capsys.readouterr().out


def test_main_returns_one_when_recorded_metrics_differ(
    cli_run: tuple[Path, Path, Path],
) -> None:
    """記録の検証値が再現できない場合に、終了コード 1 を返し、結果の JSON を書くことを確かめる。"""
    checkpoint, fp32_dir, output = cli_run
    metrics_path = checkpoint / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["choice_accuracy"] += 0.25
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    code = main(
        [
            "--checkpoint",
            str(checkpoint),
            "--fp32-dir",
            str(fp32_dir),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
        ]
    )
    assert code == 1
    data = json.loads((output / "train_loop_parity.json").read_text(encoding="utf-8"))
    assert data["reproduced"] is False
    assert set(data["stages"]) == {"torch"}


def test_main_passes_tolerance_to_comparison(cli_run: tuple[Path, Path, Path]) -> None:
    """`--tolerance` が記録との比較に使われることを確かめる (0.05 の差は、既定では再現失敗、0.1 なら成功)。"""
    checkpoint, fp32_dir, output = cli_run
    metrics_path = checkpoint / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["choice_accuracy"] += 0.05
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    common = [
        "--checkpoint",
        str(checkpoint),
        "--fp32-dir",
        str(fp32_dir),
        "--device",
        "cpu",
    ]
    assert main([*common, "--output-dir", str(output / "strict")]) == 1
    assert (
        main([*common, "--output-dir", str(output / "loose"), "--tolerance", "0.1"])
        == 0
    )


def _record_backbone_loads(
    monkeypatch: pytest.MonkeyPatch, tiny: TinySetup
) -> list[str]:
    """`load_model_from_checkpoint` に渡されたバックボーン名を記録する。"""
    backbones: list[str] = []

    def load(path: Path, backbone_name_or_path: str = "") -> tuple[Any, Any]:
        backbones.append(backbone_name_or_path)
        return tiny.model, tiny.tokenizer

    monkeypatch.setattr(train_loop_parity, "load_model_from_checkpoint", load)
    return backbones


def test_main_passes_backbone_name_from_explicit_config(
    cli_run: tuple[Path, Path, Path],
    tiny: TinySetup,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--config` で指定した設定のバックボーン名が、モデルの復元に渡されることを確かめる。"""
    checkpoint, fp32_dir, output = cli_run
    backbones = _record_backbone_loads(monkeypatch, tiny)
    config_path = tmp_path / "elsewhere" / "config.json"
    SFTConfig(output_dir="unused", model_name_or_path="example/explicit").save_json(
        config_path
    )
    assert (
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(config_path),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert backbones == ["example/explicit"]


def test_main_prefers_checkpoint_config_over_parent_config(
    cli_run: tuple[Path, Path, Path],
    tiny: TinySetup,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """設定を省略した場合に、チェックポイントの config.json を、親の config.json より優先することを確かめる。"""
    checkpoint, fp32_dir, output = cli_run
    backbones = _record_backbone_loads(monkeypatch, tiny)
    SFTConfig(output_dir="unused", model_name_or_path="example/checkpoint").save_json(
        checkpoint / "config.json"
    )
    assert (
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert backbones == ["example/checkpoint"]


def test_main_refuses_existing_output_directory(
    cli_run: tuple[Path, Path, Path],
) -> None:
    """出力先が既にある場合に、上書きせず終了コード 2 で止まることを確かめる。"""
    checkpoint, fp32_dir, output = cli_run
    output.mkdir()
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
                "--device",
                "cpu",
            ]
        )
    assert raised.value.code == 2


def test_main_requires_at_least_one_exported_model(
    cli_run: tuple[Path, Path, Path],
) -> None:
    """FP32 と INT8 のどちらも指定しない場合に、引数のエラーで終了することを確かめる。"""
    checkpoint, _, output = cli_run
    with pytest.raises(SystemExit) as raised:
        main(["--checkpoint", str(checkpoint), "--output-dir", str(output)])
    assert raised.value.code == 2
    assert not output.exists()


def test_main_exits_with_usage_error_without_recorded_metrics(
    cli_run: tuple[Path, Path, Path],
) -> None:
    """チェックポイントに検証値が無い場合は、終了コード 2 で止まる。"""
    checkpoint, fp32_dir, output = cli_run
    (checkpoint / "metrics.json").unlink()
    with pytest.raises(SystemExit, match="検証値が見つかりません") as raised:
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
            ]
        )
    assert raised.value.code == 2


def test_main_exits_with_usage_error_without_config(
    cli_run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """指定した学習の設定のファイルが無い場合は、終了コード 2 で止まる。"""
    checkpoint, fp32_dir, output = cli_run

    with pytest.raises(SystemExit, match="学習の設定が見つかりません") as raised:
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(tmp_path / "missing.json"),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
            ]
        )

    assert raised.value.code == 2
    assert not output.exists()


def test_main_exits_with_usage_error_without_weights(
    cli_run: tuple[Path, Path, Path],
) -> None:
    """チェックポイントに `model.pt` が無い場合は、終了コード 2 で止まる。"""
    checkpoint, fp32_dir, output = cli_run
    (checkpoint / "model.pt").unlink()

    with pytest.raises(
        SystemExit, match="チェックポイントの重みが見つかりません"
    ) as raised:
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--fp32-dir",
                str(fp32_dir),
                "--output-dir",
                str(output),
            ]
        )

    assert raised.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("option", ["--fp32-dir", "--int8-dir"])
def test_main_exits_with_usage_error_without_onnx_model(
    cli_run: tuple[Path, Path, Path], tmp_path: Path, option: str
) -> None:
    """指定した ONNX モデルのディレクトリに `model.onnx` が無い場合は、終了コード 2 で止まる。"""
    checkpoint, _, output = cli_run
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(SystemExit, match="ONNX モデルが見つかりません") as raised:
        main(
            [
                "--checkpoint",
                str(checkpoint),
                option,
                str(empty_dir),
                "--output-dir",
                str(output),
            ]
        )

    assert raised.value.code == 2
    assert not output.exists()
