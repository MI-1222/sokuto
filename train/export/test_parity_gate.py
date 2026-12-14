"""型が混ざったバッチでの一致の判定 (`export/parity_gate.py`) のテストスイート。

混合バッチの入力の作り方、PyTorch と FP32 ONNX のロジットの判定、
FP32 と量子化後のモデルの記録の突き合わせと型ごとの基準を検証する。
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel

from eval.harness.metrics import (
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
)
from export.exporter import export_onnx_model
from export.parity_gate import (
    DEFAULT_MIXED_BATCHES,
    MixedBatchRow,
    QuantizationGateCriteria,
    build_mixed_type_batch,
    compare_quantized_records,
    format_quantization_report,
    judge_torch_onnx_logits,
    load_suite_records,
    main,
    run_torch_onnx_parity,
)
from models.decision_head import JevDecisionModel

LOOSE = QuantizationGateCriteria(
    max_mean_probability_diff=1.0,
    max_probability_diff=1.0,
    decision_margin=0.0,
    min_confident_agreement=0.0,
    max_accuracy_diff=1.0,
    max_ece_diff=1.0,
    max_mean_expectation_diff=1.0,
)
"""1 つの基準だけを確かめるときの、ほかの基準が不合格にならない値。"""


# ---------------------------------------------------------------------------
# 記録の組み立て
# ---------------------------------------------------------------------------


def _choice(
    record_id: str,
    probabilities: list[float],
    label: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Choice の記録を作る。候補は `c0`、`c1`、... とする。"""
    record: dict[str, Any] = {
        "id": record_id,
        "status": "ok",
        "type": "choice",
        "candidates": [f"c{i}" for i in range(len(probabilities))],
        "probabilities": probabilities,
        "label": label,
        "route": "auto_execute",
        "is_ood": False,
    }
    record.update(extra)
    return record


def _score(
    record_id: str, probabilities: list[float], label: int | None = None, **extra: Any
) -> dict[str, Any]:
    """Score の記録を作る。段階は `s0`、`s1`、... とする。"""
    record: dict[str, Any] = {
        "id": record_id,
        "status": "ok",
        "type": "score",
        "candidates": [f"s{i}" for i in range(len(probabilities))],
        "probabilities": probabilities,
        "label": label,
        "route": "auto_execute",
        "is_ood": False,
    }
    record.update(extra)
    return record


def _noul(
    record_id: str, probability: float, label: bool | None = None, **extra: Any
) -> dict[str, Any]:
    """Noul の記録を作る。"""
    record: dict[str, Any] = {
        "id": record_id,
        "status": "ok",
        "type": "noul",
        "probability": probability,
        "label": label,
        "route": "auto_execute",
        "is_ood": False,
    }
    record.update(extra)
    return record


def _confident_mixed_records() -> list[dict[str, Any]]:
    """3 つの型と 2 つの段階数を含み、どの記録も上位 2 候補の差が大きい、正解付きの記録。"""
    records: list[dict[str, Any]] = []
    for i in range(20):
        records.append(_choice(f"c{i}", [0.9, 0.05, 0.05], label="c0"))
        records.append(_noul(f"n{i}", 0.9 if i % 2 else 0.1, label=bool(i % 2)))
        records.append(_score(f"s3-{i}", [0.8, 0.1, 0.1], label=0))
        records.append(_score(f"s5-{i}", [0.05, 0.05, 0.8, 0.05, 0.05], label=2))
    return records


def _group(report: Any, name: str) -> Any:
    """結果から型の名前が一致するものを返す。"""
    return next(group for group in report.groups if group.group == name)


# ---------------------------------------------------------------------------
# build_mixed_type_batch
# ---------------------------------------------------------------------------


def test_build_mixed_type_batch_pads_rows_to_runtime_layout() -> None:
    """系列長を 4 の倍数に切り上げ、各行の末尾をパディングし、足りない候補を -1 にすることを確かめる。"""
    rows = [MixedBatchRow(0, 5, 2), MixedBatchRow(1, 10, 3), MixedBatchRow(2, 7, 2)]
    batch = build_mixed_type_batch(rows, vocab_size=1000, seed=0)

    assert set(batch) == {"input_ids", "attention_mask", "op_indices", "question_type"}
    assert all(array.dtype == np.int64 for array in batch.values())
    assert batch["input_ids"].shape == (3, 12)
    assert batch["attention_mask"].shape == (3, 12)
    assert batch["op_indices"].shape == (3, 3)
    np.testing.assert_array_equal(batch["question_type"], [0, 1, 2])

    for row_index, row in enumerate(rows):
        mask = batch["attention_mask"][row_index]
        ids = batch["input_ids"][row_index]
        np.testing.assert_array_equal(mask[: row.seq_len], 1)
        np.testing.assert_array_equal(mask[row.seq_len :], 0)
        np.testing.assert_array_equal(ids[row.seq_len :], 3)
        assert np.all(ids[: row.seq_len] != 3)
        assert np.all((ids[: row.seq_len] >= 0) & (ids[: row.seq_len] < 1000))

        positions = batch["op_indices"][row_index]
        valid = positions[: row.num_options]
        np.testing.assert_array_equal(positions[row.num_options :], -1)
        assert np.all((valid >= 0) & (valid < row.seq_len))
        assert len(set(valid.tolist())) == row.num_options
        assert np.all(np.diff(valid) > 0)


def test_build_mixed_type_batch_keeps_length_already_multiple() -> None:
    """最長の行が既に 4 の倍数なら、系列長を伸ばさないことを確かめる。"""
    batch = build_mixed_type_batch(
        [MixedBatchRow(0, 8, 2), MixedBatchRow(1, 3, 2)], vocab_size=100
    )
    assert batch["input_ids"].shape == (2, 8)
    np.testing.assert_array_equal(batch["attention_mask"][0], 1)


def test_build_mixed_type_batch_is_deterministic_per_seed() -> None:
    """同じシードは同じ入力を、違うシードは違うトークンを作ることを確かめる。"""
    rows = [MixedBatchRow(0, 40, 4), MixedBatchRow(2, 30, 2)]
    first = build_mixed_type_batch(rows, vocab_size=1000, seed=1)
    second = build_mixed_type_batch(rows, vocab_size=1000, seed=1)
    other = build_mixed_type_batch(rows, vocab_size=1000, seed=2)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert not np.array_equal(first["input_ids"], other["input_ids"])


def test_build_mixed_type_batch_excludes_padding_id_with_small_vocab() -> None:
    """語彙が小さくても、有効なトークンにパディングの ID が現れないことを確かめる。"""
    batch = build_mixed_type_batch([MixedBatchRow(1, 200, 2)], vocab_size=5, seed=0)
    ids = batch["input_ids"][0]
    assert set(ids.tolist()) <= {0, 1, 2, 4}


@pytest.mark.parametrize(
    ("rows", "vocab_size"),
    [
        ([], 100),
        ([MixedBatchRow(3, 10, 2)], 100),
        ([MixedBatchRow(-1, 10, 2)], 100),
        ([MixedBatchRow(0, 10, 0)], 100),
        ([MixedBatchRow(0, 2, 2)], 100),
        ([MixedBatchRow(0, 10, 2)], 3),
    ],
    ids=[
        "空のバッチ",
        "型の番号が上限を超える",
        "型の番号が負",
        "候補が 0",
        "系列長が候補数以下",
        "語彙がパディングの ID 以下",
    ],
)
def test_build_mixed_type_batch_rejects_invalid_rows(
    rows: list[MixedBatchRow], vocab_size: int
) -> None:
    """不正な行の形と語彙数を ValueError にすることを確かめる。"""
    with pytest.raises(ValueError):
        build_mixed_type_batch(rows, vocab_size=vocab_size)


def test_default_mixed_batches_cover_types_and_padding() -> None:
    """既定のバッチに、1 行のバッチが 3 つの型ぶんと、3 つの型と -1 の候補が混ざるバッチがあることを確かめる。"""
    single_types = {
        batch[0].question_type_id for batch in DEFAULT_MIXED_BATCHES if len(batch) == 1
    }
    assert single_types == {0, 1, 2}
    mixed = [
        batch
        for batch in DEFAULT_MIXED_BATCHES
        if {row.question_type_id for row in batch} == {0, 1, 2}
        and len({row.num_options for row in batch}) > 1
        and len({row.seq_len for row in batch}) > 1
    ]
    assert mixed


def test_default_mixed_batches_pad_longest_rows() -> None:
    """既定のバッチは、上限の 512 を含むバッチを除き、最長の行を 4 の倍数でない長さにすることを確かめる。

    最長の行が 4 の倍数だと、系列長を 4 の倍数にそろえるパディングが最長の行に付かない。
    1 行のバッチは、その行が最長の行である。
    """
    longest = [max(row.seq_len for row in batch) for batch in DEFAULT_MIXED_BATCHES]
    padded = [length for length in longest if length < 512]
    assert len(padded) == len(DEFAULT_MIXED_BATCHES) - 1
    assert all(length % 4 != 0 for length in padded)


def test_default_mixed_batches_build_within_model_limits() -> None:
    """既定のバッチがどれも組み立てられ、最長の系列が 512、最多の候補数が 32 に達することを確かめる。"""
    lengths: list[int] = []
    options: list[int] = []
    for batch_rows in DEFAULT_MIXED_BATCHES:
        batch = build_mixed_type_batch(batch_rows, vocab_size=100)
        lengths.append(batch["input_ids"].shape[1])
        options.append(batch["op_indices"].shape[1])
        assert batch["input_ids"].shape[0] == len(batch_rows)
    assert max(lengths) == 512
    assert max(options) == 32


# ---------------------------------------------------------------------------
# judge_torch_onnx_logits
# ---------------------------------------------------------------------------


def _two_row_batch() -> dict[str, np.ndarray]:
    """Choice (3 候補) と Noul (2 候補、末尾は -1) の 2 行のバッチ。"""
    return build_mixed_type_batch(
        [MixedBatchRow(0, 10, 3), MixedBatchRow(2, 6, 2)], vocab_size=100
    )


@pytest.mark.parametrize(
    ("delta", "passed"),
    [(0.0, True), (5.0e-5, True), (1.0e-4, False), (2.0e-4, False)],
    ids=["差なし", "上限未満", "上限と同じ", "上限を超える"],
)
def test_judge_torch_onnx_logits_applies_strict_upper_bound(
    delta: float, passed: bool
) -> None:
    """有効な候補の最大絶対誤差が上限未満のときだけ合格にすることを確かめる。

    差が `delta` ちょうどになるよう、ずらす位置の値は 0 にする。
    """
    batch = _two_row_batch()
    torch_logits = np.array([[0.5, 0.0, 2.0], [1.0, -0.5, -1e4]], dtype=np.float64)
    onnx_logits = torch_logits.copy()
    onnx_logits[0, 1] += delta
    report = judge_torch_onnx_logits([batch], [torch_logits], [onnx_logits])
    assert report.passed is passed
    assert report.max_abs_error == pytest.approx(delta, abs=1e-12)
    assert bool(report.failures) is not passed


def test_judge_torch_onnx_logits_ignores_padded_options() -> None:
    """`op_indices` が -1 の位置の差と非有限値を判定に使わないことを確かめる。"""
    batch = _two_row_batch()
    torch_logits = np.array([[0.5, -1.0, 2.0], [1.0, -0.5, -1e4]])
    onnx_logits = torch_logits.copy()
    onnx_logits[1, 2] = np.nan
    report = judge_torch_onnx_logits([batch], [torch_logits], [onnx_logits])
    assert report.passed
    assert report.max_abs_error == 0.0
    assert report.num_valid_logits == 5


@pytest.mark.parametrize(
    ("side", "value"),
    [("onnx", np.inf), ("onnx", np.nan), ("torch", np.inf), ("torch", np.nan)],
    ids=["ONNX の inf", "ONNX の NaN", "PyTorch の inf", "PyTorch の NaN"],
)
def test_judge_torch_onnx_logits_rejects_non_finite_valid_logits(
    side: str, value: float
) -> None:
    """どちらかの有効な候補のロジットに非有限値があれば、誤差を inf として不合格にすることを確かめる。"""
    batch = _two_row_batch()
    torch_logits = np.array([[0.5, -1.0, 2.0], [1.0, -0.5, 0.0]])
    onnx_logits = torch_logits.copy()
    (onnx_logits if side == "onnx" else torch_logits)[0, 0] = value
    report = judge_torch_onnx_logits([batch], [torch_logits], [onnx_logits])
    assert not report.passed
    assert report.max_abs_error == float("inf")


def test_judge_torch_onnx_logits_reports_counts_and_types() -> None:
    """バッチ、行、有効なロジットの数と、型ごとの最大誤差を集計することを確かめる。"""
    first = _two_row_batch()
    second = build_mixed_type_batch([MixedBatchRow(1, 9, 4)], vocab_size=100)
    torch_first = np.zeros((2, 3))
    onnx_first = torch_first.copy()
    onnx_first[0, 2] = 3.0e-5
    onnx_first[1, 0] = 6.0e-5
    torch_second = np.zeros((1, 4))
    onnx_second = torch_second + 1.0e-5

    report = judge_torch_onnx_logits(
        [first, second], [torch_first, torch_second], [onnx_first, onnx_second]
    )
    assert report.num_batches == 2
    assert report.num_rows == 3
    assert report.num_valid_logits == 9
    assert report.max_abs_error == pytest.approx(6.0e-5)
    assert report.max_abs_error_by_type == pytest.approx(
        {0: 3.0e-5, 1: 1.0e-5, 2: 6.0e-5}
    )
    assert report.passed


def test_judge_torch_onnx_logits_keeps_type_maximum_across_rows() -> None:
    """同じ型の行が複数あるとき、型ごとの誤差を後の行で上書きせず最大を取ることを確かめる。"""
    batch = build_mixed_type_batch(
        [MixedBatchRow(0, 10, 2), MixedBatchRow(0, 10, 2)], vocab_size=100
    )
    torch_logits = np.zeros((2, 2))
    onnx_logits = torch_logits.copy()
    onnx_logits[0, 0] = 6.0e-5
    onnx_logits[1, 0] = 1.0e-5
    report = judge_torch_onnx_logits([batch], [torch_logits], [onnx_logits])
    assert report.max_abs_error_by_type == pytest.approx({0: 6.0e-5})


def test_judge_torch_onnx_logits_honors_custom_bound() -> None:
    """上限を引数で変えられることを確かめる。"""
    batch = _two_row_batch()
    torch_logits = np.zeros((2, 3))
    onnx_logits = torch_logits + 5.0e-4
    assert not judge_torch_onnx_logits([batch], [torch_logits], [onnx_logits]).passed
    assert judge_torch_onnx_logits(
        [batch], [torch_logits], [onnx_logits], max_abs_error=1.0e-3
    ).passed


@pytest.mark.parametrize(
    "case",
    ["長さが違う", "バッチが無い", "ロジットの形が違う", "型の数が行数と違う"],
)
def test_judge_torch_onnx_logits_rejects_inconsistent_inputs(case: str) -> None:
    """列の長さ、空の入力、ロジットの形の不一致、型の数と行数の不一致を ValueError にすることを確かめる。"""
    batch = _two_row_batch()
    logits = np.zeros((2, 3))
    with pytest.raises(ValueError):
        if case == "長さが違う":
            judge_torch_onnx_logits([batch], [logits], [logits, logits])
        elif case == "バッチが無い":
            judge_torch_onnx_logits([], [], [])
        elif case == "ロジットの形が違う":
            judge_torch_onnx_logits([batch], [logits], [np.zeros((2, 4))])
        else:
            short = dict(batch, question_type=batch["question_type"][:1])
            judge_torch_onnx_logits([short], [logits], [logits])


def test_judge_torch_onnx_logits_fails_without_valid_logits() -> None:
    """有効な候補が 1 つも無い場合は、比べていないため不合格にすることを確かめる。"""
    batch = _two_row_batch()
    batch = dict(batch, op_indices=np.full_like(batch["op_indices"], -1))
    logits = np.zeros((2, 3))
    report = judge_torch_onnx_logits([batch], [logits], [logits])
    assert report.num_valid_logits == 0
    assert not report.passed
    assert any("有効な候補" in f for f in report.failures)


# ---------------------------------------------------------------------------
# run_torch_onnx_parity
# ---------------------------------------------------------------------------


def _tiny_backbone() -> PreTrainedModel:
    """層を減らしたランダム初期化の ModernBERT を作る。"""
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = config.layer_types[:2]
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config._attn_implementation = "eager"
    return AutoModel.from_config(config)


def _tiny_model(seed: int) -> JevDecisionModel:
    """ヘッドの重みを乱数にした小さなモデルを作る。FiLM が 0 のままだと型が出力に効かない。"""
    torch.manual_seed(seed)
    model = JevDecisionModel(backbone=_tiny_backbone(), mlp_hidden_size=32)
    with torch.no_grad():
        for parameter in model.decision_head.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.5)
    return model.eval()


SMALL_BATCHES: tuple[tuple[MixedBatchRow, ...], ...] = (
    (MixedBatchRow(0, 12, 2),),
    (MixedBatchRow(0, 15, 4), MixedBatchRow(1, 22, 5), MixedBatchRow(2, 9, 2)),
)
"""小さなモデルの検査に使うバッチ。"""


@pytest.fixture(scope="module")
def tiny_export(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[JevDecisionModel, Path]:
    """小さなモデルと、そのモデルの FP32 ONNX。"""
    model = _tiny_model(seed=0)
    path = tmp_path_factory.mktemp("parity_gate") / "model.onnx"
    export_onnx_model(model=model, output_path=path)
    return model, path


def test_run_torch_onnx_parity_passes_for_exported_model(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """エクスポート元のモデルとその ONNX が、混合バッチで上限未満に一致することを確かめる。"""
    model, path = tiny_export
    report = run_torch_onnx_parity(model, path, batches=SMALL_BATCHES)
    assert report.passed, report.failures
    assert report.num_batches == 2
    assert report.num_rows == 4
    assert report.num_valid_logits == 13
    assert report.max_abs_error < 1.0e-4


def test_run_torch_onnx_parity_detects_different_head(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """ヘッドの重みが違う ONNX と比べると不合格になることを確かめる。"""
    _, path = tiny_export
    other = _tiny_model(seed=0)
    with torch.no_grad():
        other.decision_head.type_film.weight.add_(1.0)
    report = run_torch_onnx_parity(other, path, batches=SMALL_BATCHES)
    assert not report.passed
    assert report.max_abs_error >= 1.0e-4


def test_run_torch_onnx_parity_feeds_question_types(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """型の番号を ONNX に渡していることを、Score の行だけが違う型の埋め込みで確かめる。"""
    _, path = tiny_export
    other = _tiny_model(seed=0)
    with torch.no_grad():
        other.decision_head.type_film.weight[1].add_(1.0)
    choice_only = ((MixedBatchRow(0, 12, 3), MixedBatchRow(2, 10, 2)),)
    assert run_torch_onnx_parity(other, path, batches=choice_only).passed
    with_score = ((MixedBatchRow(0, 12, 3), MixedBatchRow(1, 10, 2)),)
    report = run_torch_onnx_parity(other, path, batches=with_score)
    assert not report.passed
    assert report.max_abs_error_by_type[0] < 1.0e-4
    assert report.max_abs_error_by_type[1] >= 1.0e-4


def test_run_torch_onnx_parity_uses_default_batches_and_given_bound(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """バッチを省くと既定のバッチ (6 バッチ、14 行、有効なロジット 97) を通し、渡した上限で判定することを確かめる。"""
    model, path = tiny_export
    report = run_torch_onnx_parity(model, path)
    assert report.passed, report.failures
    assert (report.num_batches, report.num_rows, report.num_valid_logits) == (6, 14, 97)
    strict = run_torch_onnx_parity(
        model, path, batches=SMALL_BATCHES, max_abs_error=0.0
    )
    assert not strict.passed


def test_run_torch_onnx_parity_varies_inputs_by_seed(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """乱数のシードで入力が変わる (誤差の値が変わる) ことを確かめる。"""
    model, path = tiny_export
    first = run_torch_onnx_parity(model, path, batches=SMALL_BATCHES, seed=0)
    second = run_torch_onnx_parity(model, path, batches=SMALL_BATCHES, seed=1)
    again = run_torch_onnx_parity(model, path, batches=SMALL_BATCHES, seed=0)
    assert first.max_abs_error == again.max_abs_error
    assert first.max_abs_error != second.max_abs_error


def test_run_torch_onnx_parity_switches_model_to_eval_mode(
    tiny_export: tuple[JevDecisionModel, Path],
) -> None:
    """学習モードのモデルを渡しても、評価モードにしてドロップアウトを止めてから比べることを確かめる。

    ドロップアウトは重みを持たないため、同じシードで作れば書き出したモデルと同じ重みになる。
    """
    _, path = tiny_export
    torch.manual_seed(0)
    model = JevDecisionModel(
        backbone=_tiny_backbone(), mlp_hidden_size=32, head_dropout=0.5
    )
    with torch.no_grad():
        for parameter in model.decision_head.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.5)
    model.train()
    report = run_torch_onnx_parity(model, path, batches=SMALL_BATCHES)
    assert report.passed, report.failures


def test_run_torch_onnx_parity_requires_existing_file(
    tiny_export: tuple[JevDecisionModel, Path], tmp_path: Path
) -> None:
    """ONNX のファイルが無い場合は FileNotFoundError にすることを確かめる。"""
    model, _ = tiny_export
    with pytest.raises(FileNotFoundError):
        run_torch_onnx_parity(model, tmp_path / "missing.onnx", batches=SMALL_BATCHES)


# ---------------------------------------------------------------------------
# compare_quantized_records
# ---------------------------------------------------------------------------


def test_compare_quantized_records_passes_identical_records() -> None:
    """同じ記録どうしは合格し、型と段階数ごとに順に並ぶことを確かめる。"""
    records = _confident_mixed_records()
    report = compare_quantized_records(records, [dict(r) for r in records])
    assert report.passed, report.failures
    assert report.unmatched == 0
    assert [group.group for group in report.groups] == [
        "choice",
        "noul",
        "score_m3",
        "score_m5",
    ]
    for group in report.groups:
        assert group.count == 20
        assert group.mean_probability_diff == 0.0
        assert group.max_probability_diff == 0.0
        assert group.decision_agreement == 1.0
        assert group.confident_count == 20
        assert group.confident_agreement == 1.0
        assert group.labeled_count == 20
        assert group.accuracy_reference == group.accuracy_quantized == 1.0
        assert group.ece_reference == group.ece_quantized
        assert group.route_flips == group.ood_flips == 0
        assert group.failures == ()
    assert _group(report, "choice").mean_expectation_diff is None
    assert _group(report, "noul").mean_expectation_diff is None
    assert _group(report, "score_m3").mean_expectation_diff == 0.0


def test_compare_quantized_records_measures_probability_diffs() -> None:
    """確率の差の平均を記録ごとの要素の平均の平均とし、最大を全要素の最大とすることを確かめる。"""
    reference = [_choice("a", [0.6, 0.4], "c0"), _choice("b", [0.7, 0.3], "c0")]
    quantized = [_choice("a", [0.5, 0.5], "c0"), _choice("b", [0.7, 0.3], "c0")]
    group = _group(compare_quantized_records(reference, quantized, LOOSE), "choice")
    assert group.mean_probability_diff == pytest.approx(0.05)
    assert group.max_probability_diff == pytest.approx(0.1)


def test_compare_quantized_records_averages_elements_within_record() -> None:
    """記録ごとの確率の差は、要素の最大ではなく平均であることを、3 候補の記録で確かめる。"""
    reference = [_choice("a", [0.5, 0.25, 0.25], "c0")]
    quantized = [_choice("a", [0.25, 0.5, 0.25], "c0")]
    group = _group(compare_quantized_records(reference, quantized, LOOSE), "choice")
    assert group.mean_probability_diff == pytest.approx(1 / 6)
    assert group.max_probability_diff == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("diff", "passed"),
    [(0.0625, True), (0.0703125, False)],
    ids=["上限と同じ", "上限を超える"],
)
def test_compare_quantized_records_checks_mean_probability_diff(
    diff: float, passed: bool
) -> None:
    """確率の差の平均が上限を超えると不合格にすることを確かめる。値は 2 進数で正確に表せるものを使う。"""
    reference = [_noul("a", 0.75, True)]
    quantized = [_noul("a", 0.75 - diff, True)]
    criteria = replace(LOOSE, max_mean_probability_diff=0.0625)
    report = compare_quantized_records(reference, quantized, criteria)
    assert report.passed is passed
    if not passed:
        assert any("noul" in f and "確率の差の平均" in f for f in report.failures)


def test_compare_quantized_records_checks_max_probability_diff() -> None:
    """確率の差の最大が上限を超えると不合格にし、上限と同じなら合格にすることを確かめる。"""
    reference = [_choice("a", [0.75, 0.25], "c0")]
    at_bound = [_choice("a", [0.25, 0.75], "c0")]
    over = [_choice("a", [0.2421875, 0.7578125], "c0")]
    criteria = replace(LOOSE, max_probability_diff=0.5)
    assert compare_quantized_records(reference, at_bound, criteria).passed
    report = compare_quantized_records(reference, over, criteria)
    assert not report.passed
    assert any("choice" in f and "確率の差の最大" in f for f in report.failures)


def test_compare_quantized_records_excludes_close_calls_from_agreement() -> None:
    """FP32 側の上位 2 候補の差が下限未満の記録は、判定が変わっても一致率に数えないことを確かめる。"""
    reference = [
        _choice("close", [0.45, 0.4, 0.15], "c0"),
        _choice("edge", [0.55, 0.45], "c0"),
        _choice("far", [0.8, 0.2], "c0"),
    ]
    quantized = [
        _choice("close", [0.4, 0.45, 0.15], "c0"),
        _choice("edge", [0.55, 0.45], "c0"),
        _choice("far", [0.8, 0.2], "c0"),
    ]
    criteria = replace(LOOSE, decision_margin=0.1, min_confident_agreement=1.0)
    report = compare_quantized_records(reference, quantized, criteria)
    group = _group(report, "choice")
    assert group.decision_agreement == pytest.approx(2 / 3)
    assert group.confident_count == 2
    assert group.confident_agreement == 1.0
    assert report.passed


def test_compare_quantized_records_measures_margin_on_reference_side() -> None:
    """僅差の除外を、量子化後ではなく FP32 側の上位 2 候補の差で決めることを確かめる。"""
    reference = [
        _choice("reference_close", [0.52, 0.48], "c0"),
        _choice("reference_far", [0.9, 0.1], "c0"),
    ]
    quantized = [
        _choice("reference_close", [0.1, 0.9], "c0"),
        _choice("reference_far", [0.52, 0.48], "c0"),
    ]
    criteria = replace(LOOSE, decision_margin=0.1)
    group = _group(compare_quantized_records(reference, quantized, criteria), "choice")
    assert group.confident_count == 1
    assert group.confident_agreement == 1.0


def test_compare_quantized_records_counts_margin_equal_to_bound() -> None:
    """上位 2 候補の差が下限とちょうど同じ記録を、一致率に数えることを確かめる。値は 2 進数で正確に表せるものを使う。"""
    reference = [_choice("edge", [0.5625, 0.4375], "c0")]
    quantized = [_choice("edge", [0.4375, 0.5625], "c0")]
    criteria = replace(LOOSE, decision_margin=0.125)
    group = _group(compare_quantized_records(reference, quantized, criteria), "choice")
    assert group.confident_count == 1
    assert group.confident_agreement == 0.0


def test_compare_quantized_records_fails_low_confident_agreement() -> None:
    """差の大きい記録の判定の一致率が下限を下回ると不合格にすることを確かめる。"""
    reference = [_score(f"s{i}", [0.8, 0.1, 0.1], 0) for i in range(200)]
    quantized = [dict(r) for r in reference]
    quantized[0] = _score("s0", [0.1, 0.8, 0.1], 0)
    criteria = replace(LOOSE, decision_margin=0.1, min_confident_agreement=0.995)
    assert compare_quantized_records(reference, quantized, criteria).passed
    quantized[1] = _score("s1", [0.1, 0.8, 0.1], 0)
    report = compare_quantized_records(reference, quantized, criteria)
    assert _group(report, "score_m3").confident_agreement == pytest.approx(0.99)
    assert not report.passed
    assert any("score_m3" in f and "判定の一致率" in f for f in report.failures)


def test_compare_quantized_records_fails_without_confident_records() -> None:
    """判定の一致を数える記録が無い型は不合格にすることを確かめる。"""
    reference = [_choice("a", [0.52, 0.48], "c0"), _noul("n", 0.9, True)]
    criteria = replace(LOOSE, decision_margin=0.1)
    report = compare_quantized_records(
        reference, [dict(r) for r in reference], criteria
    )
    assert _group(report, "choice").confident_agreement is None
    assert _group(report, "noul").confident_agreement == 1.0
    assert not report.passed
    assert any("choice" in f and "判定の一致を数える記録" in f for f in report.failures)
    assert not any(f.startswith("noul") for f in report.failures)


def test_compare_quantized_records_uses_noul_margin_and_threshold() -> None:
    """Noul は確率 0.5 以上を真とし、上位 2 候補の差を `|2p - 1|` とすることを確かめる。"""
    reference = [_noul("half", 0.5, True), _noul("edge", 0.55, True)]
    quantized = [_noul("half", 0.49, True), _noul("edge", 0.56, True)]
    criteria = replace(LOOSE, decision_margin=0.1, min_confident_agreement=1.0)
    group = _group(compare_quantized_records(reference, quantized, criteria), "noul")
    assert group.decision_agreement == 0.5
    assert group.confident_count == 1
    assert group.accuracy_reference == 1.0
    assert group.accuracy_quantized == 0.5


@pytest.mark.parametrize(
    ("num_flipped", "passed"),
    [(3, True), (4, False)],
    ids=["上限と同じ", "上限を超える"],
)
@pytest.mark.parametrize("worse_side", ["quantized", "reference"])
def test_compare_quantized_records_checks_accuracy_diff(
    num_flipped: int, passed: bool, worse_side: str
) -> None:
    """正解率の差の絶対値が上限を超えると、どちらが悪い場合も不合格にすることを確かめる。

    件数は差が 2 進数で正確に表せる 256 とする。
    """
    better = [_choice(f"c{i}", [0.6, 0.4], "c0") for i in range(256)]
    worse = [dict(r) for r in better]
    for i in range(num_flipped):
        worse[i] = _choice(f"c{i}", [0.4, 0.6], "c0")
    reference, quantized = (
        (better, worse) if worse_side == "quantized" else (worse, better)
    )
    criteria = replace(LOOSE, max_accuracy_diff=3 / 256)
    report = compare_quantized_records(reference, quantized, criteria)
    group = _group(report, "choice")
    accuracies = sorted([group.accuracy_reference, group.accuracy_quantized])
    assert accuracies == pytest.approx([1 - num_flipped / 256, 1.0])
    assert report.passed is passed
    if not passed:
        assert any("choice" in f and "正解率の差" in f for f in report.failures)


@pytest.mark.parametrize(
    ("num_flipped", "passed"),
    [(3, True), (4, False)],
    ids=["上限と同じ", "上限を超える"],
)
def test_compare_quantized_records_accepts_accuracy_diff_equal_to_default_bound(
    num_flipped: int, passed: bool
) -> None:
    """200 件中 3 件の差 (1.5pt) を、丸め誤差で上限の 0.015 を超えたとみなさないことを確かめる。

    `1.0 - 197 / 200` は 0.015000000000000013 になる。
    """
    reference = [_choice(f"c{i}", [0.6, 0.4], "c0") for i in range(200)]
    quantized = [dict(r) for r in reference]
    for i in range(num_flipped):
        quantized[i] = _choice(f"c{i}", [0.4, 0.6], "c0")
    criteria = replace(LOOSE, max_accuracy_diff=0.015)
    assert compare_quantized_records(reference, quantized, criteria).passed is passed


@pytest.mark.parametrize("worse_side", ["quantized", "reference"])
def test_compare_quantized_records_checks_ece_diff(worse_side: str) -> None:
    """型ごとの ECE を指標のモジュールと同じ値で求め、差の絶対値が上限を超えると不合格にすることを確かめる。

    差が上限と同じ場合は合格とする。
    """
    sharp = [_score(f"s{i}", [0.7, 0.2, 0.1], i % 2) for i in range(40)]
    soft = [_score(f"s{i}", [0.6, 0.3, 0.1], i % 2) for i in range(40)]
    reference, quantized = (sharp, soft) if worse_side == "quantized" else (soft, sharp)
    report = compare_quantized_records(
        reference, quantized, replace(LOOSE, max_ece_diff=0.01)
    )
    group = _group(report, "score_m3")
    assert group.ece_reference == pytest.approx(
        compute_score_metrics(reference).mean_stage_ece
    )
    assert group.ece_quantized == pytest.approx(
        compute_score_metrics(quantized).mean_stage_ece
    )
    ece_diff = abs(group.ece_reference - group.ece_quantized)
    assert ece_diff > 0.01
    assert not report.passed
    assert any("score_m3" in f and "ECE の差" in f for f in report.failures)
    at_bound = replace(LOOSE, max_ece_diff=ece_diff)
    assert compare_quantized_records(reference, quantized, at_bound).passed


def test_compare_quantized_records_computes_score_accuracy_from_argmax() -> None:
    """Score の正解率を、最大確率の段階と正解の段階の一致の割合で求めることを確かめる。"""
    reference = [
        _score("a", [0.7, 0.2, 0.1], 0),
        _score("b", [0.7, 0.2, 0.1], 1),
        _score("c", [0.1, 0.2, 0.7], 2),
        _score("d", [0.1, 0.7, 0.2], 0),
    ]
    quantized = [dict(r) for r in reference]
    quantized[0] = _score("a", [0.2, 0.7, 0.1], 0)
    group = _group(compare_quantized_records(reference, quantized, LOOSE), "score_m3")
    assert group.accuracy_reference == 0.5
    assert group.accuracy_quantized == 0.25


def test_compare_quantized_records_matches_choice_and_noul_ece() -> None:
    """Choice と Noul の ECE が、指標のモジュールの Adaptive ECE と一致することを確かめる。"""
    reference = [
        _choice(f"c{i}", [0.7, 0.2, 0.1], "c0" if i % 3 else "c1") for i in range(30)
    ] + [_noul(f"n{i}", 0.3 + 0.02 * i, bool(i % 2)) for i in range(30)]
    quantized = [dict(r) for r in reference]
    report = compare_quantized_records(reference, quantized, LOOSE)
    assert _group(report, "choice").ece_reference == pytest.approx(
        compute_choice_metrics(reference).adaptive_ece
    )
    assert _group(report, "noul").ece_reference == pytest.approx(
        compute_noul_metrics(reference).adaptive_ece
    )


def test_compare_quantized_records_checks_score_expectation() -> None:
    """Score の期待値の差を (段階数 - 1) で割って平均し、上限を超えると不合格にすることを確かめる。"""
    reference = [_score("a", [1.0, 0.0, 0.0], 0), _score("b", [0.0, 0.0, 1.0], 2)]
    quantized = [_score("a", [0.9, 0.1, 0.0], 0), _score("b", [0.0, 0.0, 1.0], 2)]
    criteria = replace(LOOSE, max_mean_expectation_diff=0.02)
    report = compare_quantized_records(reference, quantized, criteria)
    assert _group(report, "score_m3").mean_expectation_diff == pytest.approx(0.025)
    assert not report.passed
    assert any("score_m3" in f and "期待値の差" in f for f in report.failures)
    relaxed = replace(LOOSE, max_mean_expectation_diff=0.025)
    assert compare_quantized_records(reference, quantized, relaxed).passed


def test_compare_quantized_records_averages_absolute_expectation_diffs() -> None:
    """期待値の差は記録ごとに絶対値を取ってから平均し、5 段階は 4 で割ることを確かめる。

    2 件は逆向きに 0.1 ずつずれ、符号付きで平均すると 0 になる。
    """
    reference = [
        _score("low", [1.0, 0.0, 0.0, 0.0, 0.0], 0),
        _score("high", [0.0, 0.0, 0.0, 0.0, 1.0], 4),
    ]
    quantized = [
        _score("low", [0.9, 0.1, 0.0, 0.0, 0.0], 0),
        _score("high", [0.0, 0.0, 0.0, 0.1, 0.9], 4),
    ]
    group = _group(compare_quantized_records(reference, quantized, LOOSE), "score_m5")
    assert group.mean_expectation_diff == pytest.approx(0.025)


def test_compare_quantized_records_orders_score_groups_by_stage_count() -> None:
    """Score の型を、記録の順ではなく段階数の昇順に並べることを確かめる (10 段階は 3 段階の後)。"""
    records = [
        _score("ten", [0.9] + [0.1 / 9] * 9, 0),
        _choice("choice", [0.9, 0.1], "c0"),
        _score("three", [0.8, 0.1, 0.1], 0),
        _noul("noul", 0.9, True),
        _score("two", [0.9, 0.1], 0),
    ]
    report = compare_quantized_records(records, [dict(r) for r in records], LOOSE)
    assert [group.group for group in report.groups] == [
        "choice",
        "noul",
        "score_m2",
        "score_m3",
        "score_m10",
    ]


def test_compare_quantized_records_fails_group_without_labels() -> None:
    """正解のある記録が無い型は、指標を None にして不合格にすることを確かめる。"""
    reference = [_choice("a", [0.9, 0.1], "c0"), _noul("n", 0.9, None)]
    report = compare_quantized_records(reference, [dict(r) for r in reference], LOOSE)
    noul = _group(report, "noul")
    assert noul.labeled_count == 0
    assert noul.accuracy_reference is None
    assert noul.ece_reference is None
    assert not report.passed
    assert any("noul" in f and "正解のある記録" in f for f in report.failures)


def test_compare_quantized_records_uses_only_labeled_records_for_metrics() -> None:
    """正解の無い記録は確率の差に数え、正解率には数えないことを確かめる。"""
    reference = [_choice("a", [0.9, 0.1], "c0"), _choice("ood", [0.9, 0.1], None)]
    quantized = [_choice("a", [0.9, 0.1], "c0"), _choice("ood", [0.1, 0.9], None)]
    group = _group(compare_quantized_records(reference, quantized, LOOSE), "choice")
    assert group.count == 2
    assert group.labeled_count == 1
    assert group.accuracy_quantized == 1.0
    assert group.max_probability_diff == pytest.approx(0.8)


@pytest.mark.parametrize(
    "case",
    ["基準側の失敗", "量子化側の失敗", "両側の失敗", "量子化側に無い", "基準側に無い"],
)
def test_compare_quantized_records_counts_unmatched(case: str) -> None:
    """片方で失敗した記録と片方にしか無い記録を数え、不合格にすることを確かめる。"""
    reference = _confident_mixed_records()
    quantized = [dict(r) for r in reference]
    if case == "基準側の失敗":
        reference[0] = {"id": reference[0]["id"], "status": "error", "type": "choice"}
    elif case == "量子化側の失敗":
        quantized[0] = {"id": quantized[0]["id"], "status": "error", "type": "choice"}
    elif case == "両側の失敗":
        reference[0] = {"id": reference[0]["id"], "status": "error", "type": "choice"}
        quantized[0] = {"id": quantized[0]["id"], "status": "error", "type": "choice"}
    elif case == "量子化側に無い":
        quantized.pop(0)
    else:
        quantized.append(_choice("extra", [0.9, 0.05, 0.05], "c0"))
    report = compare_quantized_records(reference, quantized)
    assert report.unmatched == 1
    assert not report.passed
    assert any("比べられない記録" in f for f in report.failures)


def test_compare_quantized_records_treats_missing_status_as_ok() -> None:
    """`status` の無い記録を成功とみなすことを確かめる。"""
    reference = _confident_mixed_records()
    for record in reference:
        del record["status"]
    report = compare_quantized_records(reference, [dict(r) for r in reference])
    assert report.passed
    assert report.unmatched == 0


def test_compare_quantized_records_counts_gating_flips_without_failing() -> None:
    """`route` と `is_ood` の反転を数えるが、合否には使わないことを確かめる。"""
    reference = _confident_mixed_records()
    quantized = [dict(r) for r in reference]
    quantized[0] = dict(quantized[0], route="escalate", is_ood=True)
    quantized[1] = dict(quantized[1], route="confirm_or_escalate")
    report = compare_quantized_records(reference, quantized)
    assert report.passed
    assert _group(report, "choice").route_flips == 1
    assert _group(report, "choice").ood_flips == 1
    assert _group(report, "noul").route_flips == 1
    assert _group(report, "noul").ood_flips == 0


def test_compare_quantized_records_default_criteria() -> None:
    """既定の基準値が、決めた値であることを確かめる。"""
    criteria = QuantizationGateCriteria()
    assert criteria.max_mean_probability_diff == 0.02
    assert criteria.max_probability_diff == 0.5
    assert criteria.decision_margin == 0.1
    assert criteria.min_confident_agreement == 0.985
    assert criteria.max_accuracy_diff == 0.015
    assert criteria.max_ece_diff == 0.01
    assert criteria.max_mean_expectation_diff == 0.02


def _invalid_pair(case: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """不正な入力の組を作る。"""
    base = [_choice("a", [0.9, 0.1], "c0"), _noul("n", 0.9, True)]
    other = [dict(r) for r in base]
    if case == "記録が無い":
        return [], []
    if case == "識別子の重複":
        return [*base, _choice("a", [0.9, 0.1], "c0")], other
    if case == "量子化側の識別子の重複":
        return base, [*other, _choice("a", [0.9, 0.1], "c0")]
    if case == "識別子の欠落":
        missing = dict(base[0])
        del missing["id"]
        return [missing, base[1]], other
    if case == "量子化側の識別子の欠落":
        missing = dict(other[0])
        del missing["id"]
        return base, [missing, other[1]]
    if case == "型の違い":
        # 候補の並びと確率の数は同じにし、型の検査だけで止まるようにする。
        return base, [_score("a", [0.9, 0.1], 0, candidates=["c0", "c1"]), other[1]]
    if case == "候補の並びの違い":
        return base, [dict(other[0], candidates=["c1", "c0"]), other[1]]
    if case == "確率の数の違い":
        # 候補の並びは同じにし、確率の数の検査だけで止まるようにする。
        return base, [
            _choice("a", [0.8, 0.1, 0.1], "c0", candidates=["c0", "c1"]),
            other[1],
        ]
    if case == "正解の違い":
        return base, [other[0], _noul("n", 0.9, False)]
    if case == "未知の型":
        return [dict(base[0], type="rank"), base[1]], [
            dict(other[0], type="rank"),
            other[1],
        ]
    if case == "確率の非有限値":
        return base, [_choice("a", [float("nan"), 0.1], "c0"), other[1]]
    if case == "Noul の確率の非有限値":
        return base, [other[0], _noul("n", float("nan"), True)]
    if case == "Score の段階数が 1":
        one_stage = [_score("s", [1.0], 0)]
        return one_stage, [dict(r) for r in one_stage]
    if case == "正解が候補に無い":
        bad = [_choice("a", [0.9, 0.1], "zz"), base[1]]
        return bad, [dict(r) for r in bad]
    raise AssertionError(case)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("記録が無い", "比べる記録がありません"),
        ("識別子の重複", "FP32 の記録で識別子 a が重複"),
        ("量子化側の識別子の重複", "量子化後の記録で識別子 a が重複"),
        ("識別子の欠落", "FP32 の記録に識別子の無い記録"),
        ("量子化側の識別子の欠落", "量子化後の記録に識別子の無い記録"),
        ("型の違い", "型が違います"),
        ("候補の並びの違い", "候補の並びが違います"),
        ("確率の数の違い", "確率の数が違います"),
        ("正解の違い", "正解が違います"),
        ("未知の型", "未知の型です"),
        ("確率の非有限値", "非有限値"),
        ("Noul の確率の非有限値", "n: 確率に非有限値"),
        ("Score の段階数が 1", "段階数が 2 未満"),
        ("正解が候補に無い", "正解が候補に含まれません"),
    ],
)
def test_compare_quantized_records_rejects_invalid_records(
    case: str, message: str
) -> None:
    """突き合わせられない記録を、理由を示す ValueError にすることを確かめる。"""
    reference, quantized = _invalid_pair(case)
    with pytest.raises(ValueError, match=message):
        compare_quantized_records(reference, quantized)


@pytest.mark.parametrize(
    ("dropped", "message"),
    [("noul", "noul の記録"), ("score", "score の記録"), ("choice", "choice の記録")],
)
def test_compare_quantized_records_requires_given_types(
    dropped: str, message: str
) -> None:
    """求めた型の記録が無い場合は不合格にし、求めない場合は合格にすることを確かめる。"""
    records = [r for r in _confident_mixed_records() if r["type"] != dropped]
    quantized = [dict(r) for r in records]
    assert compare_quantized_records(records, quantized).passed
    report = compare_quantized_records(
        records, quantized, required_types=("choice", "score", "noul")
    )
    assert not report.passed
    assert any(message in f and "ありません" in f for f in report.failures)
    full = _confident_mixed_records()
    assert compare_quantized_records(
        full, [dict(r) for r in full], required_types=("choice", "score", "noul")
    ).passed


# ---------------------------------------------------------------------------
# 評価一式の出力の読み込みと CLI
# ---------------------------------------------------------------------------


def _write_records(
    directory: Path,
    name: str,
    records: list[dict[str, Any]],
    items: str | None = None,
) -> None:
    """評価の `records.jsonl` と `items.jsonl` を書く。項目は省略時、記録の識別子を並べたものとする。"""
    (directory / name).mkdir(parents=True, exist_ok=True)
    with (directory / name / "records.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    if items is None:
        items = "".join(json.dumps({"id": r.get("id")}) + "\n" for r in records)
    (directory / name / "items.jsonl").write_text(items, encoding="utf-8")


def _write_manifest(directory: Path, **values: Any) -> None:
    """一式の実行の記録 (`suite.json`) を書く。"""
    manifest = {
        "model_sha256": str(directory),
        "reference_time_settings": {
            "reference_time": "2026-01-01T00:00:00Z",
            "attach_reference_time": True,
        },
    }
    manifest.update(values)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "suite.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_load_suite_records_prefixes_ids_with_step_name(tmp_path: Path) -> None:
    """評価の名前を識別子の前に付け、評価をまたぐ同じ識別子を区別することを確かめる。"""
    _write_records(tmp_path, "first", [_choice("x", [0.9, 0.1], "c0")])
    _write_records(tmp_path, "second", [_noul("x", 0.9, True)])
    records = load_suite_records(tmp_path, ["first", "second"])
    assert [r["id"] for r in records] == ["first/x", "second/x"]
    assert [r["type"] for r in records] == ["choice", "noul"]


def test_load_suite_records_drops_labels_of_partial_input_probe(tmp_path: Path) -> None:
    """部分入力のプローブ (`noul_partial`) の正解を外し、ほかの評価の正解を残すことを確かめる。

    プローブは片方の入力だけを与えるため、正解が決まらず、正解率と ECE に使わない。
    """
    _write_records(tmp_path, "noul_partial", [_noul("x", 0.9, True)])
    _write_records(tmp_path, "noul_question", [_noul("x", 0.9, True)])
    records = load_suite_records(tmp_path, ["noul_partial", "noul_question"])
    assert [r["label"] for r in records] == [None, True]
    assert [r["probability"] for r in records] == [0.9, 0.9]


def test_load_suite_records_requires_all_steps(tmp_path: Path) -> None:
    """記録の無い評価があれば FileNotFoundError にすることを確かめる。"""
    _write_records(tmp_path, "first", [_choice("x", [0.9, 0.1], "c0")])
    with pytest.raises(FileNotFoundError):
        load_suite_records(tmp_path, ["first", "second"])


def test_format_quantization_report_lists_groups_and_failures() -> None:
    """表に型の名前、合否、満たさなかった基準が出ることを確かめる。"""
    reference = _confident_mixed_records()
    quantized = [dict(r) for r in reference]
    quantized[0] = _choice("c0", [0.05, 0.9, 0.05], "c0")
    report = compare_quantized_records(
        reference, quantized, QuantizationGateCriteria(max_accuracy_diff=0.01)
    )
    text = format_quantization_report(report)
    for name in ("choice", "noul", "score_m3", "score_m5"):
        assert name in text
    assert "不合格" in text
    assert "結果: 不合格" in text.splitlines()
    choice_row = next(line for line in text.splitlines() if line.startswith("choice\t"))
    columns = choice_row.split("\t")
    assert columns[1] == "20"
    assert columns[7] == "1.0000/0.9500"
    group = _group(report, "choice")
    assert columns[8] == f"{group.ece_reference:.4f}/{group.ece_quantized:.4f}"
    assert columns[-1] == "不合格"
    for failure in report.failures:
        assert failure in text
    passed_text = format_quantization_report(
        compare_quantized_records(reference, [dict(r) for r in reference])
    )
    assert "合格" in passed_text
    assert "不合格" not in passed_text


def _write_suite(directory: Path, records: list[dict[str, Any]]) -> None:
    """2 つの評価に分けて記録を書く。"""
    _write_records(directory, "first", records[: len(records) // 2])
    _write_records(directory, "second", records[len(records) // 2 :])


def test_main_passes_and_writes_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """一致する一式では終了せずに表を表示し、指定した保存先にも書くことを確かめる。"""
    records = _confident_mixed_records()
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", records)
    output = tmp_path / "report.txt"
    assert (
        main(
            [
                str(tmp_path / "fp32"),
                str(tmp_path / "int8"),
                "--steps",
                "first",
                "second",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    shown = capsys.readouterr().out
    assert "結果: 合格" in shown.splitlines()
    assert output.read_text(encoding="utf-8").strip() == shown.strip()


def test_main_exits_with_one_on_failure(tmp_path: Path) -> None:
    """不合格なら、結果を保存先に書いてから終了コード 1 で終わることを確かめる。"""
    records = _confident_mixed_records()
    quantized = [dict(r) for r in records]
    quantized[0] = _choice("c0", [0.05, 0.9, 0.05], "c0")
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", quantized)
    output = tmp_path / "report.txt"
    exit_code = main(
        [
            str(tmp_path / "fp32"),
            str(tmp_path / "int8"),
            "--steps",
            "first",
            "second",
            "--output",
            str(output),
        ]
    )
    assert exit_code == 1
    assert "不合格" in output.read_text(encoding="utf-8")


def _run_main_and_get_message(
    fp32: Path, int8: Path, *extra: str, code: int = 2
) -> str:
    """2 つの評価 (`first`、`second`) を指定して実行し、止まったときのメッセージを返す。

    前提の誤り (記録の欠落など) は終了コード 2、読めない入力と突き合わせの失敗は 1 で止まる。
    """
    with pytest.raises(SystemExit) as error:
        main([str(fp32), str(int8), "--steps", "first", "second", *extra])
    assert error.value.code == code
    return str(error.value)


def test_main_reports_records_that_cannot_be_matched(tmp_path: Path) -> None:
    """記録を突き合わせられない場合は、理由を示して終了コード 1 で止まることを確かめる。"""
    records = _confident_mixed_records()
    quantized = [dict(r) for r in records]
    quantized[0] = dict(quantized[0], candidates=["x", "y", "z"])
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", quantized)
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8", code=1)
    assert "記録を突き合わせられません" in message
    assert "候補の並びが違います" in message


@pytest.mark.parametrize("case", ["項目が違う", "量子化側の項目が無い"])
def test_main_requires_same_items(tmp_path: Path, case: str) -> None:
    """両側の評価の入力 (`items.jsonl`) が同じでない場合は止まることを確かめる。

    違う項目は、識別子を同じにして中身 (State) だけを変える。
    """
    records = _confident_mixed_records()
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", records)
    items = tmp_path / "int8" / "second" / "items.jsonl"
    if case == "項目が違う":
        second = records[len(records) // 2 :]
        items.write_text(
            "".join(
                json.dumps({"id": r["id"], "state": "別の State"}) + "\n"
                for r in second
            ),
            encoding="utf-8",
        )
    else:
        items.unlink()
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")
    assert "評価の入力 (items.jsonl) が無いか、両側で違います: second。" in message
    assert "first" not in message


def test_main_rejects_same_output_directory(tmp_path: Path) -> None:
    """同じ出力先を 2 つ渡した場合は止まることを確かめる。"""
    _write_suite(tmp_path / "fp32", _confident_mixed_records())
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "fp32" / ".")
    assert "同じ出力先" in message


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("同じモデル", "同じモデル"),
        ("基準時刻の違い", "基準時刻の設定が違います"),
        ("基準時刻の固定なし", "基準時刻が固定されていません"),
    ],
)
def test_main_checks_suite_manifests(tmp_path: Path, case: str, message: str) -> None:
    """両側の `suite.json` から、同じモデルの実行と、基準時刻の設定の違いや固定なしを検出することを確かめる。"""
    records = _confident_mixed_records()
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", records)
    _write_manifest(tmp_path / "fp32")
    unfixed = {"reference_time": None, "attach_reference_time": True}
    if case == "同じモデル":
        _write_manifest(tmp_path / "int8", model_sha256=str(tmp_path / "fp32"))
    elif case == "基準時刻の違い":
        _write_manifest(
            tmp_path / "int8",
            reference_time_settings={
                "reference_time": "2026-01-02T00:00:00Z",
                "attach_reference_time": True,
            },
        )
    else:
        _write_manifest(tmp_path / "fp32", reference_time_settings=unfixed)
        _write_manifest(tmp_path / "int8", reference_time_settings=unfixed)
    assert message in _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")


def test_main_accepts_matching_manifests(tmp_path: Path) -> None:
    """モデルが違い、基準時刻の設定が同じ `suite.json` なら判定に進むことを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
        _write_manifest(tmp_path / name)
    assert (
        main(
            [
                str(tmp_path / "fp32"),
                str(tmp_path / "int8"),
                "--steps",
                "first",
                "second",
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "previous",
    [{"model_sha256": "other"}, {"reference_time_settings": {"reference_time": None}}],
    ids=["前回は別のモデル", "前回は基準時刻の固定なし"],
)
@pytest.mark.parametrize(
    ("resumed", "other", "message"),
    [("int8", "fp32", "量子化後の一式"), ("fp32", "int8", "FP32 の一式")],
    ids=["量子化側", "FP32 側"],
)
def test_main_checks_previous_runs_of_resumed_suite(
    tmp_path: Path, previous: dict[str, Any], resumed: str, other: str, message: str
) -> None:
    """`--resume` で再開した一式は、前回の実行 (`previous_runs`) も同じモデルと基準時刻の設定かを確かめることを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
    _write_manifest(tmp_path / other)
    latest = {
        "model_sha256": str(tmp_path / resumed),
        "reference_time_settings": {
            "reference_time": "2026-01-01T00:00:00Z",
            "attach_reference_time": True,
        },
    }
    _write_manifest(tmp_path / resumed, previous_runs=[{**latest, **previous}])
    shown = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")
    assert f"{message}の前回の実行" in shown
    _write_manifest(tmp_path / resumed, previous_runs=[latest])
    assert (
        main(
            [
                str(tmp_path / "fp32"),
                str(tmp_path / "int8"),
                "--steps",
                "first",
                "second",
            ]
        )
        == 0
    )


def test_main_requires_manifests_on_both_sides(tmp_path: Path) -> None:
    """`suite.json` が片方にしか無い場合は止まることを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
    _write_manifest(tmp_path / "fp32")
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")
    assert "suite.json" in message
    assert "片方" in message


def test_main_warns_when_manifests_are_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """両側に `suite.json` が無い場合は、検査を省いたことを結果の表示と保存先に書いて判定に進むことを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
    output = tmp_path / "report.txt"
    assert (
        main(
            [
                str(tmp_path / "fp32"),
                str(tmp_path / "int8"),
                "--steps",
                "first",
                "second",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    note = "suite.json が無いため、モデルと基準時刻の検査を省きました"
    assert note in capsys.readouterr().out
    assert note in output.read_text(encoding="utf-8")


def test_main_reports_missing_records_on_quantized_side(tmp_path: Path) -> None:
    """量子化側だけ記録が欠けている場合も、欠けた評価を示して止まることを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
    (tmp_path / "int8" / "second" / "records.jsonl").unlink()
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")
    assert "記録の無い評価" in message
    assert str(tmp_path / "int8" / "second") in message
    assert str(tmp_path / "fp32" / "second") not in message


def test_main_requires_records_for_every_item(tmp_path: Path) -> None:
    """両側の記録が同じように欠けていても、項目と記録の識別子が合わない評価があれば止まることを確かめる。"""
    records = _confident_mixed_records()
    items = "".join(json.dumps({"id": r["id"]}) + "\n" for r in records[40:])
    for name in ("fp32", "int8"):
        _write_records(tmp_path / name, "first", records[:40])
        _write_records(tmp_path / name, "second", records[40:60], items=items)
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8")
    assert "入力と記録の識別子が合いません" in message
    assert "second" in message
    assert "first" not in message


@pytest.mark.parametrize("case", ["確率の欠落", "Noul の正解が真偽値でない"])
def test_main_reports_malformed_records(tmp_path: Path, case: str) -> None:
    """記録の項目の欠けや型の違いも、例外のまま出さずに理由を示して止まることを確かめる。"""
    reference = _confident_mixed_records()
    quantized = [dict(r) for r in reference]
    if case == "確率の欠落":
        del quantized[0]["probabilities"]
    else:
        reference = [
            dict(r, label="yes") if r["type"] == "noul" else r for r in reference
        ]
        quantized = [dict(r) for r in reference]
    _write_suite(tmp_path / "fp32", reference)
    _write_suite(tmp_path / "int8", quantized)
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8", code=1)
    assert "記録を突き合わせられません" in message


def test_main_does_not_require_types_with_given_steps(tmp_path: Path) -> None:
    """評価を指定した場合は、3 つの型がそろわなくても、ほかの基準を満たせば合格にすることを確かめる。"""
    records = [r for r in _confident_mixed_records() if r["type"] != "noul"]
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
    assert (
        main(
            [
                str(tmp_path / "fp32"),
                str(tmp_path / "int8"),
                "--steps",
                "first",
                "second",
            ]
        )
        == 0
    )


@pytest.mark.parametrize("broken", ["items.jsonl", "records.jsonl", "suite.json"])
def test_main_reports_unreadable_suite_files(tmp_path: Path, broken: str) -> None:
    """一式の JSON が壊れている場合は、ファイルの場所を示して終了コード 1 で止まることを確かめる。"""
    records = _confident_mixed_records()
    for name in ("fp32", "int8"):
        _write_suite(tmp_path / name, records)
        _write_manifest(tmp_path / name)
    target = (
        tmp_path / "int8" / broken
        if broken == "suite.json"
        else tmp_path / "int8" / "second" / broken
    )
    target.write_text('{"id": "broken"\n', encoding="utf-8")
    if broken == "items.jsonl":
        # 両側の入力を同じに壊す。先に読む FP32 側の場所が示される。
        target = tmp_path / "fp32" / "second" / broken
        target.write_text('{"id": "broken"\n', encoding="utf-8")
    message = _run_main_and_get_message(tmp_path / "fp32", tmp_path / "int8", code=1)
    assert "読めません" in message
    assert str(target) in message


SUITE_STEPS = (
    "choice_conditions",
    "choice_key_styles",
    "choice_k",
    "choice_k_single",
    "perm_full_k8",
    "perm_full_k16",
    "perm_full_k32",
    "perm_none_k8",
    "perm_none_k16",
    "perm_none_k32",
    "perm_half_k8",
    "perm_half_k16",
    "perm_half_k32",
    "score_jsts",
    "score_business",
    "noul_question",
    "noul_state",
    "noul_partial",
    "noul_checklist",
    "ood_near",
    "ood_mid",
    "ood_far",
)
"""対照セット (`counterfactual`) を除く、評価一式の全評価の名前。"""


def test_main_defaults_to_suite_steps_without_counterfactual(tmp_path: Path) -> None:
    """評価の指定が無い場合は、対照セットを除く一式の全評価を読み、欠けていれば止まることを確かめる。"""
    records = _confident_mixed_records()
    _write_suite(tmp_path / "fp32", records)
    _write_suite(tmp_path / "int8", records)
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "fp32"), str(tmp_path / "int8")])
    assert error.value.code == 2
    message = str(error.value)
    first_line = message.splitlines()[0]
    assert first_line.startswith("記録の無い評価があります: ")
    listed = first_line.split(": ", 1)[1].rstrip("。").split(", ")
    expected = [
        str(tmp_path / side / name) for side in ("fp32", "int8") for name in SUITE_STEPS
    ]
    assert listed == expected


def test_main_requires_all_types_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """評価の指定が無い場合は、3 つの型の記録がそろわなければ不合格にすることを確かめる。"""
    records = [r for r in _confident_mixed_records() if r["type"] != "noul"]
    for directory in (tmp_path / "fp32", tmp_path / "int8"):
        for index, name in enumerate(SUITE_STEPS):
            _write_records(
                directory, name, [dict(r, id=f"{index}-{r['id']}") for r in records]
            )
    exit_code = main([str(tmp_path / "fp32"), str(tmp_path / "int8")])
    assert exit_code == 1
    assert "noul の記録がありません" in capsys.readouterr().out
