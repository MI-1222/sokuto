"""検証の分布指標 (`training.sft.validation_metrics`) のユニットテスト。

手計算で求めた値、評価ハーネス (`eval.harness.metrics`) との一致、バッチの分け方への不変性、
不正な入力の拒否、ホストへの転送回数を確かめる。
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

from eval.harness.metrics import (
    adaptive_bin_count,
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
)
from training.sft.validation_metrics import ValidationSampleCollector

ABS_TOLERANCE = 1e-6
"""ロジットを `log(確率)` から作る float32 の計算で許す、確率と指標の絶対誤差。"""

PARITY_TOLERANCE = 1e-5
"""評価ハーネス (float64) との一致で許す絶対誤差。入力のロジットは float32 である。"""


def make_batch(
    rows: list[list[float]],
    labels: list[int],
    question_types: list[str],
    width: int | None = None,
) -> dict[str, Any]:
    """確率の行から、コレクターに渡すバッチを作る。

    ロジットは `log(確率)` で、有効な行の softmax が元の確率に戻る。
    無効候補には大きな値を入れ、マスクで遮断されることも確かめる。

    Args:
        rows (list[list[float]]): 行ごとの有効候補の確率 (合計 1)。空の行は有効候補が 0 件。
        labels (list[int]): 行ごとの正解の添字。
        question_types (list[str]): 行ごとの質問種別。
        width (int | None): 候補の最大数。None なら最長の行にそろえる。

    Returns:
        dict[str, Any]: `add` に渡すキーワード引数。
    """
    columns = width if width is not None else max(len(row) for row in rows)
    logits = torch.full((len(rows), columns), 7.0)
    op_mask = torch.zeros((len(rows), columns), dtype=torch.bool)
    for index, row in enumerate(rows):
        if row:
            logits[index, : len(row)] = torch.log(torch.tensor(row))
            op_mask[index, : len(row)] = True
    return {
        "logits": logits,
        "labels": torch.tensor(labels, dtype=torch.long),
        "op_mask": op_mask,
        "question_types": question_types,
    }


def collect(*batches: dict[str, Any]) -> dict[str, float]:
    """バッチを順に加えて、指標を計算する。"""
    collector = ValidationSampleCollector()
    for batch in batches:
        collector.add(**batch)
    return collector.compute()


def random_rows(
    rng: np.random.Generator, count: int, width: int, sharpness: float = 2.0
) -> list[list[float]]:
    """ディリクレ分布から、幅が一定の確率の行を作る。"""
    return rng.dirichlet(np.full(width, sharpness), size=count).tolist()


def choice_records(rows: list[list[float]], labels: list[int]) -> list[dict[str, Any]]:
    """評価ハーネスに渡す Choice の記録を作る。候補名は `c0`、`c1`、... とする。"""
    return [
        {
            "id": f"choice-{index}",
            "type": "choice",
            "status": "ok",
            "candidates": [f"c{position}" for position in range(len(row))],
            "probabilities": row,
            "label": f"c{label}",
        }
        for index, (row, label) in enumerate(zip(rows, labels, strict=True))
    ]


def score_records(rows: list[list[float]], labels: list[int]) -> list[dict[str, Any]]:
    """評価ハーネスに渡す Score の記録を作る。"""
    return [
        {
            "id": f"score-{index}",
            "type": "score",
            "status": "ok",
            "candidates": [str(position) for position in range(len(row))],
            "probabilities": row,
            "label": label,
        }
        for index, (row, label) in enumerate(zip(rows, labels, strict=True))
    ]


def noul_records(rows: list[list[float]], labels: list[int]) -> list[dict[str, Any]]:
    """評価ハーネスに渡す Noul の記録を作る。ラベル 0 が真である。"""
    return [
        {
            "id": f"noul-{index}",
            "type": "noul",
            "status": "ok",
            "probability": row[0],
            "label": label == 0,
        }
        for index, (row, label) in enumerate(zip(rows, labels, strict=True))
    ]


# ---------------------------------------------------------------------------
# 手計算の値
# ---------------------------------------------------------------------------

SCORE_ROWS = [
    [0.7, 0.2, 0.1],
    [0.1, 0.8, 0.1],
    [0.1, 0.2, 0.7],
    [0.2, 0.6, 0.2],
]
SCORE_LABELS = [0, 1, 2, 2]


def test_choice_ece_matches_hand_computed_value_with_mixed_candidate_counts() -> None:
    """候補数の異なる 4 件の Choice で、`choice_ece` が手計算の 0.1 になることの確認。

    最大確率は 0.7、0.5、0.6、0.8 で平均 0.65、正解は 3 件で 0.75 である。
    件数 4 のビン数は 1 のため、ECE は |0.65 - 0.75| = 0.1 になる。
    行 1 は最大確率の候補が正解でない。行 2 は 2 候補で、無効な位置に大きなロジットを持つ。
    """
    rows = [[0.7, 0.2, 0.1], [0.5, 0.3, 0.2], [0.6, 0.4], [0.1, 0.8, 0.1]]

    metrics = collect(make_batch(rows, [0, 1, 0, 1], ["choice"] * 4, width=3))

    assert metrics["choice_ece"] == pytest.approx(0.1, abs=ABS_TOLERANCE)


def test_choice_ece_uses_bin_count_derived_from_sample_count() -> None:
    """40 件の Choice で、ビン数が 2 になり、`choice_ece` が 0.2 になることの確認。

    確信度 0.6 の 20 件 (先頭 12 件が正解) と、確信度 0.9 の 20 件 (先頭 10 件が正解) である。
    2 ビンなら 0.5 * 0 + 0.5 * 0.4 = 0.2、10 ビンなら 0.48 になり、区別できる。
    """
    rows = [[0.6, 0.4]] * 20 + [[0.9, 0.1]] * 20
    labels = [0] * 12 + [1] * 8 + [0] * 10 + [1] * 10

    metrics = collect(make_batch(rows, labels, ["choice"] * 40))

    assert adaptive_bin_count(40) == 2
    assert metrics["choice_ece"] == pytest.approx(0.2, abs=ABS_TOLERANCE)


def test_score_metrics_match_hand_computed_values() -> None:
    """3 段階の Score 4 件で、QWK、正規化 MAE、正規化 RPS、ECE が手計算の値になることの確認。

    - QWK: 予測 [0, 1, 2, 1]、正解 [0, 1, 2, 2] で、1 - 0.25 / 1.25 = 0.8。
    - 正規化 MAE: 期待値 [0.4, 1.0, 1.6, 1.0] との絶対誤差の平均 0.45 を K - 1 = 2 で割った 0.225。
    - 正規化 RPS: 行ごとの 0.10、0.02、0.10、0.68 の平均 0.225 を K - 1 = 2 で割った 0.1125。
    - ECE: 件数 4 のビン数 1 で、段階ごとの 0.025、0.2、0.225 の平均 0.15。
    """
    metrics = collect(make_batch(SCORE_ROWS, SCORE_LABELS, ["score"] * 4))

    assert metrics["score_qwk"] == pytest.approx(0.8, abs=ABS_TOLERANCE)
    assert metrics["score_mae_normalized"] == pytest.approx(0.225, abs=ABS_TOLERANCE)
    assert metrics["score_normalized_rps"] == pytest.approx(0.1125, abs=ABS_TOLERANCE)
    assert metrics["score_ece"] == pytest.approx(0.15, abs=ABS_TOLERANCE)


def test_score_diagnostics_match_hand_computed_values() -> None:
    """3 段階の Score 4 件で、予測の標準偏差と、最大確率の段階と期待値の乖離が手計算の値になることの確認。

    - 標準偏差 (段階の幅): 行ごとに sqrt(0.44)、sqrt(0.2)、sqrt(0.44)、sqrt(0.4) の平均。
    - 乖離: 期待値 [0.4, 1.0, 1.6, 1.0] と最大確率の段階 [0, 1, 2, 1] の絶対差 [0.4, 0, 0.4, 0] の平均 0.2。
    """
    metrics = collect(make_batch(SCORE_ROWS, SCORE_LABELS, ["score"] * 4))

    expected_std = (2 * math.sqrt(0.44) + math.sqrt(0.2) + math.sqrt(0.4)) / 4
    assert metrics["score_predictive_std"] == pytest.approx(
        expected_std, abs=ABS_TOLERANCE
    )
    assert metrics["score_argmax_expectation_gap"] == pytest.approx(
        0.2, abs=ABS_TOLERANCE
    )


def test_score_diagnostics_separate_bimodal_from_unimodal_distributions() -> None:
    """期待値が同じでも、二峰の分布の乖離が大きく、単峰の分布の乖離が 0 になることの確認。

    二峰 (0.5, 0.1, 0.4) の期待値は 0.9 で、最大確率の段階 0 から 0.9 離れる。
    単峰 (0.1, 0.8, 0.1) の期待値は 1.0 で、最大確率の段階 1 と一致する。
    """
    bimodal = collect(make_batch([[0.5, 0.1, 0.4]] * 3, [0, 2, 1], ["score"] * 3))
    unimodal = collect(make_batch([[0.1, 0.8, 0.1]] * 3, [0, 2, 1], ["score"] * 3))

    assert bimodal["score_argmax_expectation_gap"] == pytest.approx(
        0.9, abs=ABS_TOLERANCE
    )
    assert unimodal["score_argmax_expectation_gap"] == pytest.approx(
        0.0, abs=ABS_TOLERANCE
    )
    assert bimodal["score_predictive_std"] > unimodal["score_predictive_std"]


def test_noul_metrics_match_hand_computed_values() -> None:
    """5 件の Noul で、AUC と ECE が手計算の値になることの確認。

    真の確率は [0.9, 0.8, 0.3, 0.2, 0.6]、ラベルは [真, 偽, 真, 偽, 真] とする。
    - AUC: 陽性 {0.9, 0.3, 0.6} と陰性 {0.8, 0.2} の 6 組のうち 4 組で陽性が上で 4 / 6。
    - ECE: 件数 5 のビン数 1 で、真の確率の平均 0.56 と真の割合 0.6 の差 0.04。
    """
    rows = [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8], [0.6, 0.4]]

    metrics = collect(make_batch(rows, [0, 1, 0, 1, 0], ["noul"] * 5))

    assert metrics["noul_auc"] == pytest.approx(4 / 6, abs=ABS_TOLERANCE)
    assert metrics["noul_ece"] == pytest.approx(0.04, abs=ABS_TOLERANCE)


def test_noul_auc_is_omitted_when_only_one_class_exists() -> None:
    """正解がすべて真の Noul では、AUC を出さず、ECE だけを出すことの確認。

    真の確率 [0.9, 0.6] の平均 0.75 と、真の割合 1.0 の差 0.25 が ECE になる。
    """
    rows = [[0.9, 0.1], [0.6, 0.4]]

    metrics = collect(make_batch(rows, [0, 0], ["noul"] * 2))

    assert "noul_auc" not in metrics
    assert metrics["noul_ece"] == pytest.approx(0.25, abs=ABS_TOLERANCE)


def test_score_qwk_is_omitted_when_every_label_and_prediction_share_one_stage() -> None:
    """正解と予測がすべて同じ段階の Score では、QWK を出さず、他の指標を出すことの確認。"""
    rows = [[0.9, 0.1], [0.8, 0.2]]

    metrics = collect(make_batch(rows, [0, 0], ["score"] * 2))

    assert "score_qwk" not in metrics
    assert metrics["score_mae_normalized"] == pytest.approx(0.15, abs=ABS_TOLERANCE)


def test_collect_returns_nothing_for_absent_types() -> None:
    """サンプルの無い型の指標は含まれず、何も集めていなければ空の辞書になることの確認。"""
    assert ValidationSampleCollector().compute() == {}

    choice_only = collect(make_batch([[0.6, 0.4]], [0], ["choice"]))

    assert set(choice_only) == {"choice_ece"}


# ---------------------------------------------------------------------------
# 評価ハーネスとの一致
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("count", [7, 45, 100], ids=["bins-1", "bins-2", "bins-5"])
def test_choice_ece_matches_evaluation_harness(count: int) -> None:
    """候補数の混ざった Choice で、`choice_ece` が評価ハーネスと一致することの確認。

    ビン数が件数で変わる 3 通り (1、2、5) で比べる。ハーネス側のビン数は同じ規則で与える。
    """
    rng = np.random.default_rng(10 + count)
    widths = rng.integers(2, 6, size=count).tolist()
    rows = [random_rows(rng, 1, width)[0] for width in widths]
    labels = [int(rng.integers(0, width)) for width in widths]

    metrics = collect(make_batch(rows, labels, ["choice"] * count, width=5))

    expected = compute_choice_metrics(
        choice_records(rows, labels), num_bins=adaptive_bin_count(count)
    )
    assert metrics["choice_ece"] == pytest.approx(
        expected.adaptive_ece, abs=PARITY_TOLERANCE
    )


@pytest.mark.parametrize("count", [30, 130], ids=["bins-1", "bins-6"])
def test_score_metrics_match_evaluation_harness(count: int) -> None:
    """5 段階の Score で、4 つの指標が評価ハーネスと一致することの確認。"""
    rng = np.random.default_rng(20 + count)
    rows = random_rows(rng, count, 5, sharpness=1.0)
    labels = rng.integers(0, 5, size=count).tolist()

    metrics = collect(make_batch(rows, labels, ["score"] * count))

    expected = compute_score_metrics(
        score_records(rows, labels), num_bins=adaptive_bin_count(count)
    )
    assert expected.qwk is not None
    assert metrics["score_qwk"] == pytest.approx(expected.qwk, abs=PARITY_TOLERANCE)
    assert metrics["score_mae_normalized"] == pytest.approx(
        expected.mae / 4, abs=PARITY_TOLERANCE
    )
    assert metrics["score_normalized_rps"] == pytest.approx(
        expected.normalized_rps, abs=PARITY_TOLERANCE
    )
    assert metrics["score_ece"] == pytest.approx(
        expected.mean_stage_ece, abs=PARITY_TOLERANCE
    )


@pytest.mark.parametrize("count", [30, 130], ids=["bins-1", "bins-6"])
def test_score_diagnostics_match_evaluation_harness(count: int) -> None:
    """5 段階の Score で、予測の標準偏差と乖離が評価ハーネスと一致することの確認。"""
    rng = np.random.default_rng(70 + count)
    rows = random_rows(rng, count, 5, sharpness=0.5)
    labels = rng.integers(0, 5, size=count).tolist()

    metrics = collect(make_batch(rows, labels, ["score"] * count))

    expected = compute_score_metrics(
        score_records(rows, labels), num_bins=adaptive_bin_count(count)
    )
    assert metrics["score_predictive_std"] == pytest.approx(
        expected.mean_predictive_std, abs=PARITY_TOLERANCE
    )
    assert metrics["score_argmax_expectation_gap"] == pytest.approx(
        expected.mean_argmax_expectation_gap, abs=PARITY_TOLERANCE
    )


@pytest.mark.parametrize("count", [30, 130], ids=["bins-1", "bins-6"])
def test_noul_metrics_match_evaluation_harness(count: int) -> None:
    """Noul の AUC と ECE が、評価ハーネスと一致することの確認。"""
    rng = np.random.default_rng(30 + count)
    rows = random_rows(rng, count, 2, sharpness=0.7)
    labels = rng.integers(0, 2, size=count).tolist()

    metrics = collect(make_batch(rows, labels, ["noul"] * count))

    expected = compute_noul_metrics(
        noul_records(rows, labels), num_bins=adaptive_bin_count(count)
    )
    assert expected.auc is not None
    assert metrics["noul_auc"] == pytest.approx(expected.auc, abs=PARITY_TOLERANCE)
    assert metrics["noul_ece"] == pytest.approx(
        expected.adaptive_ece, abs=PARITY_TOLERANCE
    )


def test_score_metrics_are_count_weighted_means_over_stage_counts() -> None:
    """段階数の異なる Score が、段階数ごとに計算した値の、件数で重みを付けた平均になることの確認。

    5 段階の 40 件と、3 段階の 20 件を混ぜる。ビン数は、段階数ごとの件数で決まる (2 と 1)。
    各グループの値は評価ハーネスで求める。
    """
    rng = np.random.default_rng(41)
    rows_five = random_rows(rng, 40, 5, sharpness=1.0)
    labels_five = rng.integers(0, 5, size=40).tolist()
    rows_three = random_rows(rng, 20, 3, sharpness=1.0)
    labels_three = rng.integers(0, 3, size=20).tolist()
    # 段階数の異なる行を、同じバッチで交互に並べる。
    batch = make_batch(
        rows_five[:20] + rows_three + rows_five[20:],
        labels_five[:20] + labels_three + labels_five[20:],
        ["score"] * 60,
        width=5,
    )

    metrics = collect(batch)

    five = compute_score_metrics(
        score_records(rows_five, labels_five), num_bins=adaptive_bin_count(40)
    )
    three = compute_score_metrics(
        score_records(rows_three, labels_three), num_bins=adaptive_bin_count(20)
    )
    assert five.qwk is not None and three.qwk is not None
    assert metrics["score_qwk"] == pytest.approx(
        (40 * five.qwk + 20 * three.qwk) / 60, abs=PARITY_TOLERANCE
    )
    assert metrics["score_mae_normalized"] == pytest.approx(
        (40 * five.mae / 4 + 20 * three.mae / 2) / 60, abs=PARITY_TOLERANCE
    )
    assert metrics["score_normalized_rps"] == pytest.approx(
        (40 * five.normalized_rps + 20 * three.normalized_rps) / 60,
        abs=PARITY_TOLERANCE,
    )
    assert metrics["score_ece"] == pytest.approx(
        (40 * five.mean_stage_ece + 20 * three.mean_stage_ece) / 60,
        abs=PARITY_TOLERANCE,
    )


def test_score_diagnostics_are_count_weighted_means_over_stage_counts() -> None:
    """段階数の異なる Score の診断値が、段階数ごとの値の、件数で重みを付けた平均になることの確認。

    値は段階の幅の単位のまま平均する (K - 1 で割らない)。
    5 段階の 40 件と、3 段階の 20 件を、同じバッチで交互に並べる。
    """
    rng = np.random.default_rng(81)
    rows_five = random_rows(rng, 40, 5, sharpness=0.5)
    labels_five = rng.integers(0, 5, size=40).tolist()
    rows_three = random_rows(rng, 20, 3, sharpness=0.5)
    labels_three = rng.integers(0, 3, size=20).tolist()
    batch = make_batch(
        rows_five[:20] + rows_three + rows_five[20:],
        labels_five[:20] + labels_three + labels_five[20:],
        ["score"] * 60,
        width=5,
    )

    metrics = collect(batch)

    five = compute_score_metrics(score_records(rows_five, labels_five))
    three = compute_score_metrics(score_records(rows_three, labels_three))
    assert metrics["score_predictive_std"] == pytest.approx(
        (40 * five.mean_predictive_std + 20 * three.mean_predictive_std) / 60,
        abs=PARITY_TOLERANCE,
    )
    assert metrics["score_argmax_expectation_gap"] == pytest.approx(
        (40 * five.mean_argmax_expectation_gap + 20 * three.mean_argmax_expectation_gap)
        / 60,
        abs=PARITY_TOLERANCE,
    )


def test_score_qwk_average_skips_groups_where_it_is_undefined() -> None:
    """QWK が定義できない段階数のグループを、QWK の平均から除くことの確認。

    5 段階の 30 件は QWK が定義できる。2 段階の 2 件は正解と予測が同じ段階で、QWK が定義できない。
    ほかの指標は、2 つのグループの件数で重みを付けて平均する。
    """
    rng = np.random.default_rng(42)
    rows_five = random_rows(rng, 30, 5, sharpness=1.0)
    labels_five = rng.integers(0, 5, size=30).tolist()
    rows_two = [[0.9, 0.1], [0.8, 0.2]]
    batch = make_batch(
        rows_five + rows_two, labels_five + [0, 0], ["score"] * 32, width=5
    )

    metrics = collect(batch)

    five = compute_score_metrics(
        score_records(rows_five, labels_five), num_bins=adaptive_bin_count(30)
    )
    two = compute_score_metrics(
        score_records(rows_two, [0, 0]), num_bins=adaptive_bin_count(2)
    )
    assert five.qwk is not None
    assert two.qwk is None
    assert metrics["score_qwk"] == pytest.approx(five.qwk, abs=PARITY_TOLERANCE)
    assert metrics["score_mae_normalized"] == pytest.approx(
        (30 * five.mae / 4 + 2 * two.mae / 1) / 32, abs=PARITY_TOLERANCE
    )


# ---------------------------------------------------------------------------
# 集め方への不変性
# ---------------------------------------------------------------------------


def _mixed_type_inputs() -> tuple[list[list[float]], list[int], list[str]]:
    """型の混ざった 60 件の確率、正解、質問種別を作る。行の位置と型が対応しない並びである。"""
    rng = np.random.default_rng(50)
    pattern = ["choice", "score", "noul", "choice", "noul", "score"]
    types = (pattern * 10)[:60]
    rows: list[list[float]] = []
    labels: list[int] = []
    for question_type in types:
        width = {"choice": 4, "score": 5, "noul": 2}[question_type]
        rows.append(random_rows(rng, 1, width)[0])
        labels.append(int(rng.integers(0, width)))
    return rows, labels, types


def test_collect_separates_types_in_mixed_batch() -> None:
    """型が交互に並ぶ 1 バッチで、型ごとの指標が型別に集めた値と一致することの確認。"""
    rows, labels, types = _mixed_type_inputs()

    mixed = collect(make_batch(rows, labels, types, width=5))

    expected: dict[str, float] = {}
    for question_type in ("choice", "score", "noul"):
        indices = [i for i, t in enumerate(types) if t == question_type]
        expected.update(
            collect(
                make_batch(
                    [rows[i] for i in indices],
                    [labels[i] for i in indices],
                    [question_type] * len(indices),
                )
            )
        )
    assert set(mixed) == set(expected)
    for name, value in expected.items():
        assert mixed[name] == pytest.approx(value, abs=PARITY_TOLERANCE), name


def test_collect_is_invariant_to_batch_split_and_batch_width() -> None:
    """バッチの分け方と、バッチごとの候補数の最大が違っても、同じ指標になることの確認。"""
    rows, labels, types = _mixed_type_inputs()
    single = collect(make_batch(rows, labels, types, width=5))

    split = collect(
        make_batch(rows[:17], labels[:17], types[:17], width=5),
        make_batch(rows[17:18], labels[17:18], types[17:18], width=6),
        make_batch(rows[18:], labels[18:], types[18:], width=5),
    )

    assert set(split) == set(single)
    for name, value in single.items():
        assert split[name] == pytest.approx(value, abs=PARITY_TOLERANCE), name


def test_compute_does_not_change_collected_samples() -> None:
    """`compute` を 2 回呼んでも、同じ値になることの確認。"""
    collector = ValidationSampleCollector()
    collector.add(**make_batch(SCORE_ROWS, SCORE_LABELS, ["score"] * 4))

    assert collector.compute() == collector.compute()


def test_collect_treats_unknown_question_type_as_choice() -> None:
    """未知の質問種別が、損失と同じく Choice として集められることの確認。"""
    rows = [[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]]

    unknown = collect(make_batch(rows, [0, 1], ["unknown", "other"]))
    choice = collect(make_batch(rows, [0, 1], ["choice", "choice"]))

    assert unknown == choice
    assert set(unknown) == {"choice_ece"}


def test_collect_skips_rows_without_valid_candidates_and_single_stage_scores() -> None:
    """有効候補が 0 件の Choice の行と、1 段階の Score の行が、指標の対象から除かれることの確認。

    除いた行が、4 件の Score の値 (手計算の値) を変えないことを確かめる。
    """
    rows = [*SCORE_ROWS, [], [1.0]]
    labels = [*SCORE_LABELS, 0, 0]
    types = ["score"] * 4 + ["choice", "score"]

    metrics = collect(make_batch(rows, labels, types, width=3))

    assert "choice_ece" not in metrics
    assert metrics["score_qwk"] == pytest.approx(0.8, abs=ABS_TOLERANCE)
    assert metrics["score_mae_normalized"] == pytest.approx(0.225, abs=ABS_TOLERANCE)


def test_score_diagnostics_exclude_single_stage_rows() -> None:
    """1 段階の Score の行 (標準偏差も乖離も 0) が、診断値の平均を薄めないことの確認。"""
    rows = [*SCORE_ROWS, [1.0], [1.0]]
    labels = [*SCORE_LABELS, 0, 0]

    with_single = collect(make_batch(rows, labels, ["score"] * 6, width=3))
    without = collect(make_batch(SCORE_ROWS, SCORE_LABELS, ["score"] * 4))

    assert with_single["score_predictive_std"] == pytest.approx(
        without["score_predictive_std"], abs=ABS_TOLERANCE
    )
    assert with_single["score_argmax_expectation_gap"] == pytest.approx(
        0.2, abs=ABS_TOLERANCE
    )


def test_collect_does_not_report_score_diagnostics_for_other_types() -> None:
    """Choice と Noul だけのバッチでは、Score の診断値を出さないことの確認。"""
    metrics = collect(
        make_batch([[0.6, 0.3, 0.1]], [0], ["choice"]),
        make_batch([[0.7, 0.3]], [0], ["noul"]),
    )

    assert "score_predictive_std" not in metrics
    assert "score_argmax_expectation_gap" not in metrics


def test_collect_accepts_bfloat16_logits_and_computes_in_float32() -> None:
    """bf16 のロジットが、float32 に直した値と同じ指標になることの確認。"""
    batch = make_batch(SCORE_ROWS, SCORE_LABELS, ["score"] * 4)
    low_precision = {**batch, "logits": batch["logits"].to(torch.bfloat16)}
    widened = {**batch, "logits": low_precision["logits"].float()}

    assert collect(low_precision) == collect(widened)


def test_collect_propagates_nan_logits_as_nan_metrics_without_raising() -> None:
    """ロジットに NaN があっても例外にならず、その型の指標が NaN になることの確認。

    NaN の指標は `is_improvement` で改善とみなされないため、学習は止まらない。
    """
    batch = make_batch([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]], [0, 1, 0], ["noul"] * 3)
    batch["logits"][0, 0] = float("nan")

    metrics = collect(batch)

    assert np.isnan(metrics["noul_ece"])


# ---------------------------------------------------------------------------
# 不正な入力
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "labels", "types", "message"),
    [
        ([[0.6, 0.4, 0.0001]], [3], ["choice"], "正解"),
        ([[0.6, 0.4]], [-1], ["choice"], "正解"),
        ([[0.6, 0.4]], [2], ["score"], "正解"),
        ([[0.5, 0.3, 0.2]], [0], ["noul"], "2 件"),
        ([[0.6, 0.4]], [2], ["noul"], "正解"),
    ],
    ids=[
        "choice-label-equal-to-count",
        "choice-negative-label",
        "score-label-equal-to-count",
        "noul-with-three-candidates",
        "noul-label-two",
    ],
)
def test_add_rejects_invalid_rows(
    rows: list[list[float]], labels: list[int], types: list[str], message: str
) -> None:
    """正解の範囲外と、候補数の合わない Noul が、ValueError で拒否されることの確認。"""
    collector = ValidationSampleCollector()
    batch = make_batch(rows, labels, types)

    with pytest.raises(ValueError, match=message):
        collector.add(**batch)
        collector.compute()


def test_add_rejects_question_types_shorter_than_batch() -> None:
    """質問種別がバッチより短い場合に、ValueError になることの確認。"""
    collector = ValidationSampleCollector()
    batch = make_batch([[0.6, 0.4], [0.3, 0.7]], [0, 1], ["choice", "choice"])
    batch["question_types"] = ["choice"]

    with pytest.raises(ValueError, match="質問種別"):
        collector.add(**batch)


# ---------------------------------------------------------------------------
# ホストへの転送
# ---------------------------------------------------------------------------


@pytest.fixture
def transfer_counter(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """テンソルからホストへ値を取り出す呼び出しの回数を数えるフィクスチャ。"""
    counter = {"count": 0}
    for name in ("item", "tolist", "__bool__", "__int__", "__float__", "cpu"):
        original = getattr(Tensor, name)

        def wrapper(
            self: Tensor,
            *args: Any,
            _original: Callable[..., Any] = original,
            **kwargs: Any,
        ) -> Any:
            counter["count"] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Tensor, name, wrapper)
    return counter


def test_add_host_transfers_do_not_grow_with_batch_size(
    transfer_counter: dict[str, int],
) -> None:
    """バッチの大きさ 4 と 64 で、転送の回数が同じで、1 回であることの確認。"""

    def count(batch_size: int) -> int:
        rng = np.random.default_rng(60)
        types = (["choice", "score", "noul"] * batch_size)[:batch_size]
        rows = [
            random_rows(rng, 1, {"choice": 4, "score": 5, "noul": 2}[kind])[0]
            for kind in types
        ]
        batch = make_batch(rows, [0] * batch_size, types, width=5)
        collector = ValidationSampleCollector()
        transfer_counter["count"] = 0
        collector.add(**batch)
        return transfer_counter["count"]

    small = count(4)
    large = count(64)

    assert small == large, (
        f"転送の回数がバッチの大きさで変わった: 4 件={small}、64 件={large}。"
    )
    assert large == 1, f"転送の回数が 1 回でない: {large}。"
