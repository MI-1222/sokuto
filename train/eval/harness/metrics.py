"""型ごとの評価指標を計算するモジュール。

`eval.harness.collect_model_outputs` が保存した JSONL の記録を入力にして、
Choice、Score、Noul の指標と、選択的分類の指標を計算する。
確率は収集時点で温度が適用済みの値をそのまま使い、このモジュールでは再較正しない。

記録に期待する項目は次のとおり。

    - `status`: `"ok"` 以外の記録は、指標の対象から除く。
    - `type`: `"choice"`、`"score"`、`"noul"` のいずれか。
    - `label`: 正解。`None` の記録は、指標の対象から除く。
    - Choice / Score: `candidates` (候補名の列) と `probabilities` (同じ順序の確率)。
    - Noul: `probability` (真である確率)。

`label` の形式は型ごとに次のとおり。

    - Choice: 正解の候補名。`candidates` に含まれる必要がある。
    - Score: 正解の段階を表す、0 から始まる整数の添字。
    - Noul: 真偽値 (`bool`)。

各関数の結果には、集計に使った件数 (`count`) と、除外した件数 (`skipped`) を含める。
Choice の指標は、候補数が異なる記録が混ざっていてもよい。
Score の指標は、段階数が記録間で同一であることを要求する。
段階数が異なる記録は、呼び出し側で分けてから渡す。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

DEFAULT_NUM_BINS = 10
"""Adaptive ECE のビン数の既定値。"""

DEFAULT_MIN_SAMPLES_PER_BIN = 20
"""件数に合わせて ECE のビン数を決めるときの、1 ビンあたりの最小の件数。"""

DEFAULT_TARGET_ACCURACIES: tuple[float, ...] = (0.95, 0.98)
"""選択的分類で、自動実行率を求める選択精度の既定値。"""

NOUL_TRUE_THRESHOLD = 0.5
"""Noul を真と判定する確率の下限。ちょうど 0.5 は真とする。ランタイムの真偽の判定と同じ。"""

PROBABILITY_FLOOR = 1e-12
"""NLL の計算で、確率の対数を取る前に下限として適用する値。"""

FloatArray = NDArray[np.float64]
"""浮動小数点の 1 次元または 2 次元の配列。"""

OutcomeArray = Sequence[float] | FloatArray | NDArray[np.bool_]
"""事象の発生を 1 / 0 または真偽で表した列。"""


@dataclass(frozen=True)
class ChoiceMetrics:
    """Choice の指標。

    Attributes:
        count (int): 集計に使った件数。
        skipped (int): 失敗または正解なしのため除外した件数。
        accuracy (float): 最大確率の候補が正解と一致した割合。
        adaptive_ece (float): 最大確率に対する、等頻度ビンの期待較正誤差。
        brier (float): 多クラスの Brier スコア。0 が最良で、最大は 2。
        nll (float): 正解候補の確率の負の対数尤度の平均。
        signed_calibration_error (float): 最大確率の平均から正解率を引いた値。
            正は過信、負は自信不足を表す。
    """

    count: int
    skipped: int
    accuracy: float
    adaptive_ece: float
    brier: float
    nll: float
    signed_calibration_error: float


@dataclass(frozen=True)
class ScoreMetrics:
    """Score の指標。

    段階の添字は 0 から始まり、期待値は添字の確率加重平均とする。

    Attributes:
        count (int): 集計に使った件数。
        skipped (int): 失敗または正解なしのため除外した件数。
        num_stages (int): 段階数 M。
        qwk (float | None): 最大確率の段階と正解の、二次重み付きカッパ。
            全記録が単一の段階に揃い、分母が 0 になる場合は None。
        mae (float): 期待値と正解の絶対誤差の平均。
        spearman (float | None): 期待値と正解の Spearman 順位相関。
            どちらかが定数で定義できない場合は None。
        normalized_rps (float): 累積確率の二乗誤差を M - 1 で割った RPS の平均。
        stage_ece (tuple[float, ...]): 段階 k の確率 p_k を「正解が k である」確率とみなした、
            段階ごとの二値 Adaptive ECE。
        mean_stage_ece (float): `stage_ece` の平均。
        mean_predictive_std (float): 予測分布の標準偏差の平均。
        mean_argmax_expectation_gap (float): 最大確率の段階と期待値の絶対差の平均。
            二峰性の目安で、大きいほど期待値が最頻段階から離れている。
    """

    count: int
    skipped: int
    num_stages: int
    qwk: float | None
    mae: float
    spearman: float | None
    normalized_rps: float
    stage_ece: tuple[float, ...]
    mean_stage_ece: float
    mean_predictive_std: float
    mean_argmax_expectation_gap: float


@dataclass(frozen=True)
class NoulMetrics:
    """Noul の指標。

    Attributes:
        count (int): 集計に使った件数。
        skipped (int): 失敗または正解なしのため除外した件数。
        accuracy (float): 真である確率が 0.5 以上なら真と判定したときの正解率。
        auc (float | None): 真である確率による ROC 曲線下面積。正解が片方の値だけの場合は None。
        adaptive_ece (float): 真である確率に対する、等頻度ビンの二値期待較正誤差。
        bias (float): 真である確率の平均から、正解における真の割合を引いた値。
            正は真に、負は偽に寄っていることを表す。
        positive_rate (float): 正解における真の割合。
    """

    count: int
    skipped: int
    accuracy: float
    auc: float | None
    adaptive_ece: float
    bias: float
    positive_rate: float


@dataclass(frozen=True)
class OperatingPoint:
    """目標の選択精度に対する、自動実行の動作点。

    Attributes:
        target_accuracy (float): 目標の選択精度。
        coverage (float): 選択精度が目標以上になる最大の自動実行率。達成できない場合は 0.0。
        accuracy (float | None): その動作点での選択精度。達成できない場合は None。
        threshold (float | None): その動作点の確信度の下限。達成できない場合は None。
    """

    target_accuracy: float
    coverage: float
    accuracy: float | None
    threshold: float | None


@dataclass(frozen=True)
class SelectiveMetrics:
    """選択的分類の指標。

    確信度が高い順に自動実行し、残りを委譲する運用を、評価データ上で近似する。
    確信度は Choice が最大確率、Score が最大確率の段階の確率、Noul が max(p, 1 - p) である。
    正誤は、最大確率の候補 (Noul は 0.5 以上で真) が正解と一致したかで決める。
    閾値は評価データから選ぶため、統計的な保証は持たない。

    Attributes:
        count (int): 集計に使った件数。
        skipped (int): 失敗または正解なしのため除外した件数。
        error_rate (float): 全件を自動実行した場合の誤り率。
        aurc (float): リスク・網羅率曲線の下の面積。小さいほど良い。
        operating_points (tuple[OperatingPoint, ...]): 目標の選択精度ごとの動作点。
    """

    count: int
    skipped: int
    error_rate: float
    aurc: float
    operating_points: tuple[OperatingPoint, ...]


def load_records(path: Path) -> list[dict[str, Any]]:
    """収集済みの JSONL から記録を読み込む。空行は読み飛ばす。

    Args:
        path (Path): `eval.harness.collect_model_outputs` の出力 JSONL。

    Returns:
        list[dict[str, Any]]: ファイルの記載順の記録。

    Raises:
        ValueError: JSON として解析できない行がある場合。
        TypeError: オブジェクトではない行がある場合。
    """
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"{line_number} 行目を JSON として解析できません: {err}。"
                ) from err
            if not isinstance(record, dict):
                raise TypeError(f"{line_number} 行目がオブジェクトではありません。")
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# 基本の指標
# ---------------------------------------------------------------------------


def adaptive_ece(
    confidences: Sequence[float] | FloatArray,
    outcomes: OutcomeArray,
    num_bins: int = DEFAULT_NUM_BINS,
) -> float:
    """等頻度ビンの期待較正誤差を計算する。

    確信度の昇順に並べ、各ビンの件数がほぼ等しくなるよう `num_bins` 個に分ける。
    ビンごとに「確信度の平均」と「結果の平均」の絶対差を求め、件数で重みづけして足す。
    確信度が同じ値の記録は、並べ替えの安定性により入力順で分かれる。

    Args:
        confidences (Sequence[float] | FloatArray): 事象が起きる確率 `[num_samples]`。
        outcomes (OutcomeArray): 事象が起きたら 1、起きなければ 0 `[num_samples]`。
        num_bins (int): ビン数。件数より多い場合は件数に切り詰める。

    Returns:
        float: 期待較正誤差 (0.0 から 1.0)。

    Raises:
        ValueError: 長さが一致しない、空である、または `num_bins` が 1 未満の場合。
    """
    probabilities = np.asarray(confidences, dtype=np.float64)
    results = np.asarray(outcomes, dtype=np.float64)
    if probabilities.shape != results.shape or probabilities.ndim != 1:
        raise ValueError(
            "confidences と outcomes は同じ長さの 1 次元配列にする必要があります: "
            f"{probabilities.shape} と {results.shape}。"
        )
    if probabilities.size == 0:
        raise ValueError("件数が 0 のため、ECE を計算できません。")
    if num_bins < 1:
        raise ValueError(f"num_bins は 1 以上にする必要があります: {num_bins}。")

    order = np.argsort(probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    sorted_results = results[order]
    total = probabilities.size
    ece = 0.0
    for bin_index in np.array_split(np.arange(total), min(num_bins, total)):
        gap = abs(
            float(sorted_probabilities[bin_index].mean())
            - float(sorted_results[bin_index].mean())
        )
        ece += bin_index.size / total * gap
    return ece


def adaptive_bin_count(
    count: int,
    max_bins: int = DEFAULT_NUM_BINS,
    min_samples_per_bin: int = DEFAULT_MIN_SAMPLES_PER_BIN,
) -> int:
    """件数に合わせて、ECE のビン数を決める。

    1 ビンあたりの件数が `min_samples_per_bin` を下回らないよう、`count // min_samples_per_bin` を
    ビン数とし、1 以上 `max_bins` 以下に収める。件数の少ない型で、ビンごとの平均が 1 件の揺れに
    左右されることを避ける。

    Args:
        count (int): 指標に使うサンプルの件数。
        max_bins (int): ビン数の上限。
        min_samples_per_bin (int): 1 ビンあたりの最小の件数。

    Returns:
        int: ビン数 (1 以上 `max_bins` 以下)。

    Raises:
        ValueError: `count`、`max_bins`、`min_samples_per_bin` のいずれかが 1 未満の場合。
    """
    for name, value in (
        ("count", count),
        ("max_bins", max_bins),
        ("min_samples_per_bin", min_samples_per_bin),
    ):
        if value < 1:
            raise ValueError(f"{name} は 1 以上にする必要があります: {value}。")
    return max(1, min(max_bins, count // min_samples_per_bin))


def normalized_rps(probabilities: FloatArray, labels: NDArray[np.int64]) -> float:
    """累積確率の二乗誤差から求める、正規化した Ranked Probability Score の平均を計算する。

    Mathematical Specification:
    $$\\text{RPS} = \\frac{1}{M-1}\\sum_{k=0}^{M-2}(F_k - \\mathbb{1}[y \\le k])^2$$

    Args:
        probabilities (FloatArray): 段階の確率 `[num_samples, num_stages]`。
        labels (NDArray[np.int64]): 正解の段階の添字 `[num_samples]`。

    Returns:
        float: RPS の平均 (0.0 から 1.0)。0 が最良。

    Raises:
        ValueError: 段階数が 2 未満の場合。
    """
    num_stages = probabilities.shape[1]
    if num_stages < 2:
        raise ValueError(f"RPS には 2 段階以上が必要です: {num_stages}。")
    cumulative = np.cumsum(probabilities, axis=1)[:, :-1]
    stage_indices = np.arange(num_stages - 1)
    reached = (labels[:, None] <= stage_indices[None, :]).astype(np.float64)
    return float(((cumulative - reached) ** 2).sum(axis=1).mean() / (num_stages - 1))


def mean_predictive_std(probabilities: FloatArray) -> float:
    """Score の予測分布の標準偏差を、サンプル平均で計算する。

    段階の添字 (0 から始まる) を値とみなし、サンプルごとの標準偏差を求めて平均する。
    単位は段階の幅である。丸め誤差で分散が僅かに負になる場合は、0 で下限を取る。

    Mathematical Specification:
    $$\\sigma = \\sqrt{\\sum_k p_k k^2 - \\left(\\sum_k p_k k\\right)^2}$$

    Args:
        probabilities (FloatArray): 段階の確率 `[num_samples, num_stages]`。

    Returns:
        float: 標準偏差の平均。0 以上。

    Raises:
        ValueError: サンプルが 0 件の場合。
    """
    _require_nonempty_distribution(probabilities)
    stage_indices = np.arange(probabilities.shape[1], dtype=np.float64)
    expectations = probabilities @ stage_indices
    variances = probabilities @ stage_indices**2 - expectations**2
    # 丸め誤差で分散が僅かに負になる場合に備えて 0 で下限を取る。
    return float(np.sqrt(np.maximum(variances, 0.0)).mean())


def mean_argmax_expectation_gap(probabilities: FloatArray) -> float:
    """Score の最大確率の段階と期待値の絶対差を、サンプル平均で計算する。

    分布が二峰で、期待値が山と山の間 (確率の低い段階) に落ちると、差が大きくなる。
    最大確率が同率の場合は、最も小さい段階を採る。単位は段階の幅である。

    Args:
        probabilities (FloatArray): 段階の確率 `[num_samples, num_stages]`。

    Returns:
        float: 絶対差の平均。0 以上。

    Raises:
        ValueError: サンプルが 0 件の場合。
    """
    _require_nonempty_distribution(probabilities)
    stage_indices = np.arange(probabilities.shape[1], dtype=np.float64)
    expectations = probabilities @ stage_indices
    modes = probabilities.argmax(axis=1)
    return float(np.abs(modes - expectations).mean())


def _require_nonempty_distribution(probabilities: FloatArray) -> None:
    """段階の確率の行が 1 件以上あることを確かめる。

    Raises:
        ValueError: サンプルが 0 件の場合。
    """
    if probabilities.shape[0] == 0:
        raise ValueError("サンプルが 0 件のため、平均を計算できません。")


def quadratic_weighted_kappa(
    predictions: NDArray[np.int64], labels: NDArray[np.int64], num_stages: int
) -> float | None:
    """二次重み付きカッパ (QWK) を計算する。

    Mathematical Specification:
    $$\\kappa = 1 - \\frac{\\sum_{i,j} w_{ij} O_{ij}}{\\sum_{i,j} w_{ij} E_{ij}},\\quad
    w_{ij} = \\frac{(i-j)^2}{(M-1)^2}$$

    Args:
        predictions (NDArray[np.int64]): 予測の段階の添字 `[num_samples]`。
        labels (NDArray[np.int64]): 正解の段階の添字 `[num_samples]`。
        num_stages (int): 段階数 M。

    Returns:
        float | None: QWK (-1.0 から 1.0)。期待される不一致が 0 で定義できない場合は None。

    Raises:
        ValueError: 段階数が 2 未満の場合。
    """
    if num_stages < 2:
        raise ValueError(f"QWK には 2 段階以上が必要です: {num_stages}。")
    observed = np.zeros((num_stages, num_stages), dtype=np.float64)
    np.add.at(observed, (labels, predictions), 1.0)
    expected = np.outer(
        np.bincount(labels, minlength=num_stages),
        np.bincount(predictions, minlength=num_stages),
    ).astype(np.float64)
    expected *= observed.sum() / expected.sum()
    stage_indices = np.arange(num_stages)
    weights = (stage_indices[:, None] - stage_indices[None, :]) ** 2 / (
        num_stages - 1
    ) ** 2
    denominator = float((weights * expected).sum())
    if denominator == 0.0:
        return None
    return 1.0 - float((weights * observed).sum()) / denominator


def roc_auc(scores: FloatArray, positives: NDArray[np.bool_]) -> float | None:
    """順位の和 (Mann-Whitney の U 統計量) から ROC 曲線下面積を計算する。

    同じスコアは平均順位で扱う。

    Args:
        scores (FloatArray): 陽性らしさのスコア `[num_samples]`。
        positives (NDArray[np.bool_]): 陽性なら True `[num_samples]`。

    Returns:
        float | None: AUC (0.0 から 1.0)。陽性か陰性のどちらかが 0 件の場合は None。
    """
    num_positive = int(positives.sum())
    num_negative = positives.size - num_positive
    if num_positive == 0 or num_negative == 0:
        return None
    ranks = stats.rankdata(scores)
    rank_sum = float(ranks[positives].sum())
    return (rank_sum - num_positive * (num_positive + 1) / 2) / (
        num_positive * num_negative
    )


def risk_coverage(
    confidences: FloatArray, correct: NDArray[np.bool_]
) -> tuple[FloatArray, FloatArray]:
    """確信度の高い順に自動実行したときの、網羅率と誤り率の対応を返す。

    確信度が同じ値の記録は、入力順に依存しないよう、その群の誤り率を各記録に均等に割り当てる。

    Args:
        confidences (FloatArray): 確信度 `[num_samples]`。
        correct (NDArray[np.bool_]): 正解なら True `[num_samples]`。

    Returns:
        tuple[FloatArray, FloatArray]: 上位 i 件を自動実行したときの
            (選択精度, 網羅率) `[num_samples]` の組。i は 1 から件数まで。
    """
    total = confidences.size
    _, group_index, group_sizes = np.unique(
        -confidences, return_inverse=True, return_counts=True
    )
    group_errors = np.bincount(group_index, weights=(~correct).astype(np.float64))
    error_value = (group_errors / group_sizes)[group_index]
    order = np.argsort(-confidences, kind="stable")
    selected = np.arange(1, total + 1, dtype=np.float64)
    selective_error = np.cumsum(error_value[order]) / selected
    return 1.0 - selective_error, selected / total


def aurc(confidences: FloatArray, correct: NDArray[np.bool_]) -> float:
    """リスク・網羅率曲線の下の面積 (AURC) を計算する。

    Mathematical Specification:
    上位 i 件の誤り率 $r_i$ を、網羅率 $i/N$ の各点で平均する。
    $$\\text{AURC} = \\frac{1}{N}\\sum_{i=1}^{N} r_i$$

    Args:
        confidences (FloatArray): 確信度 `[num_samples]`。
        correct (NDArray[np.bool_]): 正解なら True `[num_samples]`。

    Returns:
        float: AURC (0.0 から 1.0)。小さいほど、確信度が誤りを見分けられている。
    """
    selective_accuracy, _ = risk_coverage(confidences, correct)
    return float((1.0 - selective_accuracy).mean())


def operating_point(
    confidences: FloatArray, correct: NDArray[np.bool_], target_accuracy: float
) -> OperatingPoint:
    """選択精度が目標以上になる範囲で、最大の自動実行率を求める。

    閾値は確信度の実測値から選ぶため、同じ確信度の記録は同時に実行または委譲される。

    Args:
        confidences (FloatArray): 確信度 `[num_samples]`。
        correct (NDArray[np.bool_]): 正解なら True `[num_samples]`。
        target_accuracy (float): 目標の選択精度 (0.0 から 1.0)。

    Returns:
        OperatingPoint: 動作点。達成できる閾値が無い場合は、網羅率 0.0 で他は None。

    Raises:
        ValueError: 目標の選択精度が 0.0 から 1.0 の範囲外の場合。
    """
    if not 0.0 <= target_accuracy <= 1.0:
        raise ValueError(
            f"目標の選択精度は 0.0 から 1.0 にする必要があります: {target_accuracy}。"
        )
    order = np.argsort(-confidences, kind="stable")
    sorted_confidences = confidences[order]
    cumulative_correct = np.cumsum(correct[order].astype(np.float64))
    selected = np.arange(1, confidences.size + 1, dtype=np.float64)
    # 同じ確信度の記録は同時に実行されるため、各群の末尾の位置だけを動作点の候補とする。
    is_group_end = np.append(sorted_confidences[1:] != sorted_confidences[:-1], True)
    selective_accuracy = cumulative_correct / selected
    feasible = np.flatnonzero(is_group_end & (selective_accuracy >= target_accuracy))
    if feasible.size == 0:
        return OperatingPoint(target_accuracy, 0.0, None, None)
    best = int(feasible[-1])
    return OperatingPoint(
        target_accuracy=target_accuracy,
        coverage=float(selected[best] / confidences.size),
        accuracy=float(selective_accuracy[best]),
        threshold=float(sorted_confidences[best]),
    )


# ---------------------------------------------------------------------------
# 記録から配列への変換
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DistributionSamples:
    """Choice / Score の記録を配列にまとめたもの。"""

    probabilities: FloatArray
    labels: NDArray[np.int64]
    skipped: int


def _is_target(record: dict[str, Any], record_type: str) -> bool:
    """記録が指定した型で、かつ推論に成功しているかを返す。"""
    return record.get("type") == record_type and record.get("status", "ok") == "ok"


def _record_id(record: dict[str, Any]) -> str:
    """エラー文に使う記録の識別子を返す。"""
    return str(record.get("id", "(id なし)"))


def _distribution_samples(
    records: Iterable[dict[str, Any]], record_type: str
) -> _DistributionSamples:
    """Choice または Score の記録から、確率と正解の添字の配列を作る。

    Choice は候補数が異なる記録を受け付け、最大の候補数まで確率を 0 で埋める。
    0 の確率は最大確率、Brier スコア、NLL のいずれも変えないため、指標の値は変わらない。
    Score は段階数ごとに意味が変わるため、段階数が揃うことを要求する。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。
        record_type (str): `"choice"` または `"score"`。

    Returns:
        _DistributionSamples: 確率、正解の添字、除外した件数。

    Raises:
        ValueError: Score の段階数が揃わない、確率が候補数と合わない、または正解が不正な場合。
    """
    probabilities: list[list[float]] = []
    labels: list[int] = []
    skipped = 0
    for record in records:
        if not _is_target(record, record_type):
            if record.get("type") == record_type:
                skipped += 1
            continue
        if record.get("label") is None:
            skipped += 1
            continue
        candidates: list[str] = record["candidates"]
        record_probabilities: list[float] = record["probabilities"]
        if len(candidates) != len(record_probabilities):
            raise ValueError(
                f"{_record_id(record)}: 候補数と確率の数が一致しません: "
                f"{len(candidates)} と {len(record_probabilities)}。"
            )
        if (
            record_type == "score"
            and probabilities
            and len(record_probabilities) != len(probabilities[0])
        ):
            raise ValueError(
                f"{_record_id(record)}: 候補数が他の記録と異なります: "
                f"{len(record_probabilities)} と {len(probabilities[0])}。"
                "候補数ごとに記録を分けてから指標を計算してください。"
            )
        probabilities.append(record_probabilities)
        labels.append(_label_index(record, record_type, candidates))
    width = max((len(row) for row in probabilities), default=0)
    padded = [row + [0.0] * (width - len(row)) for row in probabilities]
    return _DistributionSamples(
        probabilities=np.asarray(padded, dtype=np.float64),
        labels=np.asarray(labels, dtype=np.int64),
        skipped=skipped,
    )


def _label_index(
    record: dict[str, Any], record_type: str, candidates: list[str]
) -> int:
    """記録の正解を、確率配列の添字に変換する。"""
    label = record["label"]
    if record_type == "choice":
        if label not in candidates:
            raise ValueError(
                f"{_record_id(record)}: 正解が候補に含まれません: {label!r}。"
            )
        return candidates.index(label)
    if (
        isinstance(label, bool)
        or not isinstance(label, int)
        or not 0 <= label < len(candidates)
    ):
        raise ValueError(
            f"{_record_id(record)}: Score の正解は 0 から {len(candidates) - 1} の整数にする必要があります: "
            f"{label!r}。"
        )
    return label


def _noul_samples(
    records: Iterable[dict[str, Any]],
) -> tuple[FloatArray, NDArray[np.bool_], int]:
    """Noul の記録から、真である確率と正解の配列を作る。

    Raises:
        TypeError: 正解が真偽値ではない場合。
    """
    probabilities: list[float] = []
    labels: list[bool] = []
    skipped = 0
    for record in records:
        if not _is_target(record, "noul"):
            if record.get("type") == "noul":
                skipped += 1
            continue
        label = record.get("label")
        if label is None:
            skipped += 1
            continue
        if not isinstance(label, bool):
            raise TypeError(
                f"{_record_id(record)}: Noul の正解は真偽値にする必要があります: {label!r}。"
            )
        probabilities.append(float(record["probability"]))
        labels.append(label)
    return (
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(labels, dtype=np.bool_),
        skipped,
    )


def _require_samples(count: int, record_type: str) -> None:
    """集計対象が 0 件の場合に例外を送出する。"""
    if count == 0:
        raise ValueError(f"{record_type} の指標を計算できる記録がありません。")


# ---------------------------------------------------------------------------
# 型ごとの指標
# ---------------------------------------------------------------------------


def compute_choice_metrics(
    records: Iterable[dict[str, Any]], num_bins: int = DEFAULT_NUM_BINS
) -> ChoiceMetrics:
    """Choice の記録から指標を計算する。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。Choice 以外の型は無視する。
        num_bins (int): Adaptive ECE のビン数。

    Returns:
        ChoiceMetrics: Choice の指標。

    Raises:
        ValueError: 対象の記録が無い、または正解が候補に無い場合。
    """
    samples = _distribution_samples(records, "choice")
    count = samples.labels.size
    _require_samples(count, "Choice")
    probabilities, labels = samples.probabilities, samples.labels
    rows = np.arange(count)
    confidences = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    one_hot = np.zeros_like(probabilities)
    one_hot[rows, labels] = 1.0
    accuracy = float(correct.mean())
    return ChoiceMetrics(
        count=count,
        skipped=samples.skipped,
        accuracy=accuracy,
        adaptive_ece=adaptive_ece(confidences, correct, num_bins),
        brier=float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        nll=float(
            -np.log(np.maximum(probabilities[rows, labels], PROBABILITY_FLOOR)).mean()
        ),
        signed_calibration_error=float(confidences.mean()) - accuracy,
    )


def compute_score_metrics(
    records: Iterable[dict[str, Any]], num_bins: int = DEFAULT_NUM_BINS
) -> ScoreMetrics:
    """Score の記録から指標を計算する。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。Score 以外の型は無視する。
            すべて同じ段階数で、正解は 0 から始まる段階の添字とする。
        num_bins (int): 段階別 ECE のビン数。

    Returns:
        ScoreMetrics: Score の指標。

    Raises:
        ValueError: 対象の記録が無い、段階数が揃わない、段階数が 2 未満、または正解が不正な場合。
    """
    samples = _distribution_samples(records, "score")
    count = samples.labels.size
    _require_samples(count, "Score")
    probabilities, labels = samples.probabilities, samples.labels
    num_stages = probabilities.shape[1]
    stage_indices = np.arange(num_stages, dtype=np.float64)

    expectations = probabilities @ stage_indices
    modes = probabilities.argmax(axis=1)
    stage_ece = tuple(
        adaptive_ece(probabilities[:, stage], labels == stage, num_bins)
        for stage in range(num_stages)
    )

    spearman: float | None = None
    if np.unique(expectations).size > 1 and np.unique(labels).size > 1:
        coefficient = float(stats.spearmanr(expectations, labels).statistic)
        spearman = None if math.isnan(coefficient) else coefficient

    return ScoreMetrics(
        count=count,
        skipped=samples.skipped,
        num_stages=num_stages,
        qwk=quadratic_weighted_kappa(modes.astype(np.int64), labels, num_stages),
        mae=float(np.abs(expectations - labels).mean()),
        spearman=spearman,
        normalized_rps=normalized_rps(probabilities, labels),
        stage_ece=stage_ece,
        mean_stage_ece=float(np.mean(stage_ece)),
        mean_predictive_std=mean_predictive_std(probabilities),
        mean_argmax_expectation_gap=mean_argmax_expectation_gap(probabilities),
    )


def compute_noul_metrics(
    records: Iterable[dict[str, Any]], num_bins: int = DEFAULT_NUM_BINS
) -> NoulMetrics:
    """Noul の記録から指標を計算する。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。Noul 以外の型は無視する。
        num_bins (int): Adaptive ECE のビン数。

    Returns:
        NoulMetrics: Noul の指標。

    Raises:
        ValueError: 対象の記録が無い場合。
        TypeError: 正解が真偽値ではない場合。
    """
    probabilities, labels, skipped = _noul_samples(records)
    _require_samples(labels.size, "Noul")
    positive_rate = float(labels.mean())
    return NoulMetrics(
        count=labels.size,
        skipped=skipped,
        accuracy=float(((probabilities >= NOUL_TRUE_THRESHOLD) == labels).mean()),
        auc=roc_auc(probabilities, labels),
        adaptive_ece=adaptive_ece(probabilities, labels, num_bins),
        bias=float(probabilities.mean()) - positive_rate,
        positive_rate=positive_rate,
    )


def compute_selective_metrics(
    records: Iterable[dict[str, Any]],
    target_accuracies: Sequence[float] = DEFAULT_TARGET_ACCURACIES,
) -> SelectiveMetrics:
    """記録から選択的分類の指標を計算する。

    型が混在していてもよい。確信度と正誤は、型ごとに `SelectiveMetrics` の定義に従って求める。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。
        target_accuracies (Sequence[float]): 自動実行率を求める選択精度。

    Returns:
        SelectiveMetrics: 選択的分類の指標。

    Raises:
        ValueError: 対象の記録が無い、正解が不正、または選択精度が範囲外の場合。
    """
    materialized = list(records)
    confidences: list[FloatArray] = []
    correct: list[NDArray[np.bool_]] = []
    skipped = 0

    for record_type in ("choice", "score"):
        samples = _distribution_samples(materialized, record_type)
        skipped += samples.skipped
        if samples.labels.size:
            confidences.append(samples.probabilities.max(axis=1))
            correct.append(samples.probabilities.argmax(axis=1) == samples.labels)
    noul_probabilities, noul_labels, noul_skipped = _noul_samples(materialized)
    skipped += noul_skipped
    if noul_labels.size:
        confidences.append(np.maximum(noul_probabilities, 1.0 - noul_probabilities))
        correct.append((noul_probabilities >= NOUL_TRUE_THRESHOLD) == noul_labels)

    if not confidences:
        raise ValueError("選択的分類の指標を計算できる記録がありません。")
    all_confidences = np.concatenate(confidences)
    all_correct = np.concatenate(correct)
    return SelectiveMetrics(
        count=all_correct.size,
        skipped=skipped,
        error_rate=float(1.0 - all_correct.mean()),
        aurc=aurc(all_confidences, all_correct),
        operating_points=tuple(
            operating_point(all_confidences, all_correct, target)
            for target in target_accuracies
        ),
    )
