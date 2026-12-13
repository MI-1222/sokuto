"""他実装との比較に使う指標の関数のモジュール。

各実装の応答の `probabilities` から、集計側で同じ定義の指標を求める。
確信度は「最大の確率」とし、応答の `confidence` フィールドは使わない。
`confidence` の定義は実装ごとに違い、同じ式で比べられないためである。

提供する指標は次のとおり。

    - 正解率の Wilson スコア区間: `wilson_interval`。
    - 多重比較の Holm 法による p 値の調整: `holm_adjust`。
    - 平滑化した期待較正誤差 (smooth ECE): `smooth_ece`。
    - 等幅ビンの期待較正誤差: `equal_width_ece`。Laya の公称値と同じビンの境界の扱いである。
    - 符号付き較正誤差: `signed_calibration_error`。
    - 多クラスの Brier スコア: `multiclass_brier`。
    - 2 つの確率分布の全変動距離: `total_variation_distance`。
    - 遅延の要約: `summarize_latency`。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

DEFAULT_CONFIDENCE = 0.95
"""信頼区間の信頼水準の既定値。"""

DEFAULT_SMOOTH_ECE_BANDWIDTH = 0.10
"""smooth ECE のカーネルの幅 σ の既定値。主指標に使う。"""

REFERENCE_SMOOTH_ECE_BANDWIDTH = 0.05
"""smooth ECE のカーネルの幅 σ の参考値。主指標と併記する。"""

FloatArray = NDArray[np.float64]
"""浮動小数点数の配列。"""


@dataclass(frozen=True)
class LatencySummary:
    """遅延の要約。

    Attributes:
        count (int): 測定の回数。
        p50_ms (float): 中央値 (ミリ秒)。
        p95_ms (float): 95 パーセンタイル (ミリ秒)。
        max_ms (float): 最大値 (ミリ秒)。
        mean_ms (float): 平均 (ミリ秒)。
    """

    count: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    mean_ms: float


def wilson_interval(
    successes: int, total: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    r"""割合の Wilson スコア区間を求める。

    Mathematical Specification:
    $$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
    $z$ は標準正規分布の両側 `confidence` の分位点、$\hat p$ は `successes / total` である。

    Args:
        successes (int): 成功の件数。0 以上 `total` 以下。
        total (int): 試行の件数。1 以上。
        confidence (float): 信頼水準。0 より大きく 1 より小さい。

    Returns:
        tuple[float, float]: 区間の下限と上限。0 以上 1 以下に収まる。

    Raises:
        ValueError: `total` が 1 未満、`successes` が範囲外、または `confidence` が範囲外の場合。
    """
    if total < 1:
        raise ValueError(f"total は 1 以上にする必要があります: {total}。")
    if not 0 <= successes <= total:
        raise ValueError(
            f"successes は 0 以上 total 以下にする必要があります: {successes} / {total}。"
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError(
            f"confidence は 0 より大きく 1 より小さくする必要があります: {confidence}。"
        )
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    half_width = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )
    lower = max(0.0, (center - half_width) / denominator)
    upper = min(1.0, (center + half_width) / denominator)
    return lower, upper


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm 法で、多重比較の p 値を調整する。

    p 値を昇順に並べ、i 番目 (0 始まり) に `(m - i)` を掛け、前の値との最大を取って単調にし、1 で頭打ちにする。
    調整後の値は、入力と同じ順に返す。

    Args:
        p_values (Sequence[float]): 調整前の p 値。各値は 0 以上 1 以下。

    Returns:
        list[float]: 調整後の p 値。入力が空なら空の一覧。

    Raises:
        ValueError: p 値が 0 以上 1 以下でない、または NaN の場合。
    """
    values = [float(value) for value in p_values]
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"p 値は 0 以上 1 以下にする必要があります: {value}。")
    count = len(values)
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(sorted(range(count), key=lambda i: values[i])):
        running_max = max(running_max, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running_max
    return adjusted


def smooth_ece(
    confidences: Sequence[float] | FloatArray,
    outcomes: Sequence[float] | Sequence[bool] | FloatArray,
    bandwidth: float = DEFAULT_SMOOTH_ECE_BANDWIDTH,
) -> float:
    r"""ガウスカーネルで残差を平滑化した期待較正誤差 (smooth ECE) を求める。

    各標本の確信度 $c_i$ の位置で、残差 $z_j - c_j$ を Nadaraya-Watson 推定で平滑化し、その絶対値を平均する。
    ビンの境界に左右されず、件数の少ない場合の上振れが等幅ビンの ECE より小さい。

    Mathematical Specification:
    $$K_\sigma(u, v) = \exp\left(-\frac{(u - v)^2}{2\sigma^2}\right)$$
    $$\tilde r_i = \frac{\sum_j K_\sigma(c_i, c_j)(z_j - c_j)}{\sum_j K_\sigma(c_i, c_j)}$$
    $$\mathrm{smECE}_\sigma = \frac{1}{n}\sum_i |\tilde r_i|$$

    Blasiok と Nakkiran (2023) の公式の実装 (relplot) とは、次の点で異なり、値は一致しない。
    区間 [0, 1] の端でカーネルを折り返さず、σ を固定の値とする (自動では決めない)。

    Args:
        confidences (Sequence[float] | FloatArray): 確信度 $c_i$ `[num_samples]`。各値は 0 以上 1 以下。
        outcomes (Sequence[float] | Sequence[bool] | FloatArray): 結果 $z_i$ `[num_samples]`。
            正解なら 1 (True)、不正解なら 0 (False)。
        bandwidth (float): カーネルの幅 σ。0 より大きい。

    Returns:
        float: smooth ECE (0 以上 1 以下)。

    Raises:
        ValueError: 長さが一致しない、空である、値が範囲外か NaN である、または `bandwidth` が 0 以下の場合。
    """
    if not bandwidth > 0.0:
        raise ValueError(f"bandwidth は 0 より大きくする必要があります: {bandwidth}。")
    probabilities, results = _validate_calibration_input(confidences, outcomes)
    differences = probabilities[:, None] - probabilities[None, :]
    weights = np.exp(-(differences**2) / (2.0 * bandwidth * bandwidth))
    smoothed = weights @ (results - probabilities) / weights.sum(axis=1)
    return float(np.abs(smoothed).mean())


def equal_width_ece(
    confidences: Sequence[float] | FloatArray,
    outcomes: Sequence[float] | Sequence[bool] | FloatArray,
    num_bins: int,
) -> float:
    """等幅ビンの期待較正誤差を求める。

    [0, 1] を `num_bins` 個の等幅の区間に分ける。先頭の区間は両端を含み、ほかの区間は (下限, 上限] とする。
    この境界の扱いは、Laya の公称値の計算 (`research/eval/laya_eval.py` の `ece`) と同じである。
    区間ごとに「確信度の平均」と「結果の平均」の絶対差を求め、件数の割合で重みを付けて足す。

    Args:
        confidences (Sequence[float] | FloatArray): 確信度 `[num_samples]`。各値は 0 以上 1 以下。
        outcomes (Sequence[float] | Sequence[bool] | FloatArray): 結果 `[num_samples]`。正解なら 1、不正解なら 0。
        num_bins (int): 区間の数。1 以上。

    Returns:
        float: 期待較正誤差 (0 以上 1 以下)。

    Raises:
        ValueError: 長さが一致しない、空である、値が範囲外か NaN である、または `num_bins` が 1 未満の場合。
    """
    if num_bins < 1:
        raise ValueError(f"num_bins は 1 以上にする必要があります: {num_bins}。")
    probabilities, results = _validate_calibration_input(confidences, outcomes)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = 0.0
    for index, (lower, upper) in enumerate(itertools.pairwise(edges)):
        above_lower = probabilities >= lower if index == 0 else probabilities > lower
        selected = above_lower & (probabilities <= upper)
        if selected.any():
            gap = abs(
                float(probabilities[selected].mean()) - float(results[selected].mean())
            )
            total += float(selected.mean()) * gap
    return total


def signed_calibration_error(
    confidences: Sequence[float] | FloatArray,
    outcomes: Sequence[float] | Sequence[bool] | FloatArray,
) -> float:
    """符号付き較正誤差 (確信度の平均から正解率を引いた値) を求める。

    正は過信、負は自信不足を表す。

    Args:
        confidences (Sequence[float] | FloatArray): 確信度 `[num_samples]`。各値は 0 以上 1 以下。
        outcomes (Sequence[float] | Sequence[bool] | FloatArray): 結果 `[num_samples]`。正解なら 1、不正解なら 0。

    Returns:
        float: 符号付き較正誤差 (-1 以上 1 以下)。

    Raises:
        ValueError: 長さが一致しない、空である、または値が範囲外か NaN の場合。
    """
    probabilities, results = _validate_calibration_input(confidences, outcomes)
    return float(probabilities.mean() - results.mean())


def multiclass_brier(
    probabilities: Sequence[Sequence[float]], labels: Sequence[int]
) -> float:
    r"""多クラスの Brier スコアを求める。

    Mathematical Specification:
    $$\mathrm{BS} = \frac{1}{n}\sum_i \sum_k (p_{i,k} - \mathbb{1}[y_i = k])^2$$

    問題ごとに候補の数が違ってもよい。

    Args:
        probabilities (Sequence[Sequence[float]]): 問題ごとの候補の確率。各行は 1 件以上。
        labels (Sequence[int]): 問題ごとの正解の候補の位置 (0 始まり)。

    Returns:
        float: Brier スコア (0 が最良、最大は 2)。

    Raises:
        ValueError: 長さが一致しない、空である、行が空である、または正解の位置が範囲外の場合。
    """
    if len(probabilities) != len(labels):
        raise ValueError(
            f"probabilities と labels の長さが一致しません: {len(probabilities)} と {len(labels)}。"
        )
    if not probabilities:
        raise ValueError("件数が 0 のため、Brier スコアを計算できません。")
    total = 0.0
    for row, label in zip(probabilities, labels, strict=True):
        values = np.asarray(row, dtype=np.float64)
        if values.size == 0:
            raise ValueError("候補の確率が空の行があります。")
        if not 0 <= label < values.size:
            raise ValueError(
                f"正解の位置が範囲外です: {label} (候補数 {values.size})。"
            )
        target = np.zeros_like(values)
        target[label] = 1.0
        total += float(((values - target) ** 2).sum())
    return total / len(probabilities)


def total_variation_distance(
    first: Mapping[str, float], second: Mapping[str, float]
) -> float:
    r"""同じ候補の上の 2 つの確率分布の全変動距離を求める。

    Mathematical Specification:
    $$\mathrm{TVD}(p, q) = \frac{1}{2}\sum_k |p_k - q_k|$$

    Args:
        first (Mapping[str, float]): 候補のラベルから確率への対応。
        second (Mapping[str, float]): `first` と同じラベルの集合を持つ対応。

    Returns:
        float: 全変動距離 (確率の和が 1 なら 0 以上 1 以下)。

    Raises:
        ValueError: 2 つのラベルの集合が異なる、または空の場合。
    """
    if set(first) != set(second):
        raise ValueError(
            f"2 つの分布のラベルが一致しません: {sorted(first)} と {sorted(second)}。"
        )
    if not first:
        raise ValueError("分布が空です。")
    return 0.5 * sum(abs(first[label] - second[label]) for label in first)


def summarize_latency(latencies_ms: Sequence[float]) -> LatencySummary:
    """遅延の測定値を要約する。

    パーセンタイルは、NumPy の既定 (線形補間) で求める。

    Args:
        latencies_ms (Sequence[float]): 遅延の測定値 (ミリ秒)。1 件以上。

    Returns:
        LatencySummary: 件数、中央値、95 パーセンタイル、最大値、平均。

    Raises:
        ValueError: 測定値が空の場合。
    """
    values = np.asarray(latencies_ms, dtype=np.float64)
    if values.size == 0:
        raise ValueError("遅延の測定値が空です。")
    return LatencySummary(
        count=int(values.size),
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
        max_ms=float(values.max()),
        mean_ms=float(values.mean()),
    )


def _validate_calibration_input(
    confidences: Sequence[float] | FloatArray,
    outcomes: Sequence[float] | Sequence[bool] | FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """較正の指標の入力を検証し、浮動小数点数の配列にして返す。

    Raises:
        ValueError: 長さが一致しない、空である、確信度が 0 以上 1 以下でない (NaN を含む)、
            または結果が 0 と 1 以外を含む場合。
    """
    probabilities = np.asarray(confidences, dtype=np.float64)
    results = np.asarray(outcomes, dtype=np.float64)
    if probabilities.ndim != 1 or probabilities.shape != results.shape:
        raise ValueError(
            "confidences と outcomes は同じ長さの 1 次元配列にする必要があります: "
            f"{probabilities.shape} と {results.shape}。"
        )
    if probabilities.size == 0:
        raise ValueError("件数が 0 のため、較正の指標を計算できません。")
    if not bool(((probabilities >= 0.0) & (probabilities <= 1.0)).all()):
        raise ValueError(
            "確信度は 0 以上 1 以下にする必要があります (NaN を含みます)。"
        )
    if not bool(((results == 0.0) | (results == 1.0)).all()):
        raise ValueError("結果は 0 と 1 (False と True) だけにする必要があります。")
    return probabilities, results
