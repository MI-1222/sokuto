"""評価指標の不確かさを求める共通関数のモジュール。

次の 2 つを提供する。

    - ブートストラップ信頼区間: `bootstrap_intervals`、`bootstrap_interval`。
    - McNemar 検定: `mcnemar_test`。

ブートストラップは、標本の添字を復元抽出して指標を再計算する、パーセンタイル法である。
指標の計算は呼び出し側の関数に任せるため、ECE や AUC のような任意の指標に使える。
2 つの方式の差の信頼区間は、同じ添字で両方の指標を計算して引く関数を渡して求める (対応のあるブートストラップ)。
McNemar 検定は、同じ問題に対する 2 つの方式の正誤を比べる、正確二項検定の両側検定である。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

DEFAULT_NUM_RESAMPLES = 1000
"""ブートストラップの再標本化の回数の既定値。"""

DEFAULT_CONFIDENCE = 0.95
"""信頼区間の信頼水準の既定値。"""

DEFAULT_SEED = 42
"""ブートストラップの乱数シードの既定値。"""

IndexArray = NDArray[np.int64]
"""標本の添字の 1 次元配列。"""


@dataclass(frozen=True)
class ConfidenceInterval:
    """ブートストラップ信頼区間。

    Attributes:
        estimate (float): 元の標本全体で計算した指標の値。
        lower (float): 区間の下限。
        upper (float): 区間の上限。
        confidence (float): 信頼水準。
        num_resamples (int): 区間の計算に使えた再標本の数。
            指標が定義できなかった再標本 (None を返したもの) は含まない。
    """

    estimate: float
    lower: float
    upper: float
    confidence: float
    num_resamples: int


@dataclass(frozen=True)
class McNemarResult:
    """McNemar 検定の結果。

    Attributes:
        num_pairs (int): 比べた問題の数。
        both_correct (int): 両方が正解した問題の数。
        both_wrong (int): 両方が不正解だった問題の数。
        only_a_correct (int): A だけが正解した問題の数。
        only_b_correct (int): B だけが正解した問題の数。
        p_value (float): 両側の p 値。A と B の正解率に差が無いという帰無仮説のもとで、
            観測以上に偏った不一致が起きる確率。不一致が 0 件の場合は 1.0。
    """

    num_pairs: int
    both_correct: int
    both_wrong: int
    only_a_correct: int
    only_b_correct: int
    p_value: float

    @property
    def num_discordant(self) -> int:
        """正誤が食い違った問題の数。"""
        return self.only_a_correct + self.only_b_correct


def bootstrap_intervals(
    num_samples: int,
    statistics: Callable[[IndexArray], Mapping[str, float | None]],
    num_resamples: int = DEFAULT_NUM_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> dict[str, ConfidenceInterval | None]:
    """複数の指標のブートストラップ信頼区間を、同じ再標本で求める。

    標本の添字 `0..num_samples-1` を復元抽出し、その添字を `statistics` に渡して指標を再計算する。
    全指標が同じ再標本を共有するため、指標ごとに計算を繰り返すより速い。
    乱数は `seed` から生成し、同じ引数なら同じ結果になる。

    Args:
        num_samples (int): 標本の数。
        statistics (Callable[[IndexArray], Mapping[str, float | None]]): 添字の配列を受け取り、
            指標名から値への対応を返す関数。定義できない指標は None を返す。
            全添字 (`np.arange(num_samples)`) で呼んだ結果が、点推定になる。
        num_resamples (int): 再標本化の回数。
        confidence (float): 信頼水準。0 と 1 の間 (両端を含まない)。
        seed (int): 乱数のシード。

    Returns:
        dict[str, ConfidenceInterval | None]: 指標名から信頼区間への対応。
            点推定が None の指標と、有効な再標本が 1 つも無い指標は None。

    Raises:
        ValueError: 標本の数、再標本の回数が 1 未満、または信頼水準が範囲外の場合。
    """
    if num_samples < 1:
        raise ValueError(f"標本の数は 1 以上にする必要があります: {num_samples}。")
    if num_resamples < 1:
        raise ValueError(
            f"再標本化の回数は 1 以上にする必要があります: {num_resamples}。"
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"信頼水準は 0 と 1 の間にする必要があります: {confidence}。")

    estimates = statistics(np.arange(num_samples, dtype=np.int64))
    samples: dict[str, list[float]] = {name: [] for name in estimates}
    rng = np.random.default_rng(seed)
    for _ in range(num_resamples):
        indices = rng.integers(0, num_samples, size=num_samples, dtype=np.int64)
        for name, value in statistics(indices).items():
            if name in samples and value is not None:
                samples[name].append(value)

    tail = (1.0 - confidence) / 2.0
    intervals: dict[str, ConfidenceInterval | None] = {}
    for name, estimate in estimates.items():
        values = samples[name]
        if estimate is None or not values:
            intervals[name] = None
            continue
        lower, upper = np.quantile(values, [tail, 1.0 - tail])
        intervals[name] = ConfidenceInterval(
            estimate=float(estimate),
            lower=float(lower),
            upper=float(upper),
            confidence=confidence,
            num_resamples=len(values),
        )
    return intervals


def bootstrap_interval(
    num_samples: int,
    statistic: Callable[[IndexArray], float | None],
    num_resamples: int = DEFAULT_NUM_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> ConfidenceInterval | None:
    """1 つの指標のブートストラップ信頼区間を求める。

    2 つの方式の差の区間を求めるときは、`statistic` で同じ添字の差を返す。
    例として、正解の配列 `a`、`b` の正解率の差は
    `lambda idx: float(a[idx].mean() - b[idx].mean())` で渡せる。

    Args:
        num_samples (int): 標本の数。
        statistic (Callable[[IndexArray], float | None]): 添字の配列を受け取り、指標の値を返す関数。
            定義できない場合は None を返す。
        num_resamples (int): 再標本化の回数。
        confidence (float): 信頼水準。0 と 1 の間 (両端を含まない)。
        seed (int): 乱数のシード。

    Returns:
        ConfidenceInterval | None: 信頼区間。点推定が None、または有効な再標本が 1 つも無い場合は None。

    Raises:
        ValueError: 標本の数、再標本の回数が 1 未満、または信頼水準が範囲外の場合。
    """
    result = bootstrap_intervals(
        num_samples,
        lambda indices: {"value": statistic(indices)},
        num_resamples=num_resamples,
        confidence=confidence,
        seed=seed,
    )
    return result["value"]


def _as_bool_array(
    values: Sequence[bool] | NDArray[np.bool_], name: str
) -> NDArray[np.bool_]:
    """真偽値の列を配列にする。真偽値以外の要素が含まれる場合は例外を送出する。

    `dtype=np.bool_` への強制変換は、0 以外の値 (2、NaN、文字列など) を黙って真にするため使わない。

    Raises:
        TypeError: 要素が真偽値ではない場合。
    """
    array = np.asarray(values)
    if array.dtype != np.bool_ and array.size > 0:
        raise TypeError(
            f"{name} は真偽値の列にする必要があります: dtype={array.dtype}。"
        )
    return array.astype(np.bool_)


def mcnemar_test(
    correct_a: Sequence[bool] | NDArray[np.bool_],
    correct_b: Sequence[bool] | NDArray[np.bool_],
) -> McNemarResult:
    """同じ問題に対する 2 つの方式の正誤を比べる、McNemar 検定 (正確検定) を行う。

    正誤が食い違った問題だけを使い、A だけが正解した数が二項分布 B(n, 0.5) に従うとして、両側の p 値を求める。
    連続性補正付きのカイ二乗近似は使わない。不一致が少ない場合にも正確である。

    Args:
        correct_a (Sequence[bool] | NDArray[np.bool_]): 方式 A の正誤。問題ごとの真偽値。
        correct_b (Sequence[bool] | NDArray[np.bool_]): 方式 B の正誤。`correct_a` と同じ問題の順序。

    Returns:
        McNemarResult: 不一致の内訳と p 値。

    Raises:
        TypeError: 正誤の列が真偽値ではない場合。0 と 1 の数値配列は受け付けない。
        ValueError: 2 つの長さが異なる、または問題が 0 件の場合。
    """
    array_a = _as_bool_array(correct_a, "correct_a")
    array_b = _as_bool_array(correct_b, "correct_b")
    if array_a.ndim != 1 or array_a.shape != array_b.shape:
        raise ValueError(
            f"正誤の列は、同じ長さの 1 次元にする必要があります: {array_a.shape} と {array_b.shape}。"
        )
    if array_a.size == 0:
        raise ValueError("比べる問題がありません。")

    only_a = int((array_a & ~array_b).sum())
    only_b = int((~array_a & array_b).sum())
    discordant = only_a + only_b
    p_value = (
        1.0
        if discordant == 0
        else float(stats.binomtest(min(only_a, only_b), discordant, 0.5).pvalue)
    )
    return McNemarResult(
        num_pairs=int(array_a.size),
        both_correct=int((array_a & array_b).sum()),
        both_wrong=int((~array_a & ~array_b).sum()),
        only_a_correct=only_a,
        only_b_correct=only_b,
        p_value=p_value,
    )
