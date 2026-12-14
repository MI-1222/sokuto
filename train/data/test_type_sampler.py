"""型の温度サンプリング (`data/type_sampler.py`) の単体テスト。

割当件数 (最大剰余法)、型の比率、重複と欠落の向き、シードとエポックによる再現性、
不正な入力の拒否を検証する。期待値は仕様から手で求めた値である。
"""

import math
from collections import Counter
from itertools import pairwise

import pytest

from data import type_sampler as type_sampler_module
from data.type_sampler import (
    DEFAULT_TYPE_SAMPLING_ALPHA,
    TypeTemperatureSampler,
    allocate_type_quotas,
    validate_type_sampling_alpha,
)


def _make_types(counts: dict[str, int]) -> list[str]:
    """型名ごとの件数から、型名の列 (添字がサンプルの添字) を作る。型は連続して並べる。"""
    types: list[str] = []
    for name, count in counts.items():
        types.extend([name] * count)
    return types


# --- 既定値と α の検査 ---


def test_default_alpha_is_half() -> None:
    """既定の指数が 0.5 であることを確かめる。"""
    assert DEFAULT_TYPE_SAMPLING_ALPHA == 0.5


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 1.0, 2.0])
def test_validate_alpha_accepts_finite_non_negative(alpha: float) -> None:
    """0 以上の有限な値は受け入れることを確かめる。"""
    validate_type_sampling_alpha(alpha)


@pytest.mark.parametrize(
    "alpha",
    [-0.1, -1.0, math.nan, math.inf, -math.inf],
    ids=["negative_small", "negative", "nan", "inf", "neg_inf"],
)
def test_validate_alpha_rejects_invalid(alpha: float) -> None:
    """負、NaN、無限大は `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError, match="alpha"):
        validate_type_sampling_alpha(alpha)


# --- 割当件数 ---


@pytest.mark.parametrize(
    ("type_counts", "alpha", "expected"),
    [
        # α=1: 件数のまま。
        (
            {"choice": 10000, "score": 3000, "noul": 2000},
            1.0,
            {"choice": 10000, "score": 3000, "noul": 2000},
        ),
        # α=0: 総数 15000 を 3 型で均等に分ける。
        (
            {"choice": 10000, "score": 3000, "noul": 2000},
            0.0,
            {"choice": 5000, "score": 5000, "noul": 5000},
        ),
        # α=0.5: 重みは 100 : 50 : 50 で、総数 15000 を割った 7500, 3750, 3750。
        (
            {"choice": 10000, "score": 2500, "noul": 2500},
            0.5,
            {"choice": 7500, "score": 3750, "noul": 3750},
        ),
        # 端数: 総数 10 を 3 型で均等にすると 3.33 ずつ。剰余が同じため型名の昇順で a が 1 件多い。
        ({"a": 5, "b": 4, "c": 1}, 0.0, {"a": 4, "b": 3, "c": 3}),
        # 端数: 総数 9 を均等にすると割り切れる。
        ({"a": 5, "b": 3, "c": 1}, 0.0, {"a": 3, "b": 3, "c": 3}),
        # 端数の同順は入力の並びによらず型名の昇順で決める (入力は降順に並べる)。
        ({"c": 1, "b": 4, "a": 5}, 0.0, {"a": 4, "b": 3, "c": 3}),
        # α>1 では、小さい型の理想値が 1 件を下回り、割当が 0 になりうる (理想値 0.001)。
        ({"a": 1000, "b": 1}, 2.0, {"a": 1001, "b": 0}),
        # α が大きく、件数の α 乗が浮動小数の範囲を超える場合でも、桁あふれしない (10000 ** 100 は 1e400)。
        ({"a": 10000, "b": 100}, 100.0, {"a": 10100, "b": 0}),
        ({"a": 10000, "b": 10000}, 100.0, {"a": 10000, "b": 10000}),
        ({"a": 10000, "b": 10000}, 1000.0, {"a": 10000, "b": 10000}),
        # 型が 1 つなら、総数がそのまま割り当たる。
        ({"choice": 7}, 0.5, {"choice": 7}),
        # 件数 0 の型には 0 を割り当て、他の型が総数を分ける (総数 6 を 2 型で均等に)。
        ({"a": 6, "b": 0, "c": 0}, 0.0, {"a": 6, "b": 0, "c": 0}),
        ({"a": 4, "b": 2, "c": 0}, 0.0, {"a": 3, "b": 3, "c": 0}),
        # 空と全て 0。
        ({}, 0.5, {}),
        ({"a": 0, "b": 0}, 0.5, {"a": 0, "b": 0}),
    ],
    ids=[
        "alpha_1_keeps_counts",
        "alpha_0_equal",
        "alpha_half_sqrt_ratio",
        "remainder_tie_by_name",
        "remainder_tie_ignores_input_order",
        "alpha_above_one_zero_quota",
        "alpha_overflow_dominant_type",
        "alpha_overflow_equal_types",
        "alpha_overflow_large_alpha_equal_types",
        "equal_divisible",
        "single_type",
        "zero_count_type_alone",
        "zero_count_type_mixed",
        "empty",
        "all_zero",
    ],
)
def test_allocate_type_quotas_matches_hand_computed(
    type_counts: dict[str, int], alpha: float, expected: dict[str, int]
) -> None:
    """手計算した割当件数と一致することを確かめる。"""
    assert allocate_type_quotas(type_counts, alpha) == expected


@pytest.mark.parametrize(
    "type_counts",
    [
        {"a": 1, "b": 1, "c": 1},
        {"a": 13, "b": 7, "c": 2},
        {"a": 9999, "b": 3, "c": 1},
        {"a": 1, "b": 1000},
    ],
)
@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5, 0.9, 1.0, 1.5])
def test_allocate_type_quotas_sums_to_total_and_is_near_ideal(
    type_counts: dict[str, int], alpha: float
) -> None:
    """合計が総件数と等しく、各型が理想値から 1 件未満の差に収まることを確かめる。"""
    total = sum(type_counts.values())
    quotas = allocate_type_quotas(type_counts, alpha)
    assert sum(quotas.values()) == total
    weights = {name: count**alpha for name, count in type_counts.items()}
    weight_sum = sum(weights.values())
    for name, quota in quotas.items():
        ideal = total * weights[name] / weight_sum
        assert abs(quota - ideal) < 1.0, f"{name}: quota={quota}, ideal={ideal}"


@pytest.mark.parametrize(
    "type_counts",
    [
        {"choice": 12345, "score": 6789, "noul": 1011},
        {"a": 7, "b": 3, "c": 1},
        {"a": 99991, "b": 3, "c": 1, "d": 49999},
    ],
)
def test_allocate_type_quotas_alpha_one_keeps_non_round_counts(
    type_counts: dict[str, int],
) -> None:
    """α=1 で、端数のある件数でも、割当が件数と厳密に一致することを確かめる。"""
    assert allocate_type_quotas(type_counts, 1.0) == type_counts


def test_allocate_type_quotas_is_monotone_in_alpha() -> None:
    """α が小さいほど、件数の少ない型の割当が増えることを確かめる。"""
    counts = {"choice": 10000, "score": 3000, "noul": 500}
    small_quotas = [
        allocate_type_quotas(counts, alpha)["noul"] for alpha in (1.0, 0.5, 0.0)
    ]
    assert small_quotas == sorted(small_quotas)
    assert small_quotas[0] < small_quotas[-1]


def test_allocate_type_quotas_rejects_invalid_alpha() -> None:
    """不正な α は `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError, match="alpha"):
        allocate_type_quotas({"a": 1}, -0.5)


def test_allocate_type_quotas_rejects_negative_count() -> None:
    """負の件数は `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError, match="件数"):
        allocate_type_quotas({"a": -1, "b": 3}, 0.5)


# --- サンプラー ---


def test_sampler_length_is_total_sample_count() -> None:
    """1 エポックの件数が、訓練データの全件数のままであることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    sampler = TypeTemperatureSampler(types, alpha=0.5)
    assert len(sampler) == 134
    assert len(list(sampler)) == 134


def test_sampler_alpha_one_yields_each_sample_exactly_once() -> None:
    """α=1 では、各サンプルが 1 回ずつ現れる (全件の並べ替え) ことを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    order = list(TypeTemperatureSampler(types, alpha=1.0, seed=7))
    assert sorted(order) == list(range(134))


def test_sampler_alpha_one_is_shuffled_not_identity() -> None:
    """α=1 の順序が、元の並びのままではないことを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    order = list(TypeTemperatureSampler(types, alpha=1.0, seed=7))
    assert order != list(range(134))


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.75, 1.0])
def test_sampler_type_ratio_follows_quota(alpha: float) -> None:
    """引いたサンプルの型の件数が、割当件数と一致することを確かめる。"""
    counts = {"choice": 100, "noul": 25, "score": 9}
    types = _make_types(counts)
    order = list(TypeTemperatureSampler(types, alpha=alpha, seed=3))
    drawn = Counter(types[i] for i in order)
    assert dict(drawn) == allocate_type_quotas(counts, alpha)


def test_sampler_alpha_half_ratio_is_near_square_root_of_counts() -> None:
    """α=0.5 の型の比率が、件数の平方根の比に収まることを確かめる (許容は 1 件)。"""
    counts = {"choice": 10000, "noul": 2500, "score": 2500}
    types = _make_types(counts)
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=1))
    drawn = Counter(types[i] for i in order)
    # 重みは 100 : 50 : 50 で、総数 15000 に対して 7500 : 3750 : 3750。
    assert abs(drawn["choice"] - 7500) <= 1
    assert abs(drawn["noul"] - 3750) <= 1
    assert abs(drawn["score"] - 3750) <= 1


def test_sampler_alpha_zero_gives_equal_counts() -> None:
    """α=0 では、型ごとの引いた件数が均等であることを確かめる。"""
    types = _make_types({"choice": 90, "noul": 30, "score": 30})
    order = list(TypeTemperatureSampler(types, alpha=0.0, seed=1))
    drawn = Counter(types[i] for i in order)
    assert dict(drawn) == {"choice": 50, "noul": 50, "score": 50}


def test_sampler_small_type_is_repeated_evenly() -> None:
    """件数の少ない型は、全サンプルが偏りなく (±1 回の範囲で) 重複して現れることを確かめる。"""
    counts = {"choice": 100, "noul": 25, "score": 9}
    types = _make_types(counts)
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=5))
    quotas = allocate_type_quotas(counts, 0.5)
    # score は 9 件で、割当 22 件のため、各サンプルが 2 回か 3 回現れる。
    assert quotas["score"] == 22
    score_indices = [i for i, t in enumerate(types) if t == "score"]
    appearance = Counter(order)
    for index in score_indices:
        assert appearance[index] in (2, 3), f"index={index}"
    # 全サンプルが 1 回以上現れる (欠落しない)。
    assert all(appearance[i] >= 1 for i in score_indices)


def test_sampler_large_type_is_subsampled_without_repeat() -> None:
    """件数の多い型は、重複せずに一部だけが現れることを確かめる。"""
    counts = {"choice": 100, "noul": 25, "score": 9}
    types = _make_types(counts)
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=5))
    quotas = allocate_type_quotas(counts, 0.5)
    # 理想値は 74.44, 37.22, 22.33 で、端数の 1 件は小数部が最大の choice に付く。
    # choice は 100 件のうち 75 件を引く。
    assert quotas["choice"] == 75
    choice_draws = [i for i in order if types[i] == "choice"]
    assert len(choice_draws) == 75
    assert len(set(choice_draws)) == 75


def test_sampler_returns_only_valid_indices() -> None:
    """返す添字が全て範囲内であることを確かめる。"""
    types = _make_types({"choice": 40, "noul": 3})
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=0))
    assert all(0 <= i < 43 for i in order)


def test_sampler_mixes_types_in_order() -> None:
    """型ごとにまとまらず、順序の中で型が混ざることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=2))
    changes = sum(1 for a, b in pairwise(order) if types[a] != types[b])
    assert changes > 20


def test_sampler_is_reproducible_with_same_seed_and_epoch() -> None:
    """同じシードとエポックなら、インスタンスが違っても同じ順序になることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    first = list(TypeTemperatureSampler(types, alpha=0.5, seed=11))
    second = list(TypeTemperatureSampler(types, alpha=0.5, seed=11))
    assert first == second


def test_sampler_repeated_iteration_in_same_epoch_is_identical() -> None:
    """同じエポックの中で反復し直しても、同じ順序になることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=11)
    assert list(sampler) == list(sampler)


def test_sampler_differs_across_epochs() -> None:
    """エポックを変えると、順序が変わることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=11)
    epoch_zero = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != epoch_zero


def test_sampler_set_epoch_matches_fresh_sampler_at_that_epoch() -> None:
    """`set_epoch` 後の順序が、エポックの履歴によらず、そのエポックの順序になることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    advanced = TypeTemperatureSampler(types, alpha=0.5, seed=11)
    for epoch in (1, 2, 3):
        advanced.set_epoch(epoch)
        list(advanced)
    direct = TypeTemperatureSampler(types, alpha=0.5, seed=11)
    direct.set_epoch(3)
    assert list(advanced) == list(direct)


def test_sampler_differs_across_seeds() -> None:
    """シードを変えると、順序が変わることを確かめる。"""
    types = _make_types({"choice": 100, "noul": 25, "score": 9})
    first = list(TypeTemperatureSampler(types, alpha=0.5, seed=1))
    second = list(TypeTemperatureSampler(types, alpha=0.5, seed=2))
    assert first != second


def test_sampler_type_counts_are_stable_across_epochs() -> None:
    """型の件数が、エポックによらず同じであることを確かめる。"""
    counts = {"choice": 100, "noul": 25, "score": 9}
    types = _make_types(counts)
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=4)
    expected = allocate_type_quotas(counts, 0.5)
    for epoch in range(4):
        sampler.set_epoch(epoch)
        assert dict(Counter(types[i] for i in sampler)) == expected


def test_sampler_single_type_yields_each_sample_once() -> None:
    """型が 1 つなら、α によらず各サンプルが 1 回ずつ現れることを確かめる。"""
    types = _make_types({"choice": 30})
    order = list(TypeTemperatureSampler(types, alpha=0.5, seed=0))
    assert sorted(order) == list(range(30))


def test_sampler_empty_dataset_yields_nothing() -> None:
    """データが空なら、長さ 0 で何も返さないことを確かめる。"""
    sampler = TypeTemperatureSampler([], alpha=0.5, seed=0)
    assert len(sampler) == 0
    assert list(sampler) == []


def test_sampler_one_sample_per_type_alpha_zero_keeps_total() -> None:
    """各型が 1 件だけでも、総数が保たれることを確かめる。"""
    types = ["choice", "noul", "score"]
    order = list(TypeTemperatureSampler(types, alpha=0.0, seed=0))
    assert sorted(order) == [0, 1, 2]


@pytest.mark.parametrize("alpha", [-0.1, math.nan, math.inf])
def test_sampler_rejects_invalid_alpha(alpha: float) -> None:
    """不正な α は、構築の時点で `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError, match="alpha"):
        TypeTemperatureSampler(["choice"], alpha=alpha)


def test_sampler_seeds_generator_with_epoch_seed_without_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抽出の乱数は、サンプラーのシードとエポックから、ずらす量 0 で作る。"""
    calls: list[tuple[tuple[int, ...], dict[str, int]]] = []
    real_epoch_seed = type_sampler_module.epoch_seed

    def spy(*args: int, **kwargs: int) -> int:
        calls.append((args, kwargs))
        return real_epoch_seed(*args, **kwargs)

    monkeypatch.setattr(type_sampler_module, "epoch_seed", spy)
    sampler = TypeTemperatureSampler(["choice", "noul"], alpha=1.0, seed=7)
    sampler.set_epoch(4)

    list(sampler)

    assert calls == [((7, 4), {})]
