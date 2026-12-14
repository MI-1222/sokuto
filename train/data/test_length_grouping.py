"""長さの近いサンプルをまとめるバッチサンプラーの単体テスト。

純粋ロジック (パディングの割合、塊の中の並べ替え、バッチサンプラー) は、手計算の値と性質で確かめる。
トークン長の算出は、実トークナイザーで、候補の並べ替えに長さが依存しないことを確かめる。
"""

import math
import random
from collections import Counter
from itertools import pairwise
from typing import Any, cast

import pytest
import torch
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import DataLoader, Dataset

from data import length_grouping as length_grouping_module
from data.formatter import tokenize_sample
from data.length_grouping import (
    DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER,
    LengthGroupedBatchSampler,
    compute_padding_ratio,
    compute_token_lengths,
    group_indices_by_length,
    validate_length_grouping_settings,
)
from data.schema import QuestionType, UnifiedSample
from data.type_sampler import TypeTemperatureSampler
from models.backbone import DEFAULT_MODERNBERT_MODEL_ID, prepare_backbone_and_tokenizer


def _generator(seed: int = 0) -> torch.Generator:
    """シードを固定した乱数生成器を作る。"""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _flatten(batches: list[list[int]]) -> list[int]:
    """バッチの一覧を、添字の 1 本の並びにする。"""
    return [index for batch in batches for index in batch]


def _random_lengths(count: int, seed: int = 0) -> list[int]:
    """10〜200 の長さを、固定のシードで作る。"""
    rng = random.Random(seed)
    return [rng.randint(10, 200) for _ in range(count)]


# --- validate_length_grouping_settings ---


@pytest.mark.parametrize(
    ("batch_size", "chunk_multiplier"),
    [(1, 1), (16, 50), (4, 1000)],
    ids=["最小", "既定", "大きな倍数"],
)
def test_validate_length_grouping_settings_accepts_valid_values(
    batch_size: int, chunk_multiplier: int
) -> None:
    """1 以上の値が受け入れられることを確かめる。"""
    validate_length_grouping_settings(batch_size, chunk_multiplier)


@pytest.mark.parametrize(
    ("batch_size", "chunk_multiplier"),
    [(0, 50), (-1, 50), (16, 0), (16, -3)],
    ids=["サイズ0", "サイズ負", "倍数0", "倍数負"],
)
def test_validate_length_grouping_settings_rejects_invalid_values(
    batch_size: int, chunk_multiplier: int
) -> None:
    """1 未満の値が `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="1 以上"):
        validate_length_grouping_settings(batch_size, chunk_multiplier)


def test_default_chunk_multiplier_is_in_tens() -> None:
    """既定の倍数が、バッチの数十倍であることを確かめる。"""
    assert DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER == 50


# --- compute_padding_ratio ---


@pytest.mark.parametrize(
    ("lengths", "batches", "expected"),
    [
        # 全トークン 2*2 + 2*4 = 12、有効 10。
        ([1, 2, 3, 4], [[0, 1], [2, 3]], 2 / 12),
        # 全トークン 2*4 + 2*3 = 14、有効 10。
        ([1, 2, 3, 4], [[0, 3], [1, 2]], 4 / 14),
        ([5, 5, 5, 5], [[0, 1], [2, 3]], 0.0),
        ([7], [[0]], 0.0),
        # 同じ添字が 1 つのバッチに複数回入ってもよい (温度サンプリングの繰り返し)。
        ([2, 6], [[0, 0, 1]], (18 - 10) / 18),
        # 長さ 0 だけで、全トークンが 0 の場合。
        ([0, 0], [[0, 1]], 0.0),
        ([1, 2], [], 0.0),
    ],
    ids=[
        "隣どうし",
        "端どうし",
        "同じ長さ",
        "1件",
        "同じ添字の重複",
        "長さ0",
        "バッチなし",
    ],
)
def test_compute_padding_ratio_matches_hand_calculation(
    lengths: list[int], batches: list[list[int]], expected: float
) -> None:
    """手計算した割合と一致することを確かめる。"""
    assert compute_padding_ratio(lengths, batches) == pytest.approx(expected, abs=1e-12)


def test_compute_padding_ratio_accepts_iterator_of_batches() -> None:
    """バッチをイテレータで渡しても、同じ値になることを確かめる。"""
    lengths = [1, 2, 3, 4]
    value = compute_padding_ratio(lengths, iter([[0, 1], [2, 3]]))
    assert value == pytest.approx(2 / 12, abs=1e-12)


def test_compute_padding_ratio_rejects_empty_batch_with_clear_message() -> None:
    """空のバッチが、`max()` の例外ではなく、空であることを示す `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="空のバッチ"):
        compute_padding_ratio([1, 2], [[0], []])


@pytest.mark.parametrize(
    ("lengths", "batches"),
    [
        ([1, 2], [[0, 2]]),
        ([1, 2], [[-1]]),
        ([1, -2], [[0, 1]]),
    ],
    ids=["範囲外の添字", "負の添字", "負の長さ"],
)
def test_compute_padding_ratio_rejects_invalid_input(
    lengths: list[int], batches: list[list[int]]
) -> None:
    """不正な入力が `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="."):
        compute_padding_ratio(lengths, batches)


# --- group_indices_by_length ---


def test_group_indices_by_length_hand_calculated_chunks() -> None:
    """塊の中の長さ順と、バッチの分け方を手計算と照合する。

    塊は 2 バッチ分 (4 件)。1 つ目の塊 [0, 1, 2, 3] の長さは (5, 1, 4, 2) で、
    昇順は添字 [1, 3, 2, 0]。2 つ目の塊 [4, 5, 6, 7] は (8, 3, 7, 6) で、昇順は [5, 7, 6, 4]。
    """
    batches = group_indices_by_length(
        order=list(range(8)),
        lengths=[5, 1, 4, 2, 8, 3, 7, 6],
        batch_size=2,
        chunk_multiplier=2,
        generator=_generator(),
    )
    assert sorted(batches) == [[1, 3], [2, 0], [5, 7], [6, 4]]


def test_group_indices_by_length_keeps_multiset_with_repeated_indices() -> None:
    """同じ添字が複数回あっても、出現回数が保たれることを確かめる。"""
    order = [0, 0, 1, 1, 1, 2, 3, 3, 0, 2]
    batches = group_indices_by_length(
        order=order,
        lengths=[3, 9, 1, 5],
        batch_size=3,
        chunk_multiplier=2,
        generator=_generator(),
    )
    assert Counter(_flatten(batches)) == Counter(order)


@pytest.mark.parametrize("count", [1, 5, 16, 17, 31, 32, 100])
def test_group_indices_by_length_batch_sizes(count: int) -> None:
    """バッチ数が切り上げの件数で、短いバッチは最大 1 つだけであることを確かめる。"""
    batches = group_indices_by_length(
        order=list(range(count)),
        lengths=_random_lengths(count),
        batch_size=8,
        chunk_multiplier=2,
        generator=_generator(),
    )
    assert len(batches) == math.ceil(count / 8)
    short = [batch for batch in batches if len(batch) < 8]
    assert len(short) == (0 if count % 8 == 0 else 1)
    assert all(len(batch) == count % 8 for batch in short)


def test_group_indices_by_length_empty_order() -> None:
    """並びが空なら、バッチも空であることを確かめる。"""
    batches = group_indices_by_length(
        order=[], lengths=[], batch_size=4, chunk_multiplier=3, generator=_generator()
    )
    assert batches == []


def test_group_indices_by_length_narrows_padding() -> None:
    """バッチ内の長さの幅とパディングの割合が、まとめる前より大きく縮むことを確かめる。"""
    count = 4000
    lengths = _random_lengths(count)
    order = list(range(count))
    rng = random.Random(1)
    rng.shuffle(order)
    plain = [order[i : i + 16] for i in range(0, count, 16)]
    grouped = group_indices_by_length(
        order=order,
        lengths=lengths,
        batch_size=16,
        chunk_multiplier=50,
        generator=_generator(),
    )

    def mean_spread(batches: list[list[int]]) -> float:
        spreads = [
            max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches
        ]
        return sum(spreads) / len(spreads)

    assert mean_spread(grouped) < mean_spread(plain) / 5
    assert (
        compute_padding_ratio(lengths, grouped)
        < compute_padding_ratio(lengths, plain) / 3
    )


def test_group_indices_by_length_chunk_multiplier_one_only_reorders_within_batches() -> (
    None
):
    """倍数が 1 なら、各バッチの顔ぶれが、元の並びの区切りと同じであることを確かめる。"""
    count = 40
    lengths = _random_lengths(count)
    order = list(range(count))
    batches = group_indices_by_length(
        order=order,
        lengths=lengths,
        batch_size=8,
        chunk_multiplier=1,
        generator=_generator(),
    )
    assert sorted(sorted(batch) for batch in batches) == [
        sorted(order[i : i + 8]) for i in range(0, count, 8)
    ]


def test_group_indices_by_length_huge_multiplier_sorts_globally() -> None:
    """塊が全体を覆うなら、バッチの長さの範囲が互いに重ならないことを確かめる。"""
    count = 80
    lengths = _random_lengths(count)
    batches = group_indices_by_length(
        order=list(range(count)),
        lengths=lengths,
        batch_size=8,
        chunk_multiplier=10_000,
        generator=_generator(),
    )
    ranges = sorted(
        (min(lengths[i] for i in b), max(lengths[i] for i in b)) for b in batches
    )
    for (_, upper), (lower, _) in pairwise(ranges):
        assert upper <= lower


def test_group_indices_by_length_orders_each_batch_ascending() -> None:
    """バッチの中が、長さの昇順であることを確かめる。"""
    lengths = _random_lengths(64)
    batches = group_indices_by_length(
        order=list(range(64)),
        lengths=lengths,
        batch_size=8,
        chunk_multiplier=4,
        generator=_generator(),
    )
    for batch in batches:
        values = [lengths[i] for i in batch]
        assert values == sorted(values)


def test_group_indices_by_length_keeps_original_order_for_ties() -> None:
    """同じ長さの添字が、元の並びの前後を保つことを確かめる。"""
    order = [5, 3, 9, 1, 7, 2, 8, 0, 6, 4]
    batches = group_indices_by_length(
        order=order,
        lengths=[4] * 10,
        batch_size=5,
        chunk_multiplier=2,
        generator=_generator(),
    )
    assert sorted(batches) == sorted([order[:5], order[5:]])


def test_group_indices_by_length_hand_calculated_short_batch_stays_last() -> None:
    """短いバッチが混ぜられず、常に末尾に置かれることを手計算と照合する。

    塊が全体を覆う場合 (9 件、バッチサイズ 4)、長さの昇順は添字 [1, 3, 5, 2, 0, 7, 6, 4, 8]。
    バッチは [1, 3, 5, 2]、[0, 7, 6, 4]、[8] で、短い [8] は、どのシードでも末尾に置かれる。
    """
    for seed in range(10):
        batches = group_indices_by_length(
            order=list(range(9)),
            lengths=[5, 1, 4, 2, 8, 3, 7, 6, 9],
            batch_size=4,
            chunk_multiplier=10,
            generator=_generator(seed),
        )
        assert batches[-1] == [8], seed
        assert sorted(batches[:-1]) == [[0, 7, 6, 4], [1, 3, 5, 2]], seed


@pytest.mark.parametrize("count", [5, 17, 31, 100])
def test_group_indices_by_length_short_batch_is_always_last(count: int) -> None:
    """件数がバッチサイズで割り切れないとき、短いバッチが末尾にだけ置かれることを確かめる。

    `accelerate` の `BatchSamplerShard` は、短いバッチが末尾にだけ来ることを前提にする。
    """
    for seed in range(10):
        batches = group_indices_by_length(
            order=list(range(count)),
            lengths=_random_lengths(count),
            batch_size=8,
            chunk_multiplier=2,
            generator=_generator(seed),
        )
        assert [len(batch) for batch in batches[:-1]] == [8] * (len(batches) - 1)
        assert len(batches[-1]) == count % 8


def test_group_indices_by_length_shuffles_last_batch_when_all_batches_are_full() -> (
    None
):
    """件数が割り切れるときは、最後のバッチも他と同じく混ぜられることを確かめる。

    塊が全体を覆う 64 件では、長さが最大のバッチが、塊の末尾のバッチになる。
    その位置が、シードによって末尾以外にも動く。
    """
    lengths = _random_lengths(64)
    longest = max(range(64), key=lengths.__getitem__)
    positions: set[int] = set()
    for seed in range(20):
        batches = group_indices_by_length(
            order=list(range(64)),
            lengths=lengths,
            batch_size=8,
            chunk_multiplier=10,
            generator=_generator(seed),
        )
        positions.add(next(i for i, batch in enumerate(batches) if longest in batch))
    assert len(positions) > 1


def test_group_indices_by_length_batch_order_is_shuffled() -> None:
    """バッチの順が、長さ順のままではなく混ざることを確かめる。"""
    count = 800
    lengths = _random_lengths(count)
    batches = group_indices_by_length(
        order=list(range(count)),
        lengths=lengths,
        batch_size=8,
        chunk_multiplier=100,
        generator=_generator(),
    )
    maxima = [max(lengths[i] for i in batch) for batch in batches]
    assert maxima != sorted(maxima)
    assert maxima != sorted(maxima, reverse=True)


def test_group_indices_by_length_is_reproducible_by_generator_seed() -> None:
    """同じシードなら同じ結果、別のシードならバッチの順が変わることを確かめる。"""
    lengths = _random_lengths(300)
    kwargs: dict[str, Any] = {
        "order": list(range(300)),
        "lengths": lengths,
        "batch_size": 8,
        "chunk_multiplier": 5,
    }
    first = group_indices_by_length(generator=_generator(3), **kwargs)
    again = group_indices_by_length(generator=_generator(3), **kwargs)
    other = group_indices_by_length(generator=_generator(4), **kwargs)
    assert first == again
    assert first != other
    assert Counter(_flatten(first)) == Counter(_flatten(other))


@pytest.mark.parametrize(
    ("batch_size", "chunk_multiplier", "lengths", "order"),
    [
        (0, 2, [1, 2], [0, 1]),
        (2, 0, [1, 2], [0, 1]),
        (2, 2, [1, 2], [0, 2]),
        (2, 2, [1, 2], [-1]),
        (2, 2, [1, -2], [0, 1]),
    ],
    ids=["サイズ0", "倍数0", "範囲外", "負の添字", "負の長さ"],
)
def test_group_indices_by_length_rejects_invalid_input(
    batch_size: int, chunk_multiplier: int, lengths: list[int], order: list[int]
) -> None:
    """不正な入力が `ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="."):
        group_indices_by_length(
            order=order,
            lengths=lengths,
            batch_size=batch_size,
            chunk_multiplier=chunk_multiplier,
            generator=_generator(),
        )


# --- LengthGroupedBatchSampler ---


def _type_sampler_and_lengths(
    seed: int = 5,
) -> tuple[TypeTemperatureSampler, list[int], list[str]]:
    """型の偏った温度サンプラーと、長さのばらつくサンプルを作る。"""
    types = ["choice"] * 90 + ["noul"] * 25 + ["score"] * 9
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=seed)
    return sampler, _random_lengths(len(types), seed=seed), types


def test_batch_sampler_len_is_ceil_of_sampler_length() -> None:
    """バッチ数が、元のサンプラーの件数をバッチサイズで切り上げた値であることを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=16)
    assert len(batch_sampler) == math.ceil(124 / 16)
    assert len(list(batch_sampler)) == len(batch_sampler)


@pytest.mark.parametrize("epoch", [0, 1, 2, 7])
def test_batch_sampler_keeps_appearance_counts_of_type_sampler(epoch: int) -> None:
    """各サンプルの出現回数と、型ごとの抽出件数が、元のサンプラーと一致することを確かめる。"""
    sampler, lengths, types = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(
        sampler, lengths, batch_size=8, chunk_multiplier=4
    )
    batch_sampler.set_epoch(epoch)
    expected = Counter(sampler)
    drawn = _flatten(list(batch_sampler))
    assert Counter(drawn) == expected
    assert Counter(types[i] for i in drawn) == Counter(types[i] for i in sampler)


def test_batch_sampler_never_mixes_samples_across_chunks() -> None:
    """各バッチの中身が、元の並びの 1 つの塊の中に収まることを確かめる。

    倍数 2、バッチサイズ 8 なら、元の並びの 16 件ずつが 1 つの塊になる。
    添字が重複しない並びを使い、バッチがどの塊に属するかを一意に決める。
    """

    class UniqueOrderSampler:
        def __init__(self, order: list[int]) -> None:
            self.order = order

        def __iter__(self):
            return iter(self.order)

        def __len__(self) -> int:
            return len(self.order)

    order = list(range(100))
    random.Random(4).shuffle(order)
    batch_sampler = LengthGroupedBatchSampler(
        UniqueOrderSampler(order),
        _random_lengths(100),
        batch_size=8,
        chunk_multiplier=2,
    )
    chunk_of = {index: position // 16 for position, index in enumerate(order)}
    for batch in batch_sampler:
        assert len({chunk_of[index] for index in batch}) == 1


def test_batch_sampler_narrows_length_spread_against_plain_batches() -> None:
    """まとめた後のパディングの割合が、まとめる前より小さいことを確かめる。"""
    types = ["choice"] * 3000 + ["noul"] * 800 + ["score"] * 200
    sampler = TypeTemperatureSampler(types, alpha=0.5, seed=1)
    lengths = _random_lengths(len(types), seed=2)
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=16)
    plain, grouped = batch_sampler.plan_epoch()
    assert (
        compute_padding_ratio(lengths, grouped)
        < compute_padding_ratio(lengths, plain) / 3
    )


def test_batch_sampler_plan_epoch_matches_iteration_and_sampler_order() -> None:
    """`plan_epoch` の 2 つの値が、元の並びの区切りと、`__iter__` の結果に一致することを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=16)
    batch_sampler.set_epoch(3)
    plain, grouped = batch_sampler.plan_epoch()
    order = list(sampler)
    assert plain == [order[i : i + 16] for i in range(0, len(order), 16)]
    assert grouped == list(batch_sampler)


def test_batch_sampler_is_reproducible_by_seed_and_epoch() -> None:
    """同じシードとエポックなら同じ並び、エポックかシードが違えば別の並びになることを確かめる。"""
    sampler_a, lengths, _ = _type_sampler_and_lengths()
    sampler_b, _, _ = _type_sampler_and_lengths()
    sampler_c, _, _ = _type_sampler_and_lengths()
    first = LengthGroupedBatchSampler(sampler_a, lengths, batch_size=8, seed=11)
    same = LengthGroupedBatchSampler(sampler_b, lengths, batch_size=8, seed=11)
    other_seed = LengthGroupedBatchSampler(sampler_c, lengths, batch_size=8, seed=12)

    assert list(first) == list(same)
    # 同じエポックで続けて反復しても、同じ並びになる。
    assert list(first) == list(first)
    assert list(first) != list(other_seed)

    before = list(first)
    first.set_epoch(1)
    same.set_epoch(1)
    assert list(first) == list(same)
    assert list(first) != before


def test_batch_sampler_batch_order_seed_is_separate_from_type_sampler_seed() -> None:
    """型サンプラーのシードが同じでも、バッチ順のシードを変えれば、バッチの順だけが変わることを確かめる。"""
    sampler_a, lengths, _ = _type_sampler_and_lengths()
    sampler_b, _, _ = _type_sampler_and_lengths()
    one = list(LengthGroupedBatchSampler(sampler_a, lengths, batch_size=8, seed=1))
    two = list(LengthGroupedBatchSampler(sampler_b, lengths, batch_size=8, seed=2))
    assert one != two
    assert sorted(one) == sorted(two)


def test_batch_sampler_set_epoch_forwards_to_inner_sampler() -> None:
    """`set_epoch` が、元のサンプラーにも伝わることを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=8)
    batch_sampler.set_epoch(5)
    assert batch_sampler.epoch == 5
    assert sampler.epoch == 5
    assert batch_sampler.sampler is sampler


def test_batch_sampler_works_with_sampler_without_set_epoch() -> None:
    """`set_epoch` を持たないサンプラーでも、エポックを進められることを確かめる。"""

    class FixedSampler:
        def __iter__(self):
            return iter(range(20))

        def __len__(self) -> int:
            return 20

    batch_sampler = LengthGroupedBatchSampler(
        FixedSampler(), _random_lengths(20), batch_size=4, chunk_multiplier=2
    )
    batch_sampler.set_epoch(2)
    assert Counter(_flatten(list(batch_sampler))) == Counter(range(20))


@pytest.mark.parametrize("epoch", [0, 1, 2, 3, 4])
def test_batch_sampler_keeps_only_the_last_batch_short(epoch: int) -> None:
    """全てのエポックで、短いバッチが末尾の 1 つだけであることを確かめる (124 件、バッチサイズ 16)。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=16)
    batch_sampler.set_epoch(epoch)
    sizes = [len(batch) for batch in batch_sampler]
    assert sizes == [16] * 7 + [12]


@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_batch_sampler_is_shardable_by_accelerate_batch_sampler_shard(
    epoch: int,
) -> None:
    """2 プロセス分の `BatchSamplerShard` を通しても、全サンプルがいずれかの分担に入ることを確かめる。

    短いバッチが途中にあると、そのグループの分担が出力されず、サンプルが欠ける。
    """
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=8)
    batch_sampler.set_epoch(epoch)
    drawn = set(_flatten(list(batch_sampler)))
    shards = [
        list(
            BatchSamplerShard(
                cast(Any, batch_sampler), num_processes=2, process_index=i
            )
        )
        for i in range(2)
    ]
    assert len(shards[0]) == len(shards[1])
    covered = {index for shard in shards for batch in shard for index in batch}
    assert covered >= drawn


def test_batch_order_changes_with_epoch_even_if_inner_order_is_fixed() -> None:
    """元のサンプラーの並びが同じでも、エポックを進めるとバッチの順が変わることを確かめる。

    元のサンプラーの並びは固定のまま、このクラスの乱数だけにエポックが効くことを分けて確かめる。
    """

    class FixedSampler:
        def __iter__(self):
            return iter(range(200))

        def __len__(self) -> int:
            return 200

    batch_sampler = LengthGroupedBatchSampler(
        FixedSampler(), _random_lengths(200), batch_size=4, chunk_multiplier=5, seed=3
    )
    first = list(batch_sampler)
    batch_sampler.set_epoch(1)
    second = list(batch_sampler)
    assert first != second
    assert sorted(first) == sorted(second)


def test_batch_sampler_rejects_invalid_settings() -> None:
    """不正な設定が、構築の時点で `ValueError` になることを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    with pytest.raises(ValueError, match="1 以上"):
        LengthGroupedBatchSampler(sampler, lengths, batch_size=0)
    with pytest.raises(ValueError, match="1 以上"):
        LengthGroupedBatchSampler(sampler, lengths, batch_size=8, chunk_multiplier=0)


def test_batch_sampler_rejects_lengths_shorter_than_sampler_indices() -> None:
    """長さの一覧が、サンプラーの添字を覆わない場合に `ValueError` になることを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths[:-5], batch_size=8)
    with pytest.raises(ValueError, match="."):
        list(batch_sampler)


def test_dataloader_yields_batches_of_batch_sampler() -> None:
    """`DataLoader` に渡したとき、バッチサンプラーのバッチが、そのままの中身と順で出ることを確かめる。"""
    sampler, lengths, _ = _type_sampler_and_lengths()
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=8)
    dataset = cast(Dataset[int], list(range(len(lengths))))
    loader: DataLoader[Any] = DataLoader(dataset, batch_sampler=batch_sampler)
    assert [[int(i) for i in batch] for batch in loader] == list(batch_sampler)
    assert len(loader) == len(batch_sampler)


# --- compute_token_lengths (実トークナイザー) ---


@pytest.fixture(scope="module")
def modernbert_tokenizer_and_op():
    """ModernBERT トークナイザーと [OP] トークン ID を提供するフィクスチャ。"""
    _, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        DEFAULT_MODERNBERT_MODEL_ID
    )
    return tokenizer, op_token_id


def _choice_sample(
    index: int, state: str, descriptions: list[str], target: str = "opt_0"
) -> UnifiedSample:
    """Choice のサンプルを作る。"""
    return UnifiedSample(
        dataset_name="fake",
        sample_id=f"choice_{index}",
        question_type=QuestionType.CHOICE,
        state=state,
        instructions="カテゴリを選択せよ。",
        criteria={f"opt_{i}": text for i, text in enumerate(descriptions)},
        target=target,
    )


def _mixed_samples() -> list[UnifiedSample]:
    """型、候補数、説明文の有無、長さの違うサンプルを作る。"""
    long_state = "配送が遅れています。" * 200
    return [
        _choice_sample(
            0,
            "カードを解約したい。",
            ["配送の遅延", "カードの解約", "暗証番号の再設定"],
        ),
        _choice_sample(
            1, "Cancel my card.", ["Delivery delay", "", "Reset PIN", "", "為替レート"]
        ),
        _choice_sample(2, "短い。", ["あ", "い"], target="opt_1"),
        _choice_sample(
            3,
            long_state,
            ["配送の遅延", "カードの解約", "暗証番号の再設定", "残高の照会"],
        ),
        UnifiedSample(
            dataset_name="fake",
            sample_id="score_0",
            question_type=QuestionType.SCORE,
            state="対応は丁寧だった。",
            instructions="満足度を評価せよ。",
            criteria={"0": "低い", "1": "やや低い", "2": "普通", "3": "高い"},
            target="2",
        ),
        UnifiedSample(
            dataset_name="fake",
            sample_id="noul_0",
            question_type=QuestionType.NOUL,
            state="この文は肯定的である。",
            instructions="真偽を判定せよ。",
            criteria={"true": "真", "false": "偽"},
            target="true",
        ),
    ]


def test_compute_token_lengths_matches_tokenize_sample(
    modernbert_tokenizer_and_op,
) -> None:
    """長さが、`tokenize_sample` の `input_ids` の長さと一致し、サンプルと同じ順であることを確かめる。"""
    tokenizer, op_token_id = modernbert_tokenizer_and_op
    samples = _mixed_samples()
    lengths = compute_token_lengths(samples, tokenizer, op_token_id, max_length=128)
    expected = [
        int(
            tokenize_sample(s, tokenizer, op_token_id, max_length=128)[
                "input_ids"
            ].size(0)
        )
        for s in samples
    ]
    assert lengths == expected
    # 長い State は max_length に切り詰められる。短いサンプルは、それより短い。
    assert lengths[3] == 128
    assert all(0 < value <= 128 for value in lengths)
    assert lengths[2] < lengths[3]


@pytest.mark.parametrize("seed", list(range(8)))
def test_token_length_is_invariant_under_candidate_shuffling(
    modernbert_tokenizer_and_op, seed: int
) -> None:
    """Choice の候補を並べ替えても、トークン長が変わらないことを確かめる。

    説明文が空の候補 (識別子で代用) や、日本語、英語、切り詰めを含むサンプルで確かめる。
    """
    tokenizer, op_token_id = modernbert_tokenizer_and_op
    samples = _mixed_samples()
    base = compute_token_lengths(samples, tokenizer, op_token_id, max_length=128)
    for sample, base_length in zip(samples, base, strict=True):
        shuffled = tokenize_sample(
            sample,
            tokenizer,
            op_token_id,
            max_length=128,
            shuffle_options=True,
            seed=seed,
        )
        assert int(shuffled["input_ids"].size(0)) == base_length, sample.sample_id


def _randomized_choice_samples(count: int, seed: int) -> list[UnifiedSample]:
    """日本語、英語、記号、空の説明文、長さの違う State を混ぜた Choice を、固定のシードで作る。"""
    rng = random.Random(seed)
    words = [
        "配送", "遅延", "カード", "解約", "PIN", "残高照会", "Reporting", "suspicious",
        "charge", "為替レート", "本人確認", "ー", "（注）", "12345", "テスト用", "A/B", "100%",
    ]  # fmt: skip
    samples: list[UnifiedSample] = []
    for index in range(count):
        num_options = rng.randint(2, 8)
        descriptions = [
            " ".join(rng.choices(words, k=rng.randint(0, 6)))
            for _ in range(num_options)
        ]
        state = " ".join(rng.choices(words, k=rng.randint(1, 150)))
        samples.append(_choice_sample(index, state, descriptions))
    return samples


@pytest.mark.parametrize("max_length", [256, 1024])
def test_token_length_is_invariant_for_randomized_choice_samples(
    modernbert_tokenizer_and_op, max_length: int
) -> None:
    """乱数で作った 80 件の Choice について、候補を並べ替えても長さが変わらないことを確かめる。

    説明文の空の候補、日本語と英語と記号、候補数 2〜8、切り詰めの有無 (`max_length` 256 では切り詰めが起きる) を含む。
    各サンプルを、5 通りのシードで並べ替える。
    """
    tokenizer, op_token_id = modernbert_tokenizer_and_op
    samples = _randomized_choice_samples(80, seed=7)
    base = compute_token_lengths(samples, tokenizer, op_token_id, max_length=max_length)
    for sample, base_length in zip(samples, base, strict=True):
        for seed in range(5):
            shuffled = tokenize_sample(
                sample,
                tokenizer,
                op_token_id,
                max_length=max_length,
                shuffle_options=True,
                seed=seed,
            )
            assert int(shuffled["input_ids"].size(0)) == base_length, (
                sample.sample_id,
                seed,
            )


def test_compute_token_lengths_empty(modernbert_tokenizer_and_op) -> None:
    """サンプルが 0 件なら、空の一覧を返すことを確かめる。"""
    tokenizer, op_token_id = modernbert_tokenizer_and_op
    assert compute_token_lengths([], tokenizer, op_token_id, max_length=128) == []


def test_compute_token_lengths_rejects_unfittable_sample(
    modernbert_tokenizer_and_op,
) -> None:
    """Instructions と Criteria だけで `max_length` を超えるサンプルが、`ValueError` になることを確かめる。"""
    tokenizer, op_token_id = modernbert_tokenizer_and_op
    sample = _choice_sample(0, "短い。", ["配送の遅延" * 30, "カードの解約" * 30])
    with pytest.raises(ValueError, match="max_length"):
        compute_token_lengths([sample], tokenizer, op_token_id, max_length=16)


def test_batch_order_seed_is_offset_from_sampler_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """バッチの順序の乱数は、型のサンプラーと分けるため、シードを 7,919 だけずらして作る。"""
    calls: list[tuple[object, ...]] = []
    real_epoch_seed = length_grouping_module.epoch_seed

    def spy(*args: int) -> int:
        calls.append(args)
        return real_epoch_seed(*args)

    sampler, lengths, _ = _type_sampler_and_lengths(seed=5)
    batch_sampler = LengthGroupedBatchSampler(sampler, lengths, batch_size=8, seed=11)
    batch_sampler.set_epoch(3)
    monkeypatch.setattr(length_grouping_module, "epoch_seed", spy)

    list(batch_sampler)

    assert (11, 3, 7_919) in calls
