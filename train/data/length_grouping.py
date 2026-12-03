"""長さの近いサンプルを同じバッチへまとめる、訓練用のバッチサンプラー。

系列長のばらつくバッチは、短いサンプルを最長のサンプルに合わせてパディングするため、計算の多くが無駄になる。
型の温度サンプリング (`data.type_sampler`) で引いた並びを、大きな塊に区切り、塊の中で長さ順に並べてから
バッチに分ける。バッチの順は混ぜるため、長さの似たバッチが連続しない。
各サンプルの出現回数は、元のサンプラーと変わらない。したがって型の抽出確率も保たれる。
"""

import math
from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol

import torch
from torch.utils.data import Sampler
from transformers import PreTrainedTokenizerFast

from data.formatter import tokenize_sample
from data.schema import UnifiedSample

DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER = 50
"""長さ順に並べる塊の大きさを、バッチサイズの何倍にするかの既定値。"""

_BATCH_ORDER_SEED_SALT = 7_919
"""バッチの順序の乱数を、サンプラーの乱数と分けるための値 (素数)。"""

_EPOCH_SEED_STRIDE = 1_000_003
"""エポックごとにシードをずらす歩幅 (`data.type_sampler` と同じ素数)。"""


class _SizedSampler(Protocol):
    """件数を持つ添字のサンプラー。"""

    def __iter__(self) -> Iterator[int]: ...

    def __len__(self) -> int: ...


def _validate_lengths(lengths: Sequence[int]) -> None:
    """系列長の一覧に、負の値が無いことを検査する。

    Args:
        lengths (Sequence[int]): サンプルの添字から系列長への対応。

    Raises:
        ValueError: 負の長さを含む場合。
    """
    for index, value in enumerate(lengths):
        if value < 0:
            raise ValueError(f"系列長が負です: 添字 {index} の長さ {value}。")


def _length_of(lengths: Sequence[int], index: int) -> int:
    """添字の系列長を、範囲を検査して返す。

    Args:
        lengths (Sequence[int]): サンプルの添字から系列長への対応。
        index (int): サンプルの添字。

    Returns:
        int: 系列長。

    Raises:
        ValueError: 添字が `lengths` の範囲外の場合。
    """
    if not 0 <= index < len(lengths):
        raise ValueError(
            f"サンプルの添字が範囲外です: {index} (長さの一覧は {len(lengths)} 件)。"
        )
    return lengths[index]


def validate_length_grouping_settings(batch_size: int, chunk_multiplier: int) -> None:
    """長さ順のバッチ化の設定を検査する。

    Args:
        batch_size (int): バッチサイズ。
        chunk_multiplier (int): 長さ順に並べる塊の大きさの、バッチサイズに対する倍数。

    Raises:
        ValueError: バッチサイズか倍数が 1 未満の場合。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size は 1 以上にしてください: {batch_size}。")
    if chunk_multiplier < 1:
        raise ValueError(
            f"chunk_multiplier は 1 以上にしてください: {chunk_multiplier}。"
        )


def compute_token_lengths(
    samples: Sequence[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    op_token_id: int,
    max_length: int,
) -> list[int]:
    """各サンプルのトークン長を求める。

    学習で使う `tokenize_sample` と同じ手順で、候補を並べ替えずに数える。
    Choice の候補の並べ替えは、トークン長を変えない (テストで確かめている)。
    State は `max_length` までに切り詰められるため、長さは `max_length` を超えない。

    Args:
        samples (Sequence[UnifiedSample]): 対象のサンプル。
        tokenizer (PreTrainedTokenizerFast): トークナイザー。
        op_token_id (int): `[OP]` トークンの ID。
        max_length (int): 最大系列長。

    Returns:
        list[int]: サンプルと同じ順のトークン長。

    Raises:
        ValueError: `tokenize_sample` が拒否するサンプルを含む場合。
    """
    return [
        int(
            tokenize_sample(
                sample=sample,
                tokenizer=tokenizer,
                op_token_id=op_token_id,
                max_length=max_length,
            )["input_ids"].size(0)
        )
        for sample in samples
    ]


def compute_padding_ratio(
    lengths: Sequence[int], batches: Iterable[Sequence[int]]
) -> float:
    """バッチごとに最長へそろえた場合の、パディングの割合を求める。

    各バッチの系列長は、バッチ内の最大長になる。割合は、
    (全トークン数 − 有効なトークン数) / 全トークン数 である。全トークン数が 0 の場合は 0.0 を返す。

    Args:
        lengths (Sequence[int]): サンプルの添字から系列長への対応。
        batches (Iterable[Sequence[int]]): バッチごとのサンプルの添字。

    Returns:
        float: パディングの割合 (0 以上 1 未満)。

    Raises:
        ValueError: 空のバッチ、`lengths` の範囲外の添字、負の長さを含む場合。
    """
    _validate_lengths(lengths)
    padded_total = 0
    real_total = 0
    for batch in batches:
        if len(batch) == 0:
            raise ValueError("空のバッチが含まれています。")
        batch_lengths = [_length_of(lengths, index) for index in batch]
        padded_total += len(batch) * max(batch_lengths)
        real_total += sum(batch_lengths)
    if padded_total == 0:
        return 0.0
    return (padded_total - real_total) / padded_total


def group_indices_by_length(
    order: Sequence[int],
    lengths: Sequence[int],
    batch_size: int,
    chunk_multiplier: int,
    generator: torch.Generator,
) -> list[list[int]]:
    """並びを大きな塊に区切り、塊の中で長さ順にそろえてバッチに分ける。

    1. `order` を `batch_size * chunk_multiplier` 件ずつの塊に区切る (最後の塊は短くてよい)。
    2. 塊の中を長さの昇順に並べる。同じ長さの添字は、`order` での前後を保つ。
    3. 塊ごとに `batch_size` 件ずつのバッチへ分ける。最後の塊の末尾だけが、短いバッチになりうる。
    4. 短いバッチを除いた全バッチの順を、`generator` で混ぜる。短いバッチは、通常のバッチ化と同じく末尾に置く。

    添字の出現回数は `order` と一致する (同じ添字が複数回あってもよい)。

    Args:
        order (Sequence[int]): サンプルの添字の並び。
        lengths (Sequence[int]): サンプルの添字から系列長への対応。
        batch_size (int): バッチサイズ。
        chunk_multiplier (int): 塊の大きさの、バッチサイズに対する倍数。
        generator (torch.Generator): バッチの順を混ぜる乱数生成器。

    Returns:
        list[list[int]]: バッチごとのサンプルの添字。

    Raises:
        ValueError: 設定が不正な場合、`lengths` の範囲外の添字や負の長さを含む場合。
    """
    validate_length_grouping_settings(batch_size, chunk_multiplier)
    _validate_lengths(lengths)
    for index in order:
        _length_of(lengths, index)

    chunk_size = batch_size * chunk_multiplier
    batches: list[list[int]] = []
    for start in range(0, len(order), chunk_size):
        # 昇順の安定ソートのため、同じ長さの添字は、元の並びの前後を保つ。
        chunk = sorted(order[start : start + chunk_size], key=lengths.__getitem__)
        batches.extend(
            chunk[position : position + batch_size]
            for position in range(0, len(chunk), batch_size)
        )

    # 短いバッチは、通常のバッチ化と同じく末尾に置く。`accelerate` の `BatchSamplerShard` は、
    # 短いバッチが末尾にだけ来ることを前提にしており、途中にあると分担のバッチが欠ける。
    short_tail = [batches.pop()] if batches and len(batches[-1]) < batch_size else []
    shuffled = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[position] for position in shuffled] + short_tail


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """元のサンプラーが引いた並びを、長さの近いサンプルごとのバッチにまとめる。

    `DataLoader` の `batch_sampler` に渡す。1 エポックのバッチ数と、各サンプルの出現回数は、
    元のサンプラーと同じである。短いバッチは、あるとしても末尾の 1 つだけである。並びは、元のサンプラーのシードとエポック、およびこのクラスのシードから決まる。

    Attributes:
        sampler: 添字を引く元のサンプラー。`accelerate` はこの属性をたどって `set_epoch` を呼ぶ。
        lengths: サンプルの添字から系列長への対応。
        batch_size: バッチサイズ。
        chunk_multiplier: 塊の大きさの、バッチサイズに対する倍数。
        seed: バッチの順序の乱数のシード。
        epoch: 現在のエポック番号 (0 始まり)。
    """

    def __init__(
        self,
        sampler: _SizedSampler,
        lengths: Sequence[int],
        batch_size: int,
        chunk_multiplier: int = DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER,
        seed: int = 42,
    ) -> None:
        """バッチサンプラーを初期化する。

        Args:
            sampler (_SizedSampler): 添字を引く元のサンプラー。
            lengths (Sequence[int]): サンプルの添字から系列長への対応。
            batch_size (int): バッチサイズ。
            chunk_multiplier (int): 塊の大きさの、バッチサイズに対する倍数。
            seed (int): バッチの順序の乱数のシード。

        Raises:
            ValueError: バッチサイズか倍数が 1 未満の場合。
        """
        validate_length_grouping_settings(batch_size, chunk_multiplier)
        self.sampler = sampler
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.chunk_multiplier = chunk_multiplier
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """エポック番号を更新し、元のサンプラーにも伝える。

        元のサンプラーが `set_epoch` を持たない場合は、このクラスのエポックだけを更新する。

        Args:
            epoch (int): 新しいエポック番号 (0 始まり)。
        """
        self.epoch = epoch
        inner_set_epoch = getattr(self.sampler, "set_epoch", None)
        if callable(inner_set_epoch):
            inner_set_epoch(epoch)

    def __len__(self) -> int:
        """1 エポックのバッチ数を返す。

        Returns:
            int: 元のサンプラーの件数を、バッチサイズで切り上げた値。
        """
        return math.ceil(len(self.sampler) / self.batch_size)

    def _group(self, order: list[int]) -> list[list[int]]:
        """元の並びを、現在のエポックの乱数で、長さの近いバッチにまとめる。

        Args:
            order (list[int]): 元のサンプラーが引いた並び。

        Returns:
            list[list[int]]: バッチごとのサンプルの添字。
        """
        generator = torch.Generator()
        generator.manual_seed(
            (self.seed + _BATCH_ORDER_SEED_SALT + self.epoch * _EPOCH_SEED_STRIDE)
            & 0xFFFFFFFF
        )
        return group_indices_by_length(
            order=order,
            lengths=self.lengths,
            batch_size=self.batch_size,
            chunk_multiplier=self.chunk_multiplier,
            generator=generator,
        )

    def __iter__(self) -> Iterator[list[int]]:
        """長さ順にそろえたバッチを、混ぜた順で返す。

        Returns:
            Iterator[list[int]]: バッチごとのサンプルの添字のイテレータ。

        Raises:
            ValueError: 元のサンプラーの添字が、長さの一覧の範囲外の場合。
        """
        return iter(self._group(list(self.sampler)))

    def plan_epoch(self) -> tuple[list[list[int]], list[list[int]]]:
        """現在のエポックの、まとめる前とまとめた後のバッチを返す。

        パディングの割合を、まとめる前後で比べるために使う。

        Returns:
            tuple[list[list[int]], list[list[int]]]:
                - まとめる前のバッチ (元のサンプラーの並びを、先頭から `batch_size` 件ずつ区切ったもの)。
                - まとめた後のバッチ (`__iter__` と同じ)。

        Raises:
            ValueError: 元のサンプラーの添字が、長さの一覧の範囲外の場合。
        """
        order = list(self.sampler)
        plain = [
            order[start : start + self.batch_size]
            for start in range(0, len(order), self.batch_size)
        ]
        return plain, self._group(order)


__all__ = [
    "DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER",
    "LengthGroupedBatchSampler",
    "compute_padding_ratio",
    "compute_token_lengths",
    "group_indices_by_length",
    "validate_length_grouping_settings",
]
