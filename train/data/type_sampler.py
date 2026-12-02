"""質問タイプの温度サンプリングを行う訓練用サンプラー。

質問タイプ (Choice、Score、Noul) ごとの件数に偏りがあると、件数の多い型の勾配が支配的になる。
型の抽出確率を件数 N の α 乗に比例させ、件数の少ない型の比率を引き上げる。
タイプ内ではサンプルを一様に引くため、データセットの比率は変えない。
"""

import math
from collections.abc import Iterator, Mapping, Sequence

import torch
from torch.utils.data import Sampler

DEFAULT_TYPE_SAMPLING_ALPHA = 0.5
"""型の温度サンプリングの指数 α の既定値。"""

_EPOCH_SEED_STRIDE = 1_000_003
"""エポックごとにシードをずらす歩幅 (`JevDataset` の候補シャッフルと同じ素数)。"""


def validate_type_sampling_alpha(alpha: float) -> None:
    """温度サンプリングの指数 α の値を検査する。

    Args:
        alpha (float): 指数。0 で型ごとに均等、1 で件数の比のまま。

    Raises:
        ValueError: α が負、`NaN`、または無限大の場合。
    """
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha は 0 以上の有限な値にしてください: {alpha}。")


def _compute_weights(type_counts: Mapping[str, int], alpha: float) -> dict[str, float]:
    """型ごとの重み (件数の α 乗) を求める。

    件数 0 の型は、α=0 でも重みを持たせない (0 ** 0 は 1 になるため)。
    α が大きく、件数の α 乗が浮動小数の範囲を超える場合は、最大件数で割った比の α 乗に切り替える。
    比の累乗は 1 以下に収まり、桁あふれしない。通常の範囲では件数の α 乗をそのまま使う。
    α=1 で、割当が件数と厳密に一致するためである。

    Args:
        type_counts (Mapping[str, int]): 型名から件数への対応。
        alpha (float): 検査済みの指数。

    Returns:
        dict[str, float]: 型名から重みへの対応。
    """
    try:
        return {
            name: (float(count) ** alpha if count > 0 else 0.0)
            for name, count in type_counts.items()
        }
    except OverflowError:
        pass

    max_count = max(type_counts.values(), default=0)
    if max_count <= 0:
        return dict.fromkeys(type_counts, 0.0)
    return {
        name: ((count / max_count) ** alpha if count > 0 else 0.0)
        for name, count in type_counts.items()
    }


def allocate_type_quotas(
    type_counts: Mapping[str, int],
    alpha: float,
) -> dict[str, int]:
    """型ごとの抽出件数を、件数の α 乗に比例させて割り当てる。

    合計は元の総件数と等しい。端数は最大剰余法で配分し、剰余が同じ場合は型名の昇順で決める。
    件数が 0 の型には 0 を割り当てる。
    α が 1 を超えると、件数の少ない型の割当が 0 になり、その型がエポックから消えることがある。

    Args:
        type_counts (Mapping[str, int]): 型名から訓練データの件数への対応。
        alpha (float): 指数。0 で型ごとに均等、1 で件数の比のまま。

    Returns:
        dict[str, int]: 型名から抽出件数への対応。キーは `type_counts` と同じ。

    Raises:
        ValueError: α が不正な場合、または件数が負の場合。
    """
    validate_type_sampling_alpha(alpha)
    for name, count in type_counts.items():
        if count < 0:
            raise ValueError(f"型 '{name}' の件数が負です: {count}。")

    total = sum(type_counts.values())
    weights = _compute_weights(type_counts, alpha)
    weight_sum = sum(weights.values())
    if total == 0 or weight_sum == 0.0:
        return dict.fromkeys(type_counts, 0)

    ideals = {name: total * weight / weight_sum for name, weight in weights.items()}
    quotas = {name: math.floor(ideal) for name, ideal in ideals.items()}
    # 最大剰余法: 小数部が大きい型から 1 件ずつ足す。同じ小数部は型名の昇順。
    shortage = total - sum(quotas.values())
    by_remainder = sorted(
        (name for name, weight in weights.items() if weight > 0.0),
        key=lambda name: (-(ideals[name] - quotas[name]), name),
    )
    for name in by_remainder[:shortage]:
        quotas[name] += 1
    return quotas


class TypeTemperatureSampler(Sampler[int]):
    """型の抽出確率を件数の α 乗に比例させる、再現可能な訓練用サンプラー。

    1 エポックの件数は、訓練データの全件数のままである。
    件数の少ない型は全サンプルを繰り返して引き、多い型は一部を引かない。
    引く順序は、シードとエポックから決まる。検証には使わない (検証は全件を同じ順で読む)。
    """

    def __init__(
        self,
        question_types: Sequence[str],
        alpha: float = DEFAULT_TYPE_SAMPLING_ALPHA,
        seed: int = 42,
    ) -> None:
        """サンプラーを初期化する。

        Args:
            question_types (Sequence[str]): 訓練データの各サンプルの型名 (添字がサンプルの添字)。
            alpha (float): 指数。0 で型ごとに均等、1 で件数の比のまま。
            seed (int): 乱数のシード。

        Raises:
            ValueError: α が不正な場合。
        """
        validate_type_sampling_alpha(alpha)
        self.question_types = list(question_types)
        self.alpha = alpha
        self.seed = seed
        self.epoch = 0
        self._indices_by_type: dict[str, list[int]] = {}
        for index, name in enumerate(self.question_types):
            self._indices_by_type.setdefault(name, []).append(index)
        self._quotas = allocate_type_quotas(
            {name: len(indices) for name, indices in self._indices_by_type.items()},
            alpha,
        )

    def set_epoch(self, epoch: int) -> None:
        """エポック番号を更新し、次のエポックの抽出順を切り替える。

        Args:
            epoch (int): 新しいエポック番号。
        """
        self.epoch = epoch

    def __len__(self) -> int:
        """1 エポックで引くサンプル数 (訓練データの全件数) を返す。

        Returns:
            int: サンプル数。
        """
        return len(self.question_types)

    def __iter__(self) -> Iterator[int]:
        """シードとエポックから決まる順序で、サンプルの添字を返す。

        Returns:
            Iterator[int]: サンプルの添字のイテレータ。
        """
        generator = torch.Generator()
        generator.manual_seed(
            (self.seed + self.epoch * _EPOCH_SEED_STRIDE) & 0xFFFFFFFF
        )

        drawn: list[int] = []
        for name, indices in self._indices_by_type.items():
            quota = self._quotas[name]
            # 全サンプルの並べ替えを繰り返し、割当件数で打ち切る。
            # 出現回数の差が 1 回以内に収まり、打ち切りで落ちるサンプルは一様に選ばれる。
            picked: list[int] = []
            while len(picked) < quota:
                permutation = torch.randperm(len(indices), generator=generator).tolist()
                picked.extend(indices[position] for position in permutation)
            drawn.extend(picked[:quota])

        order = torch.randperm(len(drawn), generator=generator).tolist()
        return iter([drawn[position] for position in order])


__all__ = [
    "DEFAULT_TYPE_SAMPLING_ALPHA",
    "TypeTemperatureSampler",
    "allocate_type_quotas",
    "validate_type_sampling_alpha",
]
