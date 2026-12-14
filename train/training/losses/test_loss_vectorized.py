"""損失と指標集計のベクトル化の、書き換え前後の一致を確かめる単体テスト。

サンプルごとの Python のループで計算していた `JevMultiTaskLoss.forward` と
`MetricsTracker.update` を、マスクを使ったテンソル演算に書き換えた。
このテストは、書き換え前のループの実装を参照として残し、値と勾配が一致すること、
前提を破る入力を拒否すること、バッチの大きさに応じてホストへの転送が増えないことを確かめる。

許容誤差は、float32 で先に決めた次の値である。
- 損失の値: `rtol=1e-5`, `atol=1e-6`
- ロジットへの勾配: `rtol=1e-4`, `atol=1e-6`
和の順序の違いによる丸め誤差は 1e-7 程度の相対誤差であり、これらは十分に大きい。
一方で、式の取り違え (K−1 での正規化の欠落、無効候補の混入など) は 1e-2 以上の差になる。
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
from torch import Tensor

from data.schema import QuestionType
from training.losses.auxiliary_losses import description_bias_penalty
from training.losses.choice_losses import LabelSmoothedFocalLoss
from training.losses.loss import JevMultiTaskLoss
from training.losses.noul_losses import AsymmetricBCELoss, AsymmetricLoss
from training.losses.score_losses import (
    EarthMoverDistanceLoss,
    RankedProbabilityScoreLoss,
)
from training.losses.type_keys import resolve_question_type_key
from training.sft.metrics import MetricsTracker

VALUE_RTOL = 1e-5
"""損失の値の相対許容誤差 (float32)。"""

VALUE_ATOL = 1e-6
"""損失の値の絶対許容誤差 (float32)。"""

GRAD_RTOL = 1e-4
"""勾配の相対許容誤差 (float32)。"""

GRAD_ATOL = 1e-6
"""勾配の絶対許容誤差 (float32)。"""

MAX_TRANSFERS_PER_CALL = 2
"""1 回の呼び出しで許すホストへの転送の回数の上限。バッチの大きさによらない定数である。"""


# ---------------------------------------------------------------------------
# 入力の生成
# ---------------------------------------------------------------------------


def _prefix_mask(option_counts: list[int], num_options: int) -> Tensor:
    """行ごとの有効候補数から、先頭から並ぶ有効候補マスクを作る。

    Args:
        option_counts (list[int]): 行ごとの有効候補数。
        num_options (int): 候補の最大数。

    Returns:
        Tensor: 有効候補マスク `[batch_size, num_options]` (有効: True)。
    """
    positions = torch.arange(num_options).unsqueeze(0)
    return positions < torch.tensor(option_counts).unsqueeze(1)


def _make_batch(
    seed: int,
    question_types: list[Any],
    option_counts: list[int],
    num_options: int | None = None,
    scale: float = 2.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """乱数のロジットと、有効候補数に収まる正解を持つバッチを作る。

    Args:
        seed (int): 乱数のシード。
        question_types (list[Any]): 行ごとの質問種別 (Noul の行の正解は 0 か 1 になる)。
        option_counts (list[int]): 行ごとの有効候補数。
        num_options (int | None): 候補の最大数。未指定なら有効候補数の最大値。
        scale (float): ロジットの標準偏差。

    Returns:
        tuple[Tensor, Tensor, Tensor]: (ロジット、正解、有効候補マスク)。
    """
    generator = torch.Generator().manual_seed(seed)
    batch_size = len(option_counts)
    width = num_options if num_options is not None else max(max(option_counts), 1)
    logits = torch.randn(batch_size, width, generator=generator) * scale
    labels = torch.zeros(batch_size, dtype=torch.long)
    for row, (question_type, count) in enumerate(
        zip(question_types, option_counts, strict=True)
    ):
        upper = 2 if resolve_question_type_key(question_type) == "noul" else count
        labels[row] = int(torch.randint(0, max(upper, 1), (1,), generator=generator))
    return logits, labels, _prefix_mask(option_counts, width)


MIXED_TYPES: list[Any] = [
    "choice",
    "score",
    "noul",
    "choice",
    "score",
    "noul",
    "choice",
    "score",
    "choice",
    "noul",
]
"""3 つの型が混ざり、行の位置と型が一致しない並びの質問種別。"""

MIXED_COUNTS = [5, 4, 2, 3, 6, 2, 1, 0, 2, 0]
"""`MIXED_TYPES` に対応する有効候補数。1 件の Choice、0 件の Score と Noul を含む。"""

SEEDS = [0, 1, 2]
"""乱数のシード。"""


# ---------------------------------------------------------------------------
# 書き換え前の実装 (参照)
# ---------------------------------------------------------------------------


@dataclass
class _ReferenceResult:
    """参照実装の結果。

    Attributes:
        total (Tensor): 総損失。
        means (dict[str, Tensor]): 型ごとの平均損失 (重みを掛ける前)。
        counts (dict[str, int]): 型ごとの件数。
    """

    total: Tensor
    means: dict[str, Tensor] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def _reference_forward(
    loss_fn: JevMultiTaskLoss,
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    question_types: list[Any] | None,
    state_repr: Tensor | None = None,
    option_repr: Tensor | None = None,
    has_description: Tensor | None = None,
) -> _ReferenceResult:
    """サンプルごとのループで複合損失を計算する (書き換え前の `forward` と同じ手順)。

    単一サンプル用の `forward` (有効候補の先頭からの切り出し) を直接呼ぶ。

    Args:
        loss_fn (JevMultiTaskLoss): 重みと損失層を持つ複合損失。
        logits (Tensor): ロジット `[batch_size, num_options]`。
        labels (Tensor): 正解 `[batch_size]`。
        op_mask (Tensor): 有効候補マスク。
        question_types (list[Any] | None): 行ごとの質問種別。
        state_repr (Tensor | None): 文脈表現。
        option_repr (Tensor | None): 候補マーカーの表現。
        has_description (Tensor | None): 候補ごとの説明文の有無。

    Returns:
        _ReferenceResult: 総損失と型別の内訳。
    """
    device = logits.device
    losses: dict[str, list[Tensor]] = {"choice": [], "score": [], "noul": []}
    contrast_losses: list[Tensor] = []
    should_compute_contrast = (
        loss_fn.contrastive_weight > 0.0
        and state_repr is not None
        and option_repr is not None
    )
    for i in range(logits.size(0)):
        num_valid = int(op_mask[i].sum().item())
        if num_valid == 0:
            continue
        l_i = logits[i, :num_valid]
        key = resolve_question_type_key(
            question_types[i] if question_types is not None else None
        )
        if key == "score":
            losses[key].append(loss_fn.score_loss_fn(l_i, labels[i]))
        elif key == "noul":
            losses[key].append(loss_fn.noul_loss_fn(l_i, labels[i]))
        else:
            losses[key].append(loss_fn.choice_loss_fn(l_i, labels[i]))
        if should_compute_contrast:
            assert state_repr is not None
            assert option_repr is not None
            contrast_losses.append(
                loss_fn.contrastive_loss_fn(
                    state_repr[i], option_repr[i, :num_valid], labels[i]
                )
            )

    weights = {
        "choice": loss_fn.choice_weight,
        "score": loss_fn.score_weight,
        "noul": loss_fn.noul_weight,
    }
    result = _ReferenceResult(total=torch.tensor(0.0, device=device))
    weighted = torch.tensor(0.0, device=device)
    total_weight = 0.0
    for key, items in losses.items():
        if not items:
            continue
        mean = torch.stack(items).mean()
        result.means[key] = mean
        result.counts[key] = len(items)
        weighted = weighted + weights[key] * mean
        total_weight += weights[key]
    total = weighted / total_weight if total_weight > 0.0 else weighted
    if contrast_losses and loss_fn.contrastive_weight > 0.0:
        total = total + loss_fn.contrastive_weight * torch.stack(contrast_losses).mean()
    if loss_fn.description_bias_weight > 0.0:
        assert has_description is not None
        total = total + loss_fn.description_bias_weight * description_bias_penalty(
            logits, op_mask, has_description
        )
    result.total = total
    return result


def _grads(total: Tensor, inputs: list[Tensor]) -> list[Tensor]:
    """総損失の入力ごとの勾配を返す。勾配が無い (グラフに繋がらない) 入力は 0 とする。

    Args:
        total (Tensor): スカラーの損失。
        inputs (list[Tensor]): 勾配を求める入力。

    Returns:
        list[Tensor]: 入力と同じ形の勾配。
    """
    if not total.requires_grad:
        return [torch.zeros_like(item) for item in inputs]
    grads = torch.autograd.grad(total, inputs, allow_unused=True)
    return [
        torch.zeros_like(item) if grad is None else grad
        for item, grad in zip(inputs, grads, strict=True)
    ]


def _fresh(tensor: Tensor) -> Tensor:
    """勾配を要する葉テンソルとして複製する。

    Args:
        tensor (Tensor): 複製元。

    Returns:
        Tensor: 計算グラフから切り離した複製。
    """
    return tensor.detach().clone().requires_grad_(True)


# ---------------------------------------------------------------------------
# ホストへの転送の計数
# ---------------------------------------------------------------------------


class _TransferCounter:
    """テンソルからホストへ値を取り出す呼び出しの回数を数える。"""

    def __init__(self) -> None:
        """カウンタを 0 にする。"""
        self.count = 0


@pytest.fixture
def transfer_counter(monkeypatch: pytest.MonkeyPatch) -> _TransferCounter:
    """`item` や `tolist` など、デバイスとの同期を伴う呼び出しを数えるフィクスチャ。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替えに使う。

    Returns:
        _TransferCounter: 呼び出し回数を持つカウンタ。
    """
    counter = _TransferCounter()
    names = ["item", "tolist", "__bool__", "__int__", "__float__", "__index__", "cpu"]
    for name in names:
        original = getattr(torch.Tensor, name)

        def wrapper(
            self: Tensor,
            *args: Any,
            _original: Callable[..., Any] = original,
            **kwargs: Any,
        ) -> Any:
            counter.count += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, wrapper)
    return counter


# ---------------------------------------------------------------------------
# サンプル別の損失 (損失層ごと)
# ---------------------------------------------------------------------------


def _per_sample_reference(
    module: Any, logits: Tensor, labels: Tensor, option_counts: list[int]
) -> Tensor:
    """単一サンプル用の `forward` を行ごとに呼び、サンプル別の損失を並べる。

    Args:
        module (Any): 損失層。
        logits (Tensor): ロジット `[batch_size, num_options]`。
        labels (Tensor): 正解 `[batch_size]`。
        option_counts (list[int]): 行ごとの有効候補数。

    Returns:
        Tensor: サンプル別の損失 `[batch_size]` (有効候補が 0 の行は 0)。
    """
    rows: list[Tensor] = []
    for i, count in enumerate(option_counts):
        if count == 0:
            rows.append(torch.zeros((), dtype=logits.dtype))
        else:
            rows.append(module(logits[i, :count], labels[i]))
    return torch.stack(rows)


_MULTI_OPTION_MODULES: list[tuple[str, Callable[[], Any]]] = [
    ("choice_plain", lambda: LabelSmoothedFocalLoss()),
    ("choice_smoothed", lambda: LabelSmoothedFocalLoss(label_smoothing=0.1)),
    ("choice_focal", lambda: LabelSmoothedFocalLoss(focal_gamma=2.0)),
    (
        "choice_smoothed_focal",
        lambda: LabelSmoothedFocalLoss(label_smoothing=0.05, focal_gamma=1.5),
    ),
    ("score_rps", lambda: RankedProbabilityScoreLoss()),
    ("score_emd_squared", lambda: EarthMoverDistanceLoss(power=2)),
    ("score_emd_smooth_l1", lambda: EarthMoverDistanceLoss(power=1, beta=0.1)),
]

_BINARY_MODULES: list[tuple[str, Callable[[], Any]]] = [
    ("noul_bce", lambda: AsymmetricBCELoss()),
    ("noul_bce_pos_weight", lambda: AsymmetricBCELoss(pos_weight=2.5)),
    ("noul_bce_smoothed", lambda: AsymmetricBCELoss(label_smoothing=0.1)),
    (
        "noul_bce_pos_weight_smoothed",
        lambda: AsymmetricBCELoss(pos_weight=0.5, label_smoothing=0.2),
    ),
    ("noul_asl", lambda: AsymmetricLoss()),
]

PER_SAMPLE_COUNTS = [5, 2, 1, 0, 7, 3, 2, 4]
"""サンプル別の損失の検証に使う有効候補数 (1 件と 0 件、最大幅の行を含む)。"""

BINARY_COUNTS = [2, 2, 0, 2, 2, 0, 2]
"""2 候補の損失の検証に使う有効候補数。"""


def _assert_per_sample_matches_reference(
    module: Any, option_counts: list[int], seed: int, num_options: int
) -> None:
    """`forward_per_sample` が、行ごとの `forward` と値も勾配も一致することを確かめる。

    行ごとに別の重みを掛けて和を取り、どの行の勾配が誤っても検出できるようにする。

    Args:
        module (Any): 損失層。
        option_counts (list[int]): 行ごとの有効候補数。
        seed (int): 乱数のシード。
        num_options (int): 候補の最大数。
    """
    types: list[Any] = ["choice"] * len(option_counts)
    logits, labels, op_mask = _make_batch(seed, types, option_counts, num_options)
    # 2 候補の損失層は、正解を 0 か 1 に限る。
    if isinstance(module, (AsymmetricBCELoss, AsymmetricLoss)):
        labels = labels % 2
    row_weights = torch.linspace(0.5, 2.0, len(option_counts))

    reference_logits = _fresh(logits)
    reference = _per_sample_reference(module, reference_logits, labels, option_counts)
    actual_logits = _fresh(logits)
    actual = module.forward_per_sample(actual_logits, labels, op_mask)

    assert actual.shape == (len(option_counts),), (
        f"サンプル別の損失の形が誤り: {tuple(actual.shape)}。"
    )
    torch.testing.assert_close(actual, reference, rtol=VALUE_RTOL, atol=VALUE_ATOL)
    (reference_grad,) = _grads((reference * row_weights).sum(), [reference_logits])
    (actual_grad,) = _grads((actual * row_weights).sum(), [actual_logits])
    torch.testing.assert_close(
        actual_grad, reference_grad, rtol=GRAD_RTOL, atol=GRAD_ATOL
    )


@pytest.mark.parametrize("seed", SEEDS, ids=[f"seed{s}" for s in SEEDS])
@pytest.mark.parametrize(
    "factory",
    [m[1] for m in _MULTI_OPTION_MODULES],
    ids=[m[0] for m in _MULTI_OPTION_MODULES],
)
def test_forward_per_sample_matches_row_by_row_forward(
    factory: Callable[[], Any], seed: int
) -> None:
    """Choice と Score の損失層は、行ごとの `forward` と値も勾配も一致することを確かめる。

    有効候補が 1 件の行 (損失 0) と 0 件の行、最大幅の行を含む。
    """
    _assert_per_sample_matches_reference(factory(), PER_SAMPLE_COUNTS, seed, 7)


@pytest.mark.parametrize("seed", SEEDS, ids=[f"seed{s}" for s in SEEDS])
@pytest.mark.parametrize(
    "factory", [m[1] for m in _BINARY_MODULES], ids=[m[0] for m in _BINARY_MODULES]
)
def test_forward_per_sample_matches_row_by_row_forward_for_binary_losses(
    factory: Callable[[], Any], seed: int
) -> None:
    """Noul の損失層は、行ごとの `forward` と値も勾配も一致することを確かめる。

    有効候補が 0 件の行を含み、候補の最大幅が 2 より広い場合も確かめる。
    """
    _assert_per_sample_matches_reference(factory(), BINARY_COUNTS, seed, 2)
    _assert_per_sample_matches_reference(factory(), BINARY_COUNTS, seed, 5)


@pytest.mark.parametrize(
    "factory",
    [m[1] for m in _MULTI_OPTION_MODULES + _BINARY_MODULES],
    ids=[m[0] for m in _MULTI_OPTION_MODULES + _BINARY_MODULES],
)
@pytest.mark.parametrize(
    "garbage", [1e3, -1e3, float("nan"), float("inf")], ids=["pos", "neg", "nan", "inf"]
)
def test_forward_per_sample_ignores_values_at_invalid_positions(
    factory: Callable[[], Any], garbage: float
) -> None:
    """無効候補の位置の値は、損失にも勾配にも影響しないことを確かめる (NaN と Inf も含む)。"""
    module = factory()
    binary = isinstance(module, (AsymmetricBCELoss, AsymmetricLoss))
    counts = [2, 2, 0, 2] if binary else [4, 2, 0, 3]
    types: list[Any] = ["choice"] * len(counts)
    logits, labels, op_mask = _make_batch(7, types, counts, 6)
    labels = labels % 2 if binary else labels
    polluted = logits.masked_fill(~op_mask, garbage)

    clean_input = _fresh(logits.masked_fill(~op_mask, 0.0))
    polluted_input = _fresh(polluted)
    clean = module.forward_per_sample(clean_input, labels, op_mask)
    actual = module.forward_per_sample(polluted_input, labels, op_mask)

    torch.testing.assert_close(actual, clean, rtol=0.0, atol=0.0)
    (clean_grad,) = _grads(clean.sum(), [clean_input])
    (actual_grad,) = _grads(actual.sum(), [polluted_input])
    assert torch.isfinite(actual_grad).all(), "勾配に NaN か Inf が混入。"
    torch.testing.assert_close(actual_grad, clean_grad, rtol=0.0, atol=0.0)


def test_forward_per_sample_rps_normalizes_by_each_row_option_count() -> None:
    """RPS は、行ごとの有効候補数 K で K−1 に正規化することを手計算で確かめる。

    一様な確率で正解が先頭のとき、累積分布の差は m=0..K−2 で (m+1)/K − 1 になる。
    K=3 なら (4/9 + 1/9) / 2 = 5/18、K=4 なら (9/16 + 4/16 + 1/16) / 3 = 7/24 である。
    """
    logits = torch.zeros(2, 4)
    labels = torch.zeros(2, dtype=torch.long)
    op_mask = _prefix_mask([3, 4], 4)

    actual = RankedProbabilityScoreLoss().forward_per_sample(logits, labels, op_mask)

    expected = torch.tensor([5.0 / 18.0, 7.0 / 24.0])
    torch.testing.assert_close(actual, expected, rtol=VALUE_RTOL, atol=VALUE_ATOL)


def test_forward_per_sample_choice_smoothing_uses_each_row_option_count() -> None:
    """ラベル平滑化の目標は、行ごとの有効候補数 K で ε/K に配分されることを手計算で確かめる。

    一様な確率ならロジットが等しく、損失は K によらず ln K になる。
    K=2 と K=4 で別々の値になることで、最大幅 (4) で配分する誤りを検出する。
    """
    logits = torch.zeros(2, 4)
    labels = torch.tensor([1, 3])
    op_mask = _prefix_mask([2, 4], 4)

    actual = LabelSmoothedFocalLoss(label_smoothing=0.2).forward_per_sample(
        logits, labels, op_mask
    )

    expected = torch.tensor([math.log(2.0), math.log(4.0)])
    torch.testing.assert_close(actual, expected, rtol=VALUE_RTOL, atol=VALUE_ATOL)


# ---------------------------------------------------------------------------
# 複合損失 (JevMultiTaskLoss) の前後の一致
# ---------------------------------------------------------------------------

_LOSS_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("default", {}),
    ("choice_smoothed_focal", {"label_smoothing": 0.1, "focal_gamma": 2.0}),
    ("score_emd_squared", {"score_loss_type": "emd", "score_loss_power": 2}),
    ("score_emd_smooth_l1", {"score_loss_type": "emd", "score_loss_power": 1}),
    ("noul_asl", {"noul_loss_type": "asl"}),
    (
        "noul_bce_pos_weight_smoothed",
        {"noul_pos_weight": 2.0, "noul_label_smoothing": 0.1},
    ),
    (
        "type_weights",
        {"choice_weight": 2.0, "score_weight": 0.5, "noul_weight": 1.5},
    ),
]


def _assert_forward_matches_reference(
    loss_fn: JevMultiTaskLoss,
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    question_types: list[Any] | None,
) -> None:
    """`forward` が参照実装と、総損失、型別の内訳、勾配で一致することを確かめる。

    Args:
        loss_fn (JevMultiTaskLoss): 検査する複合損失。
        logits (Tensor): ロジット。
        labels (Tensor): 正解。
        op_mask (Tensor): 有効候補マスク。
        question_types (list[Any] | None): 行ごとの質問種別。
    """
    reference_logits = _fresh(logits)
    reference = _reference_forward(
        loss_fn, reference_logits, labels, op_mask, question_types
    )
    actual_logits = _fresh(logits)
    result = loss_fn(
        logits=actual_logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        return_type_losses=True,
    )
    assert isinstance(result, tuple)
    total, type_losses = result

    torch.testing.assert_close(total, reference.total, rtol=VALUE_RTOL, atol=VALUE_ATOL)
    assert type_losses.counts == reference.counts, "型別の件数が一致しません。"
    assert set(type_losses.means) == set(reference.means), (
        "型別の内訳の型が一致しません。"
    )
    for key, mean in type_losses.means.items():
        torch.testing.assert_close(
            mean, reference.means[key], rtol=VALUE_RTOL, atol=VALUE_ATOL
        )
    (reference_grad,) = _grads(reference.total, [reference_logits])
    (actual_grad,) = _grads(total, [actual_logits])
    torch.testing.assert_close(
        actual_grad, reference_grad, rtol=GRAD_RTOL, atol=GRAD_ATOL
    )
    assert actual_grad.abs().sum().item() > 0.0, "勾配が全て 0 で、検査が成り立たない。"


@pytest.mark.parametrize("seed", SEEDS, ids=[f"seed{s}" for s in SEEDS])
@pytest.mark.parametrize(
    "kwargs",
    [c[1] for c in _LOSS_CONFIGS],
    ids=[c[0] for c in _LOSS_CONFIGS],
)
def test_multitask_loss_matches_loop_reference_on_mixed_batch(
    kwargs: dict[str, Any], seed: int
) -> None:
    """型が混ざり、候補数の異なる行と有効候補が 0 の行を含むバッチで、参照実装と一致することを確かめる。

    損失の変種 (EMD、ASL)、平滑化、Focal、型の重みごとに確かめる。
    """
    logits, labels, op_mask = _make_batch(seed, MIXED_TYPES, MIXED_COUNTS, 7)
    _assert_forward_matches_reference(
        JevMultiTaskLoss(**kwargs), logits, labels, op_mask, MIXED_TYPES
    )


@pytest.mark.parametrize(
    ("types", "counts"),
    [
        (["choice"] * 4, [2, 5, 3, 4]),
        (["score"] * 4, [3, 5, 2, 4]),
        (["noul"] * 4, [2, 2, 2, 2]),
        (["choice", "choice", "score"], [1, 1, 1]),
        (["choice", "score", "noul"], [0, 0, 0]),
        (["choice", "choice"], [1, 4]),
    ],
    ids=[
        "choice_only",
        "score_only",
        "noul_only",
        "all_single_option",
        "all_empty",
        "single_option_with_regular",
    ],
)
def test_multitask_loss_matches_loop_reference_on_single_type_and_degenerate_batches(
    types: list[Any], counts: list[int]
) -> None:
    """1 つの型だけのバッチと、有効候補が 0 件や 1 件だけのバッチでも、参照実装と一致することを確かめる。

    参照実装は、グラフに繋がらない損失 (全て 0 件か 1 件) では勾配が無い。
    ベクトル化後も勾配が 0 であることを確かめる。
    """
    logits, labels, op_mask = _make_batch(3, types, counts, max(max(counts), 2))
    loss_fn = JevMultiTaskLoss(label_smoothing=0.05)

    reference_logits = _fresh(logits)
    reference = _reference_forward(loss_fn, reference_logits, labels, op_mask, types)
    actual_logits = _fresh(logits)
    total = loss_fn(
        logits=actual_logits, labels=labels, op_mask=op_mask, question_types=types
    )

    assert isinstance(total, Tensor)
    torch.testing.assert_close(total, reference.total, rtol=VALUE_RTOL, atol=VALUE_ATOL)
    (reference_grad,) = _grads(reference.total, [reference_logits])
    (actual_grad,) = _grads(total, [actual_logits])
    torch.testing.assert_close(
        actual_grad, reference_grad, rtol=GRAD_RTOL, atol=GRAD_ATOL
    )


def test_multitask_loss_matches_loop_reference_for_type_spellings() -> None:
    """列挙型、大文字、未知の文字列、`None` の型の指定が、参照実装と同じ型に解決されることを確かめる。"""
    types: list[Any] = [
        QuestionType.SCORE,
        "SCORE",
        QuestionType.NOUL,
        "Noul",
        "unknown_type",
        None,
        "",
        QuestionType.CHOICE,
    ]
    counts = [4, 3, 2, 2, 3, 4, 2, 5]
    logits, labels, op_mask = _make_batch(5, types, counts, 6)
    _assert_forward_matches_reference(
        JevMultiTaskLoss(), logits, labels, op_mask, types
    )


def test_multitask_loss_matches_loop_reference_without_question_types() -> None:
    """質問種別を省略すると、参照実装と同じく全サンプルを Choice として計算することを確かめる。"""
    counts = [2, 4, 3, 5, 1, 0]
    logits, labels, op_mask = _make_batch(4, ["choice"] * len(counts), counts, 5)
    _assert_forward_matches_reference(JevMultiTaskLoss(), logits, labels, op_mask, None)


def test_multitask_loss_ignores_question_types_beyond_the_batch() -> None:
    """バッチより長い質問種別のリストは、書き換え前と同じく余りを無視することを確かめる。"""
    counts = [2, 3]
    logits, labels, op_mask = _make_batch(2, ["choice", "score"], counts, 3)
    types: list[Any] = ["choice", "score", "noul", "noul"]
    loss_fn = JevMultiTaskLoss()

    actual = loss_fn(
        logits=logits, labels=labels, op_mask=op_mask, question_types=types
    )
    expected = loss_fn(
        logits=logits, labels=labels, op_mask=op_mask, question_types=types[:2]
    )

    assert isinstance(actual, Tensor)
    assert isinstance(expected, Tensor)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_multitask_loss_return_dict_matches_loop_reference() -> None:
    """`return_dict` の型別の値が、参照実装の型別の平均と一致することを確かめる。"""
    logits, labels, op_mask = _make_batch(1, MIXED_TYPES, MIXED_COUNTS, 7)
    loss_fn = JevMultiTaskLoss(score_loss_type="emd", noul_loss_type="asl")
    reference = _reference_forward(loss_fn, logits, labels, op_mask, MIXED_TYPES)

    result = loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=MIXED_TYPES,
        return_dict=True,
    )

    assert isinstance(result, tuple)
    total, loss_dict = result
    assert loss_dict["loss"] == pytest.approx(float(reference.total), rel=1e-5)
    for key in ("choice", "score", "noul"):
        assert loss_dict[f"loss_{key}"] == pytest.approx(
            float(reference.means[key]), rel=1e-5
        )
    assert float(total) == pytest.approx(float(reference.total), rel=1e-5)


def test_multitask_loss_matches_loop_reference_with_contrastive_loss() -> None:
    """補助の対照損失 (ループのまま残す) を有効にしても、参照実装と値と勾配が一致することを確かめる。"""
    logits, labels, op_mask = _make_batch(6, MIXED_TYPES, MIXED_COUNTS, 7)
    generator = torch.Generator().manual_seed(11)
    state = torch.randn(len(MIXED_TYPES), 8, generator=generator)
    options = torch.randn(len(MIXED_TYPES), 7, 8, generator=generator)
    loss_fn = JevMultiTaskLoss(contrastive_weight=0.4)

    reference_inputs = [_fresh(t) for t in (logits, state, options)]
    reference = _reference_forward(
        loss_fn,
        reference_inputs[0],
        labels,
        op_mask,
        MIXED_TYPES,
        state_repr=reference_inputs[1],
        option_repr=reference_inputs[2],
    )
    actual_inputs = [_fresh(t) for t in (logits, state, options)]
    total = loss_fn(
        logits=actual_inputs[0],
        labels=labels,
        op_mask=op_mask,
        question_types=MIXED_TYPES,
        state_repr=actual_inputs[1],
        option_repr=actual_inputs[2],
    )

    assert isinstance(total, Tensor)
    torch.testing.assert_close(total, reference.total, rtol=VALUE_RTOL, atol=VALUE_ATOL)
    for expected, actual in zip(
        _grads(reference.total, reference_inputs),
        _grads(total, actual_inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=GRAD_RTOL, atol=GRAD_ATOL)


def test_multitask_loss_matches_loop_reference_with_description_bias() -> None:
    """説明文の有無の罰則を有効にしても、参照実装と値と勾配が一致することを確かめる。"""
    logits, labels, op_mask = _make_batch(8, MIXED_TYPES, MIXED_COUNTS, 7)
    generator = torch.Generator().manual_seed(12)
    has_description = torch.rand(len(MIXED_TYPES), 7, generator=generator) > 0.5
    loss_fn = JevMultiTaskLoss(description_bias_weight=0.3)

    reference_logits = _fresh(logits)
    reference = _reference_forward(
        loss_fn,
        reference_logits,
        labels,
        op_mask,
        MIXED_TYPES,
        has_description=has_description,
    )
    actual_logits = _fresh(logits)
    total = loss_fn(
        logits=actual_logits,
        labels=labels,
        op_mask=op_mask,
        question_types=MIXED_TYPES,
        has_description=has_description,
    )

    assert isinstance(total, Tensor)
    torch.testing.assert_close(total, reference.total, rtol=VALUE_RTOL, atol=VALUE_ATOL)
    (reference_grad,) = _grads(reference.total, [reference_logits])
    (actual_grad,) = _grads(total, [actual_logits])
    torch.testing.assert_close(
        actual_grad, reference_grad, rtol=GRAD_RTOL, atol=GRAD_ATOL
    )


@pytest.mark.parametrize("focal_gamma", [0.5, 0.1], ids=["gamma05", "gamma01"])
def test_multitask_loss_focal_gamma_below_one_keeps_gradients_finite_for_other_rows(
    focal_gamma: float,
) -> None:
    """`0 < focal_gamma < 1` でも、Choice の式を通らない行から NaN の勾配が漏れないことを確かめる。

    全行に Choice の式を計算してから除く実装では、有効候補が 1 件の行と、ロジット差が大きく
    確率が厳密に 1 になる Score と Noul の行で、`pow(0, γ)` の勾配が無限大になり、
    上流の勾配 0 との積で NaN になる。書き換え前のループは、これらの行を Choice の式に通さない。
    """
    types: list[Any] = ["choice", "choice", "score", "noul", "choice"]
    counts = [4, 1, 3, 2, 3]
    logits, labels, op_mask = _make_batch(2, types, counts, 4)
    logits = logits.clone()
    logits[2, :3] = torch.tensor([40.0, 0.0, -40.0])
    labels[2] = 0
    logits[3, :2] = torch.tensor([40.0, -40.0])
    labels[3] = 0

    _assert_forward_matches_reference(
        JevMultiTaskLoss(focal_gamma=focal_gamma), logits, labels, op_mask, types
    )


def test_forward_per_sample_focal_gamma_below_one_keeps_gradient_finite_at_certainty() -> (
    None
):
    """確率が厳密に 1 になる行でも、`0 < focal_gamma < 1` の勾配が有限であることを確かめる。

    単一サンプル用の `forward` は、この行で NaN の勾配になる。サンプル別のメソッドは、
    ほかの行へ NaN を広げないよう、有限の値に抑える。
    """
    logits = torch.tensor([[40.0, 0.0, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    op_mask = _prefix_mask([3, 3], 3)

    per_sample = LabelSmoothedFocalLoss(focal_gamma=0.5).forward_per_sample(
        logits, labels, op_mask
    )
    (grad,) = torch.autograd.grad(per_sample.sum(), logits)

    assert torch.isfinite(grad).all(), "勾配に NaN か Inf が混入。"


def test_multitask_loss_gradient_is_zero_at_invalid_positions() -> None:
    """無効候補の位置の勾配が 0 で、そこの値 (NaN を含む) が損失に影響しないことを確かめる。"""
    logits, labels, op_mask = _make_batch(9, MIXED_TYPES, MIXED_COUNTS, 7)
    loss_fn = JevMultiTaskLoss(label_smoothing=0.1)
    clean_input = _fresh(logits.masked_fill(~op_mask, 0.0))
    polluted_input = _fresh(logits.masked_fill(~op_mask, float("nan")))

    clean = loss_fn(
        logits=clean_input, labels=labels, op_mask=op_mask, question_types=MIXED_TYPES
    )
    polluted = loss_fn(
        logits=polluted_input,
        labels=labels,
        op_mask=op_mask,
        question_types=MIXED_TYPES,
    )

    assert isinstance(clean, Tensor)
    assert isinstance(polluted, Tensor)
    torch.testing.assert_close(polluted, clean, rtol=0.0, atol=0.0)
    (grad,) = _grads(polluted, [polluted_input])
    assert torch.isfinite(grad).all(), "勾配に NaN か Inf が混入。"
    assert grad[~op_mask].abs().sum().item() == 0.0, "無効候補の位置に勾配が流れた。"


# ---------------------------------------------------------------------------
# 前提を破る入力の拒否
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mask_rows",
    [
        [[True, False, True, False]],
        [[True, True, False, False], [False, True, True, True]],
        [[False, True, True, False]],
    ],
    ids=["gap_in_middle", "second_row_starts_late", "leading_invalid"],
)
def test_multitask_loss_rejects_mask_that_is_not_a_prefix(
    mask_rows: list[list[bool]],
) -> None:
    """有効候補が先頭から連続しないマスクは、`ValueError` になることを確かめる。

    今のスライスと同じ前提を保つため、前提を破るマスクは黙って誤った値にせず拒否する。
    """
    op_mask = torch.tensor(mask_rows)
    batch_size = op_mask.size(0)

    with pytest.raises(ValueError, match="先頭"):
        JevMultiTaskLoss()(
            logits=torch.zeros(batch_size, 4),
            labels=torch.zeros(batch_size, dtype=torch.long),
            op_mask=op_mask,
            question_types=["choice"] * batch_size,
        )


@pytest.mark.parametrize("question_type", ["choice", "score"])
@pytest.mark.parametrize(
    "bad_label", [3, 4, -1], ids=["equal_to_count", "beyond", "negative"]
)
def test_multitask_loss_rejects_label_outside_valid_options(
    question_type: str, bad_label: int
) -> None:
    """Choice と Score の正解が、有効候補の範囲 [0, K) の外なら `ValueError` になることを確かめる。

    書き換え前は、サンプルごとの切り出しの後で添字の例外になっていた。
    マスクを使うと、無効候補を正解にした誤った値が黙って出るため、明示的に拒否する。
    """
    op_mask = _prefix_mask([3, 3], 5)

    with pytest.raises(ValueError, match="正解"):
        JevMultiTaskLoss()(
            logits=torch.zeros(2, 5),
            labels=torch.tensor([0, bad_label]),
            op_mask=op_mask,
            question_types=[question_type, question_type],
        )


@pytest.mark.parametrize("question_type", ["choice", "score"])
def test_multitask_loss_accepts_any_label_for_single_option_rows(
    question_type: str,
) -> None:
    """有効候補が 1 件の行は、正解の値によらず損失 0 で、例外にならないことを確かめる。

    書き換え前は、有効候補が 1 件なら正解を見る前に 0 を返していた。
    """
    total = JevMultiTaskLoss()(
        logits=torch.zeros(2, 3),
        labels=torch.tensor([7, -3]),
        op_mask=_prefix_mask([1, 1], 3),
        question_types=[question_type, question_type],
    )

    assert isinstance(total, Tensor)
    assert total.item() == 0.0


def test_multitask_loss_noul_rejection_names_the_first_offending_sample() -> None:
    """Noul の候補数が 2 でない行がある場合、最初の行の番号をメッセージに含めることを確かめる。"""
    op_mask = _prefix_mask([2, 3, 1], 4)

    with pytest.raises(ValueError, match="サンプル 1 "):
        JevMultiTaskLoss()(
            logits=torch.zeros(3, 4),
            labels=torch.zeros(3, dtype=torch.long),
            op_mask=op_mask,
            question_types=["noul", "noul", "noul"],
        )


def test_multitask_loss_rejects_question_types_shorter_than_the_batch() -> None:
    """バッチより短い質問種別のリストは、`ValueError` になることを確かめる。"""
    with pytest.raises(ValueError, match="question_types"):
        JevMultiTaskLoss()(
            logits=torch.zeros(3, 2),
            labels=torch.zeros(3, dtype=torch.long),
            op_mask=_prefix_mask([2, 2, 2], 2),
            question_types=["choice", "choice"],
        )


# ---------------------------------------------------------------------------
# ホストへの転送がバッチの大きさに依存しないこと
# ---------------------------------------------------------------------------


def _forward_transfer_count(
    counter: _TransferCounter, batch_size: int, **call_kwargs: Any
) -> int:
    """指定のバッチの大きさで `forward` を 1 回呼び、ホストへの転送の回数を返す。

    Args:
        counter (_TransferCounter): 回数を数えるカウンタ。
        batch_size (int): バッチの大きさ。
        **call_kwargs (Any): `forward` に足す引数。

    Returns:
        int: 呼び出し中のホストへの転送の回数。
    """
    repeats = batch_size // len(MIXED_TYPES) + 1
    types = (MIXED_TYPES * repeats)[:batch_size]
    counts = (MIXED_COUNTS * repeats)[:batch_size]
    logits, labels, op_mask = _make_batch(0, types, counts, 7)
    loss_fn = JevMultiTaskLoss(label_smoothing=0.05, description_bias_weight=0.1)
    has_description = torch.ones_like(op_mask)
    counter.count = 0
    loss_fn(
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=types,
        has_description=has_description,
        **call_kwargs,
    )
    return counter.count


@pytest.mark.parametrize(
    "call_kwargs",
    [{}, {"return_type_losses": True}],
    ids=["total_only", "type_losses"],
)
def test_multitask_loss_host_transfers_do_not_grow_with_batch_size(
    transfer_counter: _TransferCounter, call_kwargs: dict[str, Any]
) -> None:
    """損失の計算で、ホストへの転送がサンプル数に比例して増えないことを確かめる。

    サンプルごとの `.item()` を無くしたことの確認である。バッチの大きさ 4 と 64 で同じ回数になり、
    その回数が上限以下であることを確かめる。
    """
    small = _forward_transfer_count(transfer_counter, 4, **call_kwargs)
    large = _forward_transfer_count(transfer_counter, 64, **call_kwargs)

    assert large == small, (
        f"転送の回数がバッチの大きさで変わった: 4 件={small}、64 件={large}。"
    )
    assert large <= MAX_TRANSFERS_PER_CALL, f"転送の回数が上限を超えた: {large}。"


# ---------------------------------------------------------------------------
# MetricsTracker.update の前後の一致
# ---------------------------------------------------------------------------


def _reference_tracker_update(
    tracker: MetricsTracker,
    loss: float,
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    question_types: list[Any] | None,
    is_negatives: list[bool] | Tensor | None,
) -> None:
    """サンプルごとのループで集計を更新する (書き換え前の `update` と同じ手順)。

    Args:
        tracker (MetricsTracker): 更新する集計器。
        loss (float): バッチの平均損失。
        logits (Tensor): ロジット。
        labels (Tensor): 正解。
        op_mask (Tensor): 有効候補マスク。
        question_types (list[Any] | None): 行ごとの質問種別。
        is_negatives (list[bool] | Tensor | None): 行ごとの合成ネガティブのフラグ。
    """
    import torch.nn.functional as F

    batch_size = logits.size(0)
    tracker.total_loss += loss * batch_size
    tracker.total_samples += batch_size
    masked_logits = logits.masked_fill(~op_mask, tracker.mask_value)
    preds = masked_logits.argmax(dim=-1)
    corrects = preds.eq(labels)
    tracker.total_correct += int(corrects.sum().item())
    probs = F.softmax(masked_logits, dim=-1)
    valid_option_counts = op_mask.sum(dim=-1).tolist()
    neg_flags: list[bool] = []
    if is_negatives is not None:
        if isinstance(is_negatives, Tensor):
            neg_flags = is_negatives.bool().tolist()
        else:
            neg_flags = [bool(x) for x in is_negatives]
    for i in range(batch_size):
        is_correct = bool(corrects[i].item())
        pred_idx = int(preds[i].item())
        label_idx = int(labels[i].item())
        num_options = int(valid_option_counts[i])
        if question_types is not None and i < len(question_types):
            q_type_raw = question_types[i]
            q_type = (
                q_type_raw.value
                if isinstance(q_type_raw, QuestionType)
                else str(q_type_raw)
            )
            if q_type in tracker.type_stats:
                tracker.type_stats[q_type]["total"] += 1
                if is_correct:
                    tracker.type_stats[q_type]["correct"] += 1
                if q_type == QuestionType.SCORE.value:
                    prob_i = probs[i, :num_options]
                    indices = torch.arange(
                        num_options, device=prob_i.device, dtype=prob_i.dtype
                    )
                    expected_score = (prob_i * indices).sum().item()
                    tracker.type_stats[q_type]["abs_error_sum"] += abs(
                        expected_score - label_idx
                    )
        if num_options <= 2:
            bucket_key = "bucket_2"
        elif num_options <= 5:
            bucket_key = "bucket_3_5"
        elif num_options <= 10:
            bucket_key = "bucket_6_10"
        else:
            bucket_key = "bucket_11_plus"
        tracker.bucket_stats[bucket_key]["total"] += 1
        if is_correct:
            tracker.bucket_stats[bucket_key]["correct"] += 1
        if neg_flags and i < len(neg_flags):
            actual_neg = neg_flags[i]
            pred_neg = pred_idx == (num_options - 1)
            if actual_neg and pred_neg:
                tracker.neg_tp += 1
            elif not actual_neg and pred_neg:
                tracker.neg_fp += 1
            elif actual_neg and not pred_neg:
                tracker.neg_fn += 1
            else:
                tracker.neg_tn += 1


def _assert_trackers_equal(actual: MetricsTracker, expected: MetricsTracker) -> None:
    """2 つの集計器の内部状態と `compute` の結果が一致することを確かめる。

    Args:
        actual (MetricsTracker): ベクトル化後の集計器。
        expected (MetricsTracker): 参照実装で更新した集計器。
    """
    assert actual.total_samples == expected.total_samples
    assert actual.total_correct == expected.total_correct
    assert actual.total_loss == pytest.approx(expected.total_loss, rel=1e-12)
    assert (actual.neg_tp, actual.neg_fp, actual.neg_fn, actual.neg_tn) == (
        expected.neg_tp,
        expected.neg_fp,
        expected.neg_fn,
        expected.neg_tn,
    )
    assert actual.bucket_stats == expected.bucket_stats
    for key, expected_stats in expected.type_stats.items():
        actual_stats = actual.type_stats[key]
        assert actual_stats.keys() == expected_stats.keys()
        for name, value in expected_stats.items():
            assert actual_stats[name] == pytest.approx(value, rel=1e-6, abs=1e-6), (
                f"{key}.{name}"
            )
    assert actual.compute() == pytest.approx(expected.compute(), rel=1e-6, abs=1e-6)


TRACKER_COUNTS = [2, 3, 5, 6, 10, 11, 12, 1, 0, 4, 2, 7]
"""候補数のバケットの境界 (2, 3, 5, 6, 10, 11) と、1 件、0 件を含む有効候補数。"""

TRACKER_TYPES: list[Any] = [
    QuestionType.CHOICE,
    "score",
    "noul",
    "choice",
    QuestionType.SCORE,
    "score",
    "",
    "choice",
    "score",
    "unknown",
    "noul",
    QuestionType.SCORE,
]
"""候補数の並びに対応する質問種別。空文字と未知の値は、型別の集計の対象外になる。"""


def _tracker_batch(seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """集計器の検証用のバッチを作る。

    Args:
        seed (int): 乱数のシード。

    Returns:
        tuple[Tensor, Tensor, Tensor]: (ロジット、正解、有効候補マスク)。
    """
    types: list[Any] = ["choice"] * len(TRACKER_COUNTS)
    return _make_batch(seed, types, TRACKER_COUNTS, 12, scale=3.0)


@pytest.mark.parametrize("seed", SEEDS, ids=[f"seed{s}" for s in SEEDS])
@pytest.mark.parametrize(
    "negatives_kind",
    ["list", "tensor", "none"],
    ids=["list", "tensor", "none"],
)
def test_metrics_tracker_update_matches_loop_reference(
    seed: int, negatives_kind: str
) -> None:
    """`update` が参照実装と、2 回の更新を通じて同じ集計になることを確かめる。

    型別、候補数のバケット別、Score の絶対誤差、合成ネガティブの混同行列を比べる。
    """
    actual = MetricsTracker()
    expected = MetricsTracker()
    for step in range(2):
        logits, labels, op_mask = _tracker_batch(seed * 10 + step)
        generator = torch.Generator().manual_seed(seed * 10 + step)
        flags = torch.rand(len(TRACKER_COUNTS), generator=generator) > 0.5
        negatives: list[bool] | Tensor | None
        if negatives_kind == "list":
            negatives = [bool(x) for x in flags.tolist()]
        elif negatives_kind == "tensor":
            negatives = flags
        else:
            negatives = None
        actual.update(
            loss=0.5 + step,
            logits=logits,
            labels=labels,
            op_mask=op_mask,
            question_types=TRACKER_TYPES,
            is_negatives=negatives,
        )
        _reference_tracker_update(
            expected,
            0.5 + step,
            logits,
            labels,
            op_mask,
            TRACKER_TYPES,
            negatives,
        )

    _assert_trackers_equal(actual, expected)


@pytest.mark.parametrize(
    "question_types",
    [None, TRACKER_TYPES[:5], TRACKER_TYPES + ["score", "score"]],
    ids=["none", "shorter_than_batch", "longer_than_batch"],
)
def test_metrics_tracker_update_matches_loop_reference_for_type_lengths(
    question_types: list[Any] | None,
) -> None:
    """質問種別が無い、バッチより短い、長い場合も、参照実装と同じ集計になることを確かめる。"""
    logits, labels, op_mask = _tracker_batch(3)
    negatives = [True, False] * (len(TRACKER_COUNTS) // 2)
    actual = MetricsTracker()
    expected = MetricsTracker()

    actual.update(
        loss=1.0,
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=question_types,
        is_negatives=negatives[:7],
    )
    _reference_tracker_update(
        expected, 1.0, logits, labels, op_mask, question_types, negatives[:7]
    )

    _assert_trackers_equal(actual, expected)


@pytest.mark.parametrize(
    "flag_count", [0, 5, 12, 15], ids=["empty", "shorter", "same", "longer"]
)
@pytest.mark.parametrize("as_tensor", [True, False], ids=["tensor", "list"])
def test_metrics_tracker_update_matches_loop_reference_for_negative_flag_lengths(
    flag_count: int, as_tensor: bool
) -> None:
    """合成ネガティブのフラグがバッチと同じ長さでなくても、参照実装と同じ集計になることを確かめる。

    書き換え前は、足りない分のサンプルを混同行列に数えず、余りを無視していた。
    """
    logits, labels, op_mask = _tracker_batch(5)
    generator = torch.Generator().manual_seed(21)
    flags = torch.rand(flag_count, generator=generator) > 0.5
    negatives: list[bool] | Tensor = (
        flags if as_tensor else [bool(x) for x in flags.tolist()]
    )
    actual = MetricsTracker()
    expected = MetricsTracker()

    actual.update(
        loss=0.3,
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=TRACKER_TYPES,
        is_negatives=negatives,
    )
    _reference_tracker_update(
        expected, 0.3, logits, labels, op_mask, TRACKER_TYPES, negatives
    )

    _assert_trackers_equal(actual, expected)


def test_metrics_tracker_update_uses_the_mask_value_for_prediction() -> None:
    """無効候補のロジットが最大でも、予測に使われないことを確かめる。"""
    logits = torch.tensor([[0.0, 1.0, 50.0], [2.0, 1.0, 50.0]])
    labels = torch.tensor([1, 0])
    op_mask = _prefix_mask([2, 2], 3)
    tracker = MetricsTracker()

    tracker.update(
        loss=0.0,
        logits=logits,
        labels=labels,
        op_mask=op_mask,
        question_types=["choice", "choice"],
    )

    assert tracker.total_correct == 2


def test_metrics_tracker_update_host_transfers_do_not_grow_with_batch_size(
    transfer_counter: _TransferCounter,
) -> None:
    """集計の更新で、ホストへの転送がサンプル数に比例して増えないことを確かめる。

    サンプルごとの `.item()` を無くしたことの確認である。バッチの大きさ 4 と 64 で同じ回数になり、
    その回数が上限以下であることを確かめる。
    """

    def count(batch_size: int) -> int:
        repeats = batch_size // len(TRACKER_COUNTS) + 1
        counts = (TRACKER_COUNTS * repeats)[:batch_size]
        types = (TRACKER_TYPES * repeats)[:batch_size]
        logits, labels, op_mask = _make_batch(
            0, ["choice"] * batch_size, counts, 12, scale=3.0
        )
        negatives = torch.rand(batch_size) > 0.5
        tracker = MetricsTracker()
        transfer_counter.count = 0
        tracker.update(
            loss=0.5,
            logits=logits,
            labels=labels,
            op_mask=op_mask,
            question_types=types,
            is_negatives=negatives,
        )
        return transfer_counter.count

    small = count(4)
    large = count(64)

    assert large == small, (
        f"転送の回数がバッチの大きさで変わった: 4 件={small}、64 件={large}。"
    )
    assert large <= MAX_TRANSFERS_PER_CALL, f"転送の回数が上限を超えた: {large}。"
