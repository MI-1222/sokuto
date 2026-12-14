"""型ごとの損失・勾配ノルムと、Score の確信を持った誤りの診断モジュール。

学習ループが、型ごとの損失の推移と、型どうしの勾配の大きさの差を記録するための部品を集める。
損失の重み (`choice_weight` など) を補正する仕組みの要否は、ここで記録した値を見て判断する。
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from contract import DEFAULT_MASK_VALUE
from training.losses.loss import TypeLosses
from training.losses.type_keys import SCORE_TYPE_KEY, resolve_question_type_key

DEFAULT_CONFIDENT_WRONG_THRESHOLD = 0.05
"""確信を持って誤ったとみなす、正解の段階の確率の閾値の既定値。"""

DEFAULT_TYPE_GRAD_NORM_INTERVAL = 100
"""型ごとの勾配ノルムを測るバッチ間隔の既定値。0 で無効。"""


def validate_type_diagnostics_settings(
    type_grad_norm_interval: int, confident_wrong_threshold: float
) -> None:
    """型ごとの診断の設定を検査する。

    Args:
        type_grad_norm_interval (int): 型ごとの勾配ノルムを測るバッチ間隔 (0 で無効)。
        confident_wrong_threshold (float): 確信を持って誤ったとみなす確率の閾値。

    Raises:
        ValueError: 間隔が負の場合、または閾値が 0 より大きく 1 以下の範囲に無い場合 (NaN を含む)。
    """
    if type_grad_norm_interval < 0:
        raise ValueError(
            "type_grad_norm_interval は 0 以上である必要があります: "
            f"{type_grad_norm_interval!r} が指定されました。"
        )
    if not 0.0 < confident_wrong_threshold <= 1.0:
        raise ValueError(
            "confident_wrong_threshold は 0 より大きく 1 以下である必要があります: "
            f"{confident_wrong_threshold!r} が指定されました。"
        )


def collect_shared_parameters(model: nn.Module) -> list[nn.Parameter]:
    """型ごとの勾配ノルムを測る、型で共有するパラメータを集める。

    範囲は、決定ヘッド (`decision_head`) の全パラメータと、
    バックボーン (`backbone`) の最終層 (`backbone.layers[-1]`) のパラメータである。
    勾配を要しないパラメータは含めない。

    Args:
        model (nn.Module): `decision_head` と、`layers` を持つ `backbone` を備えたモデル。

    Returns:
        list[nn.Parameter]: 重複を除いたパラメータの一覧。

    Raises:
        ValueError: `decision_head`、`backbone`、`backbone.layers` のいずれかが無い、
            または `layers` が空の場合。
    """
    head = getattr(model, "decision_head", None)
    if head is None:
        raise ValueError(
            "型ごとの勾配ノルムを測るには、モデルに decision_head が必要です。"
        )
    layers = getattr(getattr(model, "backbone", None), "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        raise ValueError(
            "型ごとの勾配ノルムを測るには、バックボーンに空でない layers (ModuleList) が必要です。"
        )

    seen: set[int] = set()
    parameters: list[nn.Parameter] = []
    for module in (head, layers[-1]):
        for parameter in module.parameters():
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                parameters.append(parameter)
    return parameters


def compute_type_grad_norms(
    type_losses: Mapping[str, Tensor],
    parameters: Sequence[nn.Parameter],
) -> dict[str, float]:
    """型ごとの平均損失を共有パラメータで微分し、勾配の L2 ノルムを求める。

    `.grad` には書き込まず、計算グラフも残す。後続の逆伝播の前に呼べる。
    計算グラフを持たない損失 (勾配を要しない損失) のノルムは 0.0 とする。

    Args:
        type_losses (Mapping[str, Tensor]): 型名から、計算グラフ付きの平均損失 (スカラー) への対応。
        parameters (Sequence[nn.Parameter]): 微分する共有パラメータ。

    Returns:
        dict[str, float]: 型名から勾配ノルムへの対応。損失に関与しないパラメータは 0 として数える。
    """
    if not type_losses:
        return {}

    names: list[str] = []
    norms: list[Tensor] = []
    zero_names: list[str] = []
    for name, loss in type_losses.items():
        if not loss.requires_grad:
            zero_names.append(name)
            continue
        grads = torch.autograd.grad(
            loss, list(parameters), retain_graph=True, allow_unused=True
        )
        squared = [g.detach().float().pow(2).sum() for g in grads if g is not None]
        names.append(name)
        norms.append(torch.stack(squared).sum().sqrt() if squared else torch.zeros(()))

    result: dict[str, float] = dict.fromkeys(zero_names, 0.0)
    if norms:
        # 型の数だけ同期しないよう、まとめて 1 回で転送する。
        values = torch.stack([n.cpu() for n in norms]).tolist()
        result.update(zip(names, (float(v) for v in values), strict=True))
    return {name: result[name] for name in type_losses}


def build_score_row_mask(
    question_types: Sequence[str | None] | None,
    batch_size: int,
    device: torch.device | str,
) -> Tensor:
    """質問種別から、Score の行を示す真偽のテンソルを作る。

    質問種別は `resolve_question_type_key` で正規化する。
    `None` (種別が無い) と未知の値は Choice として扱うため、Score の行にならない。

    Args:
        question_types (Sequence[str | None] | None): サンプルごとの質問種別。`None` なら全行が Choice。
            バッチ以上の長さの場合、余りは無視する。
        batch_size (int): バッチの大きさ。
        device (torch.device | str): 返すテンソルの置き場所。

    Returns:
        Tensor: Score の行が True の bool テンソル `[batch_size]`。

    Raises:
        ValueError: `question_types` がバッチより短い場合。
    """
    if question_types is None:
        return torch.zeros(batch_size, dtype=torch.bool, device=device)
    if len(question_types) < batch_size:
        raise ValueError(
            "質問種別の数がバッチの大きさより少なくなっています: "
            f"{len(question_types)} 件と {batch_size} 件。"
        )
    return torch.tensor(
        [
            resolve_question_type_key(question_type) == SCORE_TYPE_KEY
            for question_type in question_types[:batch_size]
        ],
        dtype=torch.bool,
        device=device,
    )


def count_confident_wrong_scores(
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    is_score: Tensor,
    threshold: float,
) -> tuple[Tensor, Tensor]:
    """Score のサンプルのうち、正解の段階の確率が閾値未満のものを数える。

    確率は、有効候補だけの softmax で求める。閾値と等しい確率は数えない (閾値未満のみ)。
    有効候補が 0 のサンプルは、Score の件数にも含めない。
    デバイスとの同期を避けるため、件数は 0 次元の整数テンソルで返す。

    Args:
        logits (Tensor): ロジット `[batch_size, num_options]`。
        labels (Tensor): 正解の段階の番号 `[batch_size]`。
        op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True)。
        is_score (Tensor): Score のサンプルか `[batch_size]` (bool)。
        threshold (float): 確率の閾値。

    Returns:
        tuple[Tensor, Tensor]: (確信を持って誤ったサンプル数, Score のサンプル数)。
    """
    has_options = op_mask.any(dim=-1)
    score_rows = is_score.to(device=logits.device, dtype=torch.bool) & has_options
    masked_logits = logits.detach().float().masked_fill(~op_mask, DEFAULT_MASK_VALUE)
    probs = torch.softmax(masked_logits, dim=-1)
    true_probs = probs.gather(1, labels.to(logits.device).view(-1, 1)).squeeze(1)
    wrong = score_rows & (true_probs < threshold)
    return wrong.sum(), score_rows.sum()


class TypeDiagnosticsTracker:
    """エポック内の型ごとの損失と、Score の確信を持った誤りを集計する。

    バッチごとの更新ではデバイスとの同期を行わず、`summary` の呼び出しでまとめて転送する。
    """

    def __init__(self) -> None:
        """集計を初期化する。"""
        self.reset()

    def reset(self) -> None:
        """集計を初期状態に戻す。"""
        self._loss_sums: dict[str, Tensor] = {}
        self._loss_counts: dict[str, int] = {}
        self._confident_wrong: Tensor | None = None
        self._score_samples: Tensor | None = None
        self._grad_norm_records: list[dict[str, Any]] = []

    def update_losses(self, type_losses: TypeLosses) -> None:
        """バッチの型ごとの平均損失を、件数で重みを付けて加える。

        Args:
            type_losses (TypeLosses): 損失の型別の内訳。
        """
        for key, mean in type_losses.means.items():
            count = type_losses.counts[key]
            weighted = mean.detach().float() * count
            previous = self._loss_sums.get(key)
            self._loss_sums[key] = weighted if previous is None else previous + weighted
            self._loss_counts[key] = self._loss_counts.get(key, 0) + count

    def update_confident_wrong(self, wrong: Tensor, total: Tensor) -> None:
        """バッチの、確信を持って誤った Score の件数を加える。

        Args:
            wrong (Tensor): 確信を持って誤ったサンプル数 (0 次元)。
            total (Tensor): Score のサンプル数 (0 次元)。
        """
        wrong = wrong.detach()
        total = total.detach()
        self._confident_wrong = (
            wrong if self._confident_wrong is None else self._confident_wrong + wrong
        )
        self._score_samples = (
            total if self._score_samples is None else self._score_samples + total
        )

    def add_grad_norm_record(self, record: dict[str, Any]) -> None:
        """型ごとの勾配ノルムの測定結果を 1 件加える。

        Args:
            record (dict[str, Any]): 測定の位置、型ごとのノルム、その時点の件数を含む辞書。
        """
        self._grad_norm_records.append(record)

    def type_loss_summary(self) -> dict[str, float]:
        """型ごとの損失の平均だけを返す。

        Returns:
            dict[str, float]: `loss_<型>` (その型のサンプルが 1 件以上あった型のみ)。
        """
        return {
            f"loss_{key}": float(total.item()) / self._loss_counts[key]
            for key, total in self._loss_sums.items()
        }

    def confident_wrong_summary(self) -> dict[str, int | float]:
        """確信を持って誤った Score の件数と割合だけを返す。

        Returns:
            dict[str, int | float]:`score_confident_wrong`、`score_samples` (どちらも更新が無ければ 0)、
                `score_confident_wrong_rate` (Score のサンプルがある場合のみ)。
        """
        wrong = (
            int(self._confident_wrong.item())
            if self._confident_wrong is not None
            else 0
        )
        samples = (
            int(self._score_samples.item()) if self._score_samples is not None else 0
        )
        result: dict[str, int | float] = {
            "score_confident_wrong": wrong,
            "score_samples": samples,
        }
        if samples > 0:
            result["score_confident_wrong_rate"] = wrong / samples
        return result

    def summary(self) -> dict[str, Any]:
        """エポックの集計結果を指標の辞書にして返す。

        Returns:
            dict[str, Any]: `loss_<型>` (その型のサンプルが 1 件以上あった型のみ)、
                `score_confident_wrong`、`score_samples`、
                `score_confident_wrong_rate` (Score のサンプルがある場合のみ)、
                `type_grad_norms` (測定結果の一覧、無ければ空の一覧)。
        """
        result: dict[str, Any] = dict(self.type_loss_summary())
        result.update(self.confident_wrong_summary())
        result["type_grad_norms"] = list(self._grad_norm_records)
        return result
