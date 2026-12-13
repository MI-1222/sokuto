"""Choice の損失 (マスク付きのクロスエントロピー、ラベル平滑化と Focal Loss)。"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from contract import DEFAULT_MASK_VALUE

_FOCAL_BASE_FLOOR = 1e-12
"""サンプル別の Focal Loss で、変調係数 $(1 - p)^\\gamma$ の底に設ける下限。"""


def compute_masked_loss(
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    mask_value: float = DEFAULT_MASK_VALUE,
) -> Tensor:
    """有効候補マスクを適用してクロスエントロピー損失を算出する。

    Mathematical Specification:
    $$z_i^{\\text{masked}} = \\begin{cases} z_i & (\\text{op\\_mask}_i = \\text{True}) \\\\ \\text{mask\\_value} & (\\text{op\\_mask}_i = \\text{False}) \\end{cases}$$
    $$\\mathcal{L} = -\\log \\left( \\frac{\\exp(z_{\\text{label}}^{\\text{masked}})}{\\sum_k \\exp(z_k^{\\text{masked}})} \\right)$$

    Args:
        logits (Tensor): 未マスクのロジットテンソル `[batch_size, num_options]`。
        labels (Tensor): 正解候補インデックス `[batch_size]`。
        op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。
        mask_value (float): 無効候補に代入する値 (既定は `DEFAULT_MASK_VALUE`)。

    Returns:
        Tensor: スカラー損失テンソル。
    """
    masked_logits = logits.masked_fill(~op_mask, mask_value)
    return F.cross_entropy(masked_logits, labels)


class MaskedCrossEntropyLoss(nn.Module):
    """パディング候補を自動遮断するクロスエントロピー損失層。

    Attributes:
        mask_value (float): 無効候補をマスクする負の値。
    """

    def __init__(self, mask_value: float = DEFAULT_MASK_VALUE) -> None:
        """損失層を初期化する。

        Args:
            mask_value (float): 無効候補をマスクする負の値。
        """
        super().__init__()
        self.mask_value = mask_value

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """有効候補マスクを適用して損失を算出する。

        Args:
            logits (Tensor): ロジットテンソル `[batch_size, num_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]`。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        return compute_masked_loss(
            logits=logits,
            labels=labels,
            op_mask=op_mask,
            mask_value=self.mask_value,
        )


class LabelSmoothedFocalLoss(nn.Module):
    """可変候補数に対応した動的ラベル平滑化および多クラス Focal Loss 層。

    Mathematical Specification:
    正解ラベル $y$ に対し、有効候補数 $K$ に応じた平滑化ターゲットを生成する：
    $$\\tilde{y}_k = (1 - \\epsilon) \\cdot \\mathbb{I}(k = y) + \\frac{\\epsilon}{K}$$
    予測対数確率 $\\ln p_k = \\text{log\\_softmax}(z)_k$ に対し、Focal 変調係数 $(1 - p_k)^\\gamma$ を適用する：
    $$\\mathcal{L} = - \\sum_{k=0}^{K-1} \\tilde{y}_k (1 - p_k)^\\gamma \\ln(p_k)$$

    Attributes:
        label_smoothing (float): 平滑化係数 $\\epsilon$。
        focal_gamma (float): Focal 変調係数 $\\gamma$。0.0 の場合は通常の平滑化クロスエントロピー。
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
    ) -> None:
        """ラベル平滑化 Focal Loss を初期化する。

        Args:
            label_smoothing (float): 平滑化係数 (0 で平滑化無し)。
            focal_gamma (float): Focal 変調係数。
        """
        super().__init__()
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def forward(self, logits: Tensor, label: Tensor) -> Tensor:
        """単一サンプルの有効候補スライスに対する損失を算出する。

        Args:
            logits (Tensor): 有効候補のロジット `[num_valid_options]` または `[1, num_valid_options]`。
            label (Tensor): 正解インデックススカラー。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        num_classes = logits.size(-1)
        if num_classes <= 1:
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        target_idx = label.view(-1)
        log_probs = F.log_softmax(logits, dim=-1)

        # 動的ラベル平滑化ターゲットの構築
        smooth_val = self.label_smoothing / num_classes
        targets = torch.full_like(logits, smooth_val)
        targets.scatter_add_(
            1,
            target_idx.unsqueeze(1),
            torch.full_like(
                target_idx.unsqueeze(1),
                1.0 - self.label_smoothing,
                dtype=logits.dtype,
            ),
        )

        if self.focal_gamma > 0.0:
            probs = torch.exp(log_probs)
            focal_weights = torch.pow(1.0 - probs, self.focal_gamma)
            loss = -torch.sum(targets * focal_weights * log_probs, dim=-1)
        else:
            loss = -torch.sum(targets * log_probs, dim=-1)

        return loss.mean()

    def forward_per_sample(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """サンプルごとのラベル平滑化 Focal Loss を一括で算出する。

        各行は、先頭から並ぶ有効候補だけを取り出した単一サンプルとして、`forward` と同じ値、
        同じ勾配を持つ。有効候補が 0 の行は 0 を返す (呼び出し側が損失から除く)。
        無効候補の位置の値は、結果にも勾配にも影響しない。
        有効候補が 1 以下の行は 0 になる。Focal の変調係数の底は、勾配が無限大にならないよう
        下限 `_FOCAL_BASE_FLOOR` で抑える。

        Args:
            logits (Tensor): ロジット `[batch_size, num_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。
                有効候補が各行の先頭から連続して並ぶことを前提とする。

        Returns:
            Tensor: サンプルごとの損失 `[batch_size]`。
        """
        valid = op_mask.bool()
        num_valid = valid.sum(dim=1)
        num_options = logits.size(1)
        log_probs = F.log_softmax(
            logits.masked_fill(~valid, DEFAULT_MASK_VALUE), dim=-1
        )

        # 動的ラベル平滑化ターゲット: 有効候補へ ε/K を配り、正解へ 1−ε を足す。
        option_count = num_valid.clamp(min=1).to(logits.dtype).unsqueeze(1)
        positions = torch.arange(num_options, device=logits.device).unsqueeze(0)
        is_label = (labels.unsqueeze(1) == positions).to(logits.dtype)
        targets = valid.to(logits.dtype) * (
            self.label_smoothing / option_count
        ) + is_label * (1.0 - self.label_smoothing)

        if self.focal_gamma > 0.0:
            probs = torch.exp(log_probs)
            # 底が 0 だと、0 < γ < 1 で pow の勾配が無限大になり、除外する行の上流の勾配 0 との積で
            # NaN が漏れる。底は、確率が厳密に 1 になる場合のためだけに下限を設ける。
            base = (1.0 - probs).clamp(min=_FOCAL_BASE_FLOOR)
            focal_weights = torch.pow(base, self.focal_gamma)
            loss = -torch.sum(targets * focal_weights * log_probs, dim=-1)
        else:
            loss = -torch.sum(targets * log_probs, dim=-1)

        return torch.where(num_valid > 1, loss, torch.zeros_like(loss))
