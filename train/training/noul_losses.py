"""Noul の 2 値の損失 (正例の重みとラベル平滑化付きの BCE、ASL)。"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class AsymmetricBCELoss(nn.Module):
    """Noul 型向けの非対称重み付き二値クロスエントロピー損失層。

    Mathematical Specification:
    `formatter.py` の規約 (`["true", "false"]` で True=0, False=1) に基づき、
    ロジット差分 $\\Delta z = z_0 - z_1 = z_{\\text{true}} - z_{\\text{false}}$ を入力とする。
    正解ターゲットは True (label 0) のとき 1.0、False (label 1) のとき 0.0 とし、
    ラベル平滑化係数 $\\epsilon$ で 2 候補の Choice の平滑化 CE と同じ配分に寄せる：
    $$y_{\\text{binary}} = (y == 0).\\text{float}()$$
    $$\\tilde{y} = (1 - \\epsilon) \\cdot y_{\\text{binary}} + \\frac{\\epsilon}{2}$$
    $$\\mathcal{L} = - \\beta \\cdot \\tilde{y} \\ln \\sigma(\\Delta z) - (1 - \\tilde{y}) \\ln (1 - \\sigma(\\Delta z))$$
    $\\epsilon = 0$ なら平滑化の無い BCE (= 2 候補の softmax の CE) に一致する。

    Attributes:
        pos_weight (float): 正例 (True) に対する重み係数 $\\beta$。
        label_smoothing (float): ラベル平滑化係数 $\\epsilon$ (0 以上 1 未満)。
    """

    def __init__(self, pos_weight: float = 1.0, label_smoothing: float = 0.0) -> None:
        """非対称 BCE 損失層を初期化する。

        Args:
            pos_weight (float): 正例の重み係数。
            label_smoothing (float): ラベル平滑化係数 (0 以上 1 未満、0 で平滑化無し)。

        Raises:
            ValueError: `label_smoothing` が 0 以上 1 未満でない場合。
        """
        super().__init__()
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(
                "label_smoothing は 0 以上 1 未満である必要があります: "
                f"{label_smoothing!r} が指定されました。"
            )
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: Tensor, label: Tensor) -> Tensor:
        """2候補スライスに対する二値クロスエントロピー損失を算出する。

        Args:
            logits (Tensor): 2候補のロジット `[2]` または `[1, 2]`。
            label (Tensor): 正解インデックススカラー (0: True, 1: False)。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        # True (0) と False (1) のロジット差分
        delta_z = logits[:, 0] - logits[:, 1]
        target_idx = label.view(-1)
        # label 0 (True) -> 1.0, label 1 (False) -> 0.0 を、ε/2 だけ 0.5 に寄せる
        target_float = (target_idx == 0).to(logits.dtype)
        if self.label_smoothing > 0.0:
            target_float = (
                target_float * (1.0 - self.label_smoothing) + self.label_smoothing / 2.0
            )

        pos_weight_tensor = None
        if self.pos_weight != 1.0:
            pos_weight_tensor = torch.tensor(
                [self.pos_weight], device=logits.device, dtype=logits.dtype
            )

        return F.binary_cross_entropy_with_logits(
            delta_z,
            target_float,
            pos_weight=pos_weight_tensor,
        )

    def forward_per_sample(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """サンプルごとの二値クロスエントロピー損失を一括で算出する。

        各行は、先頭から並ぶ有効候補だけを取り出した単一サンプルとして、`forward` と同じ値、
        同じ勾配を持つ。有効候補が 0 の行は 0 を返す (呼び出し側が損失から除く)。
        無効候補の位置の値は、結果にも勾配にも影響しない。
        有効候補が 2 の行だけを対象とし、値は先頭 2 候補の差から決まる。

        Args:
            logits (Tensor): ロジット `[batch_size, num_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。
                有効候補が各行の先頭から連続して並ぶことを前提とする。

        Returns:
            Tensor: サンプルごとの損失 `[batch_size]`。
        """
        valid = op_mask.bool()
        if logits.size(1) < 2:
            return torch.zeros(logits.size(0), device=logits.device, dtype=logits.dtype)
        both_valid = valid[:, 0] & valid[:, 1]

        # 無効な行の値 (NaN など) が勾配に混入しないよう、先頭 2 候補だけを取り出して置き換える。
        head = logits[:, :2].masked_fill(~valid[:, :2], 0.0)
        delta_z = head[:, 0] - head[:, 1]
        # label 0 (True) -> 1.0, label 1 (False) -> 0.0 を、ε/2 だけ 0.5 に寄せる。
        target_float = (labels == 0).to(logits.dtype)
        if self.label_smoothing > 0.0:
            target_float = (
                target_float * (1.0 - self.label_smoothing) + self.label_smoothing / 2.0
            )

        pos_weight_tensor = None
        if self.pos_weight != 1.0:
            pos_weight_tensor = torch.tensor(
                [self.pos_weight], device=logits.device, dtype=logits.dtype
            )

        loss = F.binary_cross_entropy_with_logits(
            delta_z,
            target_float,
            pos_weight=pos_weight_tensor,
            reduction="none",
        )
        return torch.where(both_valid, loss, torch.zeros_like(loss))


class AsymmetricLoss(nn.Module):
    """Noul (真偽判定) 向け非対称損失層 (Asymmetric Loss: ASL)。

    容易な負例をハードマージンで切り捨て、不均衡データでの正例の学習を安定化する。

    Mathematical Specification:
    $$p = \\sigma(\\Delta z)$$
    $$p_m = \\max(p - m, 0)$$
    $$\\mathcal{L}_{\\text{ASL}} = - y (1 - p)^{\\gamma_+} \\ln(p + \\epsilon) - (1 - y) (p_m)^{\\gamma_-} \\ln(1 - p_m + \\epsilon)$$
    ここで $y \\in \\{0.0, 1.0\\}$ は正例フラグ ($0$ 番目の候補が正解のとき $1.0$)。

    Attributes:
        gamma_neg (float): 負例の変調指数 $\\gamma_-$ (デフォルト: 4.0)。
        gamma_pos (float): 正例の変調指数 $\\gamma_+$ (デフォルト: 1.0)。
        clip_margin (float): 負例のハードマージン $m$ (デフォルト: 0.05)。
        eps (float): 数値安定化微小値。
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip_margin: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        """非対称損失層を初期化する。

        Args:
            gamma_neg (float): 負例の変調指数。
            gamma_pos (float): 正例の変調指数。
            clip_margin (float): 負例のハードマージン。
            eps (float): 微小値。
        """
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip_margin = clip_margin
        self.eps = eps

    def forward(self, logits: Tensor, label: Tensor) -> Tensor:
        """2候補スライスに対する非対称損失を算出する。

        Args:
            logits (Tensor): 2候補のロジット `[2]` または `[1, 2]`。
            label (Tensor): 正解インデックススカラー (0: True, 1: False)。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        delta_z = logits[:, 0] - logits[:, 1]
        target_idx = label.view(-1)
        target_float = (target_idx == 0).to(logits.dtype)

        probs = torch.sigmoid(delta_z)

        # 正例損失 (Focal 形式)
        loss_pos = (
            target_float
            * torch.log(probs.clamp(min=self.eps))
            * torch.pow(1.0 - probs, self.gamma_pos)
        )

        # 負例損失 (マージンシフトによる容易な負例のハードカット)
        probs_neg = (probs - self.clip_margin).clamp(min=0.0)
        loss_neg = (
            (1.0 - target_float)
            * torch.log((1.0 - probs_neg).clamp(min=self.eps))
            * torch.pow(probs_neg, self.gamma_neg)
        )

        return -torch.mean(loss_pos + loss_neg)

    def forward_per_sample(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """サンプルごとの非対称損失を一括で算出する。

        各行は、先頭から並ぶ有効候補だけを取り出した単一サンプルとして、`forward` と同じ値、
        同じ勾配を持つ。有効候補が 0 の行は 0 を返す (呼び出し側が損失から除く)。
        無効候補の位置の値は、結果にも勾配にも影響しない。
        有効候補が 2 の行だけを対象とし、値は先頭 2 候補の差から決まる。

        Args:
            logits (Tensor): ロジット `[batch_size, num_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。
                有効候補が各行の先頭から連続して並ぶことを前提とする。

        Returns:
            Tensor: サンプルごとの損失 `[batch_size]`。
        """
        valid = op_mask.bool()
        if logits.size(1) < 2:
            return torch.zeros(logits.size(0), device=logits.device, dtype=logits.dtype)
        both_valid = valid[:, 0] & valid[:, 1]

        # 無効な行の値 (NaN など) が勾配に混入しないよう、先頭 2 候補だけを取り出して置き換える。
        head = logits[:, :2].masked_fill(~valid[:, :2], 0.0)
        delta_z = head[:, 0] - head[:, 1]
        target_float = (labels == 0).to(logits.dtype)

        probs = torch.sigmoid(delta_z)

        # 正例損失 (Focal 形式)
        loss_pos = (
            target_float
            * torch.log(probs.clamp(min=self.eps))
            * torch.pow(1.0 - probs, self.gamma_pos)
        )

        # 負例損失 (マージンシフトによる容易な負例のハードカット)
        probs_neg = (probs - self.clip_margin).clamp(min=0.0)
        loss_neg = (
            (1.0 - target_float)
            * torch.log((1.0 - probs_neg).clamp(min=self.eps))
            * torch.pow(probs_neg, self.gamma_neg)
        )

        loss = -(loss_pos + loss_neg)
        return torch.where(both_valid, loss, torch.zeros_like(loss))
