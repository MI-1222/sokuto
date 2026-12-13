"""Score の順序尺度の損失 (EMD、正規化した RPS)。"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from contract import DEFAULT_MASK_VALUE


class EarthMoverDistanceLoss(nn.Module):
    """順序尺度空間での累積分布関数 (CDF) 差分に基づく Earth Mover's Distance (EMD) 損失層。

    Mathematical Specification:
    予測確率分布 $p = \\text{Softmax}(z)$ と正解 One-hot ベクトル $q$ の累積分布を算出する：
    $$P_k = \\sum_{j=0}^k p_j, \\quad Q_k = \\sum_{j=0}^k q_j \\quad (k = 0, \\dots, K-2)$$
    確率の総和は常に 1.0 であるため、最後の要素 $k=K-1$ は必ず $P_{K-1} - Q_{K-1} = 0$ となり除外する。
    1次元 Wasserstein 距離として以下のノルム総和を計算する：
    $$\\mathcal{L} = \\sum_{k=0}^{K-2} |P_k - Q_k|^r$$
    $r=2$ は二乗 Wasserstein 距離、$r=1$ は Smooth L1 (Huber) 形式により勾配振動を抑制する。

    Attributes:
        power (int): べき数 (1: Smooth L1 / Huber, 2: 二乗)。
        beta (float): Smooth L1 適用時の閾値パラメータ。
    """

    def __init__(self, power: int = 2, beta: float = 0.1) -> None:
        """EMD 損失層を初期化する。

        Args:
            power (int): 距離のべき数 (1 または 2)。
            beta (float): Smooth L1 適用時の閾値パラメータ。
        """
        super().__init__()
        self.power = power
        self.beta = beta

    def forward(self, logits: Tensor, label: Tensor) -> Tensor:
        """単一サンプルの有効候補スライスに対する EMD 損失を算出する。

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
        probs = F.softmax(logits, dim=-1)
        target_onehot = F.one_hot(target_idx, num_classes=num_classes).to(logits.dtype)

        # 累積分布関数 (CDF) の算出 (末尾要素は累積和 1.0 同士で差が 0 のため除外)
        cdf_pred = torch.cumsum(probs, dim=-1)[:, :-1]
        cdf_true = torch.cumsum(target_onehot, dim=-1)[:, :-1]

        if self.power == 1:
            loss = F.smooth_l1_loss(cdf_pred, cdf_true, beta=self.beta, reduction="sum")
        else:
            loss = torch.sum(torch.pow(cdf_pred - cdf_true, 2))

        return loss

    def forward_per_sample(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """サンプルごとの EMD 損失を一括で算出する。

        各行は、先頭から並ぶ有効候補だけを取り出した単一サンプルとして、`forward` と同じ値、
        同じ勾配を持つ。有効候補が 0 の行は 0 を返す (呼び出し側が損失から除く)。
        無効候補の位置の値は、結果にも勾配にも影響しない。
        有効候補が 1 以下の行は 0 になる。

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
        probs = F.softmax(logits.masked_fill(~valid, DEFAULT_MASK_VALUE), dim=-1)
        positions = torch.arange(num_options, device=logits.device).unsqueeze(0)
        is_label = (labels.unsqueeze(1) == positions).to(logits.dtype)

        # 累積分布の末尾 (k = K−1) は差が 0 のため除く。行ごとに k < K−1 だけを数える。
        cdf_pred = torch.cumsum(probs, dim=-1)
        cdf_true = torch.cumsum(is_label, dim=-1)
        counted = positions < (num_valid - 1).unsqueeze(1)

        if self.power == 1:
            distance = F.smooth_l1_loss(
                cdf_pred, cdf_true, beta=self.beta, reduction="none"
            )
        else:
            distance = torch.pow(cdf_pred - cdf_true, 2)
        # 有効候補が 1 以下の行は、数える位置が無いため 0 になる。
        return torch.where(counted, distance, torch.zeros_like(distance)).sum(dim=-1)


class RankedProbabilityScoreLoss(nn.Module):
    """Score (順序尺度) 向け Ranked Probability Score (RPS) 損失層。

    累積分布関数 (CDF) 間の差の二乗を、K−1 個の境界で平均する。
    CDF の差の絶対値を足す Wasserstein-1 距離とは異なり、差を二乗するため、
    判定の大きな逆転 (例: 段階 5 を段階 1 と誤認) ほど強く罰する。

    Mathematical Specification:
    予測確率ベクトル $p = \\text{Softmax}(z) \\in \\mathbb{R}^K$、正解 One-hot $q \\in \\mathbb{R}^K$。
    累積分布関数 $P_m = \\sum_{j=0}^m p_j, \\quad Q_m = \\sum_{j=0}^m q_j \\quad (m = 0, \\dots, K-2)$。
    $$\\mathcal{L}_{\\text{RPS}} = \\frac{1}{K-1} \\sum_{m=0}^{K-2} (P_m - Q_m)^2$$
    """

    def __init__(self, eps: float = 1e-8) -> None:
        """RPS 損失層を初期化する。

        Args:
            eps (float): 数値安定性のための微小値。
        """
        super().__init__()
        self.eps = eps

    def forward(
        self,
        logits_or_probs: Tensor,
        label: Tensor,
        is_probs: bool = False,
    ) -> Tensor:
        """単一サンプルの有効候補スライスに対する RPS 損失を算出する。

        Args:
            logits_or_probs (Tensor): ロジットまたは確率テンソル `[num_valid_options]` または `[1, num_valid_options]`。
            label (Tensor): 正解インデックススカラー。
            is_probs (bool): 入力がすでに確率分布であるかどうか。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        if logits_or_probs.dim() == 1:
            logits_or_probs = logits_or_probs.unsqueeze(0)
        num_classes = logits_or_probs.size(-1)
        if num_classes <= 1:
            return torch.tensor(
                0.0, device=logits_or_probs.device, dtype=logits_or_probs.dtype
            )

        target_idx = label.view(-1)
        if is_probs:
            probs = logits_or_probs
        else:
            probs = F.softmax(logits_or_probs, dim=-1)

        target_onehot = F.one_hot(target_idx, num_classes=num_classes).to(
            logits_or_probs.dtype
        )

        cdf_pred = torch.cumsum(probs, dim=-1)[:, :-1]
        cdf_true = torch.cumsum(target_onehot, dim=-1)[:, :-1]

        # 最終ランクを除外した二乗誤差平均
        rps = torch.sum(torch.pow(cdf_pred - cdf_true, 2), dim=-1) / (num_classes - 1)
        return rps.mean()

    def forward_per_sample(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """サンプルごとの RPS 損失を一括で算出する。

        各行は、先頭から並ぶ有効候補だけを取り出した単一サンプルとして、`forward` と同じ値、
        同じ勾配を持つ。有効候補が 0 の行は 0 を返す (呼び出し側が損失から除く)。
        無効候補の位置の値は、結果にも勾配にも影響しない。
        有効候補が 1 以下の行は 0 になる。K−1 での正規化は、行ごとの有効候補数で行う。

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
        probs = F.softmax(logits.masked_fill(~valid, DEFAULT_MASK_VALUE), dim=-1)
        positions = torch.arange(num_options, device=logits.device).unsqueeze(0)
        is_label = (labels.unsqueeze(1) == positions).to(logits.dtype)

        # 累積分布の末尾 (m = K−1) は差が 0 のため除く。行ごとに m < K−1 だけを数える。
        cdf_pred = torch.cumsum(probs, dim=-1)
        cdf_true = torch.cumsum(is_label, dim=-1)
        counted = positions < (num_valid - 1).unsqueeze(1)

        squared_gap = torch.pow(cdf_pred - cdf_true, 2)
        squared_sum = torch.where(
            counted, squared_gap, torch.zeros_like(squared_gap)
        ).sum(dim=-1)
        # 有効候補が 1 以下の行は、数える位置が無いため 0 になる (分母は 0 除算を避ける)。
        return squared_sum / (num_valid - 1).clamp(min=1).to(logits.dtype)
