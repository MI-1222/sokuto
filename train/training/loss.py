"""数理的複合損失エンジンモジュール。

可変候補数に対応するバッチにおいて、Choice (Label Smoothing + Focal),
Score (正規化 RPS、または EMD / Wasserstein 順序尺度損失),
Noul (2 候補の softmax の CE、または ASL),
および補助対照損失 (InfoNCE) を統合し、幾何構造に合致した動的損失計算と
パディング領域への確率漏洩の完全遮断を実現する。
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from contract import DEFAULT_MASK_VALUE
from data.schema import QuestionType
from training.insent_loss import InSeNTLoss

CHOICE_TYPE_KEY = QuestionType.CHOICE.value
"""Choice の型名。損失の型別の内訳 (`TypeLosses`) のキーに使う。"""

SCORE_TYPE_KEY = QuestionType.SCORE.value
"""Score の型名。損失の型別の内訳 (`TypeLosses`) のキーに使う。"""

NOUL_TYPE_KEY = QuestionType.NOUL.value
"""Noul の型名。損失の型別の内訳 (`TypeLosses`) のキーに使う。"""


_FOCAL_BASE_FLOOR = 1e-12
"""サンプル別の Focal Loss で、変調係数 $(1 - p)^\\gamma$ の底に設ける下限。"""

_CHOICE_TYPE_ID = 0
_SCORE_TYPE_ID = 1
_NOUL_TYPE_ID = 2
_TYPE_IDS = {
    CHOICE_TYPE_KEY: _CHOICE_TYPE_ID,
    SCORE_TYPE_KEY: _SCORE_TYPE_ID,
    NOUL_TYPE_KEY: _NOUL_TYPE_ID,
}
"""型名から、損失の計算で行を分類する番号への対応。"""


def resolve_question_type_key(question_type: "str | QuestionType | None") -> str:
    """質問種別を、損失の計算で使う型名 (choice, score, noul) に正規化する。

    `JevMultiTaskLoss` が、サンプルごとに損失の種類を選ぶ規則と同じである。
    大文字小文字は区別せず、未指定 (`None`) や未知の値は Choice として扱う。

    Args:
        question_type (str | QuestionType | None): 質問種別。

    Returns:
        str: `CHOICE_TYPE_KEY`、`SCORE_TYPE_KEY`、`NOUL_TYPE_KEY` のいずれか。
    """
    if question_type is None:
        return CHOICE_TYPE_KEY
    type_str = (
        question_type.value
        if isinstance(question_type, QuestionType)
        else str(question_type).lower()
    )
    if type_str == SCORE_TYPE_KEY:
        return SCORE_TYPE_KEY
    if type_str == NOUL_TYPE_KEY:
        return NOUL_TYPE_KEY
    return CHOICE_TYPE_KEY


@dataclass(frozen=True)
class TypeLosses:
    """`JevMultiTaskLoss` の損失の型別の内訳。

    Attributes:
        means (dict[str, Tensor]): 型名から、その型のサンプルの平均損失 (型の重みを掛ける前、
            計算グラフ付きのスカラー) への対応。バッチにその型のサンプルが無ければ含まれない。
        counts (dict[str, int]): 型名から、平均に使ったサンプル数への対応。`means` と同じ型だけを持つ。
            有効候補が 0 のサンプルは損失から除かれるため、数えない。
    """

    means: dict[str, Tensor]
    counts: dict[str, int]


def compute_masked_loss(
    logits: Tensor,
    labels: Tensor,
    op_mask: Tensor,
    mask_value: float = DEFAULT_MASK_VALUE,
) -> Tensor:
    """有効候補マスクを適用してクロスエントロピー損失を算出する。

    数理仕様:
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


def description_bias_penalty(
    logits: Tensor,
    op_mask: Tensor,
    has_description: Tensor,
) -> Tensor:
    """説明文の有無による偏りの罰則を算出する。

    サンプル $i$ の有効候補を、説明文のある候補 $W_i$ と無い候補 $N_i$ に分け、
    両方が空でないサンプル $B$ について、平均ロジットの差の二乗を平均する。
    $$\\mathcal{R} = \\frac{1}{|B|} \\sum_{i \\in B} \\left( \\frac{1}{|W_i|} \\sum_{k \\in W_i} z_{ik} - \\frac{1}{|N_i|} \\sum_{k \\in N_i} z_{ik} \\right)^2$$
    片方しか無いサンプルは寄与しない。$B$ が空なら 0 (勾配も 0) を返す。

    Args:
        logits (Tensor): ロジット `[batch_size, num_options]`。
        op_mask (Tensor): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。
        has_description (Tensor): 説明文の有無 `[batch_size, num_options]` (有: True)。
            無効候補の位置の値は使わない。

    Returns:
        Tensor: スカラーの罰則テンソル。

    Raises:
        ValueError: `has_description` と `logits` の形が一致しない場合。
    """
    if has_description.shape != logits.shape:
        raise ValueError(
            "has_description の形が logits と一致しません: "
            f"has_description={tuple(has_description.shape)}, "
            f"logits={tuple(logits.shape)}。"
        )

    valid = op_mask.bool()
    with_description = valid & has_description.bool()
    without_description = valid & ~has_description.bool()
    eligible = with_description.any(dim=1) & without_description.any(dim=1)

    # 無効候補のロジットが NaN などでも、0 との積が NaN にならないよう、先に 0 へ置き換える。
    safe_logits = logits.masked_fill(~valid, 0.0)
    with_weight = with_description.to(logits.dtype)
    without_weight = without_description.to(logits.dtype)
    mean_with = (safe_logits * with_weight).sum(dim=1) / with_weight.sum(dim=1).clamp(
        min=1.0
    )
    mean_without = (safe_logits * without_weight).sum(dim=1) / without_weight.sum(
        dim=1
    ).clamp(min=1.0)

    eligible_weight = eligible.to(logits.dtype)
    squared_gap = (mean_with - mean_without) ** 2
    return (squared_gap * eligible_weight).sum() / eligible_weight.sum().clamp(min=1.0)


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

    数理仕様:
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


class EarthMoverDistanceLoss(nn.Module):
    """順序尺度空間での累積分布関数 (CDF) 差分に基づく Earth Mover's Distance (EMD) 損失層。

    数理仕様:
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

    数理仕様:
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


class AsymmetricBCELoss(nn.Module):
    """Noul 型向けの非対称重み付き二値クロスエントロピー損失層。

    数理仕様:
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

    数理仕様:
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


class SymmetryRegularizationLoss(nn.Module):
    """候補順序の置換に対する対称性正則化損失層 ($\\mathcal{L}_{\\text{sym}}$)。

    元の入力に対する予測確率分布と、候補順序をシャッフルした入力に対する
    予測確率分布の置換結果との間の KL ダイバージェンスを計算し、位置バイアスを解消する。

    数理仕様:
    $$\\mathcal{L}_{\\text{sym}} = D_{\\text{KL}}(\\pi(\\text{Softmax}(z)) \\parallel \\text{Softmax}(z_\\pi))$$
    """

    def __init__(self, eps: float = 1e-8) -> None:
        """対称性正則化損失層を初期化する。

        Args:
            eps (float): 数値安定化微小値。
        """
        super().__init__()
        self.eps = eps

    def forward(
        self,
        orig_logits: Tensor,
        perm_logits: Tensor,
        perm_indices: Tensor,
        op_mask: Tensor,
    ) -> Tensor:
        """元のロジットと置換ロジット間の対称性 KL 損失を算出する。

        Args:
            orig_logits (Tensor): 元の順序でのロジット `[batch_size, num_options]`。
            perm_logits (Tensor): 置換順序でのロジット `[batch_size, num_options]`。
            perm_indices (Tensor): 置換順序インデックス `[batch_size, num_options]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]`。

        Returns:
            Tensor: スカラー対称性正則化損失。
        """
        orig_probs = F.softmax(
            orig_logits.masked_fill(~op_mask, DEFAULT_MASK_VALUE), dim=-1
        )
        perm_probs = F.softmax(
            perm_logits.masked_fill(~op_mask, DEFAULT_MASK_VALUE), dim=-1
        )

        # orig_probs を perm_indices で並び替えて perm_probs と比較
        permuted_orig_probs = torch.gather(orig_probs, dim=1, index=perm_indices)

        # 有効要素のみを対象に KL ダイバージェンスを計算
        kl_div = permuted_orig_probs * (
            torch.log(permuted_orig_probs.clamp(min=self.eps))
            - torch.log(perm_probs.clamp(min=self.eps))
        )
        masked_kl = kl_div * op_mask.to(kl_div.dtype)
        return masked_kl.sum(dim=-1).mean()


class InfoNCEContrastiveLoss(nn.Module):
    """State 文脈ベクトルと候補マーカーベクトル間の InfoNCE 類似度対照損失層。

    数理仕様:
    文脈ベクトル $h_{\\text{State}} \\in \\mathbb{R}^D$ と各候補マーカーベクトル $h_{\\text{op}, k} \\in \\mathbb{R}^D$
    の $L_2$ 正規化コサイン類似度を行列化し、正解インデックス $y$ に対するクロスエントロピーを算出する：
    $$\\mathcal{L} = - \\ln \\frac{\\exp(\\text{sim}(h_{\\text{State}}, h_{\\text{op}, y}) / \\tau_c)}{\\sum_{k=0}^{K-1} \\exp(\\text{sim}(h_{\\text{State}}, h_{\\text{op}, k}) / \\tau_c)}$$

    Attributes:
        temperature (float): スケーリング温度パラメータ $\\tau_c$。
    """

    def __init__(self, temperature: float = 0.07) -> None:
        """対照損失層を初期化する。

        Args:
            temperature (float): 温度パラメータ。
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        state_repr: Tensor,
        option_repr: Tensor,
        label: Tensor,
    ) -> Tensor:
        """単一サンプルの特徴量ベクトルに対する対照損失を算出する。

        Args:
            state_repr (Tensor): 文脈ベクトル `[hidden_size]` または `[1, hidden_size]`。
            option_repr (Tensor): 有効候補ベクトル `[num_valid_options, hidden_size]`。
            label (Tensor): 正解候補インデックススカラー。

        Returns:
            Tensor: スカラー損失テンソル。
        """
        if state_repr.dim() == 1:
            state_repr = state_repr.unsqueeze(0)
        if option_repr.size(0) <= 1:
            return torch.tensor(0.0, device=state_repr.device, dtype=state_repr.dtype)

        # L2 正規化 (ゼロ除算防止の eps 付き)
        state_norm = F.normalize(state_repr, p=2, dim=-1, eps=1e-8)
        option_norm = F.normalize(option_repr, p=2, dim=-1, eps=1e-8)

        # コサイン類似度: [1, num_valid_options]
        sim = torch.matmul(state_norm, option_norm.transpose(0, 1)) / self.temperature
        target_idx = label.view(-1)

        return F.cross_entropy(sim, target_idx)


class JevMultiTaskLoss(nn.Module):
    """Jev アーキテクチャ用 数理的複合損失エンジン。

    Choice (動的平滑化 + Focal), Score (RPS / EMD), Noul (BCE / ASL),
    および補助対照損失 (InfoNCE) を統合し、異種タスク混在バッチに対して
    サンプル単位で幾何損失を動的ディスパッチして集約する。

    Score と Noul も、Choice と同じく `[OP]` ごとのスカラーのロジットから損失を計算する。
    既定の Score は、有効候補のロジットの softmax に K−1 で正規化した RPS をかける。
    既定の Noul は、2 候補の softmax の CE (= σ(z_真 − z_偽) の BCE) であり、
    真の比率をそのまま確率として出す点で最小になる。

    Attributes:
        choice_loss_fn (LabelSmoothedFocalLoss): Choice 用損失層。
        score_loss_fn (RankedProbabilityScoreLoss | EarthMoverDistanceLoss): Score 用損失層 (RPS または EMD)。
        noul_loss_fn (AsymmetricBCELoss | AsymmetricLoss): Noul 用損失層。
        contrastive_loss_fn (InfoNCEContrastiveLoss): 補助対照損失層。
        contrastive_weight (float): 対照損失の結合係数 $\\lambda_c$。
        choice_weight (float): Choice 損失の重み係数。
        score_weight (float): Score 損失の重み係数。
        noul_weight (float): Noul 損失の重み係数。
        description_bias_weight (float): 説明文の有無による偏りの罰則の係数 $\\lambda_d$ (0 で無効)。
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
        score_loss_type: str = "rps",
        score_loss_power: int = 2,
        noul_loss_type: str = "bce",
        noul_pos_weight: float = 1.0,
        noul_label_smoothing: float = 0.0,
        contrastive_weight: float = 0.0,
        contrastive_temperature: float = 0.07,
        choice_weight: float = 1.0,
        score_weight: float = 1.0,
        noul_weight: float = 1.0,
        insent_weight: float = 0.0,
        insent_temperature: float = 0.05,
        insent_lambda_seq: float = 0.2,
        description_bias_weight: float = 0.0,
    ) -> None:
        """複合損失エンジンを初期化する。

        Args:
            label_smoothing (float): Choice 型のラベル平滑化係数 (0 で平滑化無し)。
            focal_gamma (float): Choice 型の Focal Loss 変調係数。
            score_loss_type (str): Score 型損失種別 ('rps' または 'emd')。大文字小文字は区別しない。
            score_loss_power (int): Score 型 EMD 損失のべき数 (1: Smooth L1, 2: 二乗)。
            noul_loss_type (str): Noul 型損失種別 ('bce' または 'asl')。既定の 'bce' は、
                `noul_pos_weight` が 1.0 なら 2 候補の softmax の CE と一致する。
            noul_pos_weight (float): Noul 型 BCE 適用時の正例重み係数 (1.0 で重み無し)。
            noul_label_smoothing (float): Noul 型 BCE 適用時のラベル平滑化係数 (0 で平滑化無し)。
                'asl' では使われない。
            contrastive_weight (float): 補助対照損失の重み係数 (0.0 で無効化)。
            contrastive_temperature (float): 補助対照損失の温度パラメータ。
            choice_weight (float): Choice 型損失の重み係数。
            score_weight (float): Score 型損失の重み係数。
            noul_weight (float): Noul 型損失の重み係数。
            insent_weight (float): InSeNT 対照損失の重み係数 (0.0 で無効化)。
            insent_temperature (float): InSeNT 対照損失の温度パラメータ。
            insent_lambda_seq (float): InSeNT の In-Sequence 損失比率。
            description_bias_weight (float): 説明文の有無による偏りの罰則
                (`description_bias_penalty`) の係数。0 で無効。

        Raises:
            ValueError: `score_loss_type` が 'rps' でも 'emd' でもない場合、
                `noul_loss_type` が 'bce' でも 'asl' でもない場合、
                'bce' のとき `noul_label_smoothing` が 0 以上 1 未満でない場合、
                または `description_bias_weight` が負の場合。
        """
        super().__init__()
        if description_bias_weight < 0.0:
            raise ValueError(
                "description_bias_weight は 0 以上である必要があります: "
                f"{description_bias_weight!r} が指定されました。"
            )
        self.choice_loss_fn = LabelSmoothedFocalLoss(
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

        normalized_score_loss_type = score_loss_type.lower()
        if normalized_score_loss_type == "emd":
            self.score_loss_fn: EarthMoverDistanceLoss | RankedProbabilityScoreLoss = (
                EarthMoverDistanceLoss(power=score_loss_power)
            )
        elif normalized_score_loss_type == "rps":
            self.score_loss_fn = RankedProbabilityScoreLoss()
        else:
            raise ValueError(
                "score_loss_type は 'rps' または 'emd' である必要があります: "
                f"{score_loss_type!r} が指定されました。"
            )

        normalized_noul_loss_type = noul_loss_type.lower()
        if normalized_noul_loss_type == "bce":
            self.noul_loss_fn: AsymmetricBCELoss | AsymmetricLoss = AsymmetricBCELoss(
                pos_weight=noul_pos_weight,
                label_smoothing=noul_label_smoothing,
            )
        elif normalized_noul_loss_type == "asl":
            self.noul_loss_fn = AsymmetricLoss()
        else:
            raise ValueError(
                "noul_loss_type は 'bce' または 'asl' である必要があります: "
                f"{noul_loss_type!r} が指定されました。"
            )

        self.contrastive_loss_fn = InfoNCEContrastiveLoss(
            temperature=contrastive_temperature
        )
        self.insent_loss_fn = InSeNTLoss(
            temperature=insent_temperature,
            lambda_seq=insent_lambda_seq,
        )

        self.contrastive_weight = contrastive_weight
        self.choice_weight = choice_weight
        self.score_weight = score_weight
        self.noul_weight = noul_weight
        self.insent_weight = insent_weight
        self.description_bias_weight = description_bias_weight

    @staticmethod
    def _resolve_type_ids(
        question_types: list[str | QuestionType] | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        """サンプルごとの質問種別を、型の番号のテンソルに変換する。

        Args:
            question_types (list[str | QuestionType] | None): サンプルごとの質問種別。
                未指定なら全て Choice として扱う。バッチより長い分は無視する。
            batch_size (int): バッチの大きさ。
            device (torch.device): テンソルを置くデバイス。

        Returns:
            Tensor: 型の番号 `[batch_size]` (Choice: 0, Score: 1, Noul: 2)。

        Raises:
            ValueError: `question_types` がバッチの大きさより短い場合。
        """
        if question_types is None:
            return torch.zeros(batch_size, dtype=torch.long, device=device)
        if len(question_types) < batch_size:
            raise ValueError(
                "question_types の長さがバッチの大きさに足りません: "
                f"question_types は {len(question_types)} 件、バッチは {batch_size} 件です。"
            )
        type_ids = [
            _TYPE_IDS[resolve_question_type_key(question_type)]
            for question_type in question_types[:batch_size]
        ]
        return torch.tensor(type_ids, dtype=torch.long, device=device)

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
        question_types: list[str | QuestionType] | None = None,
        state_repr: Tensor | None = None,
        option_repr: Tensor | None = None,
        query_embeddings: Tensor | None = None,
        chunk_embeddings: Tensor | None = None,
        target_chunk_indices: Tensor | None = None,
        chunk_mask: Tensor | None = None,
        has_description: Tensor | None = None,
        return_dict: bool = False,
        return_type_losses: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, float]] | tuple[Tensor, TypeLosses]:
        """異種タスク混在バッチに対する複合数理損失を算出する。

        内部ロジック:
        1. 各サンプル $i$ の有効候補数 $K_i$ を `op_mask` から求め、前提 (有効候補が先頭から連続すること、
           Noul の有効候補数が 2 であること、Choice と Score の正解が $[0, K_i)$ に収まること) を検査する。
           検査と型別の件数の取り出しは、ホストへの 1 回の転送で行う。
        2. タスク種別 (`choice`, `score`, `noul`) ごとに、サブ損失をバッチ全体に対するテンソル演算で一度に計算する。
           無効候補はマスクで遮断し、有効候補が 0 のサンプルと、その型でない行は平均から除く。
        3. `contrastive_weight > 0` かつ特徴量が提供されている場合、有効候補マーカーとの InfoNCE 類似度損失を算出する。
        4. タスクごとに平均損失を求め、タスク重みで合算する (ゼロ除算ガード適用)。
        5. `insent_weight > 0` かつチャンク情報が提供されている場合、InSeNT 対照損失を加算する。
        6. `description_bias_weight > 0` の場合、説明文の有無による偏りの罰則
           (`description_bias_penalty`) を係数倍して加算する。型では除外せず、フラグだけで対象を決める。
           Noul の候補は常に説明文ありのため、Noul のサンプルは罰則に寄与しない。
           Score は、空の説明文の候補と空でない候補が混在するサンプルだけが寄与する。
        7. `return_dict=True` の場合はメトリクス内訳辞書を併せて返却する。

        Args:
            logits (Tensor): ロジットテンソル `[batch_size, max_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, max_options]`。
            question_types (list[str | QuestionType] | None): 各サンプルの質問種別リスト。未指定時は全て Choice として処理。
            state_repr (Tensor | None): 文脈表現ベクトル `[batch_size, hidden_size]`。
            option_repr (Tensor | None): 候補マーカーベクトル `[batch_size, max_options, hidden_size]`。
            query_embeddings (Tensor | None): 質問表現ベクトル `[batch_size, hidden_size]` (InSeNT 用)。
            chunk_embeddings (Tensor | None): 集約チャンク表現 `[batch_size, num_chunks, hidden_size]`。
            target_chunk_indices (Tensor | None): 各サンプルの正解条項インデックス `[batch_size]`。
            chunk_mask (Tensor | None): 有効チャンクマスク `[batch_size, num_chunks]`。
            has_description (Tensor | None): 候補ごとの説明文の有無 `[batch_size, max_options]`
                (有: True)。`description_bias_weight > 0` のときに必須。
            return_dict (bool): メトリクス辞書を同時に返却するかどうか。
                値の取り出しごとにデバイスとの同期が起きる。
            return_type_losses (bool): 型別の平均損失 (計算グラフ付きのテンソル) を同時に返却するかどうか。
                同期は起きない。`return_dict` とは同時に指定できない。

        Returns:
            Tensor | tuple[Tensor, dict[str, float]] | tuple[Tensor, TypeLosses]:
                - 通常時: スカラー総損失テンソル。
                - 辞書返却時: (total_loss, loss_dict) のタプル。
                - 型別損失の返却時: (total_loss, type_losses) のタプル。

        Raises:
            ValueError: 有効候補が各行の先頭から連続していない場合。
                Noul のサンプルの有効候補数が 1 以上で 2 でない場合。
                Noul の損失は先頭 2 候補 (真、偽) の差だけを使うため、ほかの候補数では誤った値になる。
                有効候補が 0 のサンプルは、型によらず損失から除く。
                有効候補が 2 以上の Choice か Score のサンプルで、正解が有効候補の範囲外の場合
                (有効候補が 1 以下なら損失は 0 のため、正解は検査しない)。
                `question_types` がバッチの大きさより短い場合。
                また、`description_bias_weight > 0` なのに `has_description` が無い場合、
                `has_description` の形が `logits` と一致しない場合、
                または `return_dict` と `return_type_losses` を同時に指定した場合。
        """
        if return_dict and return_type_losses:
            raise ValueError(
                "return_dict と return_type_losses は同時に指定できません。"
            )
        if self.description_bias_weight > 0.0 and has_description is None:
            raise ValueError(
                "description_bias_weight が 0 より大きい場合は、"
                "has_description を渡す必要があります。"
            )

        batch_size, num_options = logits.shape
        device = logits.device

        type_ids = self._resolve_type_ids(question_types, batch_size, device)
        valid = op_mask.bool()
        num_valid = valid.sum(dim=1)
        has_options = num_valid > 0
        positions = torch.arange(num_options, device=device).unsqueeze(0)
        is_noul = type_ids == _NOUL_TYPE_ID

        # 前提の検査と、型別の件数、有効候補数の取り出しを、ホストへの 1 回の転送にまとめる。
        is_prefix_row = (positions < num_valid.unsqueeze(1)) == valid
        noul_row_invalid = is_noul & has_options & (num_valid != 2)
        needs_label = ~is_noul & (num_valid > 1)
        label_invalid = needs_label & ((labels < 0) | (labels >= num_valid))
        summary = torch.cat(
            [
                torch.stack(
                    [
                        ~is_prefix_row.all(),
                        noul_row_invalid.any(),
                        label_invalid.any(),
                    ]
                ).long(),
                torch.stack(
                    [
                        ((type_ids == type_id) & has_options).sum()
                        for type_id in (
                            _CHOICE_TYPE_ID,
                            _SCORE_TYPE_ID,
                            _NOUL_TYPE_ID,
                        )
                    ]
                ).long(),
                num_valid.long(),
            ]
        ).tolist()
        prefix_violated, noul_violated, label_violated = (bool(x) for x in summary[:3])
        choice_count, score_count, noul_count = summary[3:6]
        num_valid_list: list[int] = summary[6:]

        if prefix_violated:
            first_row = int((~is_prefix_row.all(dim=1)).nonzero()[0].item())
            raise ValueError(
                "有効候補は各行の先頭から連続して並ぶ必要があります: "
                f"サンプル {first_row} の有効候補が先頭から連続していません。"
            )
        if noul_violated:
            first_row = int(noul_row_invalid.nonzero()[0].item())
            raise ValueError(
                "Noul のサンプルの有効候補数は 2 (真、偽) である必要があります: "
                f"サンプル {first_row} の有効候補数は {num_valid_list[first_row]} です。"
            )
        if label_violated:
            first_row = int(label_invalid.nonzero()[0].item())
            raise ValueError(
                "Choice と Score の正解は、有効候補の範囲 [0, 有効候補数) に収まる必要があります: "
                f"サンプル {first_row} の正解は {int(labels[first_row].item())}、"
                f"有効候補数は {num_valid_list[first_row]} です。"
            )

        def masked_mean(per_sample: Tensor, type_id: int, count: int) -> Tensor:
            """型 `type_id` の有効なサンプルだけで、サンプル別の損失を平均する。"""
            in_type = (type_ids == type_id) & has_options
            return torch.where(
                in_type, per_sample, torch.zeros_like(per_sample)
            ).sum() / float(count)

        zero = torch.tensor(0.0, device=device)
        mean_choice = (
            masked_mean(
                self.choice_loss_fn.forward_per_sample(logits, labels, valid),
                _CHOICE_TYPE_ID,
                choice_count,
            )
            if choice_count > 0
            else zero
        )
        mean_score = (
            masked_mean(
                self.score_loss_fn.forward_per_sample(logits, labels, valid),
                _SCORE_TYPE_ID,
                score_count,
            )
            if score_count > 0
            else zero
        )
        mean_noul = (
            masked_mean(
                self.noul_loss_fn.forward_per_sample(logits, labels, valid),
                _NOUL_TYPE_ID,
                noul_count,
            )
            if noul_count > 0
            else zero
        )

        # 補助対照損失は、既定で無効のため、サンプルごとのループのまま計算する。
        contrast_losses: list[Tensor] = []
        if (
            self.contrastive_weight > 0.0
            and state_repr is not None
            and option_repr is not None
        ):
            for i, num_valid_i in enumerate(num_valid_list):
                if num_valid_i == 0:
                    continue
                contrast_losses.append(
                    self.contrastive_loss_fn(
                        state_repr[i], option_repr[i, :num_valid_i], labels[i]
                    )
                )
        mean_contrast = torch.stack(contrast_losses).mean() if contrast_losses else zero

        # タスク損失の加重合成
        total_task_weight = 0.0
        weighted_task_loss = torch.tensor(0.0, device=device)

        if choice_count > 0:
            weighted_task_loss = weighted_task_loss + self.choice_weight * mean_choice
            total_task_weight += self.choice_weight
        if score_count > 0:
            weighted_task_loss = weighted_task_loss + self.score_weight * mean_score
            total_task_weight += self.score_weight
        if noul_count > 0:
            weighted_task_loss = weighted_task_loss + self.noul_weight * mean_noul
            total_task_weight += self.noul_weight

        if total_task_weight > 0.0:
            task_loss = weighted_task_loss / total_task_weight
        else:
            task_loss = torch.tensor(0.0, device=device)

        # 補助対照損失の加算
        total_loss = task_loss
        if contrast_losses and self.contrastive_weight > 0.0:
            total_loss = total_loss + self.contrastive_weight * mean_contrast

        # 説明文の有無による偏りの罰則の加算
        description_bias: Tensor | None = None
        if self.description_bias_weight > 0.0:
            assert has_description is not None
            description_bias = description_bias_penalty(
                logits, op_mask, has_description
            )
            total_loss = total_loss + self.description_bias_weight * description_bias

        # InSeNT 対照損失の加算 (長系列 & Late Chunking 時)
        insent_loss_val = 0.0
        if (
            self.insent_weight > 0.0
            and chunk_embeddings is not None
            and target_chunk_indices is not None
        ):
            # 質問側表現: query_embeddings または state_repr または option_repr の平均。
            q_emb = (
                query_embeddings
                if query_embeddings is not None
                else (
                    state_repr
                    if state_repr is not None
                    else (option_repr.mean(dim=1) if option_repr is not None else None)
                )
            )
            if q_emb is None:
                raise ValueError(
                    "InSeNT 損失の計算には質問側の表現 (query_embeddings, state_repr, または option_repr) が必須です。"
                    "chunk_embeddings への自己対照フォールバックは数理的に推奨されません。"
                )

            insent_loss = self.insent_loss_fn(
                query_embeddings=q_emb,
                chunk_embeddings=chunk_embeddings,
                target_chunk_indices=target_chunk_indices,
                chunk_mask=chunk_mask,
            )
            total_loss = total_loss + self.insent_weight * insent_loss
            insent_loss_val = float(insent_loss.detach().item())

        if return_type_losses:
            means: dict[str, Tensor] = {}
            counts: dict[str, int] = {}
            for key, count, mean in (
                (CHOICE_TYPE_KEY, choice_count, mean_choice),
                (SCORE_TYPE_KEY, score_count, mean_score),
                (NOUL_TYPE_KEY, noul_count, mean_noul),
            ):
                if count > 0:
                    means[key] = mean
                    counts[key] = count
            return total_loss, TypeLosses(means=means, counts=counts)

        if not return_dict:
            return total_loss

        loss_dict: dict[str, float] = {
            "loss": float(total_loss.detach().item()),
            "loss_choice": float(mean_choice.detach().item())
            if choice_count > 0
            else 0.0,
            "loss_score": float(mean_score.detach().item()) if score_count > 0 else 0.0,
            "loss_noul": float(mean_noul.detach().item()) if noul_count > 0 else 0.0,
            "loss_contrast": float(mean_contrast.detach().item())
            if contrast_losses
            else 0.0,
            "loss_insent": insent_loss_val,
            "loss_description_bias": float(description_bias.detach().item())
            if description_bias is not None
            else 0.0,
        }

        return total_loss, loss_dict
