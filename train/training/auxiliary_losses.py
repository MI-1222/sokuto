"""型ごとの損失とは別の、補助の損失と罰則。

`JevMultiTaskLoss` は、説明文の有無の偏りの罰則と、InfoNCE の対照損失を、係数を掛けて足す。
候補の並べ替えの対称性の損失 (`SymmetryRegularizationLoss`) は、学習のコードからは使っていない。
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from contract import DEFAULT_MASK_VALUE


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


class SymmetryRegularizationLoss(nn.Module):
    """候補順序の置換に対する対称性正則化損失層 ($\\mathcal{L}_{\\text{sym}}$)。

    元の入力に対する予測確率分布と、候補順序をシャッフルした入力に対する
    予測確率分布の置換結果との間の KL ダイバージェンスを計算し、位置バイアスを解消する。

    Mathematical Specification:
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

    Mathematical Specification:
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
