"""Choice の損失 (`training/choice_losses.py`) のテスト。"""

import torch

from training.choice_losses import MaskedCrossEntropyLoss


def test_masked_cross_entropy_loss_padding_immunity() -> None:
    """パディング候補のロジットが損失計算に影響を与えないことの検証。

    有効候補のみの損失値と、パディング候補に極端な値(巨大な正の値)を
    代入したマスク付き損失値が一致することを確認する。
    """
    # サンプル0は2択、サンプル1は3択
    op_mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
        ],
        dtype=torch.bool,
    )
    labels = torch.tensor([1, 0], dtype=torch.long)

    # 基準ロジット
    logits_base = torch.tensor(
        [
            [1.0, 2.0, -100.0, -100.0],
            [3.0, 1.0, 0.5, -100.0],
        ],
        dtype=torch.float32,
    )

    # 無効候補にノイズや極端に大きなロジットを入れたテンソル
    logits_noisy = logits_base.clone()
    logits_noisy[0, 2:] = 999.0  # 本来なら Softmax を歪ませる巨大な値
    logits_noisy[1, 3] = 999.0

    loss_fn = MaskedCrossEntropyLoss(mask_value=-1e4)

    loss_base = loss_fn(logits_base, labels, op_mask)
    loss_noisy = loss_fn(logits_noisy, labels, op_mask)

    # マスクにより無効候補の値が遮断され、損失が完全に一致すること
    assert torch.isclose(loss_base, loss_noisy, atol=1e-5), (
        f"損失が一致しません: base={loss_base.item()}, noisy={loss_noisy.item()}。"
    )
