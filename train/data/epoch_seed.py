"""エポックごとに変える乱数のシードの決め方。

Choice の候補の並べ替え、型の温度サンプリング、長さ順のバッチの順序は、
同じ基準のシードから、エポックごとに違うシードを作る。
"""

EPOCH_SEED_STRIDE: int = 1_000_003
"""エポックが 1 つ進むごとに、シードをずらす幅 (素数)。"""


def epoch_seed(base_seed: int, epoch: int, offset: int = 0) -> int:
    """基準のシード、エポック、ずらす量から、32 ビットのシードを作る。

    `(base_seed + epoch * EPOCH_SEED_STRIDE + offset)` の下位 32 ビットである。
    offset が EPOCH_SEED_STRIDE 以上になると、次のエポックの小さい offset と同じシードになる。
    サンプルの位置を offset に使うときは、サンプルの数が EPOCH_SEED_STRIDE より少ない前提である。

    Args:
        base_seed (int): 基準のシード。
        epoch (int): エポックの番号。
        offset (int): 同じエポックの中で乱数を分けるための値。サンプルの位置などを渡す。

    Returns:
        int: 0 以上 2^32 未満のシード。
    """
    return (base_seed + epoch * EPOCH_SEED_STRIDE + offset) & 0xFFFFFFFF
