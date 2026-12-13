"""エポックごとのシード (`data/epoch_seed.py`) のテスト。"""

from data.epoch_seed import epoch_seed


def test_epoch_seed_shifts_by_prime_stride_per_epoch() -> None:
    """エポックが 1 つ進むと 1,000,003 だけずれ、ずらす量はそのまま足す。"""
    assert epoch_seed(42, 0) == 42
    assert epoch_seed(42, 1) == 1_000_045
    assert epoch_seed(42, 2, offset=5) == 2_000_053


def test_epoch_seed_keeps_lower_32_bits() -> None:
    """32 ビットを超える値は、下位 32 ビットだけを残す。"""
    assert epoch_seed(0xFFFFFFFF, 0, offset=1) == 0
    assert epoch_seed(2**32 + 7, 0) == 7
