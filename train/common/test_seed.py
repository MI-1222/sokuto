"""乱数のシードの設定 (`common/seed.py`) のテスト。"""

import random

import numpy as np
import torch

from common.seed import set_seed


def _draw() -> tuple[float, float, list[float]]:
    """Python、NumPy、PyTorch の乱数を 1 つずつ引く。"""
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_set_seed_makes_all_generators_repeatable() -> None:
    """同じシードを設定すると、Python、NumPy、PyTorch の乱数が同じ列になる。"""
    set_seed(123)
    first = _draw()
    set_seed(123)
    second = _draw()
    set_seed(124)
    other = _draw()

    assert first == second
    assert first[0] != other[0]
    assert first[1] != other[1]
    assert first[2] != other[2]
