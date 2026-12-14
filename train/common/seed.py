"""乱数のシードを設定するモジュール。"""

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Python、NumPy、PyTorch (CPU と全ての CUDA の装置) の乱数のシードを設定する。

    Args:
        seed (int): 乱数のシード。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("乱数シードを %d に固定しました。", seed)
