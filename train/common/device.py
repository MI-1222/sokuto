"""実行の記録に残す、計算装置の名前を取得するモジュール。"""

import torch

MPS_DEVICE_NAME: str = "Apple Silicon MPS"
"""MPS を使える環境で、計算装置の名前として記録する文字列。"""


def describe_device() -> str:
    """記録に残す計算装置の名前を返す。

    CUDA を使えれば 0 番の GPU の名前、MPS を使えれば `MPS_DEVICE_NAME`、どちらも無ければ `cpu` とする。

    Returns:
        str: 計算装置の名前。
    """
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return MPS_DEVICE_NAME
    return "cpu"
