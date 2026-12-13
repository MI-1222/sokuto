"""計算装置の名前の取得 (`common/device.py`) のテスト。"""

import pytest
import torch

from common.device import MPS_DEVICE_NAME, describe_device


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "Fake GPU"),
        (False, True, MPS_DEVICE_NAME),
        (False, False, "cpu"),
    ],
    ids=["cuda", "mps", "cpu"],
)
def test_describe_device_prefers_cuda_then_mps(
    cuda: bool, mps: bool, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA、MPS、CPU の順に、使える計算装置の名前を返す。"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda index: "Fake GPU" if index == 0 else ""
    )
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    assert describe_device() == expected
