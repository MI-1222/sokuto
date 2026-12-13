"""`common.file_hash` のテスト。"""

import hashlib
from pathlib import Path

from common.file_hash import file_sha256


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    """読み込みの区切り (1 MiB) をまたぐファイルで、hashlib と同じ値になることを確かめる。"""
    data = bytes(range(256)) * ((1 << 20) // 256 + 3)
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    assert file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_file_sha256_empty_file(tmp_path: Path) -> None:
    """空のファイルで、空の入力の SHA-256 を返すことを確かめる。"""
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert file_sha256(path) == hashlib.sha256(b"").hexdigest()
