"""`export` のモジュールの読み込み順と起動方法のテスト。

モジュール同士の循環した import は、どのモジュールを最初に読むかで失敗する場合と成功する場合がある。
pytest は 1 つのプロセスでモジュールを読み込むため、新しいインタプリタで 1 つずつ確かめる。
"""

import subprocess
import sys
from pathlib import Path

import pytest

TRAIN_DIR: Path = Path(__file__).resolve().parent.parent
"""`train/` のディレクトリ。モジュールはここを起点に読み込む。"""

MODULES_ONCE_IN_CYCLE: tuple[str, ...] = (
    "export.validator",
    "export.bundle",
    "export.behavior_gate",
    "export.parity_gate",
    "export.quantize",
    "export.graph_audit",
    "export.head_nodes",
)
"""互いに読み込み合っていたモジュール。どれを最初に読んでも読み込めなければならない。"""


@pytest.mark.parametrize("module", MODULES_ONCE_IN_CYCLE)
def test_module_imports_first_in_fresh_interpreter(module: str) -> None:
    """新しいインタプリタで最初に読み込んでも、循環した import で失敗しない。"""
    completed = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-c", f"import {module}"],
        cwd=TRAIN_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_quantize_starts_as_script_from_repository_root() -> None:
    """Rust の CLI と同じく、リポジトリのルートからスクリプトのパスで起動できる。

    `sokuto quantize` は `train/export/quantize.py` をパスで直接起動するため、
    `train/` が `sys.path` に無い状態でもプロジェクト内のモジュールを読み込めなければならない。
    """
    completed = subprocess.run(
        [sys.executable, str(TRAIN_DIR / "export" / "quantize.py"), "--help"],
        cwd=TRAIN_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--model-dir" in completed.stdout
