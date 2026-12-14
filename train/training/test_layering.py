"""`training` のサブパッケージの依存の向きと、コマンドの読み込みのテスト。

依存は、`losses` ← `sft` ← `rlcd` と、`losses` ← `hierarchical` の向きだけにする (`README.md`)。
逆向きの import は、循環しない限り、実行しても失敗しないため、import 文を直接調べる。
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

TRAIN_DIR: Path = Path(__file__).resolve().parent.parent
"""`train/` のディレクトリ。モジュールはここを起点に読み込む。"""

TRAINING_DIR: Path = TRAIN_DIR / "training"
"""`training/` のディレクトリ。"""

ALLOWED_DEPENDENCIES: dict[str, frozenset[str]] = {
    "": frozenset(),
    "losses": frozenset(),
    "sft": frozenset({"losses"}),
    "rlcd": frozenset({"sft"}),
    "hierarchical": frozenset({"losses"}),
}
"""サブパッケージごとの、import してよい別のサブパッケージ。空文字列は `training/` 直下のファイルである。"""

COMMAND_MODULES: tuple[str, ...] = (
    "training.sft.run_sft",
    "training.rlcd.run_rlcd",
    "training.hierarchical.run_hierarchical_sft",
)
"""学習のコマンドのモジュール。"""


def imported_subpackages(source: str, package: tuple[str, ...], own: str) -> set[str]:
    """ソースが import する、`training` の別のサブパッケージの名前を返す。

    絶対と相対の import、`from training import sft` の形、関数の中の import を数える。

    Args:
        source (str): 調べるソース。
        package (tuple[str, ...]): ソースを置くパッケージの名前の列 (例: `("training", "sft")`)。
        own (str): ソースが属するサブパッケージの名前。直下のファイルでは空文字列。

    Returns:
        set[str]: import 先のサブパッケージ名。自分のサブパッケージは含めない。
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = list(package[: len(package) - (node.level - 1)])
                tail = node.module.split(".") if node.module else []
                module = ".".join([*base, *tail])
            else:
                module = node.module or ""
            # `from training import sft` では、名前がサブパッケージになる。
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        for module in modules:
            parts = module.split(".")
            if parts[0] == "training" and len(parts) > 1 and parts[1] != own:
                found.add(parts[1])
    return found


def _source_files() -> list[Path]:
    """テストを除く、`training/` の下のソースを返す。直下のファイルも含める。"""
    return sorted(
        path for path in TRAINING_DIR.rglob("*.py") if not path.name.startswith("test_")
    )


def _package_and_subpackage(path: Path) -> tuple[tuple[str, ...], str]:
    """ソースを置くパッケージの名前の列と、属するサブパッケージの名前を返す。

    Args:
        path (Path): `training/` の下のソースのパス。

    Returns:
        tuple[tuple[str, ...], str]: (例: `("training", "sft")`)と `"sft"`。直下のファイルでは `("training",)` と空文字列。
    """
    parts = path.relative_to(TRAINING_DIR).parts
    return ("training", *parts[:-1]), (parts[0] if len(parts) > 1 else "")


@pytest.mark.parametrize(
    ("relative_path", "expected"),
    [
        ("__init__.py", (("training",), "")),
        ("losses/loss.py", (("training", "losses"), "losses")),
        ("sft/data/x.py", (("training", "sft", "data"), "sft")),
    ],
)
def test_package_and_subpackage_follow_the_path(
    relative_path: str, expected: tuple[tuple[str, ...], str]
) -> None:
    """パスから、置くパッケージと属するサブパッケージを求める。直下のファイルは、サブパッケージを持たない。"""
    assert _package_and_subpackage(TRAINING_DIR / relative_path) == expected


def test_source_files_include_files_directly_under_training_and_exclude_tests() -> None:
    """検査の対象は、`training/` 直下のファイルを含み、テストを含まない。"""
    names = {path.relative_to(TRAINING_DIR).as_posix() for path in _source_files()}
    assert "__init__.py" in names
    assert not any(name.rsplit("/", 1)[-1].startswith("test_") for name in names)


def test_every_subpackage_has_a_declared_dependency_rule() -> None:
    """`training/` の下のサブパッケージが、全て依存の決まりに載っている。"""
    subpackages = {
        path.name
        for path in TRAINING_DIR.iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    }
    assert subpackages == set(ALLOWED_DEPENDENCIES) - {""}


@pytest.mark.parametrize(
    "path", _source_files(), ids=lambda p: p.relative_to(TRAINING_DIR).as_posix()
)
def test_source_imports_only_allowed_subpackages(path: Path) -> None:
    """ソースは、決めた向きのサブパッケージだけを import する。"""
    package, own = _package_and_subpackage(path)
    found = imported_subpackages(path.read_text(encoding="utf-8"), package, own)
    unexpected = found - ALLOWED_DEPENDENCIES[own]
    assert not unexpected, (
        f"{own or 'training'} が、決めた向きに反して {sorted(unexpected)} を import しています。"
    )


@pytest.mark.parametrize(
    "statement",
    [
        "from training.rlcd import scoring",
        "from training.rlcd.scoring import compute_rps_loss",
        "import training.rlcd.scoring",
        "import training.rlcd.scoring as scoring",
        "from training import rlcd",
        "from training import rlcd as r",
        "from ..rlcd import scoring",
        "from .. import rlcd",
        "def f() -> None:\n    from training.rlcd import scoring",
    ],
)
def test_detects_import_of_another_subpackage_in_every_form(statement: str) -> None:
    """依存の検査は、import 文の絶対、相対、`from training import x`、関数の中のどの書き方でも、別のサブパッケージを見つける。"""
    assert imported_subpackages(statement, ("training", "losses"), "losses") == {"rlcd"}


@pytest.mark.parametrize(
    "statement",
    [
        "from training.losses import loss",
        "from .loss import JevMultiTaskLoss",
        "from . import loss",
        "from training import losses",
        "import torch",
        "from eval.harness import metrics",
    ],
)
def test_ignores_import_of_own_subpackage_and_other_packages(statement: str) -> None:
    """自分のサブパッケージと、`training` 以外のパッケージの import は、数えない。"""
    assert imported_subpackages(statement, ("training", "losses"), "losses") == set()


@pytest.mark.parametrize("module", COMMAND_MODULES)
def test_command_module_imports_in_fresh_interpreter(module: str) -> None:
    """学習のコマンドは、新しいインタプリタで最初に読み込んでも、失敗しない。"""
    completed = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-c", f"import {module}"],
        cwd=TRAIN_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
