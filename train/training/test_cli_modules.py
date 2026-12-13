"""学習のコマンドのモジュールの、ログの設定と引数の受け取りのテスト。"""

from pathlib import Path

import pytest

import main as main_entry
from testing.cli import (
    assert_import_leaves_root_logger_unconfigured,
    assert_main_configures_logging_and_reads_argv,
)
from training.sft import run_sft

CLI_MODULES: tuple[str, ...] = (
    "training.sft.run_sft",
    "training.hierarchical.run_hierarchical_sft",
    "training.rlcd.run_rlcd",
)
"""確かめるコマンドのモジュール。"""

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
"""学習のコマンドが使うログの形式。"""

LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
"""学習のコマンドが使うログの時刻の書式。"""


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_module_import_leaves_root_logger_unconfigured(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """読み込んだだけでは、ルートのロガーの設定を変えない。"""
    assert_import_leaves_root_logger_unconfigured(module, monkeypatch)


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_main_configures_logging_and_reads_argv(
    module: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main` は、引数を解析する前に、ログの出力を設定する。"""
    assert_main_configures_logging_and_reads_argv(
        module, LOG_FORMAT, LOG_DATE_FORMAT, monkeypatch, capsys
    )


def test_main_entry_delegates_to_run_sft_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """`train/main.py` の `main` は、受け取った引数の列で `run_sft.main` を呼び、その終了コードを返す。"""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(run_sft, "main", lambda *args: calls.append(args) or 7)

    assert main_entry.main(["--epochs", "1"]) == 7
    assert main_entry.main() == 7

    assert calls == [(["--epochs", "1"],), (None,)]


def test_run_rlcd_exits_with_usage_error_without_sft_config(tmp_path: Path) -> None:
    """チェックポイントに SFT の設定が無い場合は、学習を始めずに終了コード 2 で止まる。"""
    from training.rlcd import run_rlcd

    with pytest.raises(SystemExit, match="SFT 設定が見つかりません") as raised:
        run_rlcd.main(["--checkpoint-dir", str(tmp_path)])

    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("module", "option"),
    [
        ("training.sft.run_sft", "--config"),
        ("training.hierarchical.run_hierarchical_sft", "--config"),
        ("training.hierarchical.run_hierarchical_sft", "--mapping-path"),
    ],
)
def test_training_commands_exit_with_usage_error_for_missing_files(
    tmp_path: Path, module: str, option: str
) -> None:
    """指定した設定やマッピングのファイルが無い場合は、学習を始めずに終了コード 2 で止まる。"""
    import importlib

    cli = importlib.import_module(module)

    with pytest.raises(SystemExit, match="見つかりません") as raised:
        cli.main([option, str(tmp_path / "missing.json")])

    assert raised.value.code == 2
