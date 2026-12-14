"""コマンドのモジュールに共通する、ログの設定と引数の受け取りの確かめ方。

ログの設定は `main` の中で行い、読み込んだだけでは変えない。
"""

import argparse
import importlib
import logging
import sys
from collections.abc import Callable, Sequence

import pytest


def assert_import_leaves_root_logger_unconfigured(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """モジュールを読み込み直し、ログの設定を変えないことを確かめる。

    `logging.basicConfig` の呼び出しと、ルートのロガーの水準とハンドラーの変化を見る。
    先に読み込んだときの設定と区別するため、水準とハンドラーを目印の値に置き換えてから読み込み直す。
    新しいインタプリタでの読み込みは、ONNX を書き出すテストと同じプロセスで終了時に異常終了したため使わない。

    Args:
        module (str): 読み込み直すモジュールの名前。
        monkeypatch (pytest.MonkeyPatch): `logging.basicConfig` の差し替えに使う。
    """
    cli = importlib.import_module(module)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(logging, "basicConfig", calls_recorder(calls))
    root = logging.getLogger()
    marker_level = 7
    monkeypatch.setattr(root, "level", marker_level)
    monkeypatch.setattr(root, "handlers", [])

    importlib.reload(cli)

    assert calls == []
    assert root.level == marker_level
    assert root.handlers == []


def calls_recorder(calls: list[dict[str, object]]) -> Callable[..., None]:
    """キーワード引数を `calls` に足していく関数を返す。

    Args:
        calls (list[dict[str, object]]): 呼び出しごとのキーワード引数を足す先。

    Returns:
        Callable[..., None]: `logging.basicConfig` の代わりに置く関数。
    """

    def record(**kwargs: object) -> None:
        calls.append(kwargs)

    return record


def assert_main_configures_logging_and_reads_argv(
    module: str,
    expected_format: str,
    expected_date_format: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main` が、ログの出力を 1 回設定してから、引数を解析することを確かめる。

    `main(["--help"])` は渡した引数を、`main()` は `sys.argv[1:]` を読むことを、それぞれ確かめる。
    前者では `sys.argv` に解析できない引数を置き、渡した引数を無視すると失敗するようにする。

    Args:
        module (str): `main(argv)` を持つモジュールの名前。
        expected_format (str): `logging.basicConfig` に渡すべき形式。
        expected_date_format (str | None): 渡すべき時刻の書式。渡さないなら None。
        monkeypatch (pytest.MonkeyPatch): `logging.basicConfig` と `sys.argv` の差し替えに使う。
        capsys (pytest.CaptureFixture[str]): ヘルプの出力の確認に使う。
    """
    cli = importlib.import_module(module)
    for argv, sys_argv in (
        (["--help"], [module, "--unknown-option-for-test"]),
        (None, [module, "--help"]),
    ):
        calls: list[dict[str, object]] = []
        monkeypatch.setattr(logging, "basicConfig", calls_recorder(calls))
        monkeypatch.setattr(sys, "argv", sys_argv)

        with pytest.raises(SystemExit) as raised:
            if argv is None:
                cli.main()
            else:
                cli.main(argv)

        assert raised.value.code == 0, argv
        assert "usage:" in capsys.readouterr().out
        assert len(calls) == 1
        assert calls[0]["level"] == logging.INFO
        assert calls[0]["format"] == expected_format
        assert calls[0].get("datefmt") == expected_date_format


class _StopParsing(Exception):
    """引数の解析の時点で、コマンドの本体に進まずに止めるための例外。"""


def assert_main_reads_argv(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main` が、渡した引数の列をそのまま解析に渡し、省略すると None を渡すことを確かめる。

    `argparse.ArgumentParser.parse_args` を差し替え、受け取った引数を記録してから止める。
    コマンドの本体には進まない。None を受け取った `argparse` は `sys.argv[1:]` を読む。

    Args:
        module (str): `main(argv)` を持つモジュールの名前。
        monkeypatch (pytest.MonkeyPatch): `parse_args` の差し替えに使う。
    """
    cli = importlib.import_module(module)
    received: list[object] = []

    def record(
        self: argparse.ArgumentParser,
        args: Sequence[str] | None = None,
        namespace: object = None,
    ) -> argparse.Namespace:
        received.append(None if args is None else list(args))
        raise _StopParsing

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", record)

    with pytest.raises(_StopParsing):
        cli.main(["--marker-for-test"])
    with pytest.raises(_StopParsing):
        cli.main()

    assert received == [["--marker-for-test"], None]
