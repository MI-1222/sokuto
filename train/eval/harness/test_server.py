"""`eval.harness.server` のテスト。

`sokuto` の代わりに、シェルスクリプトを起動する。
"""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from eval.harness import server
from eval.harness.server import (
    ReferenceTimeSettings,
    resolve_reference_time_settings,
    server_command,
)

REFERENCE_TIME = "2026-01-01T00:00:00Z"
OTHER_REFERENCE_TIME = "2025-06-30T09:00:00+09:00"
TIME_ENV = "SOKUTO_REFERENCE_TIME"
NO_ATTACH_ENV = "SOKUTO_NO_ATTACH_REFERENCE_TIME"


def test_server_command() -> None:
    """サーバーの起動コマンドが、ログと同じ設定になることを確かめる。"""
    assert server_command(Path("bin/sokuto"), Path("models/x"), 18081) == [
        str(Path("bin/sokuto")),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "18081",
        "--model-dir",
        str(Path("models/x")),
        "--provider",
        "cpu",
    ]


def test_managed_server_refuses_port_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同じポートで応答するサーバーがある場合、起動せずに RuntimeError を送出することを確かめる。"""

    def fail_popen(*args: object, **kwargs: object) -> None:
        raise AssertionError("サーバーを起動してはならない。")

    monkeypatch.setattr(server, "_responds", lambda base_url: True)
    monkeypatch.setattr(server.subprocess, "Popen", fail_popen)
    with (
        pytest.raises(RuntimeError, match="既に"),
        server.managed_server(
            Path("sokuto"), Path("model"), 18099, tmp_path / "server.log"
        ),
    ):
        pass


def test_managed_server_reports_early_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """サーバーが準備完了の前に終了した場合、RuntimeError を送出することを確かめる。

    `sokuto` の代わりに Python を起動する。`serve` という名前のスクリプトは無いため、すぐに終了する。
    """
    import sys

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: False)
    monkeypatch.chdir(tmp_path)
    with (
        pytest.raises(RuntimeError, match="起動前に終了"),
        server.managed_server(
            Path(sys.executable), Path("model"), 18099, tmp_path / "server.log"
        ),
    ):
        pass


def test_managed_server_yields_url_and_stops_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """準備完了の後に URL を渡し、終了時にサーバーのプロセスを止めることを確かめる。"""
    fake_bin = tmp_path / "fake-sokuto"
    fake_bin.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    processes: list[subprocess.Popen[Any]] = []
    original_popen = server.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(server.subprocess, "Popen", recording_popen)
    with server.managed_server(
        fake_bin, Path("model"), 18099, tmp_path / "server.log"
    ) as base_url:
        assert base_url == "http://127.0.0.1:18099"
        (process,) = processes
        assert process.poll() is None
    assert process.poll() is not None


def write_fake_server(path: Path, body: str) -> Path:
    """`sokuto` の代わりに起動する、シェルスクリプトを書く。"""
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_managed_server_waits_until_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/ready` が 200 を返すまで、確認を繰り返して待つことを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    answers = iter([False, False, True])
    checks: list[str] = []

    def fake_is_ready(base_url: str) -> bool:
        checks.append(base_url)
        return next(answers)

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", fake_is_ready)
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)
    with server.managed_server(
        fake_bin, Path("model"), 18099, tmp_path / "server.log"
    ) as base_url:
        assert base_url == "http://127.0.0.1:18099"
    assert checks == ["http://127.0.0.1:18099"] * 3


def test_managed_server_times_out_and_stops_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """起動の待機が上限を超えた場合、RuntimeError を送出し、サーバーのプロセスを止めることを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    processes: list[subprocess.Popen[Any]] = []
    original_popen = server.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: False)
    monkeypatch.setattr(server.subprocess, "Popen", recording_popen)
    with (
        pytest.raises(RuntimeError, match="応答しませんでした"),
        server.managed_server(
            fake_bin,
            Path("model"),
            18099,
            tmp_path / "server.log",
            startup_timeout_sec=0.0,
        ),
    ):
        pass
    (process,) = processes
    assert process.poll() is not None


def test_managed_server_kills_process_ignoring_terminate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """終了の要求 (SIGTERM) に応じないサーバーを、待機の上限の後に強制終了することを確かめる。"""
    fake_bin = write_fake_server(
        tmp_path / "fake-sokuto", "trap '' TERM\nwhile :; do sleep 0.1; done"
    )
    processes: list[subprocess.Popen[Any]] = []
    original_popen = server.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(server.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(server, "SERVER_SHUTDOWN_TIMEOUT_SEC", 0.5)
    with server.managed_server(fake_bin, Path("model"), 18099, tmp_path / "server.log"):
        # trap を設定し終えるまで待つ (設定前の SIGTERM では終了してしまうため)。
        time.sleep(0.3)
    (process,) = processes
    assert process.returncode == -signal.SIGKILL


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(200, True), (503, False)],
    ids=["ok", "not_ready"],
)
def test_get_ok_checks_status_code(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: bool
) -> None:
    """`_responds` は `/health`、`_is_ready` は `/ready` を GET し、200 だけを真とすることを確かめる。"""
    import httpx

    requested: list[str] = []

    def fake_get(url: str, timeout: float) -> httpx.Response:
        requested.append(url)
        return httpx.Response(status_code)

    monkeypatch.setattr(httpx, "get", fake_get)
    assert server._responds("http://127.0.0.1:1") is expected
    assert server._is_ready("http://127.0.0.1:1") is expected
    assert requested == ["http://127.0.0.1:1/health", "http://127.0.0.1:1/ready"]


def test_get_ok_treats_connection_error_as_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """接続できない場合に、例外を送出せず偽を返すことを確かめる。"""
    import httpx

    def fake_get(url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("接続に失敗", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    assert server._responds("http://127.0.0.1:1") is False
    assert server._is_ready("http://127.0.0.1:1") is False


def test_managed_server_appends_server_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """続きからの実行でサーバーを起動し直しても、前回のサーバーの出力を残すことを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "echo started; sleep 30")
    log_path = tmp_path / "server.log"
    log_path.write_text("前回の出力\n", encoding="utf-8")
    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: True)
    with server.managed_server(fake_bin, Path("model"), 18099, log_path):
        time.sleep(0.3)
    text = log_path.read_text(encoding="utf-8")
    assert text.startswith("前回の出力\n")
    assert "サーバーを起動" in text
    assert text.rstrip().endswith("started")


@pytest.mark.parametrize(
    ("reference_time", "no_attach", "environ", "expected"),
    [
        (None, False, {}, (None, True)),
        (REFERENCE_TIME, False, {}, (REFERENCE_TIME, True)),
        (None, True, {}, (None, False)),
        (REFERENCE_TIME, True, {}, (REFERENCE_TIME, False)),
        (f"  {REFERENCE_TIME} ", False, {}, (REFERENCE_TIME, True)),
        (None, False, {TIME_ENV: REFERENCE_TIME}, (REFERENCE_TIME, True)),
        (None, False, {TIME_ENV: f" {REFERENCE_TIME}\n"}, (REFERENCE_TIME, True)),
        (
            REFERENCE_TIME,
            False,
            {TIME_ENV: OTHER_REFERENCE_TIME},
            (REFERENCE_TIME, True),
        ),
        (None, False, {TIME_ENV: ""}, (None, True)),
        (None, False, {TIME_ENV: "   "}, (None, True)),
        (None, True, {NO_ATTACH_ENV: "0"}, (None, False)),
    ],
    ids=[
        "default",
        "arg_time",
        "arg_no_attach",
        "arg_both",
        "arg_time_trimmed",
        "env_time",
        "env_time_trimmed",
        "arg_time_over_env",
        "env_time_empty",
        "env_time_blank",
        "flag_over_env_false",
    ],
)
def test_resolve_reference_time_settings(
    reference_time: str | None,
    no_attach: bool,
    environ: dict[str, str],
    expected: tuple[str | None, bool],
) -> None:
    """引数を環境変数より優先し、空白のみの環境変数を未指定と扱うことを確かめる。"""
    assert resolve_reference_time_settings(
        reference_time, no_attach, environ
    ) == ReferenceTimeSettings(*expected)


@pytest.mark.parametrize(
    ("value", "attach"),
    [
        ("1", False),
        ("true", False),
        ("TRUE", False),
        ("Yes", False),
        ("on", False),
        ("0", True),
        ("false", True),
        ("no", True),
        ("OFF", True),
        ("", True),
        ("maybe", True),
        (" 1", True),
        ("y", True),
    ],
)
def test_resolve_reference_time_settings_no_attach_env(
    value: str, attach: bool
) -> None:
    """付加を止める環境変数を、サーバーと同じ規則で解釈することを確かめる。"""
    settings = resolve_reference_time_settings(None, False, {NO_ATTACH_ENV: value})
    assert settings.attach_reference_time is attach


@pytest.mark.parametrize("value", ["", "  "], ids=["empty", "blank"])
def test_resolve_reference_time_settings_rejects_blank_argument(value: str) -> None:
    """空の引数は、未指定や環境変数の値に置き換えず、ValueError にすることを確かめる。"""
    with pytest.raises(ValueError, match="--reference-time"):
        resolve_reference_time_settings(value, False, {TIME_ENV: REFERENCE_TIME})


@pytest.mark.parametrize(
    ("settings", "extra"),
    [
        (None, []),
        (ReferenceTimeSettings(), []),
        (
            ReferenceTimeSettings(reference_time=REFERENCE_TIME),
            ["--reference-time", REFERENCE_TIME],
        ),
        (
            ReferenceTimeSettings(attach_reference_time=False),
            ["--no-attach-reference-time"],
        ),
        (
            ReferenceTimeSettings(REFERENCE_TIME, False),
            ["--reference-time", REFERENCE_TIME, "--no-attach-reference-time"],
        ),
    ],
    ids=["none", "default", "time", "no_attach", "both"],
)
def test_server_command_reference_time_settings(
    settings: ReferenceTimeSettings | None, extra: list[str]
) -> None:
    """指定した設定だけを、起動コマンドの末尾に足すことを確かめる。"""
    base = server_command(Path("bin/sokuto"), Path("models/x"), 18081)
    assert server_command(Path("bin/sokuto"), Path("models/x"), 18081, settings) == [
        *base,
        *extra,
    ]


def test_managed_server_passes_settings_to_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """設定の引数を付けて、サーバーのプロセスを起動することを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    commands: list[list[str]] = []
    original_popen = server.subprocess.Popen

    def recording_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        commands.append(command)
        return original_popen(command, **kwargs)

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(server.subprocess, "Popen", recording_popen)
    settings = ReferenceTimeSettings(REFERENCE_TIME, False)
    with server.managed_server(
        fake_bin,
        Path("model"),
        18099,
        tmp_path / "server.log",
        settings=settings,
    ):
        pass
    (command,) = commands
    assert command[-3:] == [
        "--reference-time",
        REFERENCE_TIME,
        "--no-attach-reference-time",
    ]


@pytest.mark.parametrize(
    ("settings", "allow_contract_v1", "extra"),
    [
        (None, True, ["--allow-contract-v1"]),
        (
            ReferenceTimeSettings(REFERENCE_TIME, False),
            True,
            [
                "--reference-time",
                REFERENCE_TIME,
                "--no-attach-reference-time",
                "--allow-contract-v1",
            ],
        ),
        (
            ReferenceTimeSettings(REFERENCE_TIME),
            False,
            ["--reference-time", REFERENCE_TIME],
        ),
    ],
    ids=["flag_only", "with_reference_time", "without_flag"],
)
def test_server_command_allow_contract_v1(
    settings: ReferenceTimeSettings | None,
    allow_contract_v1: bool,
    extra: list[str],
) -> None:
    """互換フラグを指定した場合だけ、起動コマンドの末尾に足すことを確かめる。"""
    base = server_command(Path("bin/sokuto"), Path("models/x"), 18081)
    assert server_command(
        Path("bin/sokuto"),
        Path("models/x"),
        18081,
        settings,
        allow_contract_v1=allow_contract_v1,
    ) == [*base, *extra]


def test_managed_server_passes_allow_contract_v1_to_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """互換フラグを付けて、サーバーのプロセスを起動することを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    commands: list[list[str]] = []
    original_popen = server.subprocess.Popen

    def recording_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        commands.append(command)
        return original_popen(command, **kwargs)

    monkeypatch.setattr(server, "_responds", lambda base_url: False)
    monkeypatch.setattr(server, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(server.subprocess, "Popen", recording_popen)
    with server.managed_server(
        fake_bin,
        Path("model"),
        18099,
        tmp_path / "server.log",
        allow_contract_v1=True,
    ):
        pass
    (command,) = commands
    assert command[-1] == "--allow-contract-v1"


@pytest.mark.parametrize(
    ("flag", "environ", "expected"),
    [
        (False, {}, False),
        (True, {}, True),
        (False, {"SOKUTO_ALLOW_CONTRACT_V1": "1"}, True),
        (False, {"SOKUTO_ALLOW_CONTRACT_V1": "TRUE"}, True),
        (False, {"SOKUTO_ALLOW_CONTRACT_V1": "0"}, False),
        (False, {"SOKUTO_ALLOW_CONTRACT_V1": " 1"}, False),
        (True, {"SOKUTO_ALLOW_CONTRACT_V1": "0"}, True),
    ],
    ids=[
        "default",
        "flag",
        "env_1",
        "env_upper",
        "env_0",
        "env_padded",
        "flag_over_env",
    ],
)
def test_resolve_allow_contract_v1(
    flag: bool, environ: dict[str, str], expected: bool
) -> None:
    """引数か、サーバーと同じ規則で真と解釈する環境変数で、読み込みを許すことを確かめる。"""
    assert server.resolve_allow_contract_v1(flag, environ) is expected
