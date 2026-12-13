"""負荷の測定 (`eval.external.external_load`) のユニットテスト。

純粋な関数は、仕様から決めた期待値で確かめる。サーバーの起動を含む測定は、
このテストの中で起動する小さな HTTP サーバーで確かめ、外部のサーバーやモデルは使わない。
"""

import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from common.exit_codes import UsageError
from eval.external.external_load import (
    FootprintSnapshot,
    LoadPlan,
    PhaseMeasurement,
    ProcessSampler,
    aggregate_load_results,
    assign_targets,
    build_replica_targets,
    combine_phases,
    expand_port_placeholder,
    flatten_numeric,
    parse_footprint_output,
    peak_in_window,
    read_footprint,
    run_load,
    send_concurrently,
    summarize_phase,
)

FOOTPRINT_OUTPUT = """\
======================================================================
sokuto [1234]: 64-bit    Footprint: 1288490188 B (16384 bytes per page)
======================================================================

  Dirty      Clean  Reclaimable    Regions    Category
    ---        ---          ---        ---    ---
1048576 B        0 B          0 B          5    Malloc Small

    Auxiliary data:
    phys_footprint: 1288490188 B
    phys_footprint_peak: 1610612736 B
"""
"""`footprint -f bytes -p <PID>` の出力の例 (主な行を模したもの)。"""


# --- parse_footprint_output -------------------------------------------------


def test_parse_footprint_output_reads_current_and_peak() -> None:
    """`phys_footprint` と `phys_footprint_peak` の行を、取り違えずに読むことを確かめる。

    見出しの `Footprint:` の行は読まない。
    """
    assert parse_footprint_output(FOOTPRINT_OUTPUT) == FootprintSnapshot(
        current_bytes=1288490188, peak_bytes=1610612736
    )


def test_parse_footprint_output_peak_line_first() -> None:
    """ピークの行が先に現れても、現在値をピークと取り違えないことを確かめる。"""
    text = "phys_footprint_peak: 20 B\nphys_footprint: 10 B\n"
    assert parse_footprint_output(text) == FootprintSnapshot(10, 20)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", FootprintSnapshot(None, None)),
        ("phys_footprint: 10 B\n", FootprintSnapshot(10, None)),
        ("phys_footprint_peak: 20 B\n", FootprintSnapshot(None, 20)),
        ("phys_footprint: 0 B\nphys_footprint_peak: 0 B\n", FootprintSnapshot(0, 0)),
        ("  phys_footprint:   7\n", FootprintSnapshot(7, None)),
        (
            "x: Footprint: 10 B\nPhys_footprint: 10 B\nphys_footprint_max: 9 B\n",
            FootprintSnapshot(None, None),
        ),
    ],
    ids=["empty", "current-only", "peak-only", "zero", "no-unit", "other-lines-only"],
)
def test_parse_footprint_output_lines(text: str, expected: FootprintSnapshot) -> None:
    """行が無い項目を None にし、単位 `B` の省略と 0 を受け付けることを確かめる。項目名は厳密に照合する。"""
    assert parse_footprint_output(text) == expected


def test_parse_footprint_output_uses_first_line() -> None:
    """同じ項目の行が複数あれば、最初の行を使うことを確かめる。"""
    text = "phys_footprint: 1 B\nphys_footprint: 2 B\n"
    assert parse_footprint_output(text).current_bytes == 1


@pytest.mark.parametrize(
    "text",
    [
        "phys_footprint: 5.5 MB\n",
        "phys_footprint: lots\n",
        "phys_footprint: -3 B\n",
        "phys_footprint_peak: 1.2G\n",
        "phys_footprint: \n",
    ],
    ids=["formatted-unit", "not-a-number", "negative", "peak-formatted", "empty-value"],
)
def test_parse_footprint_output_rejects_unreadable_value(text: str) -> None:
    """行はあるが、値がバイト単位の整数でない場合に `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        parse_footprint_output(text)


# --- peak_in_window ---------------------------------------------------------


SAMPLES = [(1.0, 100), (2.0, 300), (3.0, 200), (4.0, 500)]
"""時刻の順の RSS の記録。"""


@pytest.mark.parametrize(
    ("samples", "start", "end", "expected"),
    [
        (SAMPLES, 0.0, 10.0, 500),
        (SAMPLES, 1.5, 3.5, 300),
        (SAMPLES, 2.0, 3.0, 300),
        (SAMPLES, 3.0, 3.0, 200),
        (SAMPLES, 4.5, 9.0, None),
        ([], 0.0, 1.0, None),
        (list(reversed(SAMPLES)), 0.0, 3.0, 300),
    ],
    ids=[
        "all",
        "middle",
        "inclusive-ends",
        "single-instant",
        "no-samples-in-window",
        "empty",
        "unordered",
    ],
)
def test_peak_in_window(
    samples: list[tuple[float, int]], start: float, end: float, expected: int | None
) -> None:
    """区間の両端を含め、区間の最大値を返し、記録が無ければ None を返すことを確かめる。"""
    assert peak_in_window(samples, start, end) == expected


def test_peak_in_window_rejects_reversed_window() -> None:
    """始まりが終わりより後なら `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        peak_in_window(SAMPLES, 3.0, 2.0)


# --- summarize_phase --------------------------------------------------------


def test_summarize_phase_computes_rates() -> None:
    """スループットは成功の件数だけを数え、CPU 時間は成功の件数で割ることを確かめる。"""
    summary = summarize_phase(
        name="main_c4",
        concurrency=4,
        requests=10,
        latencies_ms=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        failures=2,
        wall_s=2.0,
        cpu_s=1.6,
    )
    assert summary["name"] == "main_c4"
    assert summary["concurrency"] == 4
    assert summary["requests"] == 10
    assert summary["successes"] == 8
    assert summary["failures"] == 2
    assert summary["wall_s"] == pytest.approx(2.0)
    assert summary["throughput_rps"] == pytest.approx(4.0)
    assert summary["cpu_s"] == pytest.approx(1.6)
    assert summary["cpu_ms_per_request"] == pytest.approx(200.0)
    latency = summary["latency"]
    assert latency["count"] == 8
    assert latency["p50_ms"] == pytest.approx(45.0)
    assert latency["max_ms"] == pytest.approx(80.0)


def test_summarize_phase_all_failed() -> None:
    """成功が 0 件なら、遅延と 1 件あたりの CPU 時間を None にし、スループットを 0 にすることを確かめる。"""
    summary = summarize_phase(
        name="long_c1",
        concurrency=1,
        requests=3,
        latencies_ms=[],
        failures=3,
        wall_s=0.5,
        cpu_s=0.0,
    )
    assert summary["successes"] == 0
    assert summary["throughput_rps"] == 0.0
    assert summary["latency"] is None
    assert summary["cpu_ms_per_request"] is None


def test_summarize_phase_zero_cpu_time() -> None:
    """CPU 時間が 0 でも、1 件あたりの CPU 時間を 0 として返すことを確かめる (境界値)。"""
    summary = summarize_phase(
        name="warmup",
        concurrency=1,
        requests=1,
        latencies_ms=[5.0],
        failures=0,
        wall_s=0.25,
        cpu_s=0.0,
    )
    assert summary["cpu_ms_per_request"] == 0.0
    assert summary["throughput_rps"] == pytest.approx(4.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"concurrency": 0},
        {"failures": -1, "requests": 1},
        {"requests": 5},
        {"wall_s": 0.0},
        {"wall_s": -1.0},
        {"wall_s": math.inf},
        {"wall_s": math.nan},
        {"cpu_s": -0.1},
        {"cpu_s": math.nan},
    ],
    ids=[
        "zero-concurrency",
        "negative-failures",
        "requests-mismatch",
        "zero-wall",
        "negative-wall",
        "infinite-wall",
        "nan-wall",
        "negative-cpu",
        "nan-cpu",
    ],
)
def test_summarize_phase_rejects_invalid(overrides: dict[str, Any]) -> None:
    """不正な引数を `ValueError` にすることを確かめる。"""
    arguments: dict[str, Any] = {
        "name": "main_c1",
        "concurrency": 1,
        "requests": 2,
        "latencies_ms": [10.0, 20.0],
        "failures": 0,
        "wall_s": 1.0,
        "cpu_s": 0.1,
    }
    arguments.update(overrides)
    with pytest.raises(ValueError):
        summarize_phase(**arguments)


# --- combine_phases ---------------------------------------------------------


def test_combine_phases_joins_parts() -> None:
    """件数・遅延・失敗・所要時間・CPU 時間をつないで要約することを確かめる。"""
    parts = [
        PhaseMeasurement(
            requests=3, latencies_ms=[10.0, 20.0], failures=1, wall_s=1.0, cpu_s=0.2
        ),
        PhaseMeasurement(
            requests=2, latencies_ms=[30.0, 40.0], failures=0, wall_s=3.0, cpu_s=0.6
        ),
    ]
    summary = combine_phases("main_c4", 4, parts)
    assert summary["name"] == "main_c4"
    assert summary["concurrency"] == 4
    assert (summary["requests"], summary["successes"], summary["failures"]) == (5, 4, 1)
    assert summary["wall_s"] == pytest.approx(4.0)
    assert summary["throughput_rps"] == pytest.approx(1.0)
    assert summary["cpu_s"] == pytest.approx(0.8)
    assert summary["cpu_ms_per_request"] == pytest.approx(200.0)
    assert summary["latency"]["p50_ms"] == pytest.approx(25.0)
    assert summary["latency"]["count"] == 4


def test_combine_phases_single_part_equals_summary() -> None:
    """部分が 1 つなら、その部分を `summarize_phase` で要約した値と同じになることを確かめる。"""
    part = PhaseMeasurement(
        requests=2, latencies_ms=[5.0, 7.0], failures=0, wall_s=0.5, cpu_s=0.1
    )
    assert combine_phases("x", 1, [part]) == summarize_phase(
        name="x",
        concurrency=1,
        requests=2,
        latencies_ms=[5.0, 7.0],
        failures=0,
        wall_s=0.5,
        cpu_s=0.1,
    )


def test_combine_phases_rejects_empty_and_invalid() -> None:
    """部分が空、または部分の件数が成功と失敗の和と違う場合に `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        combine_phases("x", 1, [])
    bad = PhaseMeasurement(
        requests=5, latencies_ms=[1.0], failures=0, wall_s=1.0, cpu_s=0.0
    )
    with pytest.raises(ValueError):
        combine_phases("x", 1, [bad])


# --- expand_port_placeholder / build_replica_targets / assign_targets -------


@pytest.mark.parametrize(
    ("values", "port", "expected"),
    [
        (["serve", "--port", "{port}"], 18091, ["serve", "--port", "18091"]),
        (["LAYA_PORT={port}", "x"], 1, ["LAYA_PORT=1", "x"]),
        (["a{port}b{port}"], 65535, ["a65535b65535"]),
        (["{other}", "{0}", "{"], 80, ["{other}", "{0}", "{"]),
        ([], 80, []),
    ],
    ids=[
        "argument",
        "env-assignment-min-port",
        "twice-max-port",
        "other-braces-kept",
        "empty",
    ],
)
def test_expand_port_placeholder(
    values: list[str], port: int, expected: list[str]
) -> None:
    """`{port}` だけを置き換え、ほかの波括弧を残すことを確かめる。"""
    assert expand_port_placeholder(values, port) == expected


@pytest.mark.parametrize("port", [0, -1, 65536])
def test_expand_port_placeholder_rejects_out_of_range(port: int) -> None:
    """ポート番号が 1〜65535 の外なら `ValueError` にすることを確かめる。"""
    with pytest.raises(UsageError):
        expand_port_placeholder(["{port}"], port)


def test_build_replica_targets_without_ports() -> None:
    """ポートが無ければ、起動のコマンドとベース URL をそのまま 1 組で返すことを確かめる。"""
    assert build_replica_targets(["serve", "--port", "9"], "http://h:9", []) == [
        (["serve", "--port", "9"], "http://h:9")
    ]


def test_build_replica_targets_with_ports() -> None:
    """ポートごとに `{port}` を置き換えた組を、ポートの順に返すことを確かめる。"""
    targets = build_replica_targets(
        ["env", "LAYA_PORT={port}", "laya-serve"],
        "http://127.0.0.1:{port}",
        [18092, 18091],
    )
    assert targets == [
        (["env", "LAYA_PORT=18092", "laya-serve"], "http://127.0.0.1:18092"),
        (["env", "LAYA_PORT=18091", "laya-serve"], "http://127.0.0.1:18091"),
    ]


@pytest.mark.parametrize(
    ("command", "base_url", "ports"),
    [
        ([], "http://h:{port}", [1]),
        (["serve", "{port}"], "http://h:9", []),
        (["serve"], "http://h:{port}", []),
        (["serve"], "http://h:{port}", [1]),
        (["serve", "{port}"], "http://h:9", [1]),
        (["serve", "{port}"], "http://h:{port}", [1, 1]),
        (["serve", "{port}"], "http://h:{port}", [70000]),
    ],
    ids=[
        "empty-command",
        "placeholder-in-command-without-ports",
        "placeholder-in-url-without-ports",
        "ports-without-command-placeholder",
        "ports-without-url-placeholder",
        "duplicate-ports",
        "out-of-range-port",
    ],
)
def test_build_replica_targets_rejects_invalid(
    command: list[str], base_url: str, ports: list[int]
) -> None:
    """プレースホルダーとポートの指定が食い違う場合に `ValueError` にすることを確かめる。"""
    with pytest.raises(UsageError):
        build_replica_targets(command, base_url, ports)


@pytest.mark.parametrize(
    ("connections", "targets", "expected"),
    [
        (1, 1, [0]),
        (1, 2, [0]),
        (4, 2, [0, 1, 0, 1]),
        (3, 4, [0, 1, 2]),
        (8, 3, [0, 1, 2, 0, 1, 2, 0, 1]),
    ],
    ids=["single", "fewer-connections", "even", "fewer-than-targets", "uneven"],
)
def test_assign_targets(connections: int, targets: int, expected: list[int]) -> None:
    """接続 `i` を `i % targets` に割り当てることを確かめる。"""
    assert assign_targets(connections, targets) == expected


@pytest.mark.parametrize(("connections", "targets"), [(0, 1), (1, 0), (-1, 2)])
def test_assign_targets_rejects_non_positive(connections: int, targets: int) -> None:
    """接続かサーバーの数が 1 未満なら `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        assign_targets(connections, targets)


# --- flatten_numeric --------------------------------------------------------


def test_flatten_numeric_keeps_finite_numbers_only() -> None:
    """有限の数だけを、`.` でつないだパスで残すことを確かめる。真偽値、None、文字列、リスト、非有限の数は除く。"""
    value = {
        "label": "x",
        "startup_s": 1.5,
        "threads_idle": 19,
        "ready": True,
        "missing": None,
        "list": [1, 2],
        "memory": {"rss_idle_mib": 768.0, "footprint_idle_mib": None, "nan": math.nan},
        "phases": {"main_c1": {"latency": {"p50_ms": 97.0}, "inf": math.inf}},
    }
    assert flatten_numeric(value) == {
        "startup_s": 1.5,
        "threads_idle": 19.0,
        "memory.rss_idle_mib": 768.0,
        "phases.main_c1.latency.p50_ms": 97.0,
    }


def test_flatten_numeric_prefix_and_empty() -> None:
    """接頭辞を付けられること、空の辞書は空を返すことを確かめる。"""
    assert flatten_numeric({"a": {"b": 1}}, prefix="run") == {"run.a.b": 1.0}
    assert flatten_numeric({}) == {}


# --- aggregate_load_results -------------------------------------------------


def test_aggregate_load_results_groups_by_label() -> None:
    """`label` ごとに、中央値・最小・最大・件数・値の並びをまとめることを確かめる。"""
    results = [
        {"label": "b", "startup_s": 2.0, "memory": {"rss_idle_mib": 100.0}},
        {"label": "a", "startup_s": 1.0},
        {"label": "b", "startup_s": 4.0, "memory": {"rss_idle_mib": None}},
        {"label": "b", "startup_s": 3.0, "memory": {"rss_idle_mib": 300.0}},
    ]
    aggregated = aggregate_load_results(results)
    assert list(aggregated) == ["b", "a"]
    assert aggregated["b"]["runs"] == 3
    startup = aggregated["b"]["metrics"]["startup_s"]
    assert startup == {
        "median": 3.0,
        "min": 2.0,
        "max": 4.0,
        "count": 3,
        "values": [2.0, 4.0, 3.0],
    }
    rss = aggregated["b"]["metrics"]["memory.rss_idle_mib"]
    assert rss == {
        "median": 200.0,
        "min": 100.0,
        "max": 300.0,
        "count": 2,
        "values": [100.0, 300.0],
    }
    assert aggregated["a"]["runs"] == 1
    assert aggregated["a"]["metrics"] == {
        "startup_s": {
            "median": 1.0,
            "min": 1.0,
            "max": 1.0,
            "count": 1,
            "values": [1.0],
        }
    }


@pytest.mark.parametrize(
    "results",
    [[], [{"startup_s": 1.0}], [{"label": 3}]],
    ids=["empty", "no-label", "non-string-label"],
)
def test_aggregate_load_results_rejects_invalid(results: list[dict[str, Any]]) -> None:
    """結果が空、または `label` が無いか文字列でない場合に `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        aggregate_load_results(results)


# --- send_concurrently ------------------------------------------------------


def test_send_concurrently_sends_each_payload_once() -> None:
    """接続が複数でも、各本文を 1 回ずつ送り、成功と失敗を数えることを確かめる。"""
    sent: list[int] = []
    lock = threading.Lock()

    def make_fn() -> Any:
        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            with lock:
                sent.append(payload["i"])
            if payload["i"] == 3:
                raise RuntimeError("接続の失敗")
            return (200 if payload["i"] % 5 else 500), {"ok": True}

        return query

    payloads = [{"i": i} for i in range(20)]
    latencies, failures, wall_s = send_concurrently(
        [make_fn() for _ in range(4)],
        payloads,
        lambda status, _body, _payload: status == 200,
    )
    assert sorted(sent) == list(range(20))
    # 0、5、10、15 は 500、3 は例外。
    assert failures == 5
    assert len(latencies) == 15
    assert wall_s >= 0.0


def test_send_concurrently_empty_payloads_and_invalid() -> None:
    """本文が空なら何も送らないこと、問い合わせの関数が空なら `ValueError` にすることを確かめる。"""
    latencies, failures, _ = send_concurrently(
        [lambda payload: (200, None)], [], lambda *_: True
    )
    assert (latencies, failures) == ([], 0)
    with pytest.raises(ValueError):
        send_concurrently([], [{"i": 0}], lambda *_: True)


# --- read_footprint ---------------------------------------------------------


def _fake_footprint(outputs: dict[int, str]) -> Any:
    """プロセスの ID ごとに決まった出力を返す、`subprocess.run` の代わりを作る。"""

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        pid = int(command[-1])
        return subprocess.CompletedProcess(command, 0, stdout=outputs[pid], stderr="")

    return run


def test_read_footprint_sums_processes() -> None:
    """複数のプロセスの現在値とピークを、それぞれ足すことを確かめる。"""
    run = _fake_footprint(
        {
            1: "phys_footprint: 100 B\nphys_footprint_peak: 300 B\n",
            2: "phys_footprint: 200 B\nphys_footprint_peak: 400 B\n",
        }
    )
    snapshot = read_footprint([1, 2], run=run, system="Darwin")
    assert snapshot == FootprintSnapshot(300, 700)


def test_read_footprint_none_when_any_unreadable() -> None:
    """どれかのプロセスで読めない項目は、和を None にすることを確かめる。

    2 つ目のプロセスはピークの行を持たず、3 つ目は値を読めない (例外を出さずに None として扱う)。
    """
    run = _fake_footprint(
        {
            1: "phys_footprint: 100 B\nphys_footprint_peak: 300 B\n",
            2: "phys_footprint: 200 B\n",
        }
    )
    assert read_footprint([1, 2], run=run, system="Darwin") == FootprintSnapshot(
        300, None
    )
    unreadable = _fake_footprint(
        {1: "phys_footprint: 100 B\n", 3: "phys_footprint: 1.2 GB\n"}
    )
    assert read_footprint([1, 3], run=unreadable, system="Darwin") == FootprintSnapshot(
        None, None
    )


def test_read_footprint_runs_footprint_in_bytes() -> None:
    """`footprint -f bytes -p <PID>` を、プロセスごとに呼ぶことを確かめる。"""
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout="phys_footprint: 1 B\n", stderr=""
        )

    read_footprint([11, 12], run=run, system="Darwin")
    assert commands == [
        ["footprint", "-f", "bytes", "-p", "11"],
        ["footprint", "-f", "bytes", "-p", "12"],
    ]


def test_read_footprint_other_os_and_no_pids() -> None:
    """macOS 以外とプロセスが無い場合は、コマンドを呼ばずに None を返すことを確かめる。"""

    def run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("呼ばれないはずです。")

    assert read_footprint([1], run=run, system="Linux") == FootprintSnapshot(None, None)
    assert read_footprint([], run=run, system="Darwin") == FootprintSnapshot(None, None)


# --- LoadPlan ---------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"main_groups": []},
        {"main_groups": [("e2", [])]},
        {"main_groups": [("", [{"i": 0}])]},
        {"main_groups": [("e2", [{"i": 0}]), ("e2", [{"i": 1}])]},
        {"warmup": -1},
        {"concurrency": ()},
        {"concurrency": (1, 0)},
        {"idle_wait_sec": -0.1},
        {"after_wait_sec": -0.1},
    ],
    ids=[
        "no-groups",
        "empty-group",
        "empty-group-name",
        "duplicate-group-names",
        "negative-warmup",
        "no-concurrency",
        "zero-concurrency",
        "negative-idle",
        "negative-after",
    ],
)
def test_load_plan_rejects_invalid(overrides: dict[str, Any]) -> None:
    """不正な段階の指定を `ValueError` にすることを確かめる。"""
    arguments: dict[str, Any] = {
        "main_groups": [("e2", [{"i": 0}])],
        "long_payloads": [],
    }
    arguments.update(overrides)
    with pytest.raises(UsageError):
        LoadPlan(**arguments).validate()


def test_load_plan_warmup_payloads_span_groups() -> None:
    """ウォームアップの本文は、問題セットをこの順につないだ先頭から取ることを確かめる。"""
    plan = LoadPlan(
        main_groups=[("a", [{"i": 0}, {"i": 1}]), ("b", [{"i": 2}, {"i": 3}])],
        long_payloads=[],
        warmup=3,
    )
    assert plan.warmup_payloads() == [{"i": 0}, {"i": 1}, {"i": 2}]
    assert plan.main_payload_count() == 4


# --- ProcessSampler と run_load (小さな HTTP サーバーで確かめる) -----------------


FAKE_SERVER = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
BUSY_SEC = float(sys.argv[2]) / 1000.0 if len(sys.argv) > 2 else 0.0

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200 if self.path == "/ready" else 404, {})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        end = time.process_time() + BUSY_SEC
        while time.process_time() < end:
            pass
        if payload.get("fail"):
            self._send(500, {"error": "fail"})
            return
        self._send(200, {"port": PORT, "answers": {"q": {"probabilities": {"a": 1.0}}}})

    def log_message(self, *args):
        pass

ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
"""
"""`/ready` に 200 を、`POST` に自身のポート番号を含む固定の応答を返す、テスト用のサーバー。

2 つ目の引数を与えると、`POST` ごとに、その値 (ミリ秒) だけ CPU を使ってから応答する。
"""


def _free_port() -> int:
    """空いているポートを 1 つ選ぶ。"""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_factory(
    received: list[tuple[str, dict[str, Any]]] | None = None,
) -> Any:
    """ベース URL ごとの問い合わせの関数を作る関数を返す。送った宛先と本文を `received` に記録する。"""
    lock = threading.Lock()

    def factory(base_url: str) -> Any:
        client = httpx.Client(timeout=10.0)

        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            if received is not None:
                with lock:
                    received.append((base_url, payload))
            response = client.post(f"{base_url}/v1/systemone", json=payload)
            return response.status_code, response.json()

        return query

    return factory


def test_process_sampler_sums_processes() -> None:
    """複数のプロセスの RSS と CPU 時間とスレッド数を足し、プロセスの ID を返すことを確かめる。"""
    processes = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        for _ in range(2)
    ]
    try:
        single = ProcessSampler([processes[0].pid], interval_sec=0.01)
        both = ProcessSampler([p.pid for p in processes], interval_sec=0.01)
        both.start()
        threading.Event().wait(0.2)
        both.stop()
        samples = both.snapshot()
        assert samples
        assert all(rss > 0 for _, rss in samples)
        assert both.rss_bytes() > single.rss_bytes() > 0
        assert both.cpu_seconds() >= single.cpu_seconds() >= 0.0
        assert both.thread_count() >= 2
        assert both.pids()[:2] == [p.pid for p in processes]
    finally:
        for process in processes:
            process.kill()
            process.wait()


def test_process_sampler_counts_cpu_time() -> None:
    """CPU を使うプロセスの CPU 時間が増えることを確かめる (眠るだけのプロセスでは確かめられないため)。"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time\nend = time.time() + 5\nwhile time.time() < end: pass",
        ]
    )
    try:
        sampler = ProcessSampler([process.pid], interval_sec=0.05)
        before = sampler.cpu_seconds()
        threading.Event().wait(0.4)
        assert sampler.cpu_seconds() - before >= 0.1
    finally:
        process.kill()
        process.wait()


def test_process_sampler_rejects_invalid() -> None:
    """記録の間隔が正でない場合と、プロセスが空の場合に `ValueError` にすることを確かめる。"""
    with pytest.raises(ValueError):
        ProcessSampler([1], interval_sec=0.0)
    with pytest.raises(ValueError):
        ProcessSampler([], interval_sec=0.1)


def test_run_load_measures_phases(tmp_path: Path) -> None:
    """起動から停止までを通し、問題セットごとと全体の段階、メモリの項目を記録することを確かめる。"""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    footprints: list[list[int]] = []

    def footprint_reader(pids: Any) -> FootprintSnapshot:
        footprints.append(list(pids))
        return FootprintSnapshot(10 * 1024**2, 20 * 1024**2)

    plan = LoadPlan(
        main_groups=[
            ("e2", [{"i": i, "fail": i == 2} for i in range(4)]),
            ("e1ja", [{"i": 10 + i} for i in range(2)]),
        ],
        long_payloads=[{"i": 100}] * 3,
        warmup=2,
        concurrency=(1, 3),
        idle_wait_sec=0.0,
        after_wait_sec=0.0,
    )
    result = run_load(
        label="fake",
        servers=[([sys.executable, "-c", FAKE_SERVER, str(port)], base_url)],
        ready_path="/ready",
        query_fn_factory=_http_factory(),
        is_success=lambda status, _body, _payload: status == 200,
        plan=plan,
        log_dir=tmp_path,
        sample_interval_sec=0.01,
        footprint_reader=footprint_reader,
    )
    assert result["label"] == "fake"
    assert result["startup_s"] > 0.0
    assert result["server_count"] == 1
    assert (tmp_path / "server.log").exists()
    assert list(result["phases"]) == [
        "warmup",
        "main_c1_e2",
        "main_c1_e1ja",
        "main_c1",
        "main_c3_e2",
        "main_c3_e1ja",
        "main_c3",
        "long_c1",
    ]
    phases = result["phases"]
    assert phases["warmup"]["requests"] == 2
    assert (phases["main_c1_e2"]["requests"], phases["main_c1_e2"]["failures"]) == (
        4,
        1,
    )
    assert phases["main_c1_e1ja"]["successes"] == 2
    assert (phases["main_c1"]["requests"], phases["main_c1"]["successes"]) == (6, 5)
    assert phases["main_c1"]["wall_s"] == pytest.approx(
        phases["main_c1_e2"]["wall_s"] + phases["main_c1_e1ja"]["wall_s"]
    )
    assert phases["main_c3"]["concurrency"] == 3
    assert phases["long_c1"]["successes"] == 3
    # 記録の間隔より短い段階は、区間に記録が無く None になる (`peak_in_window` の仕様)。
    peaks = [phase["rss_peak_mib"] for phase in phases.values()]
    assert any(peak is not None for peak in peaks)
    assert all(peak is None or peak > 0 for peak in peaks)
    assert result["memory"]["footprint_idle_mib"] == 10.0
    assert result["memory"]["footprint_peak_mib"] == 20.0
    assert result["memory"]["rss_idle_mib"] > 0
    assert result["threads_idle"] >= 1
    # 待機中、7 つの送信 (ウォームアップ、問題セットごとの 4 つ、長い入力の 1 つ。全体の段階は読まない)、負荷の後。
    assert len(footprints) == 1 + 6 + 1
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"{base_url}/ready", timeout=1.0)


def test_run_load_counts_server_cpu_time(tmp_path: Path) -> None:
    """1 件あたりの CPU 時間に、サーバーのプロセスが使った CPU が入ることを確かめる。

    テスト用のサーバーは、要求ごとに 30ms の CPU を使う。送る側の CPU だけを数える誤りや、
    差分を取り違える誤りがあると、値が 0 付近か、所要時間の分を大きく超える。
    """
    port = _free_port()
    result = run_load(
        label="fake-busy",
        servers=[
            (
                [sys.executable, "-c", FAKE_SERVER, str(port), "30"],
                f"http://127.0.0.1:{port}",
            )
        ],
        ready_path="/ready",
        query_fn_factory=_http_factory(),
        is_success=lambda status, _body, _payload: status == 200,
        plan=LoadPlan(
            main_groups=[("e2", [{"i": i} for i in range(10)])],
            long_payloads=[],
            warmup=0,
            concurrency=(1,),
            idle_wait_sec=0.0,
            after_wait_sec=0.0,
        ),
        log_dir=tmp_path,
        sample_interval_sec=0.01,
        footprint_reader=lambda pids: FootprintSnapshot(None, None),
    )
    phase = result["phases"]["main_c1"]
    assert phase["successes"] == 10
    assert 20.0 <= phase["cpu_ms_per_request"] <= phase["latency"]["max_ms"] + 20.0
    assert phase["rss_peak_mib"] > 0


def test_run_load_reports_startup_timeout(tmp_path: Path) -> None:
    """準備の確認が上限の時間内に 200 を返さない場合に `RuntimeError` にし、サーバーを止めることを確かめる。"""
    port = _free_port()
    marker = tmp_path / "alive"
    script = (
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(marker)!r}).write_text('1')\n"
        "time.sleep(30)\n"
    )
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="準備できませんでした"):
        run_load(
            label="fake-slow",
            servers=[([sys.executable, "-c", script], f"http://127.0.0.1:{port}")],
            ready_path="/ready",
            query_fn_factory=lambda url: lambda payload: (200, None),
            is_success=lambda *_: True,
            plan=LoadPlan(main_groups=[("e2", [{"i": 0}])], long_payloads=[]),
            log_dir=tmp_path,
            startup_timeout_sec=1.0,
        )
    assert time.perf_counter() - started < 15.0
    assert marker.exists()


def test_run_load_single_group_has_no_breakdown(tmp_path: Path) -> None:
    """問題セットが 1 つなら、セットごとの段階を作らず、全体の段階だけにすることを確かめる。"""
    port = _free_port()
    result = run_load(
        label="fake",
        servers=[
            ([sys.executable, "-c", FAKE_SERVER, str(port)], f"http://127.0.0.1:{port}")
        ],
        ready_path="/ready",
        query_fn_factory=_http_factory(),
        is_success=lambda status, _body, _payload: status == 200,
        plan=LoadPlan(
            main_groups=[("e2", [{"i": 0}, {"i": 1}])],
            long_payloads=[],
            warmup=0,
            concurrency=(1,),
            idle_wait_sec=0.0,
            after_wait_sec=0.0,
        ),
        log_dir=tmp_path,
        sample_interval_sec=0.01,
        footprint_reader=lambda pids: FootprintSnapshot(None, None),
    )
    assert list(result["phases"]) == ["main_c1"]


def test_run_load_distributes_over_replicas(tmp_path: Path) -> None:
    """複数のサーバーを起動し、ウォームアップを全サーバーへ、接続を順にサーバーへ割り当てることを確かめる。"""
    ports = [_free_port(), _free_port()]
    servers = [
        ([sys.executable, "-c", FAKE_SERVER, str(port)], f"http://127.0.0.1:{port}")
        for port in ports
    ]
    received: list[tuple[str, dict[str, Any]]] = []
    pid_counts: list[int] = []

    def footprint_reader(pids: Any) -> FootprintSnapshot:
        pid_counts.append(len(list(pids)))
        return FootprintSnapshot(None, None)

    plan = LoadPlan(
        main_groups=[("e2", [{"i": i} for i in range(8)])],
        long_payloads=[{"i": 100}],
        warmup=2,
        concurrency=(1, 2),
        idle_wait_sec=0.0,
        after_wait_sec=0.0,
    )
    result = run_load(
        label="fake-2x",
        servers=servers,
        ready_path="/ready",
        query_fn_factory=_http_factory(received),
        is_success=lambda status, _body, _payload: status == 200,
        plan=plan,
        log_dir=tmp_path,
        sample_interval_sec=0.01,
        footprint_reader=footprint_reader,
    )
    assert result["server_count"] == 2
    assert [s["base_url"] for s in result["servers"]] == [url for _, url in servers]
    assert (tmp_path / "server-1.log").exists() and (tmp_path / "server-2.log").exists()
    # ウォームアップは、2 件を各サーバーへ送る。
    assert result["phases"]["warmup"]["requests"] == 4
    warmup = received[:4]
    assert sorted(url for url, _ in warmup) == sorted(
        [servers[0][1]] * 2 + [servers[1][1]] * 2
    )
    # 接続 2 では、接続 0 がサーバー 0、接続 1 がサーバー 1 に送る。
    main_c2 = received[4 + 8 : 4 + 8 + 8]
    assert {url for url, _ in main_c2} == {servers[0][1], servers[1][1]}
    # 接続 1 と長い入力は、サーバー 0 だけに送る。
    main_c1 = received[4 : 4 + 8]
    assert {url for url, _ in main_c1} == {servers[0][1]}
    assert received[-1][0] == servers[0][1]
    # メモリは、2 つのサーバーのプロセスをまとめて読む。
    assert pid_counts and all(count >= 2 for count in pid_counts)


def test_run_load_refuses_running_server(tmp_path: Path) -> None:
    """起動の前から準備の確認が応答する場合は、起動せずに `RuntimeError` にすることを確かめる。"""
    port = _free_port()
    other = subprocess.Popen([sys.executable, "-c", FAKE_SERVER, str(port)])
    try:
        base_url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if httpx.get(f"{base_url}/ready", timeout=0.5).status_code == 200:
                    break
            except httpx.HTTPError:
                threading.Event().wait(0.05)
        with pytest.raises(RuntimeError):
            run_load(
                label="fake",
                servers=[([sys.executable, "-c", "pass"], base_url)],
                ready_path="/ready",
                query_fn_factory=lambda url: lambda payload: (200, None),
                is_success=lambda *_: True,
                plan=LoadPlan(main_groups=[("e2", [{"i": 0}])], long_payloads=[]),
                log_dir=tmp_path,
            )
        assert not (tmp_path / "server.log").exists()
    finally:
        other.kill()
        other.wait()


def test_run_load_reports_early_exit(tmp_path: Path) -> None:
    """サーバーが準備の前に終了した場合に `RuntimeError` にすることを確かめる。"""
    port = _free_port()
    with pytest.raises(RuntimeError, match="終了"):
        run_load(
            label="fake",
            servers=[
                (
                    [sys.executable, "-c", "import sys; sys.exit(3)"],
                    f"http://127.0.0.1:{port}",
                )
            ],
            ready_path="/ready",
            query_fn_factory=lambda url: lambda payload: (200, None),
            is_success=lambda *_: True,
            plan=LoadPlan(main_groups=[("e2", [{"i": 0}])], long_payloads=[]),
            log_dir=tmp_path,
            startup_timeout_sec=10.0,
        )
