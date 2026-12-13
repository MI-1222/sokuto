"""手元で動く推論サーバーに負荷をかけ、起動時間・メモリ・CPU 時間・スループット・遅延を測るモジュール。

`eval.external.compare_external` の `load` と `load-summary` の本体である。精度の比較 (`run`) と同じ評価項目を、
複数の接続から送り切り、サーバーのプロセスの資源の使い方を段階ごとに記録する。

測定の流れは次のとおり。

1. サーバーを子プロセスとして起動し、準備の確認 (sokuto は `GET /ready`、Laya は `GET /health`) が 200 を返すまでの時間を測る。
2. 起動直後に一定時間待ち、待機中のメモリとスレッド数を記録する。
3. ウォームアップ、主な項目 (接続数ごと)、長い入力の順に送り切り、段階ごとに所要時間、遅延、CPU 時間、RSS のピークを記録する。
4. 負荷の後に一定時間待ち、メモリを記録してから、サーバーを止める。

メモリは 2 種類を記録する。

- RSS: `psutil` で、サーバーのプロセスと子プロセスの RSS の和を一定間隔で記録する。macOS ではメモリの圧縮で増減する。
- 物理フットプリント: macOS だけで、`footprint -f bytes -p <PID>` の `phys_footprint` と `phys_footprint_peak` を区切りごとに読む。
  圧縮されたメモリも含む、macOS がプロセスのメモリの使用量として数える値である。
  ピークはプロセスの起動からの最大値で、起動中の一時的な増加も含む。ほかの OS では記録しない (None)。

CPU 時間は、サーバーのプロセスと子プロセスの user と system の和で、段階の前後の差を成功した件数で割って 1 件あたりにする。
送る側 (このプロセス) の CPU 時間は含まない。
"""

from __future__ import annotations

import math
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from common.exit_codes import UsageError
from eval.external.external_metrics import summarize_latency
from eval.harness.query import QueryFn

MIB = 1024 * 1024
"""1 MiB のバイト数。"""

DEFAULT_LOAD_WARMUP = 30
"""負荷の測定の前に、接続 1 本で送るウォームアップの件数の既定値。"""

DEFAULT_LOAD_CONCURRENCY: tuple[int, ...] = (1, 4, 8)
"""主な項目を送る同時接続数の既定値。この順に送る。"""

DEFAULT_LONG_REPEATS = 40
"""長い入力を接続 1 本で送る回数の既定値。"""

DEFAULT_IDLE_WAIT_SEC = 3.0
"""起動の後、待機中のメモリを測るまでに待つ秒数の既定値。"""

DEFAULT_AFTER_WAIT_SEC = 5.0
"""負荷の後、メモリを測るまでに待つ秒数の既定値。"""

DEFAULT_SAMPLE_INTERVAL_SEC = 0.05
"""RSS を記録する間隔の既定値 (秒)。"""

DEFAULT_STARTUP_TIMEOUT_SEC = 300.0
"""サーバーの準備を待つ秒数の上限の既定値。"""

READY_POLL_INTERVAL_SEC = 0.1
"""準備の確認を送る間隔 (秒)。起動時間の分解能になる。"""

SERVER_SHUTDOWN_TIMEOUT_SEC = 20.0
"""サーバーの終了を待つ秒数。過ぎたら強制終了する。"""

FOOTPRINT_COMMAND = "footprint"
"""macOS の物理フットプリントを読むコマンド。"""

_FOOTPRINT_LINE = re.compile(
    r"^\s*(?P<name>phys_footprint(?:_peak)?):(?P<value>.*)$", re.MULTILINE
)
"""`footprint -f bytes` の物理フットプリントの行。項目名は厳密に照合する。"""

_FOOTPRINT_VALUE = re.compile(r"(?P<bytes>\d+)(?:\s*B)?")
"""物理フットプリントの値 (バイト単位の整数。単位 `B` は省略してよい)。"""

PORT_PLACEHOLDER = "{port}"
"""起動のコマンドとベース URL の中で、サーバーごとのポート番号に置き換える文字列。"""

MIN_PORT = 1
"""ポート番号の下限。"""

MAX_PORT = 65535
"""ポート番号の上限。"""

RssSample = tuple[float, int]
"""RSS の記録 1 件 (`time.perf_counter()` の時刻、バイト数)。"""


@dataclass(frozen=True)
class FootprintSnapshot:
    """macOS の物理フットプリントの読み取りの結果。

    Attributes:
        current_bytes (int | None): 現在の物理フットプリント (バイト)。読めなければ None。
        peak_bytes (int | None): 起動からの物理フットプリントの最大値 (バイト)。読めなければ None。
    """

    current_bytes: int | None
    peak_bytes: int | None


def parse_footprint_output(text: str) -> FootprintSnapshot:
    """`footprint -f bytes -p <PID>` の出力から、物理フットプリントの現在値とピークを読む。

    行頭の空白に続く `phys_footprint:` の行を現在値、`phys_footprint_peak:` の行をピークとする。
    値はバイト単位の整数で、単位 `B` は省略してよい。見出しの `Footprint:` の行は読まない。
    行が無い項目は None にする。同じ項目の行が複数あれば、最初の行を使う。

    Args:
        text (str): `footprint -f bytes` の標準出力。

    Returns:
        FootprintSnapshot: 読み取りの結果。

    Raises:
        ValueError: 行はあるが、値がバイト単位の 0 以上の整数でない場合 (`-f bytes` を付けずに得た `1.2 GB` など)。
    """
    values: dict[str, int] = {}
    for match in _FOOTPRINT_LINE.finditer(text):
        name = match.group("name")
        if name in values:
            continue
        value = _FOOTPRINT_VALUE.fullmatch(match.group("value").strip())
        if value is None:
            raise ValueError(
                f"物理フットプリントの値を読めません: {match.group(0).strip()!r}。"
            )
        values[name] = int(value.group("bytes"))
    return FootprintSnapshot(
        values.get("phys_footprint"), values.get("phys_footprint_peak")
    )


def peak_in_window(
    samples: Sequence[RssSample], start: float, end: float
) -> int | None:
    """時刻が `start` 以上 `end` 以下の記録のうち、最大のバイト数を返す。

    Args:
        samples (Sequence[RssSample]): RSS の記録。時刻の順でなくてよい。
        start (float): 区間の始まりの時刻。
        end (float): 区間の終わりの時刻。

    Returns:
        int | None: 区間の最大値。区間に記録が無ければ None。

    Raises:
        ValueError: `start` が `end` より後の場合。
    """
    if start > end:
        raise ValueError(f"区間の始まりが終わりより後です: {start} > {end}。")
    values = [rss for moment, rss in samples if start <= moment <= end]
    return max(values) if values else None


def summarize_phase(
    *,
    name: str,
    concurrency: int,
    requests: int,
    latencies_ms: Sequence[float],
    failures: int,
    wall_s: float,
    cpu_s: float,
) -> dict[str, Any]:
    """1 つの段階の送信の結果を要約する。

    スループットは、成功した件数を所要時間で割った値 (件/秒) とする。失敗した件は数えない。
    1 件あたりの CPU 時間は、段階の CPU 時間を成功した件数で割った値 (ミリ秒) とする。

    Args:
        name (str): 段階の名前。
        concurrency (int): 同時接続数。1 以上。
        requests (int): 送った件数。成功と失敗の和に等しい。
        latencies_ms (Sequence[float]): 成功した件の遅延 (ミリ秒)。
        failures (int): 失敗した件数。0 以上。
        wall_s (float): 段階の所要時間 (秒)。正の有限の数。
        cpu_s (float): 段階のサーバーの CPU 時間 (秒)。0 以上の有限の数。

    Returns:
        dict[str, Any]: `name`、`concurrency`、`requests`、`successes`、`failures`、`wall_s`、
            `throughput_rps`、`latency` (`LatencySummary` の値。成功が 0 件なら None)、
            `cpu_s`、`cpu_ms_per_request` (成功が 0 件なら None)。

    Raises:
        ValueError: `concurrency` が 1 未満、`failures` が負、`requests` が成功と失敗の和と違う、
            `wall_s` が正の有限の数でない、または `cpu_s` が 0 以上の有限の数でない場合。
    """
    if concurrency < 1:
        raise ValueError(f"同時接続数は 1 以上にする必要があります: {concurrency}。")
    if failures < 0:
        raise ValueError(f"失敗の件数は 0 以上にする必要があります: {failures}。")
    successes = len(latencies_ms)
    if requests != successes + failures:
        raise ValueError(
            f"送った件数 {requests} が、成功 {successes} と失敗 {failures} の和と違います。"
        )
    if not (math.isfinite(wall_s) and wall_s > 0):
        raise ValueError(f"所要時間は正の有限の数にする必要があります: {wall_s}。")
    if not (math.isfinite(cpu_s) and cpu_s >= 0):
        raise ValueError(f"CPU 時間は 0 以上の有限の数にする必要があります: {cpu_s}。")
    return {
        "name": name,
        "concurrency": concurrency,
        "requests": requests,
        "successes": successes,
        "failures": failures,
        "wall_s": wall_s,
        "throughput_rps": successes / wall_s,
        "latency": asdict(summarize_latency(latencies_ms)) if successes else None,
        "cpu_s": cpu_s,
        "cpu_ms_per_request": cpu_s * 1000.0 / successes if successes else None,
    }


@dataclass(frozen=True)
class PhaseMeasurement:
    """1 つの段階 (または段階の一部) の送信の生の測定値。

    Attributes:
        requests (int): 送った件数。
        latencies_ms (list[float]): 成功した件の遅延 (ミリ秒)。
        failures (int): 失敗した件数。
        wall_s (float): 所要時間 (秒)。
        cpu_s (float): サーバーの CPU 時間 (秒)。
    """

    requests: int
    latencies_ms: list[float]
    failures: int
    wall_s: float
    cpu_s: float


def combine_phases(
    name: str, concurrency: int, parts: Sequence[PhaseMeasurement]
) -> dict[str, Any]:
    """続けて実行した複数の部分 (問題セットごとの送信など) を、1 つの段階として要約する。

    件数、遅延、失敗、所要時間、CPU 時間をそれぞれつなぐか足し、`summarize_phase` で要約する。
    スループットは、全部分の成功の件数を、所要時間の和で割った値になる。

    Args:
        name (str): 段階の名前。
        concurrency (int): 同時接続数。
        parts (Sequence[PhaseMeasurement]): 部分の測定値。1 つ以上。

    Returns:
        dict[str, Any]: `summarize_phase` の値。

    Raises:
        ValueError: 部分が空の場合、または `summarize_phase` が拒む値になる場合。
    """
    if not parts:
        raise ValueError("要約する部分がありません。")
    latencies = [value for part in parts for value in part.latencies_ms]
    return summarize_phase(
        name=name,
        concurrency=concurrency,
        requests=sum(part.requests for part in parts),
        latencies_ms=latencies,
        failures=sum(part.failures for part in parts),
        wall_s=sum(part.wall_s for part in parts),
        cpu_s=sum(part.cpu_s for part in parts),
    )


def expand_port_placeholder(values: Sequence[str], port: int) -> list[str]:
    """各文字列の `{port}` を、ポート番号に置き換える。

    `{port}` 以外の波括弧はそのまま残す (`str.format` は使わない)。

    Args:
        values (Sequence[str]): 置き換える文字列の列 (起動のコマンドの引数など)。
        port (int): ポート番号。1 以上 65535 以下。

    Returns:
        list[str]: 置き換えた文字列の列。

    Raises:
        ValueError: ポート番号が範囲外の場合。
    """
    if not MIN_PORT <= port <= MAX_PORT:
        raise UsageError(
            f"ポート番号は {MIN_PORT}〜{MAX_PORT} にする必要があります: {port}。"
        )
    return [value.replace(PORT_PLACEHOLDER, str(port)) for value in values]


def build_replica_targets(
    server_command: Sequence[str], base_url: str, ports: Sequence[int]
) -> list[tuple[list[str], str]]:
    """起動のコマンドとベース URL から、サーバーごとの `(起動のコマンド, ベース URL)` を作る。

    `ports` が空なら、`{port}` を含まない起動のコマンドとベース URL を、そのまま 1 組で返す。
    `ports` があれば、ポートごとに `{port}` を置き換えた組を、`ports` の順に返す。

    Args:
        server_command (Sequence[str]): 起動のコマンド。空でない。
        base_url (str): ベース URL。
        ports (Sequence[int]): ポート番号の列。

    Returns:
        list[tuple[list[str], str]]: サーバーごとの組。

    Raises:
        ValueError: 起動のコマンドが空、`ports` が空なのに `{port}` がある、`ports` があるのに
            起動のコマンドかベース URL に `{port}` が無い、ポート番号が重複する、または範囲外の場合。
    """
    if not server_command:
        raise UsageError("起動のコマンドが空です。")
    command_has = any(PORT_PLACEHOLDER in value for value in server_command)
    url_has = PORT_PLACEHOLDER in base_url
    if not ports:
        if command_has or url_has:
            raise UsageError(
                f"`{PORT_PLACEHOLDER}` を使う場合は、ポートを指定してください。"
            )
        return [(list(server_command), base_url)]
    if not (command_has and url_has):
        raise UsageError(
            f"ポートを指定した場合は、起動のコマンドとベース URL の両方に `{PORT_PLACEHOLDER}` が必要です。"
        )
    if len(set(ports)) != len(ports):
        raise UsageError(f"ポート番号が重複しています: {list(ports)}。")
    return [
        (
            expand_port_placeholder(server_command, port),
            expand_port_placeholder([base_url], port)[0],
        )
        for port in ports
    ]


def assign_targets(connections: int, targets: int) -> list[int]:
    """接続ごとに、送り先のサーバーの番号を順に割り当てる (接続 `i` は `i % targets`)。

    Args:
        connections (int): 接続の数。1 以上。
        targets (int): サーバーの数。1 以上。

    Returns:
        list[int]: 接続ごとのサーバーの番号 (0 始まり)。

    Raises:
        ValueError: どちらかが 1 未満の場合。
    """
    if connections < 1 or targets < 1:
        raise ValueError(
            f"接続とサーバーの数は 1 以上にする必要があります: {connections}、{targets}。"
        )
    return [index % targets for index in range(connections)]


def flatten_numeric(value: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """入れ子の辞書の数値の葉を、`.` でつないだパスから値への対応にする。

    数値は `int` と `float` (真偽値は除く) で、有限の値だけを残す。None、文字列、リスト、真偽値、非有限の数は除く。

    Args:
        value (Mapping[str, Any]): 入れ子の辞書。
        prefix (str): パスの先頭に付ける文字列。空でなければ `<prefix>.<キー>` とする。

    Returns:
        dict[str, float]: パスから値への対応。
    """
    flattened: dict[str, float] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            flattened.update(flatten_numeric(item, path))
        elif (
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(item)
        ):
            flattened[path] = float(item)
    return flattened


def aggregate_load_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """複数回の測定の結果を、`label` ごとに、数値の項目の中央値・最小・最大にまとめる。

    各結果の数値の葉を `flatten_numeric` でパスにし、同じ `label` の結果の間で集計する。
    ある結果に無い項目は、その結果を除いて集計する。

    Args:
        results (Sequence[Mapping[str, Any]]): `run_load` の結果。各要素は文字列の `label` を持つ。

    Returns:
        dict[str, Any]: `label` から `{"runs": 回数, "metrics": {パス: {"median", "min", "max", "count", "values"}}}` への対応。
            `label` は最初に現れた順に並べる。`values` は結果の順である。

    Raises:
        ValueError: 結果が空、または `label` が無いか文字列でない結果がある場合。
    """
    if not results:
        raise ValueError("集計する結果がありません。")
    grouped: dict[str, list[dict[str, float]]] = {}
    for result in results:
        label = result.get("label")
        if not isinstance(label, str):
            raise ValueError(  # noqa: TRY004 (読み込んだ結果の値の検証であり、型の誤用ではない)
                f"`label` が無いか、文字列でない結果があります: {label!r}。"
            )
        grouped.setdefault(label, []).append(flatten_numeric(result))
    aggregated: dict[str, Any] = {}
    for label, runs in grouped.items():
        paths: list[str] = []
        for run in runs:
            paths.extend(path for path in run if path not in paths)
        metrics: dict[str, Any] = {}
        for path in paths:
            values = [run[path] for run in runs if path in run]
            metrics[path] = {
                "median": float(statistics.median(values)),
                "min": min(values),
                "max": max(values),
                "count": len(values),
                "values": values,
            }
        aggregated[label] = {"runs": len(runs), "metrics": metrics}
    return aggregated


class ProcessSampler(threading.Thread):
    """サーバーのプロセス (複数可) と子プロセスの RSS を一定間隔で記録し、CPU 時間を返す。

    Attributes:
        samples (list[RssSample]): RSS の記録。
    """

    def __init__(
        self, pids: Sequence[int], interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC
    ) -> None:
        """記録の対象のプロセスと間隔を決める。

        Args:
            pids (Sequence[int]): サーバーのプロセスの ID。1 つ以上。値はプロセスと子プロセスの和にする。
            interval_sec (float): 記録の間隔 (秒)。正の数。

        Raises:
            ValueError: `pids` が空、または `interval_sec` が正でない場合。
            psutil.NoSuchProcess: プロセスが無い場合。
        """
        import psutil

        if not pids:
            raise ValueError("記録の対象のプロセスがありません。")
        if not interval_sec > 0:
            raise ValueError(f"記録の間隔は正にする必要があります: {interval_sec}。")
        super().__init__(daemon=True)
        self._processes = [psutil.Process(pid) for pid in pids]
        self._interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.samples: list[RssSample] = []

    def _tree(self) -> list[Any]:
        """対象のプロセスと、その子孫のプロセスの一覧を返す。終了したプロセスは除く。"""
        import psutil

        tree: list[Any] = []
        for process in self._processes:
            try:
                tree.extend([process, *process.children(recursive=True)])
            except psutil.Error:
                continue
        return tree

    def rss_bytes(self) -> int:
        """現在の RSS の和 (バイト) を返す。読めないプロセスは除く。"""
        import psutil

        total = 0
        for process in self._tree():
            try:
                total += process.memory_info().rss
            except psutil.Error:
                continue
        return total

    def cpu_seconds(self) -> float:
        """現在までの CPU 時間 (user と system) の和 (秒) を返す。読めないプロセスは除く。"""
        import psutil

        total = 0.0
        for process in self._tree():
            try:
                times = process.cpu_times()
            except psutil.Error:
                continue
            total += times.user + times.system
        return total

    def thread_count(self) -> int:
        """現在のスレッド数の和を返す。読めないプロセスは除く。"""
        import psutil

        total = 0
        for process in self._tree():
            try:
                total += process.num_threads()
            except psutil.Error:
                continue
        return total

    def pids(self) -> list[int]:
        """対象のプロセスと子孫のプロセスの ID を返す。"""
        return [process.pid for process in self._tree()]

    def run(self) -> None:
        """停止が求められるまで、RSS を記録し続ける。"""
        while not self._stop_event.is_set():
            sample = (time.perf_counter(), self.rss_bytes())
            with self._lock:
                self.samples.append(sample)
            self._stop_event.wait(self._interval_sec)

    def snapshot(self) -> list[RssSample]:
        """現在までの記録の写しを返す。"""
        with self._lock:
            return list(self.samples)

    def stop(self) -> None:
        """記録を止め、スレッドの終了を待つ。"""
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=5.0)


def read_footprint(
    pids: Sequence[int],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    system: str | None = None,
) -> FootprintSnapshot:
    """macOS で、各プロセスの物理フットプリントを `footprint -f bytes` で読み、和を返す。

    macOS 以外、プロセスが無い場合、またはいずれかのプロセスで読めなかった項目は None にする。
    ピークの和は、各プロセスのピークの和で、同じ時刻の値ではない。

    Args:
        pids (Sequence[int]): プロセスの ID。
        run (Callable[..., subprocess.CompletedProcess[str]]): コマンドの実行の関数 (テスト用の差し替え)。
        system (str | None): OS の名前 (`platform.system()` の値)。None なら現在の OS。

    Returns:
        FootprintSnapshot: 和。
    """
    if (system or platform.system()) != "Darwin" or not pids:
        return FootprintSnapshot(None, None)
    currents: list[int | None] = []
    peaks: list[int | None] = []
    for pid in pids:
        try:
            completed = run(
                [FOOTPRINT_COMMAND, "-f", "bytes", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            snapshot = parse_footprint_output(completed.stdout or "")
        except (OSError, subprocess.SubprocessError, ValueError):
            snapshot = FootprintSnapshot(None, None)
        currents.append(snapshot.current_bytes)
        peaks.append(snapshot.peak_bytes)

    def total(values: list[int | None]) -> int | None:
        return (
            None
            if any(v is None for v in values)
            else sum(v for v in values if v is not None)
        )

    return FootprintSnapshot(total(currents), total(peaks))


def send_concurrently(
    query_fns: Sequence[QueryFn],
    payloads: Sequence[dict[str, Any]],
    is_success: Callable[[int, Any, dict[str, Any]], bool],
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[float], int, float]:
    """本文の列を、問い合わせの関数の数だけの接続から送り切る。

    各接続は、まだ送っていない本文を先頭から 1 件ずつ取り、応答を受けてから次を取る。
    同じ本文を 2 回送ることはない。例外は失敗として数える。

    Args:
        query_fns (Sequence[QueryFn]): 接続ごとの問い合わせの関数。1 つ以上。
        payloads (Sequence[dict[str, Any]]): 送る本文。
        is_success (Callable[[int, Any, dict[str, Any]], bool]): `(ステータス, 本文, 送った本文)` から成否を決める関数。
        clock (Callable[[], float]): 秒単位の時刻を返す関数。

    Returns:
        tuple[list[float], int, float]: 成功した件の遅延 (ミリ秒)、失敗した件数、全体の所要時間 (秒)。

    Raises:
        ValueError: 問い合わせの関数が空の場合。
    """
    if not query_fns:
        raise ValueError("問い合わせの関数が 1 つ以上必要です。")
    lock = threading.Lock()
    next_index = 0
    latencies: list[float] = []
    failures = 0

    def worker(query_fn: QueryFn) -> None:
        nonlocal next_index, failures
        while True:
            with lock:
                index = next_index
                next_index += 1
            if index >= len(payloads):
                return
            payload = payloads[index]
            started = clock()
            try:
                status_code, body = query_fn(payload)
                ok = is_success(status_code, body, payload)
            except Exception:  # noqa: BLE001 (1 件の失敗で測定全体を止めないため)
                ok = False
            elapsed_ms = (clock() - started) * 1000.0
            with lock:
                if ok:
                    latencies.append(elapsed_ms)
                else:
                    failures += 1

    threads = [threading.Thread(target=worker, args=(fn,)) for fn in query_fns]
    started = clock()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return latencies, failures, clock() - started


def _get_status(url: str, timeout_sec: float = 2.0) -> int | None:
    """`GET` のステータスを返す。接続できなければ None とする。"""
    import httpx

    try:
        return httpx.get(url, timeout=timeout_sec).status_code
    except httpx.HTTPError:
        return None


def machine_info(
    *, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
) -> dict[str, Any]:
    """測定した機械の情報 (OS、CPU の型番、コア数、メモリ) を返す。読めない項目は None にする。"""
    import psutil

    cpu_model: str | None = None
    if platform.system() == "Darwin":
        try:
            completed = run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            cpu_model = completed.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            cpu_model = None
    else:
        cpu_model = platform.processor() or None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "memory_total_mib": round(psutil.virtual_memory().total / MIB, 1),
        "python": sys.version.split()[0],
    }


def _mib(value: int | None) -> float | None:
    """バイト数を MiB に直し、小数 1 桁に丸める。None はそのまま返す。"""
    return None if value is None else round(value / MIB, 1)


@dataclass(frozen=True)
class LoadPlan:
    """負荷の測定の段階の指定。

    Attributes:
        main_groups (list[tuple[str, list[dict[str, Any]]]]): 主な項目の `(問題セットの名前, 本文の列)` の列。
            接続数ごとに、この順にすべてを送る。
        long_payloads (list[dict[str, Any]]): 長い入力の本文。接続 1 本で送る。空なら送らない。
        warmup (int): ウォームアップの件数。主な項目をつないだ先頭から、接続 1 本で各サーバーへ送る。0 以上。
        concurrency (tuple[int, ...]): 主な項目を送る同時接続数。この順に送る。
        idle_wait_sec (float): 起動の後、待機中のメモリを測るまでに待つ秒数。
        after_wait_sec (float): 負荷の後、メモリを測るまでに待つ秒数。
    """

    main_groups: list[tuple[str, list[dict[str, Any]]]]
    long_payloads: list[dict[str, Any]]
    warmup: int = DEFAULT_LOAD_WARMUP
    concurrency: tuple[int, ...] = DEFAULT_LOAD_CONCURRENCY
    idle_wait_sec: float = DEFAULT_IDLE_WAIT_SEC
    after_wait_sec: float = DEFAULT_AFTER_WAIT_SEC

    def validate(self) -> None:
        """指定を検証する。

        Raises:
            ValueError: 問題セットが無い、空のセットか名前の無いセットがある、名前が重複する、
                `warmup` が負、接続数が空か 1 未満を含む、または待ち時間が負の場合。
        """
        if not self.main_groups:
            raise UsageError("主な項目の問題セットがありません。")
        names = [name for name, _ in self.main_groups]
        if any(not name for name in names):
            raise UsageError("名前の無い問題セットがあります。")
        if len(set(names)) != len(names):
            raise UsageError(f"問題セットの名前が重複しています: {names}。")
        if any(not payloads for _, payloads in self.main_groups):
            raise UsageError("空の問題セットがあります。")
        if self.warmup < 0:
            raise UsageError(f"warmup は 0 以上にする必要があります: {self.warmup}。")
        if not self.concurrency or any(c < 1 for c in self.concurrency):
            raise UsageError(
                f"同時接続数は 1 以上にする必要があります: {self.concurrency}。"
            )
        if self.idle_wait_sec < 0 or self.after_wait_sec < 0:
            raise UsageError("待ち時間は 0 以上にする必要があります。")

    def warmup_payloads(self) -> list[dict[str, Any]]:
        """主な項目をつないだ先頭から、ウォームアップの件数の本文を返す。"""
        joined = [payload for _, payloads in self.main_groups for payload in payloads]
        return joined[: self.warmup]

    def main_payload_count(self) -> int:
        """主な項目の件数の和を返す。"""
        return sum(len(payloads) for _, payloads in self.main_groups)


def run_load(
    *,
    label: str,
    servers: Sequence[tuple[Sequence[str], str]],
    ready_path: str,
    query_fn_factory: Callable[[str], QueryFn],
    is_success: Callable[[int, Any, dict[str, Any]], bool],
    plan: LoadPlan,
    log_dir: Path,
    startup_timeout_sec: float = DEFAULT_STARTUP_TIMEOUT_SEC,
    sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    footprint_reader: Callable[[Sequence[int]], FootprintSnapshot] = read_footprint,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """サーバーを起動して負荷をかけ、資源の使い方を測る。終了時にサーバーを止める。

    `servers` のサーバーを同時に起動し、すべての準備の確認が 200 を返すまでを起動の時間とする。
    起動の前に、どの準備の確認も応答しないことを確かめる (別のサーバーを測るのを避けるため)。

    段階は、ウォームアップ (各サーバーへ接続 1 本)、接続数ごとの主な項目、長い入力 (接続 1 本) の順に送る。
    主な項目は、問題セットごとに送り、セットごとの段階 (`main_c<接続数>_<セット>`) と、それらを合わせた
    全体の段階 (`main_c<接続数>`) を記録する。セットが 1 つなら全体の段階だけを記録する。
    接続 `i` の送り先は、サーバー `i % サーバーの数` とする (`assign_targets`)。接続 1 本の段階は、最初のサーバーだけに送る。
    メモリ、CPU 時間、スレッド数は、全サーバーのプロセス (と子プロセス) の和である。

    Args:
        label (str): 測定の構成の名前 (`sokuto-t2-p1t4` など)。集計の単位になる。
        servers (Sequence[tuple[Sequence[str], str]]): サーバーごとの `(起動のコマンド, ベース URL)`。1 つ以上。
        ready_path (str): 準備の確認のパス (`/ready` など)。
        query_fn_factory (Callable[[str], QueryFn]): ベース URL から、接続 1 本の問い合わせの関数を作る関数。接続ごとに呼ぶ。
        is_success (Callable[[int, Any, dict[str, Any]], bool]): 応答の成否を決める関数。
        plan (LoadPlan): 段階の指定。
        log_dir (Path): サーバーの出力の保存先のディレクトリ。サーバーが 1 つなら `server.log`、
            複数なら `server-<番号>.log` (1 始まり) に書く。
        startup_timeout_sec (float): 準備を待つ秒数の上限。
        sample_interval_sec (float): RSS を記録する間隔 (秒)。
        footprint_reader (Callable[[Sequence[int]], FootprintSnapshot]): 物理フットプリントを読む関数。
        env (Mapping[str, str] | None): サーバーの環境変数。None なら現在の環境を引き継ぐ。

    Returns:
        dict[str, Any]: `label`、`servers` (`command` と `base_url` の列)、`server_count`、`ready_path`、`machine`、
            `startup_s`、`memory`、`threads_idle`、`plan`、
            `phases` (段階の名前から `summarize_phase` の値への対応。各段階に `rss_peak_mib` を足す。
            `footprint_mib` (送り終えた時点の物理フットプリント) は、送信の単位の段階 (ウォームアップ、セットごと、
            長い入力) に足し、セットが複数のときの全体の段階には足さない)。

    Raises:
        ValueError: サーバーが空、または段階の指定が不正な場合。
        RuntimeError: 準備の確認が起動の前から応答する、起動の前にサーバーが終了する、または準備を待ちきれない場合。
    """
    if not servers:
        raise ValueError("起動するサーバーがありません。")
    plan.validate()
    base_urls = [base_url.rstrip("/") for _, base_url in servers]
    ready_urls = [f"{base_url}{ready_path}" for base_url in base_urls]
    for ready_url in ready_urls:
        if _get_status(ready_url) is not None:
            raise RuntimeError(
                f"起動の前から {ready_url} が応答しています。別のサーバーを止めてください。"
            )
    machine = machine_info()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_paths = (
        [log_dir / "server.log"]
        if len(servers) == 1
        else [log_dir / f"server-{index + 1}.log" for index in range(len(servers))]
    )
    logs: list[Any] = []
    processes: list[subprocess.Popen[bytes]] = []
    sampler: ProcessSampler | None = None
    try:
        started = time.perf_counter()
        for (command, _), log_path in zip(servers, log_paths, strict=True):
            log = log_path.open("x", encoding="utf-8")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    list(command),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=None if env is None else dict(env),
                )
            )
        sampler = ProcessSampler(
            [process.pid for process in processes], sample_interval_sec
        )
        sampler.start()
        deadline = started + startup_timeout_sec
        pending = list(range(len(servers)))
        while pending:
            pending = [
                i for i in pending if _get_status(ready_urls[i], timeout_sec=1.0) != 200
            ]
            if not pending:
                break
            for i in pending:
                if processes[i].poll() is not None:
                    raise RuntimeError(
                        f"サーバーが準備の前に終了しました (終了コード {processes[i].returncode})。"
                        f"ログ: {log_paths[i]}。"
                    )
            if time.perf_counter() > deadline:
                raise RuntimeError(
                    f"サーバーが {startup_timeout_sec:.0f} 秒以内に準備できませんでした。ログ: {log_dir}。"
                )
            time.sleep(READY_POLL_INTERVAL_SEC)
        ready_at = time.perf_counter()
        startup_peak = peak_in_window(sampler.snapshot(), started, ready_at)
        time.sleep(plan.idle_wait_sec)
        idle_footprint = footprint_reader(sampler.pids())
        memory: dict[str, Any] = {
            "rss_startup_peak_mib": _mib(startup_peak),
            "rss_idle_mib": _mib(sampler.rss_bytes()),
            "footprint_idle_mib": _mib(idle_footprint.current_bytes),
        }
        threads_idle = sampler.thread_count()
        active_sampler = sampler

        def send(
            payloads: Sequence[dict[str, Any]], target_indices: Sequence[int]
        ) -> tuple[PhaseMeasurement, float, float]:
            """指定のサーバーへの接続で本文を送り切り、測定値と開始・終了の時刻を返す。"""
            query_fns = [query_fn_factory(base_urls[i]) for i in target_indices]
            cpu_before = active_sampler.cpu_seconds()
            phase_start = time.perf_counter()
            latencies, failures, wall_s = send_concurrently(
                query_fns, payloads, is_success
            )
            phase_end = time.perf_counter()
            measurement = PhaseMeasurement(
                requests=len(payloads),
                latencies_ms=latencies,
                failures=failures,
                wall_s=wall_s,
                cpu_s=max(0.0, active_sampler.cpu_seconds() - cpu_before),
            )
            return measurement, phase_start, phase_end

        def record(
            name: str,
            concurrency: int,
            parts: Sequence[PhaseMeasurement],
            start: float,
            end: float,
        ) -> dict[str, Any]:
            """段階の要約に、RSS のピークと、送り終えた時点の物理フットプリントを足す。"""
            summary = combine_phases(name, concurrency, parts)
            summary["rss_peak_mib"] = _mib(
                peak_in_window(active_sampler.snapshot(), start, end)
            )
            summary["footprint_mib"] = _mib(
                footprint_reader(active_sampler.pids()).current_bytes
            )
            return summary

        phases: dict[str, Any] = {}
        warmup_payloads = plan.warmup_payloads()
        if warmup_payloads:
            parts: list[PhaseMeasurement] = []
            warmup_start = time.perf_counter()
            for index in range(len(servers)):
                part, _, _ = send(warmup_payloads, [index])
                parts.append(part)
            phases["warmup"] = record(
                "warmup", 1, parts, warmup_start, time.perf_counter()
            )
        for concurrency in plan.concurrency:
            targets = assign_targets(concurrency, len(servers))
            group_parts: list[PhaseMeasurement] = []
            total_start = time.perf_counter()
            for group_name, payloads in plan.main_groups:
                part, start, end = send(payloads, targets)
                group_parts.append(part)
                if len(plan.main_groups) > 1:
                    phases[f"main_c{concurrency}_{group_name}"] = record(
                        f"main_c{concurrency}_{group_name}",
                        concurrency,
                        [part],
                        start,
                        end,
                    )
            total = combine_phases(f"main_c{concurrency}", concurrency, group_parts)
            total["rss_peak_mib"] = _mib(
                peak_in_window(
                    active_sampler.snapshot(), total_start, time.perf_counter()
                )
            )
            if len(plan.main_groups) == 1:
                total["footprint_mib"] = _mib(
                    footprint_reader(active_sampler.pids()).current_bytes
                )
            phases[f"main_c{concurrency}"] = total
        if plan.long_payloads:
            part, start, end = send(plan.long_payloads, [0])
            phases["long_c1"] = record("long_c1", 1, [part], start, end)

        time.sleep(plan.after_wait_sec)
        after_footprint = footprint_reader(sampler.pids())
        samples = sampler.snapshot()
        memory.update(
            {
                "rss_after_mib": _mib(sampler.rss_bytes()),
                "footprint_after_mib": _mib(after_footprint.current_bytes),
                "footprint_peak_mib": _mib(after_footprint.peak_bytes),
                "rss_peak_mib": _mib(max((r for _, r in samples), default=None)),
            }
        )
    finally:
        if sampler is not None:
            sampler.stop()
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=SERVER_SHUTDOWN_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
    return {
        "label": label,
        "servers": [
            {"command": list(command), "base_url": base_url}
            for (command, _), base_url in zip(servers, base_urls, strict=True)
        ],
        "server_count": len(servers),
        "ready_path": ready_path,
        "machine": machine,
        "startup_s": round(ready_at - started, 3),
        "memory": memory,
        "threads_idle": threads_idle,
        "plan": {
            "main_groups": {name: len(payloads) for name, payloads in plan.main_groups},
            "main_items": plan.main_payload_count(),
            "long_items": len(plan.long_payloads),
            "warmup": plan.warmup,
            "concurrency": list(plan.concurrency),
            "idle_wait_sec": plan.idle_wait_sec,
            "after_wait_sec": plan.after_wait_sec,
            "sample_interval_sec": sample_interval_sec,
        },
        "phases": phases,
    }
