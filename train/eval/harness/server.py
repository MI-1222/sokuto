"""評価用のサーバー (`sokuto serve`) を起動して止める処理と、起動の設定を扱うモジュール。

診断用評価の一式 (`eval.suite.diagnostic_suite`) と、エクスポートの検証ゲート (`export.behavior_gate`、
`export.fixture_gate`) が使う。サーバーは `127.0.0.1` で待ち受け、CPU の実行プロバイダで動かす。
"""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_PORT = 18080
"""サーバーを起動するときの既定のポート。"""

DEFAULT_SOKUTO_BIN = Path("../target/release/sokuto")
"""サーバーの実行ファイルの既定のパス (`train/` からの相対パス)。"""

SERVER_STARTUP_TIMEOUT_SEC = 180.0
"""サーバーの起動 (モデルの読み込み) を待つ秒数の上限。"""

SERVER_SHUTDOWN_TIMEOUT_SEC = 10.0
"""サーバーの終了を待つ秒数の上限。超えた場合は強制終了する。"""

REFERENCE_TIME_ENV = "SOKUTO_REFERENCE_TIME"
"""基準時刻を固定するサーバーの環境変数。"""

NO_ATTACH_REFERENCE_TIME_ENV = "SOKUTO_NO_ATTACH_REFERENCE_TIME"
"""State の末尾への基準時刻の付加を止めるサーバーの環境変数。"""


ALLOW_CONTRACT_V1_ENV = "SOKUTO_ALLOW_CONTRACT_V1"
"""旧構成 (契約 v1) のモデルの読み込みを許すサーバーの環境変数。"""

ENV_TRUE_VALUES: tuple[str, ...] = ("1", "true", "yes", "on")
"""サーバーが環境変数の真と解釈する値 (大文字小文字は区別しない)。サーバーの解釈と揃える。"""


@dataclass(frozen=True)
class ReferenceTimeSettings:
    """起動するサーバーの、基準時刻の設定。

    Attributes:
        reference_time (str | None): 固定する基準時刻 (RFC 3339)。None ならサーバーはリクエストごとの現在日時を使う。
        attach_reference_time (bool): State の末尾に基準時刻を付けるか。
    """

    reference_time: str | None = None
    attach_reference_time: bool = True


def resolve_reference_time_settings(
    reference_time: str | None, no_attach: bool, environ: Mapping[str, str]
) -> ReferenceTimeSettings:
    """引数と環境変数から、起動するサーバーに適用する基準時刻の設定を決める。

    起動するサーバーは環境変数を引き継ぐため、引数が無い項目は環境変数の値を設定とする。
    解釈はサーバーに合わせる。基準時刻は前後の空白を除き、空白のみの環境変数は未指定と扱う。
    付加を止める環境変数は `ENV_TRUE_VALUES` の場合だけ有効で、それ以外は付加する。
    基準時刻の書式は検査しない (解釈できない値では、サーバーが起動に失敗する)。

    Args:
        reference_time (str | None): `--reference-time` の値。未指定は None。
        no_attach (bool): `--no-attach-reference-time` を指定したか。
        environ (Mapping[str, str]): 起動するサーバーに引き継ぐ環境変数。

    Returns:
        ReferenceTimeSettings: 適用する設定。

    Raises:
        ValueError: `reference_time` が空または空白のみの場合。固定したつもりの時刻が使われないのを防ぐ。
    """
    if reference_time is None:
        fixed = environ.get(REFERENCE_TIME_ENV, "").strip() or None
    else:
        fixed = reference_time.strip()
        if not fixed:
            raise ValueError("--reference-time が空です。")
    env_no_attach = environ.get(NO_ATTACH_REFERENCE_TIME_ENV, "").lower()
    return ReferenceTimeSettings(
        reference_time=fixed,
        attach_reference_time=not (no_attach or env_no_attach in ENV_TRUE_VALUES),
    )


def resolve_allow_contract_v1(flag: bool, environ: Mapping[str, str]) -> bool:
    """引数と環境変数から、起動するサーバーで旧構成 (契約 v1) のモデルの読み込みを許すかを決める。

    起動するサーバーは環境変数を引き継ぐため、引数が無くても、環境変数が真ならサーバーは読み込みを許す。
    環境変数は `ENV_TRUE_VALUES` の場合 (大文字小文字は区別しない) だけ真とし、サーバーの解釈と揃える。

    Args:
        flag (bool): `--allow-contract-v1` を指定したか。
        environ (Mapping[str, str]): 起動するサーバーに引き継ぐ環境変数。

    Returns:
        bool: 読み込みを許す場合は True。
    """
    return flag or environ.get(ALLOW_CONTRACT_V1_ENV, "").lower() in ENV_TRUE_VALUES


def server_command(
    sokuto_bin: Path,
    model_dir: Path,
    port: int,
    settings: ReferenceTimeSettings | None = None,
    allow_contract_v1: bool = False,
) -> list[str]:
    """評価用のサーバーを起動するコマンドを作る。

    外部から接続されないよう `127.0.0.1` で待ち受け、実行環境による差が出ないよう CPU の実行プロバイダを使う。

    Args:
        sokuto_bin (Path): `sokuto` の実行ファイル。
        model_dir (Path): モデルのバンドルのディレクトリ。
        port (int): 待ち受けるポート。
        settings (ReferenceTimeSettings | None): 基準時刻の設定。None または既定値なら引数を足さない。
        allow_contract_v1 (bool): 旧構成 (契約 v1) のモデルの読み込みを許すか。True なら互換フラグを足す。

    Returns:
        list[str]: コマンドの並び。
    """
    command = [
        str(sokuto_bin),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-dir",
        str(model_dir),
        "--provider",
        "cpu",
    ]
    if settings is not None:
        if settings.reference_time is not None:
            command += ["--reference-time", settings.reference_time]
        if not settings.attach_reference_time:
            command.append("--no-attach-reference-time")
    if allow_contract_v1:
        command.append("--allow-contract-v1")
    return command


@contextlib.contextmanager
def managed_server(
    sokuto_bin: Path,
    model_dir: Path,
    port: int,
    log_path: Path,
    startup_timeout_sec: float = SERVER_STARTUP_TIMEOUT_SEC,
    settings: ReferenceTimeSettings | None = None,
    allow_contract_v1: bool = False,
) -> Iterator[str]:
    """評価用のサーバーを起動し、推論の準備が済む (`GET /ready` が 200) まで待ってからベース URL を渡す。終了時にサーバーを止める。

    起動前に同じポートで応答する (`GET /health` が 200) サーバーがある場合は、
    別のモデルを測るのを避けるため、起動せずにエラーにする。
    サーバーの出力は `log_path` の末尾に追記する (続きからの実行で、前回の出力を残すため)。

    Args:
        sokuto_bin (Path): `sokuto` の実行ファイル。
        model_dir (Path): モデルのバンドルのディレクトリ。
        port (int): 待ち受けるポート。
        log_path (Path): サーバーの出力の保存先 (追記する)。
        startup_timeout_sec (float): 起動を待つ秒数の上限。
        settings (ReferenceTimeSettings | None): 起動コマンドに足す基準時刻の設定。
        allow_contract_v1 (bool): 旧構成 (契約 v1) のモデルの読み込みを許す互換フラグを足すか。

    Yields:
        str: サーバーのベース URL。

    Raises:
        RuntimeError: ポートが使われている場合、起動前にサーバーが終了した場合、または起動を待ちきれない場合。
    """
    base_url = f"http://127.0.0.1:{port}"
    if _responds(base_url):
        raise RuntimeError(f"ポート {port} で既に別のサーバーが応答しています。")
    command = server_command(
        sokuto_bin, model_dir, port, settings, allow_contract_v1=allow_contract_v1
    )
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"=== [{_now()}] サーバーを起動: {' '.join(command)} ===\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + startup_timeout_sec
            while not _is_ready(base_url):
                if process.poll() is not None:
                    raise RuntimeError(
                        f"サーバーが起動前に終了しました (終了コード {process.returncode})。"
                        f"ポート {port} を sokuto 以外のプロセスが使っている場合も、ここで終了します。"
                        f"ログ: {log_path}。"
                    )
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"サーバーが {startup_timeout_sec:.0f} 秒以内に応答しませんでした。"
                        f"ログ: {log_path}。"
                    )
                time.sleep(1.0)
            yield base_url
        finally:
            process.terminate()
            try:
                process.wait(timeout=SERVER_SHUTDOWN_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _responds(base_url: str) -> bool:
    """サーバーの `GET /health` (稼働の確認) が 200 を返すかを確かめる。接続できなければ偽とする。

    推論の準備が済んでいるかは問わない。ポートが使われているかの確認に使う。
    """
    return _get_ok(f"{base_url}/health")


def _is_ready(base_url: str) -> bool:
    """サーバーの `GET /ready` (推論の準備の確認) が 200 を返すかを確かめる。接続できなければ偽とする。"""
    return _get_ok(f"{base_url}/ready")


def _get_ok(url: str) -> bool:
    """`GET` が 200 を返すかを確かめる。接続できなければ偽とする。"""
    import httpx

    try:
        return httpx.get(url, timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def _now() -> str:
    """現在時刻 (UTC) を ISO 8601 で返す。"""
    return datetime.now(UTC).isoformat(timespec="seconds")
