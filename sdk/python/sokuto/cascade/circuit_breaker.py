"""サーキットブレーカーおよび高可用性フェイルオープン機構モジュール。

sokuto サーバーの障害、過負荷、タイムアウトを検知した際に
System 1 への無駄なアクセスを遮断し、System 2 へ即時フェイルオープンする。
遮断はクールダウンの満了で解除を試みる (HALF_OPEN へ移る)。`check_health_async()` を呼ぶと、
ヘルスチェックエンドポイント (/ready) の結果で、クールダウンを待たずに解除を試みる。
SDK のカスケードクライアントは `check_health_async()` を呼ばないため、使う場合は呼び出し側で定期的に呼ぶ。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, assert_never

if TYPE_CHECKING:
    import httpx


class CircuitState(StrEnum):
    """サーキットブレーカーの動作状態。"""

    CLOSED = "closed"  # 正常稼働: System 1 へリクエストを通す
    OPEN = "open"  # 障害遮断: System 1 をバイパスして System 2 へフェイルオープン
    HALF_OPEN = "half_open"  # 復帰試験: 上限件数までの試験リクエストで回復を確認


class CircuitBreaker:
    """System 1 通信を保護するインメモリサーキットブレーカー。

    呼び出し側は、要求の前に `can_execute()` で許可を得て、結果を `record_success()` または
    `record_failure()` で返す。状態ごとの扱いは次のとおり。

    - CLOSED: 要求を常に許可する。成功で連続失敗数を 0 に戻し、連続失敗数が
      `failure_threshold` に達したら OPEN へ遷移する。
    - OPEN: 要求を拒否する。届いた結果は遮断前の要求の遅れた応答として無視する。
      `recovery_timeout` の経過、またはヘルスチェックの成功で HALF_OPEN へ遷移する。
    - HALF_OPEN: 同時に `half_open_max_calls` 件まで試験要求を許可する。試験要求が
      `success_threshold` 回連続で成功したら CLOSED、1 回でも失敗したら OPEN へ遷移する。
      試験中の要求が無いときに届いた結果は、遮断前の要求の遅れた応答として無視する。

    結果が返らない試験要求 (取り消しや、許可後の例外) の枠は、許可から
    `recovery_timeout` が経過した時点で回収する。どの要求の結果かは区別しないため、
    結果は許可の古い順に枠を返すものとして扱う。

    Attributes:
        failure_threshold (int): OPEN へ遷移する連続失敗回数閾値。
        recovery_timeout (float): OPEN から HALF_OPEN へ移行するまでのクールダウン秒数。
            HALF_OPEN で結果が返らない試験要求の枠を回収するまでの秒数にも使う。
        success_threshold (int): HALF_OPEN から CLOSED へ復帰するために必要な連続成功回数。
        half_open_max_calls (int): HALF_OPEN で同時に許可する試験要求の上限件数。
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 10.0,
        success_threshold: int = 2,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """サーキットブレーカーを初期化する。

        Args:
            failure_threshold (int): 連続失敗許容回数。
            recovery_timeout (float): クールダウン秒数。
            success_threshold (int): 復帰に必要な連続成功回数。
            half_open_max_calls (int): HALF_OPEN で同時に許可する試験要求の上限件数。
            clock (Callable[[], float]): 単調増加する現在時刻 (秒) を返す関数。
                テストで時刻を差し替えるために使う。

        Raises:
            ValueError: `half_open_max_calls` が 1 未満の場合。
        """
        if half_open_max_calls < 1:
            raise ValueError(
                f"half_open_max_calls は 1 以上を指定する必要があります: {half_open_max_calls}"
            )

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_state_change = self._clock()
        # HALF_OPEN で結果を待っている試験要求の許可時刻 (古い順)。
        self._probe_grant_times: deque[float] = deque()
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        """現在のサーキット状態を取得する。クールダウン経過時は HALF_OPEN に遷移してから返す。"""
        with self._lock:
            self._apply_elapsed_time_locked(self._clock())
            return self._state

    def can_execute(self) -> bool:
        """System 1 を呼び出してよいかどうかを判定する。

        HALF_OPEN で許可した場合は試験要求の枠を 1 つ消費する。許可を得た呼び出し側は、
        結果を必ず `record_success()` または `record_failure()` で返すこと。

        Returns:
            bool: CLOSED のとき True。HALF_OPEN では試験要求の枠が空いていれば True。
                OPEN のときと、HALF_OPEN で枠が満杯のときは False。
        """
        with self._lock:
            now = self._clock()
            self._apply_elapsed_time_locked(now)
            match self._state:
                case CircuitState.CLOSED:
                    return True
                case CircuitState.OPEN:
                    return False
                case CircuitState.HALF_OPEN:
                    if len(self._probe_grant_times) >= self.half_open_max_calls:
                        return False
                    self._probe_grant_times.append(now)
                    return True
                case _:
                    assert_never(self._state)

    def record_success(self) -> None:
        """System 1 呼び出しの成功を記録し、必要に応じて CLOSED へ復帰する。"""
        self._record(succeeded=True, is_health_check=False)

    def record_failure(self) -> None:
        """System 1 呼び出しの失敗を記録し、閾値到達時に OPEN へ遮断する。"""
        self._record(succeeded=False, is_health_check=False)

    def reset(self) -> None:
        """サーキットブレーカーを CLOSED 状態へ強制リセットする。"""
        with self._lock:
            self._transition_locked(CircuitState.CLOSED, self._clock())

    async def check_health_async(
        self,
        http_client: httpx.AsyncClient,
        ready_endpoint: str = "/ready",
        timeout: float = 1.0,
    ) -> bool:
        """sokuto-server の /ready エンドポイントへヘルスチェックを行い、結果を記録する。

        ヘルスチェックは `can_execute()` の許可を必要とせず、試験要求の枠も消費しない。
        結果の扱いは状態によって異なる。

        - 成功: CLOSED では連続失敗数を 0 に戻す。OPEN ではクールダウンを待たずに
          HALF_OPEN へ移す (成功数には数えない)。HALF_OPEN では成功 1 回として数える。
        - 失敗: CLOSED では失敗 1 回として数える。OPEN では無視する。HALF_OPEN では OPEN へ戻す。

        Args:
            http_client (httpx.AsyncClient): 非同期 HTTP クライアント。
            ready_endpoint (str): ヘルスチェックパス。
            timeout (float): ヘルスチェックのタイムアウト秒数。

        Returns:
            bool: ステータスコード 200 が返れば True。
        """
        try:
            resp = await http_client.get(ready_endpoint, timeout=timeout)
            healthy = resp.status_code == 200
        except Exception:
            healthy = False

        self._record(succeeded=healthy, is_health_check=True)
        return healthy

    def _record(self, *, succeeded: bool, is_health_check: bool) -> None:
        """要求またはヘルスチェックの結果を、現在の状態に応じて反映する。

        Args:
            succeeded (bool): 成功したか。
            is_health_check (bool): ヘルスチェックの結果か。False のときは `can_execute()`
                で許可した要求の結果として扱う。
        """
        with self._lock:
            now = self._clock()
            self._apply_elapsed_time_locked(now)
            match self._state:
                case CircuitState.CLOSED:
                    if succeeded:
                        self._consecutive_failures = 0
                        return
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= self.failure_threshold:
                        self._transition_locked(CircuitState.OPEN, now)
                case CircuitState.OPEN:
                    # 遮断中は要求を許可しないため、届いた要求の結果は遮断前の要求の遅れた応答である。
                    if succeeded and is_health_check:
                        self._transition_locked(CircuitState.HALF_OPEN, now)
                case CircuitState.HALF_OPEN:
                    if not is_health_check:
                        if not self._probe_grant_times:
                            # 試験中の要求が無いため、遮断前の要求の遅れた応答として無視する。
                            return
                        self._probe_grant_times.popleft()
                    if not succeeded:
                        self._transition_locked(CircuitState.OPEN, now)
                        return
                    self._consecutive_successes += 1
                    if self._consecutive_successes >= self.success_threshold:
                        self._transition_locked(CircuitState.CLOSED, now)
                case _:
                    assert_never(self._state)

    def _apply_elapsed_time_locked(self, now: float) -> None:
        """時間の経過で起きる遷移と、試験要求の枠の回収を行う。ロックを保持して呼ぶ。

        Args:
            now (float): 現在時刻 (秒)。
        """
        if (
            self._state == CircuitState.OPEN
            and (now - self._last_state_change) >= self.recovery_timeout
        ):
            self._transition_locked(CircuitState.HALF_OPEN, now)
        elif self._state == CircuitState.HALF_OPEN:
            while (
                self._probe_grant_times
                and (now - self._probe_grant_times[0]) >= self.recovery_timeout
            ):
                self._probe_grant_times.popleft()

    def _transition_locked(self, new_state: CircuitState, now: float) -> None:
        """状態を遷移させ、状態に付随する値をすべて初期化する。ロックを保持して呼ぶ。

        Args:
            new_state (CircuitState): 遷移先の状態。
            now (float): 現在時刻 (秒)。
        """
        self._state = new_state
        self._last_state_change = now
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._probe_grant_times.clear()
