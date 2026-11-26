"""サーキットブレーカーの状態遷移のテスト。

状態 (CLOSED / OPEN / HALF_OPEN) とイベント (要求の許可、成功、失敗、ヘルスチェックの成否、
reset、時間の経過) の全組み合わせを遷移表として列挙し、1 セルを 1 ケースとして検査する。
時刻は差し替えた時計で進め、実際の待機は行わない。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest

from sokuto.cascade import CircuitBreaker, CircuitState

FAILURE_THRESHOLD = 3
SUCCESS_THRESHOLD = 2
RECOVERY_TIMEOUT = 10.0
EPSILON = 1e-3


class FakeClock:
    """テストから時刻を進められる時計。"""

    def __init__(self, start: float = 100.0) -> None:
        """開始時刻を指定して初期化する。"""
        self.now = start

    def __call__(self) -> float:
        """現在時刻を返す。"""
        return self.now

    def advance(self, seconds: float) -> None:
        """時刻を指定秒数だけ進める。"""
        self.now += seconds


class FakeResponse:
    """`status_code` だけを持つ HTTP 応答の代用。"""

    def __init__(self, status_code: int) -> None:
        """ステータスコードを指定して初期化する。"""
        self.status_code = status_code


class FakeHttpClient:
    """`get` が固定の応答を返す、または例外を送出する HTTP クライアントの代用。"""

    def __init__(self, status_code: int | None) -> None:
        """`status_code` が `None` のとき、`get` は接続エラーを送出する。"""
        self.status_code = status_code

    async def get(self, url: str, timeout: float) -> FakeResponse:
        """固定の応答を返す。"""
        if self.status_code is None:
            raise ConnectionError("接続できません")
        return FakeResponse(self.status_code)


def fake_http_client(status_code: int | None) -> httpx.AsyncClient:
    """`FakeHttpClient` を `check_health_async` に渡せる型として返す。"""
    return cast("httpx.AsyncClient", FakeHttpClient(status_code))


def make_breaker(
    clock: FakeClock | None = None, half_open_max_calls: int = 1
) -> tuple[CircuitBreaker, FakeClock]:
    """テスト用の閾値でサーキットブレーカーを生成する。"""
    clock = clock or FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=FAILURE_THRESHOLD,
        recovery_timeout=RECOVERY_TIMEOUT,
        success_threshold=SUCCESS_THRESHOLD,
        half_open_max_calls=half_open_max_calls,
        clock=clock,
    )
    return breaker, clock


def to_open(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """閾値ちょうどの失敗で OPEN にする。"""
    for _ in range(FAILURE_THRESHOLD):
        breaker.record_failure()
    assert breaker.state == CircuitState.OPEN


def to_half_open(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """OPEN にしてクールダウンを満了させ、試験要求の無い HALF_OPEN にする。"""
    to_open(breaker, clock)
    clock.advance(RECOVERY_TIMEOUT)
    assert breaker.state == CircuitState.HALF_OPEN


def to_half_open_probing(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """HALF_OPEN にして試験要求の枠を 1 つ取る (既定の上限 1 件で満杯になる)。"""
    to_half_open(breaker, clock)
    assert breaker.can_execute() is True


def health_ok(breaker: CircuitBreaker) -> bool:
    """成功するヘルスチェックを実行する。"""
    return _run(breaker.check_health_async(fake_http_client(200)))


def health_ng(breaker: CircuitBreaker) -> bool:
    """失敗するヘルスチェックを実行する。"""
    return _run(breaker.check_health_async(fake_http_client(None)))


def _run(coro: Any) -> Any:
    """コルーチンを同期的に実行する。"""
    return asyncio.run(coro)


@dataclass(frozen=True)
class TransitionCase:
    """遷移表の 1 セル。"""

    name: str
    setup: Callable[[CircuitBreaker, FakeClock], None]
    event: Callable[[CircuitBreaker], Any]
    expected_state: CircuitState
    expected_return: Any = None


def no_setup(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """CLOSED のまま何もしない。"""


def one_failure_below_threshold(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """閾値の 1 回手前まで失敗を記録する。"""
    for _ in range(FAILURE_THRESHOLD - 1):
        breaker.record_failure()


TRANSITION_TABLE = [
    # 要求の許可
    TransitionCase(
        "closed-permit", no_setup, CircuitBreaker.can_execute, CircuitState.CLOSED, True
    ),
    TransitionCase("open-permit", to_open, CircuitBreaker.can_execute, CircuitState.OPEN, False),
    TransitionCase(
        "half_open-permit", to_half_open, CircuitBreaker.can_execute, CircuitState.HALF_OPEN, True
    ),
    TransitionCase(
        "half_open_full-permit",
        to_half_open_probing,
        CircuitBreaker.can_execute,
        CircuitState.HALF_OPEN,
        False,
    ),
    # 成功
    TransitionCase("closed-success", no_setup, CircuitBreaker.record_success, CircuitState.CLOSED),
    TransitionCase("open-success", to_open, CircuitBreaker.record_success, CircuitState.OPEN),
    TransitionCase(
        "half_open_probing-success",
        to_half_open_probing,
        CircuitBreaker.record_success,
        CircuitState.HALF_OPEN,
    ),
    TransitionCase(
        "half_open_idle-success",
        to_half_open,
        CircuitBreaker.record_success,
        CircuitState.HALF_OPEN,
    ),
    # 失敗
    TransitionCase("closed-failure", no_setup, CircuitBreaker.record_failure, CircuitState.CLOSED),
    TransitionCase(
        "closed_near_threshold-failure",
        one_failure_below_threshold,
        CircuitBreaker.record_failure,
        CircuitState.OPEN,
    ),
    TransitionCase("open-failure", to_open, CircuitBreaker.record_failure, CircuitState.OPEN),
    TransitionCase(
        "half_open_probing-failure",
        to_half_open_probing,
        CircuitBreaker.record_failure,
        CircuitState.OPEN,
    ),
    TransitionCase(
        "half_open_idle-failure",
        to_half_open,
        CircuitBreaker.record_failure,
        CircuitState.HALF_OPEN,
    ),
    # ヘルスチェックの成功
    TransitionCase("closed-health_ok", no_setup, health_ok, CircuitState.CLOSED, True),
    TransitionCase("open-health_ok", to_open, health_ok, CircuitState.HALF_OPEN, True),
    TransitionCase("half_open-health_ok", to_half_open, health_ok, CircuitState.HALF_OPEN, True),
    # ヘルスチェックの失敗
    TransitionCase("closed-health_ng", no_setup, health_ng, CircuitState.CLOSED, False),
    TransitionCase(
        "closed_near_threshold-health_ng",
        one_failure_below_threshold,
        health_ng,
        CircuitState.OPEN,
        False,
    ),
    TransitionCase("open-health_ng", to_open, health_ng, CircuitState.OPEN, False),
    TransitionCase("half_open-health_ng", to_half_open, health_ng, CircuitState.OPEN, False),
    # reset
    TransitionCase("closed-reset", no_setup, CircuitBreaker.reset, CircuitState.CLOSED),
    TransitionCase("open-reset", to_open, CircuitBreaker.reset, CircuitState.CLOSED),
    TransitionCase(
        "half_open_probing-reset", to_half_open_probing, CircuitBreaker.reset, CircuitState.CLOSED
    ),
]


@pytest.mark.parametrize("case", TRANSITION_TABLE, ids=[case.name for case in TRANSITION_TABLE])
def test_transition_table(case: TransitionCase) -> None:
    """遷移表の各セルで、イベント後の状態と戻り値が期待どおりであることを検証する。"""
    breaker, clock = make_breaker()
    case.setup(breaker, clock)

    returned = case.event(breaker)

    assert returned == case.expected_return, case.name
    assert breaker.state == case.expected_state, case.name


@pytest.mark.parametrize(
    ("elapsed", "expected_state"),
    [
        (RECOVERY_TIMEOUT - EPSILON, CircuitState.OPEN),
        (RECOVERY_TIMEOUT, CircuitState.HALF_OPEN),
        (RECOVERY_TIMEOUT + EPSILON, CircuitState.HALF_OPEN),
    ],
    ids=["before", "exact", "after"],
)
def test_cooldown_boundary(elapsed: float, expected_state: CircuitState) -> None:
    """クールダウンの満了の直前・ちょうど・直後で、OPEN から HALF_OPEN への遷移を検証する。"""
    breaker, clock = make_breaker()
    to_open(breaker, clock)

    clock.advance(elapsed)

    assert breaker.state == expected_state


def test_cooldown_expiry_is_evaluated_on_record_without_reading_state() -> None:
    """状態を参照しないまま満了後に結果が届いた場合も、満了を評価してから扱うことを検証する。"""
    breaker, clock = make_breaker()
    to_open(breaker, clock)
    clock.advance(RECOVERY_TIMEOUT)

    # 状態を参照せずにヘルスチェックの成功を記録する。HALF_OPEN の成功として 1 回数える
    assert health_ok(breaker) is True

    assert breaker.can_execute() is True
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED


@pytest.mark.parametrize(
    ("elapsed", "expected_permit"),
    [
        (RECOVERY_TIMEOUT - EPSILON, False),
        (RECOVERY_TIMEOUT, True),
    ],
    ids=["before", "exact"],
)
def test_probe_slot_is_reclaimed_after_timeout(elapsed: float, expected_permit: bool) -> None:
    """結果が返らない試験要求の枠が、recovery_timeout の経過で回収されることを検証する。"""
    breaker, clock = make_breaker()
    to_half_open_probing(breaker, clock)

    clock.advance(elapsed)

    assert breaker.can_execute() is expected_permit
    assert breaker.state == CircuitState.HALF_OPEN


def test_closed_success_resets_failure_count() -> None:
    """CLOSED での成功が連続失敗数を 0 に戻すことを検証する。"""
    breaker, clock = make_breaker()
    one_failure_below_threshold(breaker, clock)

    breaker.record_success()
    one_failure_below_threshold(breaker, clock)
    assert breaker.state == CircuitState.CLOSED

    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN


def test_open_ignores_results_and_keeps_cooldown_start() -> None:
    """OPEN での成功・失敗が、状態もクールダウンの起点も変えないことを検証する。"""
    breaker, clock = make_breaker()
    to_open(breaker, clock)

    clock.advance(RECOVERY_TIMEOUT / 2)
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN

    clock.advance(RECOVERY_TIMEOUT / 2)
    assert breaker.state == CircuitState.HALF_OPEN


def test_half_open_idle_results_do_not_count() -> None:
    """試験要求の無い HALF_OPEN に届いた成功は、復帰に必要な成功数に数えないことを検証する。"""
    breaker, clock = make_breaker()
    to_half_open(breaker, clock)

    for _ in range(SUCCESS_THRESHOLD):
        breaker.record_success()
    assert breaker.state == CircuitState.HALF_OPEN

    for _ in range(SUCCESS_THRESHOLD - 1):
        assert breaker.can_execute() is True
        breaker.record_success()
        assert breaker.state == CircuitState.HALF_OPEN

    assert breaker.can_execute() is True
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED


def test_half_open_probe_success_releases_slot() -> None:
    """試験要求の成功が枠を返し、次の試験要求を許可することを検証する。"""
    breaker, clock = make_breaker()
    to_half_open_probing(breaker, clock)

    breaker.record_success()

    assert breaker.can_execute() is True
    assert breaker.can_execute() is False


def test_half_open_max_calls_limits_concurrent_probes() -> None:
    """HALF_OPEN で同時に許可する試験要求が上限の件数までであることを検証する。"""
    breaker, clock = make_breaker(half_open_max_calls=2)
    to_half_open(breaker, clock)

    assert [breaker.can_execute() for _ in range(3)] == [True, True, False]


def test_recovery_resets_failure_count() -> None:
    """HALF_OPEN から CLOSED へ復帰した後、閾値ちょうどの失敗で初めて OPEN になることを検証する。"""
    breaker, clock = make_breaker()
    to_half_open(breaker, clock)
    for _ in range(SUCCESS_THRESHOLD):
        assert breaker.can_execute() is True
        breaker.record_success()
    assert breaker.state == CircuitState.CLOSED

    one_failure_below_threshold(breaker, clock)
    assert breaker.state == CircuitState.CLOSED
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN


def test_half_open_failure_restarts_cooldown() -> None:
    """HALF_OPEN での失敗で OPEN に戻ったとき、クールダウンがその時点から始まることを検証する。"""
    breaker, clock = make_breaker()
    to_half_open_probing(breaker, clock)
    clock.advance(RECOVERY_TIMEOUT / 2)
    breaker.record_failure()

    clock.advance(RECOVERY_TIMEOUT - EPSILON)
    assert breaker.state == CircuitState.OPEN
    clock.advance(EPSILON)
    assert breaker.state == CircuitState.HALF_OPEN


def test_health_ok_in_open_starts_fresh_half_open() -> None:
    """OPEN でのヘルスチェックの成功は HALF_OPEN へ移すだけで、成功数には数えないことを検証する。"""
    breaker, clock = make_breaker()
    to_open(breaker, clock)

    assert health_ok(breaker) is True
    assert breaker.state == CircuitState.HALF_OPEN

    assert breaker.can_execute() is True
    breaker.record_success()
    assert breaker.state == CircuitState.HALF_OPEN


def test_health_ok_in_half_open_counts_without_releasing_slot() -> None:
    """HALF_OPEN でのヘルスチェックの成功が、成功数に数えられ、試験要求の枠は返さないことを検証する。"""
    breaker, clock = make_breaker()
    to_half_open_probing(breaker, clock)

    assert health_ok(breaker) is True
    assert breaker.can_execute() is False

    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED


def test_health_check_non_200_is_failure() -> None:
    """ヘルスチェックの応答が 200 以外の場合に失敗として扱うことを検証する。"""
    breaker, clock = make_breaker()
    to_half_open(breaker, clock)

    result = _run(breaker.check_health_async(fake_http_client(503)))

    assert result is False
    assert breaker.state == CircuitState.OPEN


def test_representative_recovery_path() -> None:
    """CLOSED → OPEN → HALF_OPEN → CLOSED の代表的な経路を検証する。"""
    breaker, clock = make_breaker()
    assert breaker.can_execute() is True

    for _ in range(FAILURE_THRESHOLD):
        assert breaker.can_execute() is True
        breaker.record_failure()
    assert breaker.can_execute() is False

    clock.advance(RECOVERY_TIMEOUT)
    for _ in range(SUCCESS_THRESHOLD):
        assert breaker.can_execute() is True
        breaker.record_success()

    assert breaker.state == CircuitState.CLOSED
    assert breaker.can_execute() is True


@pytest.mark.parametrize("invalid", [0, -1], ids=["zero", "negative"])
def test_half_open_max_calls_must_be_positive(invalid: int) -> None:
    """half_open_max_calls が 1 未満のときに ValueError を送出することを検証する。"""
    with pytest.raises(ValueError, match="half_open_max_calls"):
        CircuitBreaker(half_open_max_calls=invalid)
