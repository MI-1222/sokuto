/**
 * サーキットブレーカーの状態遷移のテスト。
 *
 * 状態 (closed / open / half_open) とイベント (要求の許可、成功、失敗、ヘルスチェックの成否、
 * reset、時間の経過) の全組み合わせを遷移表として列挙し、1 セルを 1 ケースとして検査する。
 * Python SDK (`sdk/python/tests/test_circuit_breaker.py`) と同じ遷移表を使う。
 * 時刻は差し替えた時計で進め、実際の待機は行わない。
 */

import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { CircuitBreaker, type CircuitState } from "../src/index.js";

const FAILURE_THRESHOLD = 3;
const SUCCESS_THRESHOLD = 2;
const RECOVERY_TIMEOUT_MS = 10_000;
const EPSILON_MS = 1;

/** テストから時刻を進められる時計。 */
class FakeClock {
  public now = 100_000;

  /** 現在時刻 (ミリ秒) を返す関数。 */
  readonly read = (): number => this.now;

  /** 時刻を指定ミリ秒だけ進める。 */
  advance(ms: number): void {
    this.now += ms;
  }
}

function makeBreaker(halfOpenMaxCalls = 1): { cb: CircuitBreaker; clock: FakeClock } {
  const clock = new FakeClock();
  const cb = new CircuitBreaker({
    failureThreshold: FAILURE_THRESHOLD,
    recoveryTimeoutMs: RECOVERY_TIMEOUT_MS,
    successThreshold: SUCCESS_THRESHOLD,
    halfOpenMaxCalls,
    clock: clock.read,
  });
  return { cb, clock };
}

type Setup = (cb: CircuitBreaker, clock: FakeClock) => void;

const noSetup: Setup = () => {};

const nearThreshold: Setup = (cb) => {
  for (let i = 0; i < FAILURE_THRESHOLD - 1; i++) cb.recordFailure();
};

const toOpen: Setup = (cb) => {
  for (let i = 0; i < FAILURE_THRESHOLD; i++) cb.recordFailure();
  assert.equal(cb.state, "open");
};

const toHalfOpen: Setup = (cb, clock) => {
  toOpen(cb, clock);
  clock.advance(RECOVERY_TIMEOUT_MS);
  assert.equal(cb.state, "half_open");
};

const toHalfOpenProbing: Setup = (cb, clock) => {
  toHalfOpen(cb, clock);
  assert.equal(cb.canExecute(), true);
};

const originalFetch = globalThis.fetch;

/** `fetch` を、指定したステータスを返す (null なら接続エラーを送出する) 関数に差し替える。 */
function mockFetch(status: number | null): void {
  globalThis.fetch = (async () => {
    if (status === null) throw new TypeError("fetch failed");
    return { ok: status >= 200 && status < 300, status } as Response;
  }) as typeof fetch;
}

async function healthOk(cb: CircuitBreaker): Promise<boolean> {
  mockFetch(200);
  return cb.checkHealth("http://localhost:8080");
}

async function healthNg(cb: CircuitBreaker): Promise<boolean> {
  mockFetch(null);
  return cb.checkHealth("http://localhost:8080");
}

interface TransitionCase {
  name: string;
  setup: Setup;
  event: (cb: CircuitBreaker) => unknown;
  expectedState: CircuitState;
  expectedReturn?: unknown;
}

const TRANSITION_TABLE: TransitionCase[] = [
  // 要求の許可
  { name: "closed-permit", setup: noSetup, event: (cb) => cb.canExecute(), expectedState: "closed", expectedReturn: true },
  { name: "open-permit", setup: toOpen, event: (cb) => cb.canExecute(), expectedState: "open", expectedReturn: false },
  { name: "half_open-permit", setup: toHalfOpen, event: (cb) => cb.canExecute(), expectedState: "half_open", expectedReturn: true },
  { name: "half_open_full-permit", setup: toHalfOpenProbing, event: (cb) => cb.canExecute(), expectedState: "half_open", expectedReturn: false },
  // 成功
  { name: "closed-success", setup: noSetup, event: (cb) => cb.recordSuccess(), expectedState: "closed" },
  { name: "open-success", setup: toOpen, event: (cb) => cb.recordSuccess(), expectedState: "open" },
  { name: "half_open_probing-success", setup: toHalfOpenProbing, event: (cb) => cb.recordSuccess(), expectedState: "half_open" },
  { name: "half_open_idle-success", setup: toHalfOpen, event: (cb) => cb.recordSuccess(), expectedState: "half_open" },
  // 失敗
  { name: "closed-failure", setup: noSetup, event: (cb) => cb.recordFailure(), expectedState: "closed" },
  { name: "closed_near_threshold-failure", setup: nearThreshold, event: (cb) => cb.recordFailure(), expectedState: "open" },
  { name: "open-failure", setup: toOpen, event: (cb) => cb.recordFailure(), expectedState: "open" },
  { name: "half_open_probing-failure", setup: toHalfOpenProbing, event: (cb) => cb.recordFailure(), expectedState: "open" },
  { name: "half_open_idle-failure", setup: toHalfOpen, event: (cb) => cb.recordFailure(), expectedState: "half_open" },
  // ヘルスチェックの成功
  { name: "closed-health_ok", setup: noSetup, event: healthOk, expectedState: "closed", expectedReturn: true },
  { name: "open-health_ok", setup: toOpen, event: healthOk, expectedState: "half_open", expectedReturn: true },
  { name: "half_open-health_ok", setup: toHalfOpen, event: healthOk, expectedState: "half_open", expectedReturn: true },
  // ヘルスチェックの失敗
  { name: "closed-health_ng", setup: noSetup, event: healthNg, expectedState: "closed", expectedReturn: false },
  { name: "closed_near_threshold-health_ng", setup: nearThreshold, event: healthNg, expectedState: "open", expectedReturn: false },
  { name: "open-health_ng", setup: toOpen, event: healthNg, expectedState: "open", expectedReturn: false },
  { name: "half_open-health_ng", setup: toHalfOpen, event: healthNg, expectedState: "open", expectedReturn: false },
  // reset
  { name: "closed-reset", setup: noSetup, event: (cb) => cb.reset(), expectedState: "closed" },
  { name: "open-reset", setup: toOpen, event: (cb) => cb.reset(), expectedState: "closed" },
  { name: "half_open_probing-reset", setup: toHalfOpenProbing, event: (cb) => cb.reset(), expectedState: "closed" },
];

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("サーキットブレーカーの遷移表", () => {
  for (const c of TRANSITION_TABLE) {
    it(c.name, async () => {
      const { cb, clock } = makeBreaker();
      c.setup(cb, clock);

      const returned = await c.event(cb);

      assert.equal(returned, c.expectedReturn, c.name);
      assert.equal(cb.state, c.expectedState, c.name);
    });
  }
});

describe("サーキットブレーカーの時間による遷移", () => {
  const cooldownCases: [string, number, CircuitState][] = [
    ["before", RECOVERY_TIMEOUT_MS - EPSILON_MS, "open"],
    ["exact", RECOVERY_TIMEOUT_MS, "half_open"],
    ["after", RECOVERY_TIMEOUT_MS + EPSILON_MS, "half_open"],
  ];
  for (const [name, elapsed, expected] of cooldownCases) {
    it(`クールダウンの満了の境界 (${name})`, () => {
      const { cb, clock } = makeBreaker();
      toOpen(cb, clock);
      clock.advance(elapsed);
      assert.equal(cb.state, expected);
    });
  }

  it("状態を参照しないまま満了後に結果が届いた場合も、満了を評価してから扱う", async () => {
    const { cb, clock } = makeBreaker();
    toOpen(cb, clock);
    clock.advance(RECOVERY_TIMEOUT_MS);

    // 状態を参照せずにヘルスチェックの成功を記録する。half_open の成功として 1 回数える
    assert.equal(await healthOk(cb), true);

    assert.equal(cb.canExecute(), true);
    cb.recordSuccess();
    assert.equal(cb.state, "closed");
  });

  const reclaimCases: [string, number, boolean][] = [
    ["before", RECOVERY_TIMEOUT_MS - EPSILON_MS, false],
    ["exact", RECOVERY_TIMEOUT_MS, true],
  ];
  for (const [name, elapsed, expected] of reclaimCases) {
    it(`結果が返らない試験要求の枠を recoveryTimeoutMs の経過で回収する (${name})`, () => {
      const { cb, clock } = makeBreaker();
      toHalfOpenProbing(cb, clock);
      clock.advance(elapsed);
      assert.equal(cb.canExecute(), expected);
      assert.equal(cb.state, "half_open");
    });
  }

  it("half_open での失敗で open に戻ると、クールダウンがその時点から始まる", () => {
    const { cb, clock } = makeBreaker();
    toHalfOpenProbing(cb, clock);
    clock.advance(RECOVERY_TIMEOUT_MS / 2);
    cb.recordFailure();

    clock.advance(RECOVERY_TIMEOUT_MS - EPSILON_MS);
    assert.equal(cb.state, "open");
    clock.advance(EPSILON_MS);
    assert.equal(cb.state, "half_open");
  });
});

describe("サーキットブレーカーの付随値", () => {
  it("closed での成功が連続失敗数を 0 に戻す", () => {
    const { cb, clock } = makeBreaker();
    nearThreshold(cb, clock);
    cb.recordSuccess();
    nearThreshold(cb, clock);
    assert.equal(cb.state, "closed");
    cb.recordFailure();
    assert.equal(cb.state, "open");
  });

  it("open での成功・失敗は、状態もクールダウンの起点も変えない", () => {
    const { cb, clock } = makeBreaker();
    toOpen(cb, clock);
    clock.advance(RECOVERY_TIMEOUT_MS / 2);
    cb.recordSuccess();
    cb.recordFailure();
    assert.equal(cb.state, "open");
    clock.advance(RECOVERY_TIMEOUT_MS / 2);
    assert.equal(cb.state, "half_open");
  });

  it("試験要求の無い half_open に届いた成功は、復帰に必要な成功数に数えない", () => {
    const { cb, clock } = makeBreaker();
    toHalfOpen(cb, clock);
    for (let i = 0; i < SUCCESS_THRESHOLD; i++) cb.recordSuccess();
    assert.equal(cb.state, "half_open");

    for (let i = 0; i < SUCCESS_THRESHOLD - 1; i++) {
      assert.equal(cb.canExecute(), true);
      cb.recordSuccess();
      assert.equal(cb.state, "half_open");
    }
    assert.equal(cb.canExecute(), true);
    cb.recordSuccess();
    assert.equal(cb.state, "closed");
  });

  it("試験要求の成功が枠を返し、次の試験要求を許可する", () => {
    const { cb, clock } = makeBreaker();
    toHalfOpenProbing(cb, clock);
    cb.recordSuccess();
    assert.equal(cb.canExecute(), true);
    assert.equal(cb.canExecute(), false);
  });

  it("half_open で同時に許可する試験要求は上限の件数まで", () => {
    const { cb, clock } = makeBreaker(2);
    toHalfOpen(cb, clock);
    assert.deepEqual([cb.canExecute(), cb.canExecute(), cb.canExecute()], [true, true, false]);
  });

  it("half_open から closed へ復帰した後、閾値ちょうどの失敗で初めて open になる", () => {
    const { cb, clock } = makeBreaker();
    toHalfOpen(cb, clock);
    for (let i = 0; i < SUCCESS_THRESHOLD; i++) {
      assert.equal(cb.canExecute(), true);
      cb.recordSuccess();
    }
    assert.equal(cb.state, "closed");
    nearThreshold(cb, clock);
    assert.equal(cb.state, "closed");
    cb.recordFailure();
    assert.equal(cb.state, "open");
  });

  it("open でのヘルスチェックの成功は half_open へ移すだけで、成功数には数えない", async () => {
    const { cb, clock } = makeBreaker();
    toOpen(cb, clock);
    assert.equal(await healthOk(cb), true);
    assert.equal(cb.state, "half_open");
    assert.equal(cb.canExecute(), true);
    cb.recordSuccess();
    assert.equal(cb.state, "half_open");
  });

  it("half_open でのヘルスチェックの成功は成功数に数え、試験要求の枠は返さない", async () => {
    const { cb, clock } = makeBreaker();
    toHalfOpenProbing(cb, clock);
    assert.equal(await healthOk(cb), true);
    assert.equal(cb.canExecute(), false);
    cb.recordSuccess();
    assert.equal(cb.state, "closed");
  });

  it("ヘルスチェックの応答が 2xx 以外なら失敗として扱う", async () => {
    const { cb, clock } = makeBreaker();
    toHalfOpen(cb, clock);
    mockFetch(503);
    assert.equal(await cb.checkHealth("http://localhost:8080"), false);
    assert.equal(cb.state, "open");
  });

  it("closed -> open -> half_open -> closed の代表的な経路", () => {
    const { cb, clock } = makeBreaker();
    for (let i = 0; i < FAILURE_THRESHOLD; i++) {
      assert.equal(cb.canExecute(), true);
      cb.recordFailure();
    }
    assert.equal(cb.canExecute(), false);

    clock.advance(RECOVERY_TIMEOUT_MS);
    for (let i = 0; i < SUCCESS_THRESHOLD; i++) {
      assert.equal(cb.canExecute(), true);
      cb.recordSuccess();
    }
    assert.equal(cb.state, "closed");
    assert.equal(cb.canExecute(), true);
  });

  for (const invalid of [0, -1]) {
    it(`halfOpenMaxCalls が 1 未満 (${invalid}) なら RangeError`, () => {
      assert.throws(() => new CircuitBreaker({ halfOpenMaxCalls: invalid }), {
        name: "RangeError",
        message: /halfOpenMaxCalls/,
      });
    });
  }
});
