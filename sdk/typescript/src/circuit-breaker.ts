/**
 * サーキットブレーカーおよび高可用性フェイルオープン機構モジュール。
 *
 * sokuto サーバーの障害、過負荷、タイムアウトを検知した際に
 * System 1 へのアクセスを遮断して System 2 へ即時フェイルオープンする。
 * 遮断はクールダウンの満了で解除を試みる (half_open へ移る)。`checkHealth()` を呼ぶと、
 * ヘルスチェックエンドポイント (/ready) の結果で、クールダウンを待たずに解除を試みる。
 * SDK のカスケードクライアントは `checkHealth()` を呼ばないため、使う場合は呼び出し側で定期的に呼ぶ。
 */

export type CircuitState = "closed" | "open" | "half_open";

/**
 * System 1 通信を保護するインメモリサーキットブレーカー。
 *
 * 呼び出し側は、要求の前に `canExecute()` で許可を得て、結果を `recordSuccess()` または
 * `recordFailure()` で返す。状態ごとの扱いは次のとおり。
 *
 * - closed: 要求を常に許可する。成功で連続失敗数を 0 に戻し、連続失敗数が
 *   `failureThreshold` に達したら open へ遷移する。
 * - open: 要求を拒否する。届いた結果は遮断前の要求の遅れた応答として無視する。
 *   `recoveryTimeoutMs` の経過、またはヘルスチェックの成功で half_open へ遷移する。
 * - half_open: 同時に `halfOpenMaxCalls` 件まで試験要求を許可する。試験要求が
 *   `successThreshold` 回連続で成功したら closed、1 回でも失敗したら open へ遷移する。
 *   試験中の要求が無いときに届いた結果は、遮断前の要求の遅れた応答として無視する。
 *
 * 結果が返らない試験要求 (中断や、許可後の例外) の枠は、許可から `recoveryTimeoutMs` が
 * 経過した時点で回収する。どの要求の結果かは区別しないため、結果は許可の古い順に
 * 枠を返すものとして扱う。
 */
export class CircuitBreaker {
  /** open へ遷移する連続失敗回数閾値。 */
  public readonly failureThreshold: number;
  /** open から half_open へ移行するまでのクールダウン (ミリ秒)。試験要求の枠の回収にも使う。 */
  public readonly recoveryTimeoutMs: number;
  /** half_open から closed へ復帰するために必要な連続成功回数。 */
  public readonly successThreshold: number;
  /** half_open で同時に許可する試験要求の上限件数。 */
  public readonly halfOpenMaxCalls: number;
  private readonly clock: () => number;

  private _state: CircuitState = "closed";
  private _consecutiveFailures = 0;
  private _consecutiveSuccesses = 0;
  private _lastStateChange: number;
  /** half_open で結果を待っている試験要求の許可時刻 (古い順)。 */
  private _probeGrantTimes: number[] = [];

  /**
   * サーキットブレーカーを初期化する。
   *
   * @param options 設定オプション。
   * @param options.failureThreshold 連続失敗許容回数 (既定 5)。
   * @param options.recoveryTimeoutMs クールダウン (ミリ秒、既定 10000)。
   * @param options.successThreshold 復帰に必要な連続成功回数 (既定 2)。
   * @param options.halfOpenMaxCalls half_open で同時に許可する試験要求の上限件数 (既定 1)。
   * @param options.clock 現在時刻 (ミリ秒) を返す関数 (既定 `Date.now`)。テストで時刻を差し替えるために使う。
   * @throws {RangeError} `halfOpenMaxCalls` が 1 未満の場合。
   */
  constructor(options?: {
    failureThreshold?: number;
    recoveryTimeoutMs?: number;
    successThreshold?: number;
    halfOpenMaxCalls?: number;
    clock?: () => number;
  }) {
    const halfOpenMaxCalls = options?.halfOpenMaxCalls ?? 1;
    if (halfOpenMaxCalls < 1) {
      throw new RangeError(
        `halfOpenMaxCalls は 1 以上を指定する必要があります: ${halfOpenMaxCalls}`,
      );
    }

    this.failureThreshold = options?.failureThreshold ?? 5;
    this.recoveryTimeoutMs = options?.recoveryTimeoutMs ?? 10000;
    this.successThreshold = options?.successThreshold ?? 2;
    this.halfOpenMaxCalls = halfOpenMaxCalls;
    this.clock = options?.clock ?? Date.now;
    this._lastStateChange = this.clock();
  }

  /**
   * 現在のサーキット状態を取得する。クールダウン経過時は half_open に遷移してから返す。
   */
  get state(): CircuitState {
    this.applyElapsedTime(this.clock());
    return this._state;
  }

  /**
   * System 1 を呼び出してよいかどうかを判定する。
   *
   * half_open で許可した場合は試験要求の枠を 1 つ消費する。許可を得た呼び出し側は、
   * 結果を必ず `recordSuccess()` または `recordFailure()` で返すこと。
   *
   * @returns closed のとき true。half_open では試験要求の枠が空いていれば true。
   *   open のときと、half_open で枠が満杯のときは false。
   */
  canExecute(): boolean {
    const now = this.clock();
    this.applyElapsedTime(now);
    switch (this._state) {
      case "closed":
        return true;
      case "open":
        return false;
      case "half_open":
        if (this._probeGrantTimes.length >= this.halfOpenMaxCalls) {
          return false;
        }
        this._probeGrantTimes.push(now);
        return true;
      default:
        return assertNever(this._state);
    }
  }

  /**
   * System 1 呼び出しの成功を記録し、必要に応じて closed へ復帰する。
   */
  recordSuccess(): void {
    this.record(true, false);
  }

  /**
   * System 1 呼び出しの失敗を記録し、閾値到達時に open へ遮断する。
   */
  recordFailure(): void {
    this.record(false, false);
  }

  /**
   * サーキットブレーカーを closed 状態へ強制リセットする。
   */
  reset(): void {
    this.transition("closed", this.clock());
  }

  /**
   * サーバーの /ready エンドポイントへヘルスチェックを行い、結果を記録する。
   *
   * ヘルスチェックは `canExecute()` の許可を必要とせず、試験要求の枠も消費しない。
   * 結果の扱いは状態によって異なる。
   *
   * - 成功: closed では連続失敗数を 0 に戻す。open ではクールダウンを待たずに
   *   half_open へ移す (成功数には数えない)。half_open では成功 1 回として数える。
   * - 失敗: closed では失敗 1 回として数える。open では無視する。half_open では open へ戻す。
   *
   * @param baseUrl sokuto サーバーの URL。
   * @param timeoutMs タイムアウト (ミリ秒)。
   * @returns 2xx の応答が返れば true。
   */
  async checkHealth(baseUrl: string, timeoutMs = 1000): Promise<boolean> {
    let healthy = false;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const url = `${baseUrl.replace(/\/+$/, "")}/ready`;
      const resp = await fetch(url, { signal: controller.signal });
      healthy = resp.ok;
    } catch {
      // 通信失敗
      healthy = false;
    } finally {
      clearTimeout(timer);
    }

    this.record(healthy, true);
    return healthy;
  }

  /**
   * 要求またはヘルスチェックの結果を、現在の状態に応じて反映する。
   *
   * @param succeeded 成功したか。
   * @param isHealthCheck ヘルスチェックの結果か。false のときは `canExecute()` で許可した要求の結果として扱う。
   */
  private record(succeeded: boolean, isHealthCheck: boolean): void {
    const now = this.clock();
    this.applyElapsedTime(now);
    switch (this._state) {
      case "closed":
        if (succeeded) {
          this._consecutiveFailures = 0;
          return;
        }
        this._consecutiveFailures++;
        if (this._consecutiveFailures >= this.failureThreshold) {
          this.transition("open", now);
        }
        return;
      case "open":
        // 遮断中は要求を許可しないため、届いた要求の結果は遮断前の要求の遅れた応答である。
        if (succeeded && isHealthCheck) {
          this.transition("half_open", now);
        }
        return;
      case "half_open":
        if (!isHealthCheck) {
          if (this._probeGrantTimes.length === 0) {
            // 試験中の要求が無いため、遮断前の要求の遅れた応答として無視する。
            return;
          }
          this._probeGrantTimes.shift();
        }
        if (!succeeded) {
          this.transition("open", now);
          return;
        }
        this._consecutiveSuccesses++;
        if (this._consecutiveSuccesses >= this.successThreshold) {
          this.transition("closed", now);
        }
        return;
      default:
        assertNever(this._state);
    }
  }

  /**
   * 時間の経過で起きる遷移と、試験要求の枠の回収を行う。
   *
   * @param now 現在時刻 (ミリ秒)。
   */
  private applyElapsedTime(now: number): void {
    if (
      this._state === "open" &&
      now - this._lastStateChange >= this.recoveryTimeoutMs
    ) {
      this.transition("half_open", now);
    } else if (this._state === "half_open") {
      while (
        this._probeGrantTimes.length > 0 &&
        now - this._probeGrantTimes[0] >= this.recoveryTimeoutMs
      ) {
        this._probeGrantTimes.shift();
      }
    }
  }

  /**
   * 状態を遷移させ、状態に付随する値をすべて初期化する。
   *
   * @param newState 遷移先の状態。
   * @param now 現在時刻 (ミリ秒)。
   */
  private transition(newState: CircuitState, now: number): void {
    this._state = newState;
    this._lastStateChange = now;
    this._consecutiveFailures = 0;
    this._consecutiveSuccesses = 0;
    this._probeGrantTimes = [];
  }
}

/**
 * 到達しないはずの分岐で呼び、未処理の状態をコンパイルエラーにする。
 *
 * @param value 網羅済みであれば `never` 型になる値。
 * @throws {Error} 実行時に到達した場合。
 */
function assertNever(value: never): never {
  throw new Error(`未処理の状態です: ${String(value)}`);
}
