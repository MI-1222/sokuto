"""System One 互換の他実装へ同じ Choice の問題を送り、日本語での精度・較正・順序・遅延を比べるモジュール。

問題セット (`eval.external.external_sets`) を評価項目の JSONL に書き出し、それを各実装へ送って記録し、記録から指標を集計する。
同じ項目のファイルを全実装に送るため、問題、件数、指標の定義がそろう。

対応する接続先は次のとおり。

    - `sokuto`: 手元の `sokuto serve` (`POST /v1/systemone`)。
    - `laya`: 手元の Laya の HTTP サーバー (`laya-serve`、`POST /v1/systemone`)。
      チェックポイント名 (`multilingual` など) を `--model` で必ず指定する。省略すると、Laya が別のエンジンを選ぶ場合があるため。
    - `workers-ai`: Cloudflare Workers AI の Clef 系 (`clef`、`clef-flash`、`clef-omni`)。
      アカウントの ID と API トークンは、環境変数 `CLOUDFLARE_ACCOUNT_ID` と `CLOUDFLARE_AUTH_TOKEN` から読む。

Jev (TypeSafe) と Gemini Decision 1 の接続先は持たない。どちらも、規約で結果の公表の可否を確かめられず、実測しないと決めたためである。
加える場合は、`EndpointSpec` の種類と、`build_request`、`resolve_url`、`build_headers`、`unwrap_response` を足す。

問い合わせの関数は、`eval.harness.query` の `QueryFn` の型 (`(HTTP ステータス, 本文)` を返す) にそろえる。
同じモジュールの `http_query_fn` は、パスが `/v1/systemone` に固定で、ヘッダーと応答の包みを扱えないため使わない。

確率は、応答の `probabilities` を候補のキーから元のラベルに戻して集計する。予測は最大の確率の候補 (同率なら提示の順で先の候補)、
確信度はその確率とし、応答の `choice` と `confidence` は使わない。どちらも実装ごとに定義が違うためである。

記録 (`records.jsonl`) には、送った本文と応答の本文を残す。データセットの発話を含むため、公開のリポジトリに置かない。
API トークンは、記録にも出力にも残さない。Workers AI の URL はアカウントの ID を含むため、記録しない。

使い方は次のとおり。
    ```bash
    # 問題を作る (出力先が既にあるとエラーにする)。
    uv run python -m eval.external.compare_external build --set e2 --output runs/eval/compare/e2.jsonl
    uv run python -m eval.external.compare_external build --set e2 --variant order --output runs/eval/compare/e2_order.jsonl
    # 送って記録する。
    uv run python -m eval.external.compare_external run --items runs/eval/compare/e2.jsonl \\
        --endpoint sokuto --base-url http://127.0.0.1:18080 --output-dir runs/eval/compare/sokuto_e2
    uv run python -m eval.external.compare_external run --items runs/eval/compare/e2.jsonl \\
        --endpoint workers-ai --model clef-flash --limit 10 --output-dir runs/eval/compare/clef_flash_trial
    # 集計する。
    uv run python -m eval.external.compare_external summarize --reference sokuto \\
        --records runs/eval/compare/sokuto_e2/records.jsonl runs/eval/compare/laya_e2/records.jsonl \\
        --output runs/eval/compare/summary_e2.json
    # 遅延を測る。
    uv run python -m eval.external.compare_external latency --items runs/eval/compare/e2.jsonl --item-id e2-000 \\
        --endpoint sokuto --base-url http://127.0.0.1:18080 --output runs/eval/compare/latency_sokuto.json
    # 手元のサーバーを起動して負荷をかけ、メモリ・CPU 時間・スループットを測る (`eval.external.external_load`)。
    # 起動のコマンドは `--` の後に書く。ほかのサーバーは止めておく。
    uv run python -m eval.external.compare_external load --items runs/eval/compare/e2.jsonl runs/eval/compare/e1ja.jsonl \\
        --long-items runs/eval/compare/latency.jsonl --long-item-id lat-long \\
        --endpoint sokuto --base-url http://127.0.0.1:18090 --label sokuto-t2-p1t4 \\
        --output-dir runs/eval/compare/load/sokuto-t2-p1t4-r1 -- \\
        ../target/release/sokuto serve --port 18090 --model-dir ../models/modernbert-310m-int8 \\
        --pool-size 1 --intra-threads 4 --allow-contract-v1
    # 複数回の結果を、構成ごとに中央値・最小・最大にまとめる。
    uv run python -m eval.external.compare_external load-summary \\
        --results runs/eval/compare/load/*/result.json --output runs/eval/compare/load_summary.json
    ```
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from common.exit_codes import EXIT_SUCCESS, UsageError, exit_usage_error
from eval.external.external_load import (
    DEFAULT_AFTER_WAIT_SEC,
    DEFAULT_IDLE_WAIT_SEC,
    DEFAULT_LOAD_CONCURRENCY,
    DEFAULT_LOAD_WARMUP,
    DEFAULT_LONG_REPEATS,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_STARTUP_TIMEOUT_SEC,
    LoadPlan,
    aggregate_load_results,
    build_replica_targets,
    run_load,
)
from eval.external.external_metrics import (
    REFERENCE_SMOOTH_ECE_BANDWIDTH,
    equal_width_ece,
    holm_adjust,
    multiclass_brier,
    signed_calibration_error,
    smooth_ece,
    summarize_latency,
    total_variation_distance,
    wilson_interval,
)
from eval.external.external_sets import (
    E1JA_ORDER_QUESTIONS,
    E1JA_SHIFTS,
    E2_SHIFTS,
    KEY_STYLES,
    SET_NAMES,
    ChoiceProblem,
    build_e1_problems,
    build_e1ja_problems,
    build_e2_problems,
    build_order_problems,
    load_banking77_ja,
    load_massive_descriptions,
    load_massive_rows,
)
from eval.harness.collect_model_outputs import EvalItem, load_items
from eval.harness.query import SYSTEMONE_PATH, QueryFn
from eval.harness.significance import bootstrap_interval, mcnemar_test

ENDPOINT_KINDS: tuple[str, ...] = ("sokuto", "laya", "workers-ai")
"""接続先の種類の一覧。"""

LOCAL_ENDPOINT_KINDS: tuple[str, ...] = ("sokuto", "laya")
"""手元で起動して負荷の測定 (`load`) ができる接続先の種類。"""

LOCAL_READY_PATHS: dict[str, str] = {"sokuto": "/ready", "laya": "/health"}
"""接続先の種類ごとの、準備の確認の既定のパス。Laya はモデルを読み込んでから待ち受けを始める。"""

WORKERS_AI_MODELS: tuple[str, ...] = ("clef", "clef-flash", "clef-omni")
"""Workers AI で呼べる Clef 系のモデル名。リクエストの `model` と URL の末尾に使う。"""

WORKERS_AI_URL_TEMPLATE = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/{model}"
"""Workers AI の Run API の URL。"""

CLOUDFLARE_ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
"""Workers AI のアカウントの ID を読む環境変数。"""

CLOUDFLARE_TOKEN_ENV = "CLOUDFLARE_AUTH_TOKEN"
"""Workers AI の API トークンを読む環境変数。"""

QUESTION_ID = "q"
"""1 リクエストに入れる質問の ID。"""

RETRY_STATUSES: frozenset[int] = frozenset({0, 429, 500, 502, 503, 504})
"""再送する HTTP ステータス。0 は接続の失敗を表す。"""

DEFAULT_MAX_RETRIES = 5
"""再送の回数の上限の既定値。"""

DEFAULT_INITIAL_WAIT_SEC = 2.0
"""最初の再送までの待ち時間の既定値 (秒)。再送のたびに 2 倍にする。"""

DEFAULT_TIMEOUT_SEC = 60.0
"""リクエストのタイムアウトの既定値 (秒)。"""

PROBABILITY_SUM_TOLERANCE = 1e-2
"""応答の確率の和と 1 の差の許容幅。超えた応答は失敗として扱う。"""

DEFAULT_BOOTSTRAP_RESAMPLES = 5000
"""符号付き較正誤差のブートストラップ区間の再標本の数。"""

DEFAULT_LATENCY_WARMUP = 10
"""遅延の測定の前に送る、ウォームアップの回数の既定値。"""

DEFAULT_LATENCY_REPEATS = 50
"""遅延の測定の回数の既定値。"""

DEFAULT_BANKING77_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "benchmarks"
    / "banking77_ja_test.jsonl"
)
"""Banking77-ja の発話の既定のパス。実行したディレクトリによらず、`train/data/benchmarks/` を指す。"""

ECE_BIN_COUNTS: tuple[int, ...] = (10, 15)
"""参考に併記する等幅ビンの ECE の区間の数。15 は Laya の公称値と同じである。"""

PROGRESS_INTERVAL = 50
"""進捗を標準エラーに出す間隔 (件数)。"""


@dataclass(frozen=True)
class EndpointSpec:
    """接続先の指定。

    Attributes:
        kind (str): 接続先の種類 (`ENDPOINT_KINDS` のいずれか)。
        model (str | None): モデルの指定。`laya` はチェックポイント名 (必須)、
            `workers-ai` は `WORKERS_AI_MODELS` のいずれか (必須)、`sokuto` は指定しない。
        base_url (str | None): 手元のサーバーのベース URL。`sokuto` と `laya` で必須とする。
    """

    kind: str
    model: str | None = None
    base_url: str | None = None

    def validate(self) -> None:
        """指定の組み合わせを検証する。

        Raises:
            ValueError: 種類が未知、必須の値が無い、`sokuto` にモデルを指定した、
                `workers-ai` のモデルが未知、または `workers-ai` にベース URL を指定した場合。
        """
        if self.kind not in ENDPOINT_KINDS:
            raise UsageError(f"未知の接続先です: {self.kind}。")
        if self.kind in ("sokuto", "laya") and not self.base_url:
            raise UsageError(f"{self.kind} にはベース URL が必要です。")
        if self.kind == "sokuto" and self.model is not None:
            raise UsageError("sokuto にはモデルを指定しません。")
        if self.kind == "laya" and not self.model:
            raise UsageError(
                "laya にはチェックポイント名 (multilingual など) が必要です。"
            )
        if self.kind == "workers-ai":
            if self.model not in WORKERS_AI_MODELS:
                raise UsageError(
                    f"workers-ai のモデルは {list(WORKERS_AI_MODELS)} のいずれかです: {self.model}。"
                )
            if self.base_url is not None:
                raise UsageError("workers-ai にはベース URL を指定しません。")

    @property
    def name(self) -> str:
        """記録と集計に使う接続先の名前。モデルがあれば `<種類>:<モデル>` とする。"""
        return self.kind if self.model is None else f"{self.kind}:{self.model}"


@dataclass(frozen=True)
class QueryAttempt:
    """再送を含めた 1 回の問い合わせの結果。

    Attributes:
        status_code (int): 最後の応答の HTTP ステータス。接続に失敗した場合は 0。
        body (Any): 最後の応答の本文 (Workers AI の包みは外した値)。JSON でなければ None。
        attempts (int): 送った回数 (1 以上)。
        latency_ms (float): 最後の 1 回の所要時間 (ミリ秒)。
    """

    status_code: int
    body: Any
    attempts: int
    latency_ms: float


@dataclass(frozen=True)
class ParsedChoice:
    """Choice の応答の解析の結果。

    Attributes:
        probabilities (dict[str, float] | None): 候補のキーから確率への対応。和が 1 になるよう割った値。失敗なら None。
        probability_sum (float | None): 割る前の確率の和。確率を読めなかった場合は None。
        response_model (str | None): 応答の `model`。
        input_tokens (int | None): 応答の `usage.input_tokens`。
        error (str): 失敗の理由。成功なら空文字。
    """

    probabilities: dict[str, float] | None
    probability_sum: float | None
    response_model: str | None
    input_tokens: int | None
    error: str = ""


@dataclass(frozen=True)
class ChoiceOutcome:
    """1 件の成功した記録を、元のラベルの上の確率に戻したもの。

    Attributes:
        item_id (str): 評価項目の識別子。
        repeat (int): 同じ項目を送った回の番号 (0 始まり)。
        set_name (str): 問題セットの名前。
        base_problem_id (str | None): 巡回シフトの元の問題の識別子。順序の評価の項目でなければ None。
        shift (int | None): 巡回シフトの幅。順序の評価の項目でなければ None。
        option_labels (tuple[str, ...]): 提示の順のラベル。
        gold_label (str): 正解のラベル。
        probabilities (dict[str, float]): ラベルから確率への対応。
    """

    item_id: str
    repeat: int
    set_name: str
    base_problem_id: str | None
    shift: int | None
    option_labels: tuple[str, ...]
    gold_label: str
    probabilities: dict[str, float]

    @property
    def predicted_label(self) -> str:
        """最大の確率の候補のラベル。同率なら提示の順で先の候補。"""
        return max(self.option_labels, key=lambda label: self.probabilities[label])

    @property
    def confidence(self) -> float:
        """最大の確率。"""
        return self.probabilities[self.predicted_label]

    @property
    def correct(self) -> bool:
        """予測が正解と一致するか。"""
        return self.predicted_label == self.gold_label

    @property
    def predicted_position(self) -> int:
        """予測した候補の提示の位置 (0 始まり)。"""
        return self.option_labels.index(self.predicted_label)

    @property
    def gold_position(self) -> int:
        """正解の候補の提示の位置 (0 始まり)。"""
        return self.option_labels.index(self.gold_label)


def build_request(spec: EndpointSpec, item: EvalItem) -> dict[str, Any]:
    """評価項目から、接続先に送る本文を作る。

    本文は `{"state": ..., "questions": {"q": 質問}}` とし、`laya` と `workers-ai` には `model` を足す。

    Args:
        spec (EndpointSpec): 接続先。
        item (EvalItem): 評価項目。

    Returns:
        dict[str, Any]: 送る本文。
    """
    payload: dict[str, Any] = {
        "state": item.state,
        "questions": {QUESTION_ID: item.question},
    }
    if spec.kind in ("laya", "workers-ai"):
        payload = {"model": spec.model, **payload}
    return payload


def resolve_url(spec: EndpointSpec, env: Mapping[str, str]) -> str:
    """接続先の URL を決める。

    Args:
        spec (EndpointSpec): 接続先。
        env (Mapping[str, str]): 環境変数。`workers-ai` はアカウントの ID を読む。

    Returns:
        str: 推論の URL。

    Raises:
        ValueError: `workers-ai` でアカウントの ID の環境変数が無い、または空の場合。
    """
    if spec.kind == "workers-ai":
        account_id = _require_env(env, CLOUDFLARE_ACCOUNT_ENV)
        return WORKERS_AI_URL_TEMPLATE.format(account_id=account_id, model=spec.model)
    return f"{str(spec.base_url).rstrip('/')}{SYSTEMONE_PATH}"


def build_headers(spec: EndpointSpec, env: Mapping[str, str]) -> dict[str, str]:
    """接続先に送るヘッダーを作る。

    Args:
        spec (EndpointSpec): 接続先。
        env (Mapping[str, str]): 環境変数。`workers-ai` は API トークンを読む。

    Returns:
        dict[str, str]: ヘッダー。`workers-ai` だけが `Authorization` を持つ。

    Raises:
        ValueError: `workers-ai` で API トークンの環境変数が無い、または空の場合。
    """
    headers = {"Content-Type": "application/json"}
    if spec.kind == "workers-ai":
        headers["Authorization"] = f"Bearer {_require_env(env, CLOUDFLARE_TOKEN_ENV)}"
    return headers


def unwrap_response(spec: EndpointSpec, body: Any) -> Any:
    """接続先ごとの応答の包みを外し、System One の応答の形にする。

    Workers AI は `{"result": ..., "success": true, ...}` と包むため、`success` が偽でなければ `result` を返す。
    ほかの接続先と、包みの無い応答は、そのまま返す。

    Args:
        spec (EndpointSpec): 接続先。
        body (Any): 応答の本文。

    Returns:
        Any: System One の応答の形の本文。
    """
    if (
        spec.kind == "workers-ai"
        and isinstance(body, dict)
        and "result" in body
        and body.get("success", True) is not False
    ):
        return body["result"]
    return body


REDACTED = "[REDACTED]"
"""記録から除いた秘匿の値の代わりに入れる文字列。"""


def redact(value: Any, secrets: Sequence[str]) -> Any:
    """JSON の値に含まれる秘匿の文字列を、`REDACTED` に置き換える。

    文字列の中の部分一致も置き換える。辞書のキーと、文字列でない値は変えない。

    Args:
        value (Any): JSON として読み込んだ値。
        secrets (Sequence[str]): 置き換える文字列。空文字は無視する。

    Returns:
        Any: 置き換えた値。秘匿の文字列が無ければ、元と同じ内容の値。
    """
    targets = [secret for secret in secrets if secret]
    if not targets:
        return value
    if isinstance(value, str):
        for secret in targets:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, dict):
        return {key: redact(item, targets) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, targets) for item in value]
    return value


def make_query_fn(
    spec: EndpointSpec,
    *,
    env: Mapping[str, str] | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    transport: httpx.BaseTransport | None = None,
) -> QueryFn:
    """接続先へ本文を送り、`(HTTP ステータス, 本文)` を返す関数を作る。

    URL とヘッダーは作成の時点で決める。応答の本文は `unwrap_response` で包みを外す。
    接続の失敗とタイムアウトは、例外にせず、ステータス 0 と `{"error": {"message": ...}}` を返す。
    `workers-ai` では、応答の本文と失敗の説明に含まれるアカウントの ID と API トークンを `REDACTED` に置き換える。

    Args:
        spec (EndpointSpec): 接続先。
        env (Mapping[str, str] | None): 環境変数。省略時は `os.environ`。
        timeout_sec (float): タイムアウト (秒)。
        transport (httpx.BaseTransport | None): テスト用の通信の差し替え。

    Returns:
        QueryFn: 問い合わせの関数。

    Raises:
        ValueError: 接続先の指定が不正、または必要な環境変数が無い場合。
    """
    spec.validate()
    environment = os.environ if env is None else env
    url = resolve_url(spec, environment)
    headers = build_headers(spec, environment)
    secrets = (
        [environment[CLOUDFLARE_ACCOUNT_ENV], environment[CLOUDFLARE_TOKEN_ENV]]
        if spec.kind == "workers-ai"
        else []
    )
    client = httpx.Client(timeout=timeout_sec, transport=transport)

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TransportError as error:
            message = f"{type(error).__name__}: {error}"
            return 0, {"error": {"message": redact(message, secrets)}}
        try:
            body = response.json()
        except ValueError:
            body = None
        return response.status_code, redact(unwrap_response(spec, body), secrets)

    return query


def query_with_retry(
    query_fn: QueryFn,
    payload: dict[str, Any],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    initial_wait_sec: float = DEFAULT_INITIAL_WAIT_SEC,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> QueryAttempt:
    """`RETRY_STATUSES` の応答を、待ち時間を倍にしながら再送する。

    待ち時間は `initial_wait_sec`、その 2 倍、4 倍、... とする。上限に達したら、最後の応答を返す。

    Args:
        query_fn (QueryFn): 問い合わせの関数。
        payload (dict[str, Any]): 送る本文。
        max_retries (int): 再送の回数の上限。0 以上。
        initial_wait_sec (float): 最初の再送までの待ち時間 (秒)。0 以上。
        sleep (Callable[[float], None]): 待つ関数。テストで差し替える。
        clock (Callable[[], float]): 秒単位の時刻を返す関数。テストで差し替える。

    Returns:
        QueryAttempt: 最後の応答と、送った回数、最後の 1 回の所要時間。

    Raises:
        ValueError: `max_retries` か `initial_wait_sec` が負の場合。
    """
    if max_retries < 0:
        raise UsageError(f"max_retries は 0 以上にする必要があります: {max_retries}。")
    if initial_wait_sec < 0:
        raise UsageError(
            f"initial_wait_sec は 0 以上にする必要があります: {initial_wait_sec}。"
        )
    attempts = 0
    while True:
        attempts += 1
        started = clock()
        status_code, body = query_fn(payload)
        latency_ms = (clock() - started) * 1000.0
        if status_code not in RETRY_STATUSES or attempts > max_retries:
            return QueryAttempt(status_code, body, attempts, latency_ms)
        sleep(initial_wait_sec * 2 ** (attempts - 1))


def read_input_tokens(body: Any) -> int | None:
    """応答の `usage.input_tokens` を読む。

    Args:
        body (Any): System One の応答の形の本文。

    Returns:
        int | None: 入力トークン数。無い場合と、整数でない場合 (真偽値を含む) は None。
    """
    usage = body.get("usage") if isinstance(body, dict) else None
    value = usage.get("input_tokens") if isinstance(usage, dict) else None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def parse_choice_response(
    status_code: int, body: Any, option_keys: Sequence[str]
) -> ParsedChoice:
    """Choice の応答から、候補のキーごとの確率を取り出す。

    確率のキーの集合が候補のキーと一致し、各値が 0 以上 1 以下の有限の数で、
    和と 1 の差が `PROBABILITY_SUM_TOLERANCE` 以下のときに成功とする。成功したら、和で割った確率を返す。

    Args:
        status_code (int): HTTP ステータス。
        body (Any): System One の応答の形の本文。
        option_keys (Sequence[str]): 送った候補のキー。

    Returns:
        ParsedChoice: 解析の結果。失敗しても、読めた `model` と `input_tokens` は入れる。
    """
    response_model = None
    input_tokens = None
    if isinstance(body, dict):
        model_value = body.get("model")
        response_model = model_value if isinstance(model_value, str) else None
        input_tokens = read_input_tokens(body)

    def failure(message: str, probability_sum: float | None = None) -> ParsedChoice:
        return ParsedChoice(
            None, probability_sum, response_model, input_tokens, message
        )

    if status_code != 200:
        return failure(f"HTTP {status_code}: {_error_message(body)}")
    try:
        raw = body["answers"][QUESTION_ID]["probabilities"]
    except (KeyError, TypeError):
        return failure("応答に answers.q.probabilities がありません。")
    if not isinstance(raw, dict):
        return failure("probabilities がオブジェクトではありません。")
    if set(raw) != set(option_keys):
        return failure(
            f"確率のキーが候補と一致しません: {sorted(raw)} と {sorted(option_keys)}。"
        )
    values: dict[str, float] = {}
    for key in option_keys:
        value = raw[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            return failure(f"確率が 0 以上 1 以下の数ではありません: {key}={value!r}。")
        values[key] = float(value)
    total = sum(values.values())
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        return failure(f"確率の和が 1 から離れています: {total}。", total)
    return ParsedChoice(
        {key: value / total for key, value in values.items()},
        total,
        response_model,
        input_tokens,
    )


def run_items(
    items: Sequence[EvalItem],
    spec: EndpointSpec,
    query_fn: QueryFn,
    *,
    repeats: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
    initial_wait_sec: float = DEFAULT_INITIAL_WAIT_SEC,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """評価項目を順に送り、1 回の送信ごとに 1 件の記録を作る。

    `repeats` が 2 以上なら、項目ごとに続けて `repeats` 回送る (決定性の確認)。
    記録は次のキーを持つ。`item_id`、`repeat`、`endpoint` (接続先の名前)、`endpoint_kind`、`requested_model`、
    `response_model`、`status` (`ok` か `error`)、`http_status`、`attempts`、`latency_ms`、`input_tokens`、
    `probabilities` (候補のキーから確率)、`probability_sum`、`error`、`label`、`meta`、`request`、`response`。

    Args:
        items (Sequence[EvalItem]): 評価項目。`meta` に `option_keys` を持つ (`ChoiceProblem.to_eval_item` の出力)。
        spec (EndpointSpec): 接続先。
        query_fn (QueryFn): 問い合わせの関数。
        repeats (int): 項目ごとに送る回数。1 以上。
        max_retries (int): 再送の回数の上限。
        initial_wait_sec (float): 最初の再送までの待ち時間 (秒)。
        sleep (Callable[[float], None]): 待つ関数。
        clock (Callable[[], float]): 秒単位の時刻を返す関数。
        progress (Callable[[int, int], None] | None): 1 件送るごとに `(済んだ件数, 全件数)` で呼ぶ関数。

    Returns:
        list[dict[str, Any]]: 送った順の記録。

    Raises:
        ValueError: `repeats` が 1 未満、または項目の `meta` に `option_keys` が無い場合。
    """
    if repeats < 1:
        raise UsageError(f"repeats は 1 以上にする必要があります: {repeats}。")
    for item in items:
        if "option_keys" not in item.meta:
            raise ValueError(
                f"項目の meta に option_keys がありません: {item.item_id}。"
            )
    total = len(items) * repeats
    records: list[dict[str, Any]] = []
    for item in items:
        payload = build_request(spec, item)
        for repeat in range(repeats):
            attempt = query_with_retry(
                query_fn,
                payload,
                max_retries=max_retries,
                initial_wait_sec=initial_wait_sec,
                sleep=sleep,
                clock=clock,
            )
            parsed = parse_choice_response(
                attempt.status_code, attempt.body, item.meta["option_keys"]
            )
            records.append(
                {
                    "item_id": item.item_id,
                    "repeat": repeat,
                    "endpoint": spec.name,
                    "endpoint_kind": spec.kind,
                    "requested_model": spec.model,
                    "response_model": parsed.response_model,
                    "status": "ok" if parsed.probabilities is not None else "error",
                    "http_status": attempt.status_code,
                    "attempts": attempt.attempts,
                    "latency_ms": attempt.latency_ms,
                    "input_tokens": parsed.input_tokens,
                    "probabilities": parsed.probabilities,
                    "probability_sum": parsed.probability_sum,
                    "error": parsed.error,
                    "label": item.label,
                    "meta": item.meta,
                    "request": payload,
                    "response": attempt.body,
                }
            )
            if progress is not None:
                progress(len(records), total)
    return records


def outcomes_from_records(
    records: Iterable[Mapping[str, Any]],
) -> list[ChoiceOutcome]:
    """成功した記録を、元のラベルの上の確率に戻す。失敗した記録は除く。

    Args:
        records (Iterable[Mapping[str, Any]]): `run_items` の記録。

    Returns:
        list[ChoiceOutcome]: 記録の順の結果。

    Raises:
        ValueError: 成功した記録の `meta` に、`set`、`option_labels`、`option_keys`、`gold_position` が無い場合、
            または `probabilities` のキーが `option_keys` と一致しない場合。
    """
    outcomes: list[ChoiceOutcome] = []
    for record in records:
        if record["status"] != "ok":
            continue
        meta = record["meta"]
        missing = [
            key
            for key in ("set", "option_labels", "option_keys", "gold_position")
            if key not in meta
        ]
        if missing:
            raise ValueError(
                f"記録の meta に必要な項目がありません: {record['item_id']} {missing}。"
            )
        labels = tuple(meta["option_labels"])
        raw = record.get("probabilities")
        if not isinstance(raw, dict) or set(raw) != set(meta["option_keys"]):
            raise ValueError(
                f"記録の確率のキーが候補と一致しません: {record['item_id']}。"
            )
        probabilities = {
            label: float(raw[key])
            for label, key in zip(labels, meta["option_keys"], strict=True)
        }
        outcomes.append(
            ChoiceOutcome(
                item_id=str(record["item_id"]),
                repeat=int(record.get("repeat", 0)),
                set_name=str(meta["set"]),
                base_problem_id=meta.get("base_problem_id"),
                shift=meta.get("shift"),
                option_labels=labels,
                gold_label=labels[int(meta["gold_position"])],
                probabilities=probabilities,
            )
        )
    return outcomes


def summarize_accuracy_calibration(
    outcomes: Sequence[ChoiceOutcome],
    *,
    num_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """正解率と較正の指標を求める。

    確信度は最大の確率である。smooth ECE は σ = 0.10 を主、σ = 0.05 を参考とし、等幅ビンの ECE は 10 と 15 区間を参考に併記する。
    符号付き較正誤差には、パーセンタイル法のブートストラップ区間 (シード 42) を付ける。

    Args:
        outcomes (Sequence[ChoiceOutcome]): 結果。1 件以上。
        num_resamples (int): ブートストラップの再標本の数。

    Returns:
        dict[str, Any]: `count`、`correct`、`accuracy`、`accuracy_ci`、`mean_confidence`、`smooth_ece`、
            `smooth_ece_sigma_005`、`signed_calibration_error`、`signed_calibration_error_ci`、
            `ece_10_bins`、`ece_15_bins`、`brier`。

    Raises:
        ValueError: 結果が空の場合。
    """
    if not outcomes:
        raise ValueError("結果が空のため、指標を計算できません。")
    confidences = np.array([outcome.confidence for outcome in outcomes])
    corrects = np.array([outcome.correct for outcome in outcomes])
    correct_count = int(corrects.sum())

    def sce_of(indices: np.ndarray) -> float:
        return signed_calibration_error(confidences[indices], corrects[indices])

    sce_interval = bootstrap_interval(
        len(outcomes), sce_of, num_resamples=num_resamples
    )
    # 指標は常に定義できるため、区間は None にならない。
    assert sce_interval is not None
    summary: dict[str, Any] = {
        "count": len(outcomes),
        "correct": correct_count,
        "accuracy": correct_count / len(outcomes),
        "accuracy_ci": list(wilson_interval(correct_count, len(outcomes))),
        "mean_confidence": float(confidences.mean()),
        "smooth_ece": smooth_ece(confidences, corrects),
        "smooth_ece_sigma_005": smooth_ece(
            confidences, corrects, bandwidth=REFERENCE_SMOOTH_ECE_BANDWIDTH
        ),
        "signed_calibration_error": sce_interval.estimate,
        "signed_calibration_error_ci": [sce_interval.lower, sce_interval.upper],
        "brier": multiclass_brier(
            [
                [outcome.probabilities[label] for label in outcome.option_labels]
                for outcome in outcomes
            ],
            [outcome.gold_position for outcome in outcomes],
        ),
    }
    for num_bins in ECE_BIN_COUNTS:
        summary[f"ece_{num_bins}_bins"] = equal_width_ece(
            confidences, corrects, num_bins=num_bins
        )
    return summary


def summarize_order(outcomes: Sequence[ChoiceOutcome]) -> dict[str, Any]:
    """巡回シフトした結果から、順序の入れ替えでの変化を求める。

    元の問題ごとに、シフトの間で予測したラベルが 1 回でも変わった問題の割合 (`flip_rate`) と、
    シフトの全ての組の全変動距離 (確率はラベルの上で比べる) を求める。
    あわせて、正解の位置ごとの正解率と、予測した位置の占める割合を出す。

    Args:
        outcomes (Sequence[ChoiceOutcome]): `shift` を持つ結果。元の問題ごとに 2 件以上。

    Returns:
        dict[str, Any]: `num_problems`、`num_outcomes`、`flip_count`、`flip_rate`、`flip_rate_ci`、
            `mean_tvd` (問題ごとの組の平均を、問題の間で平均した値)、`max_tvd`、`accuracy`、
            `accuracy_by_gold_position`、`selection_share_by_position`。位置のキーは文字列の番号である。

    Raises:
        ValueError: 結果が空、`shift` の無い結果を含む、または 1 件しかない元の問題がある場合。
    """
    if not outcomes:
        raise ValueError("結果が空のため、順序の指標を計算できません。")
    groups: dict[str, list[ChoiceOutcome]] = defaultdict(list)
    for outcome in outcomes:
        if outcome.base_problem_id is None or outcome.shift is None:
            raise ValueError(f"巡回シフトの情報がありません: {outcome.item_id}。")
        groups[outcome.base_problem_id].append(outcome)
    flip_count = 0
    problem_mean_tvds: list[float] = []
    max_tvd = 0.0
    for base_problem_id, group in groups.items():
        if len(group) < 2:
            raise ValueError(f"シフトが 1 件しかありません: {base_problem_id}。")
        if len({outcome.predicted_label for outcome in group}) > 1:
            flip_count += 1
        distances = [
            total_variation_distance(first.probabilities, second.probabilities)
            for index, first in enumerate(group)
            for second in group[index + 1 :]
        ]
        problem_mean_tvds.append(float(np.mean(distances)))
        max_tvd = max(max_tvd, *distances)
    by_gold: dict[int, list[bool]] = defaultdict(list)
    selections: dict[int, int] = defaultdict(int)
    for outcome in outcomes:
        by_gold[outcome.gold_position].append(outcome.correct)
        selections[outcome.predicted_position] += 1
    return {
        "num_problems": len(groups),
        "num_outcomes": len(outcomes),
        "flip_count": flip_count,
        "flip_rate": flip_count / len(groups),
        "flip_rate_ci": list(wilson_interval(flip_count, len(groups))),
        "mean_tvd": float(np.mean(problem_mean_tvds)),
        "max_tvd": max_tvd,
        "accuracy": float(np.mean([outcome.correct for outcome in outcomes])),
        "accuracy_by_gold_position": {
            str(position): float(np.mean(values))
            for position, values in sorted(by_gold.items())
        },
        "selection_share_by_position": {
            str(position): count / len(outcomes)
            for position, count in sorted(selections.items())
        },
    }


def summarize_repeats(outcomes: Sequence[ChoiceOutcome]) -> dict[str, Any]:
    """同じ項目を繰り返し送った結果から、確率の揺れを求める。

    項目ごとに、各ラベルの確率の最大と最小の差のうち最大のものを、その項目の揺れとする。

    Args:
        outcomes (Sequence[ChoiceOutcome]): 結果。2 回以上送った項目だけを集計する。

    Returns:
        dict[str, Any]: `num_items`、`max_abs_difference`、`mean_max_abs_difference`、`top1_changed`
            (予測したラベルが回によって変わった項目の数)。2 回以上送った項目が無ければ `num_items` は 0。
    """
    groups: dict[str, list[ChoiceOutcome]] = defaultdict(list)
    for outcome in outcomes:
        groups[outcome.item_id].append(outcome)
    differences: list[float] = []
    top1_changed = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        labels = group[0].option_labels
        differences.append(
            max(
                max(outcome.probabilities[label] for outcome in group)
                - min(outcome.probabilities[label] for outcome in group)
                for label in labels
            )
        )
        if len({outcome.predicted_label for outcome in group}) > 1:
            top1_changed += 1
    if not differences:
        return {"num_items": 0}
    return {
        "num_items": len(differences),
        "max_abs_difference": max(differences),
        "mean_max_abs_difference": float(np.mean(differences)),
        "top1_changed": top1_changed,
    }


def compare_with_reference(
    outcomes_by_endpoint: Mapping[str, Sequence[ChoiceOutcome]],
    reference: str,
) -> list[dict[str, Any]]:
    """基準の接続先とほかの接続先の正誤を、McNemar 検定で比べる。

    比べるのは、両方が成功した同じ項目 (1 回目の送信) だけである。p 値は、比較の全ての組に Holm 法をかける。

    Args:
        outcomes_by_endpoint (Mapping[str, Sequence[ChoiceOutcome]]): 接続先の名前ごとの結果 (同じ問題セットのもの)。
        reference (str): 基準の接続先の名前。

    Returns:
        list[dict[str, Any]]: 接続先の名前の順の比較。各要素は `reference`、`other`、`num_pairs`、`only_reference_correct`、
            `only_other_correct`、`p_value`、`p_value_holm` を持つ。共通の項目が無い組は除く。

    Raises:
        KeyError: 基準の接続先が無い場合。
    """
    reference_correct = {
        outcome.item_id: outcome.correct
        for outcome in outcomes_by_endpoint[reference]
        if outcome.repeat == 0
    }
    comparisons: list[dict[str, Any]] = []
    for name in sorted(outcomes_by_endpoint):
        if name == reference:
            continue
        other_correct = {
            outcome.item_id: outcome.correct
            for outcome in outcomes_by_endpoint[name]
            if outcome.repeat == 0
        }
        common = sorted(set(reference_correct) & set(other_correct))
        if not common:
            continue
        result = mcnemar_test(
            [reference_correct[item_id] for item_id in common],
            [other_correct[item_id] for item_id in common],
        )
        comparisons.append(
            {
                "reference": reference,
                "other": name,
                "num_pairs": result.num_pairs,
                "only_reference_correct": result.only_a_correct,
                "only_other_correct": result.only_b_correct,
                "p_value": result.p_value,
            }
        )
    adjusted = holm_adjust([comparison["p_value"] for comparison in comparisons])
    for comparison, p_value in zip(comparisons, adjusted, strict=True):
        comparison["p_value_holm"] = p_value
    return comparisons


def summarize_records(
    records: Iterable[Mapping[str, Any]],
    *,
    reference: str | None = None,
    num_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """記録を、接続先と、問題セットとキーの付け方の組 (`e2:neutral` など) ごとに集計する。

    同じ問題をキーの付け方を変えて送った記録は、項目の識別子が同じなので、別の組として集計する。
    失敗した項目を送り直した記録を合わせて渡してよい。失敗の記録は `failures` に数え、成功の記録だけを指標に使う。
    1 回目の送信のうち、`shift` の無い項目を精度と較正に、`shift` のある項目を順序に使う。
    2 回以上送った項目があれば、確率の揺れも出す。失敗した送信の数と、入力トークン数の合計も出す。

    Args:
        records (Iterable[Mapping[str, Any]]): `run_items` の記録。複数の接続先と問題セットが混ざってよい。
        reference (str | None): McNemar 検定の基準の接続先の名前。None なら比較しない。
        num_resamples (int): ブートストラップの再標本の数。

    Returns:
        dict[str, Any]: `endpoints` (接続先の名前 → `<問題セット>:<キーの付け方>` → 集計) と、
            `comparisons` (`<問題セット>:<キーの付け方>` → 比較の一覧)。
            集計は `records`、`failures`、`input_tokens`、`input_tokens_missing`、`response_models` と、
            該当する結果があれば `main`、`order`、`repeats` を持つ。

    Raises:
        ValueError: `reference` が記録の接続先に無い場合、または同じ接続先、組、項目、回の成功の記録が重なる場合。
    """
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen: set[tuple[str, str, str, int]] = set()
    for record in records:
        endpoint = str(record["endpoint"])
        group = f"{record['meta']['set']}:{record['meta'].get('key_style', 'neutral')}"
        key = (endpoint, group, str(record["item_id"]), int(record.get("repeat", 0)))
        if record["status"] == "ok":
            if key in seen:
                raise ValueError(
                    f"成功の記録が重なっています: {endpoint} {group} {key[2]} (回 {key[3]})。"
                )
            seen.add(key)
        grouped[endpoint][group].append(record)
    endpoints: dict[str, dict[str, Any]] = {}
    main_outcomes: dict[str, dict[str, list[ChoiceOutcome]]] = defaultdict(dict)
    for endpoint, by_set in sorted(grouped.items()):
        endpoints[endpoint] = {}
        for set_name, set_records in sorted(by_set.items()):
            outcomes = outcomes_from_records(set_records)
            first = [outcome for outcome in outcomes if outcome.repeat == 0]
            main = [outcome for outcome in first if outcome.shift is None]
            order = [outcome for outcome in first if outcome.shift is not None]
            tokens = [
                int(record["input_tokens"])
                for record in set_records
                if record.get("input_tokens") is not None
            ]
            summary: dict[str, Any] = {
                "records": len(set_records),
                "failures": sum(
                    1 for record in set_records if record["status"] != "ok"
                ),
                "input_tokens": sum(tokens) if tokens else None,
                "input_tokens_missing": len(set_records) - len(tokens),
                "response_models": sorted(
                    {
                        str(record["response_model"])
                        for record in set_records
                        if record.get("response_model")
                    }
                ),
            }
            if main:
                summary["main"] = summarize_accuracy_calibration(
                    main, num_resamples=num_resamples
                )
                main_outcomes[set_name][endpoint] = main
            if order:
                summary["order"] = summarize_order(order)
            repeats = summarize_repeats(outcomes)
            if repeats["num_items"]:
                summary["repeats"] = repeats
            endpoints[endpoint][set_name] = summary
    comparisons: dict[str, list[dict[str, Any]]] = {}
    if reference is not None and reference not in endpoints:
        raise ValueError(
            f"基準の接続先が記録にありません: {reference} (記録にあるもの: {sorted(endpoints)})。"
        )
    if reference is not None:
        for set_name, by_endpoint in sorted(main_outcomes.items()):
            if reference in by_endpoint:
                comparisons[set_name] = compare_with_reference(by_endpoint, reference)
    return {"endpoints": endpoints, "comparisons": comparisons}


def measure_latency(
    query_fn: QueryFn,
    payload: dict[str, Any],
    *,
    warmup: int = DEFAULT_LATENCY_WARMUP,
    repeats: int = DEFAULT_LATENCY_REPEATS,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """同じ本文を繰り返し送り、遅延を測る。

    ウォームアップの `warmup` 回を捨て、続く `repeats` 回のうち成功した回の所要時間を要約する。再送はしない。
    成功は、`parse_choice_response` が確率を読めた応答とする (HTTP 200 でも、確率が不正なら失敗に数える)。

    Args:
        query_fn (QueryFn): 問い合わせの関数。
        payload (dict[str, Any]): 送る本文。`build_request` の出力で、`questions.q.criteria` を持つ。
        warmup (int): ウォームアップの回数。0 以上。
        repeats (int): 測定の回数。1 以上。
        clock (Callable[[], float]): 秒単位の時刻を返す関数。

    Returns:
        dict[str, Any]: `warmup`、`warmup_failures`、`repeats`、`failures`、`input_tokens` (最後に成功した応答の値)、
            `latencies_ms` (成功した回の値)、`summary` (成功が 1 回以上なら `LatencySummary` の値、無ければ None)。

    Raises:
        ValueError: `warmup` が負、または `repeats` が 1 未満の場合。
    """
    if warmup < 0:
        raise UsageError(f"warmup は 0 以上にする必要があります: {warmup}。")
    if repeats < 1:
        raise UsageError(f"repeats は 1 以上にする必要があります: {repeats}。")
    option_keys = list(payload["questions"][QUESTION_ID]["criteria"])
    warmup_failures = 0
    for _ in range(warmup):
        status_code, body = query_fn(payload)
        if parse_choice_response(status_code, body, option_keys).probabilities is None:
            warmup_failures += 1
    latencies: list[float] = []
    failures = 0
    input_tokens = None
    for _ in range(repeats):
        started = clock()
        status_code, body = query_fn(payload)
        elapsed_ms = (clock() - started) * 1000.0
        parsed = parse_choice_response(status_code, body, option_keys)
        if parsed.probabilities is None:
            failures += 1
            continue
        latencies.append(elapsed_ms)
        input_tokens = parsed.input_tokens
    return {
        "warmup": warmup,
        "warmup_failures": warmup_failures,
        "repeats": repeats,
        "failures": failures,
        "input_tokens": input_tokens,
        "latencies_ms": latencies,
        "summary": asdict(summarize_latency(latencies)) if latencies else None,
    }


def build_problems(
    set_name: str,
    *,
    variant: str = "main",
    banking77_path: Path = DEFAULT_BANKING77_PATH,
    limit: int | None = None,
) -> list[ChoiceProblem]:
    """問題セットの問題を作る。

    `order` は、`e1-ja` では先頭の `E1JA_ORDER_QUESTIONS` 問を正解を先頭に置いてから `E1JA_SHIFTS` でシフトし、
    `e2` では全問を `E2_SHIFTS` でシフトする。`e1` の `order` は無い。
    `limit` は、シフトする前の問題の数を絞る (試送信用)。

    Args:
        set_name (str): 問題セットの名前。
        variant (str): `main` か `order`。
        banking77_path (Path): Banking77-ja の発話の JSONL。
        limit (int | None): シフトする前の問題の数の上限。None なら絞らない。

    Returns:
        list[ChoiceProblem]: 問題。

    Raises:
        ValueError: 問題セットか種類が未知、`e1` に `order` を指定した、または `limit` が 1 未満の場合。
    """
    if set_name not in SET_NAMES:
        raise UsageError(f"未知の問題セットです: {set_name}。")
    if variant not in ("main", "order"):
        raise UsageError(f"未知の種類です: {variant}。")
    if limit is not None and limit < 1:
        raise UsageError(f"limit は 1 以上にする必要があります: {limit}。")
    if set_name == "e1":
        if variant == "order":
            raise UsageError("e1 には順序の評価がありません。")
        return build_e1_problems(load_massive_rows())[:limit]
    if set_name == "e1-ja":
        problems = build_e1ja_problems(load_massive_rows(), load_massive_descriptions())
        if variant == "main":
            return problems[:limit]
        base = problems[:E1JA_ORDER_QUESTIONS][:limit]
        return build_order_problems(base, E1JA_SHIFTS, gold_first=True)
    samples, descriptions = load_banking77_ja(banking77_path)
    problems = build_e2_problems(samples, descriptions)[:limit]
    if variant == "main":
        return problems
    return build_order_problems(problems, E2_SHIFTS, gold_first=False)


def write_items(items: Sequence[EvalItem], path: Path) -> None:
    """評価項目を、`collect_model_outputs.load_items` で読める JSONL に書く。

    Args:
        items (Sequence[EvalItem]): 評価項目。
        path (Path): 出力先。既にある場合はエラーにする。

    Raises:
        FileExistsError: 出力先が既にある場合。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for item in items:
            row = {
                "id": item.item_id,
                "state": item.state,
                "question": item.question,
                "label": item.label,
                "meta": item.meta,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _require_env(env: Mapping[str, str], name: str) -> str:
    """環境変数の値を返す。無いか空ならエラーにする。値はエラー文に含めない。"""
    value = env.get(name, "")
    if not value:
        raise UsageError(f"環境変数 {name} が設定されていません。")
    return value


def _error_message(body: Any) -> str:
    """応答の本文から、エラーの説明を取り出す。"""
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return f"{error.get('code', '')}: {error.get('message', '')}".strip(": ")
        errors = body.get("errors")
        if isinstance(errors, list) and errors:
            return json.dumps(errors, ensure_ascii=False)
    return "" if body is None else json.dumps(body, ensure_ascii=False)[:200]


def _print_progress(done: int, total: int) -> None:
    """進捗を標準エラーに出す。"""
    if done % PROGRESS_INTERVAL == 0 or done == total:
        print(f"{done}/{total} 件を送信。", file=sys.stderr, flush=True)


def _endpoint_from_args(args: argparse.Namespace) -> EndpointSpec:
    """引数から接続先を作り、検証する。"""
    spec = EndpointSpec(kind=args.endpoint, model=args.model, base_url=args.base_url)
    spec.validate()
    return spec


def _select_items(
    items: Sequence[EvalItem], ids_file: Path | None, limit: int | None
) -> list[EvalItem]:
    """識別子の一覧のファイルと件数の上限で、評価項目を絞る。

    Raises:
        ValueError: 一覧の識別子が項目に無い場合。
    """
    selected = list(items)
    if ids_file is not None:
        wanted = [
            line.strip()
            for line in ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_id = {item.item_id: item for item in items}
        missing = [item_id for item_id in wanted if item_id not in by_id]
        if missing:
            raise UsageError(f"項目に無い識別子があります: {missing}。")
        selected = [by_id[item_id] for item_id in wanted]
    return selected if limit is None else selected[:limit]


def _add_endpoint_arguments(parser: argparse.ArgumentParser) -> None:
    """接続先の引数を足す。"""
    parser.add_argument("--endpoint", required=True, choices=ENDPOINT_KINDS)
    parser.add_argument(
        "--model",
        default=None,
        help="laya のチェックポイント名 (multilingual など)、または workers-ai のモデル名。",
    )
    parser.add_argument(
        "--base-url", default=None, help="sokuto と laya のサーバーのベース URL。"
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。

    Args:
        argv (Sequence[str] | None): 引数。None なら `sys.argv` を使う。

    Returns:
        argparse.Namespace: 解析の結果。`command` にサブコマンドの名前が入る。
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser(
        "build", help="問題セットを評価項目の JSONL に書き出す。"
    )
    build.add_argument("--set", dest="set_name", required=True, choices=SET_NAMES)
    build.add_argument("--variant", choices=("main", "order"), default="main")
    build.add_argument(
        "--key-style",
        choices=KEY_STYLES,
        default=None,
        help="候補のキーの付け方。e1 は label、ほかは neutral が既定。e1 には label しか指定できない。",
    )
    build.add_argument(
        "--limit", type=int, default=None, help="シフトする前の問題の数の上限。"
    )
    build.add_argument("--banking77", type=Path, default=DEFAULT_BANKING77_PATH)
    build.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run", help="評価項目を接続先へ送り、記録する。")
    run.add_argument("--items", type=Path, required=True)
    _add_endpoint_arguments(run)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument(
        "--repeats", type=int, default=1, help="項目ごとに送る回数 (決定性の確認)。"
    )
    run.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="送る項目の識別子を 1 行に 1 つ書いたファイル。",
    )
    run.add_argument(
        "--limit", type=int, default=None, help="送る項目の数の上限 (試送信用)。"
    )
    run.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    run.add_argument("--initial-wait", type=float, default=DEFAULT_INITIAL_WAIT_SEC)

    summarize = commands.add_parser("summarize", help="記録を集計する。")
    summarize.add_argument("--records", type=Path, nargs="+", required=True)
    summarize.add_argument(
        "--reference",
        default=None,
        help="McNemar 検定の基準の接続先の名前 (sokuto など)。",
    )
    summarize.add_argument("--output", type=Path, required=True)

    latency = commands.add_parser(
        "latency", help="1 つの項目を繰り返し送り、遅延を測る。"
    )
    latency.add_argument("--items", type=Path, required=True)
    latency.add_argument("--item-id", required=True)
    _add_endpoint_arguments(latency)
    latency.add_argument("--warmup", type=int, default=DEFAULT_LATENCY_WARMUP)
    latency.add_argument("--repeats", type=int, default=DEFAULT_LATENCY_REPEATS)
    latency.add_argument("--output", type=Path, required=True)

    load = commands.add_parser(
        "load",
        help="手元のサーバーを起動して負荷をかけ、起動時間・メモリ・CPU 時間・スループット・遅延を測る。",
        description=(
            "起動のコマンドは `--` の後に書く。例: `load --items e2.jsonl e1ja.jsonl --endpoint sokuto "
            "--base-url http://127.0.0.1:18090 --label sokuto-t2 --output-dir out -- "
            "../target/release/sokuto serve --port 18090 ...`。"
        ),
    )
    load.add_argument(
        "--items",
        type=Path,
        nargs="+",
        required=True,
        help="主な項目のファイル。この順につなぐ。",
    )
    load.add_argument(
        "--long-items", type=Path, default=None, help="長い入力の項目のファイル。"
    )
    load.add_argument(
        "--long-item-id", default=None, help="長い入力に使う項目の識別子。"
    )
    load.add_argument("--long-repeats", type=int, default=DEFAULT_LONG_REPEATS)
    _add_endpoint_arguments(load)
    load.add_argument(
        "--ports",
        type=int,
        nargs="+",
        default=None,
        help="起動するサーバーごとのポート。起動のコマンドと --base-url の {port} を置き換え、ポートの数だけ起動する。",
    )
    load.add_argument(
        "--label",
        required=True,
        help="測定の構成の名前 (sokuto-t2-p1t4 など)。集計の単位になる。",
    )
    load.add_argument(
        "--ready-path",
        default=None,
        help="準備の確認のパス。sokuto は /ready、laya は /health が既定。",
    )
    load.add_argument("--warmup", type=int, default=DEFAULT_LOAD_WARMUP)
    load.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=list(DEFAULT_LOAD_CONCURRENCY),
        help="主な項目を送る同時接続数。この順に送る。",
    )
    load.add_argument("--idle-wait", type=float, default=DEFAULT_IDLE_WAIT_SEC)
    load.add_argument("--after-wait", type=float, default=DEFAULT_AFTER_WAIT_SEC)
    load.add_argument(
        "--sample-interval", type=float, default=DEFAULT_SAMPLE_INTERVAL_SEC
    )
    load.add_argument(
        "--startup-timeout", type=float, default=DEFAULT_STARTUP_TIMEOUT_SEC
    )
    load.add_argument("--output-dir", type=Path, required=True)
    load.add_argument(
        "server_command",
        nargs=argparse.REMAINDER,
        help="`--` の後に書く、サーバーの起動のコマンド。",
    )

    load_summary = commands.add_parser(
        "load-summary",
        help="複数回の load の結果を、構成ごとに中央値・最小・最大にまとめる。",
    )
    load_summary.add_argument("--results", type=Path, nargs="+", required=True)
    load_summary.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _utc_now() -> str:
    """現在の UTC 時刻を ISO 8601 の文字列で返す。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json(path: Path, value: Any) -> None:
    """JSON を書く。既にある場合はエラーにする。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run_command(
    args: argparse.Namespace, *, query_fn: QueryFn | None = None
) -> dict[str, Any]:
    """`run` サブコマンドを実行し、`records.jsonl` と `run.json` を書く。

    Args:
        args (argparse.Namespace): `parse_args` の結果。
        query_fn (QueryFn | None): テスト用の問い合わせの関数。None なら `make_query_fn` で作る。

    Returns:
        dict[str, Any]: `run.json` に書いた内容。

    Raises:
        FileExistsError: 出力先のディレクトリが既にある場合。
        UsageError: 繰り返しの回数か、再試行の回数か待ち時間が範囲外の場合。出力先を作る前に検査する。
    """
    spec = _endpoint_from_args(args)
    if args.repeats < 1:
        raise UsageError(f"repeats は 1 以上にする必要があります: {args.repeats}。")
    if args.max_retries < 0 or args.initial_wait < 0:
        raise UsageError(
            f"max_retries と initial_wait は 0 以上にする必要があります: "
            f"{args.max_retries}、{args.initial_wait}。"
        )
    items = _select_items(load_items(args.items), args.ids_file, args.limit)
    if query_fn is None:
        query_fn = make_query_fn(spec, timeout_sec=args.timeout)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started_at = _utc_now()
    records = run_items(
        items,
        spec,
        query_fn,
        repeats=args.repeats,
        max_retries=args.max_retries,
        initial_wait_sec=args.initial_wait,
        progress=_print_progress,
    )
    with (args.output_dir / "records.jsonl").open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    info = {
        "endpoint": spec.name,
        "endpoint_kind": spec.kind,
        "requested_model": spec.model,
        "base_url": spec.base_url,
        "items": str(args.items),
        "num_items": len(items),
        "repeats": args.repeats,
        "num_records": len(records),
        "failures": sum(1 for record in records if record["status"] != "ok"),
        "response_models": sorted(
            {str(r["response_model"]) for r in records if r.get("response_model")}
        ),
        "started_at": started_at,
        "finished_at": _utc_now(),
    }
    _write_json(args.output_dir / "run.json", info)
    return info


def latency_command(
    args: argparse.Namespace, *, query_fn: QueryFn | None = None
) -> dict[str, Any]:
    """`latency` サブコマンドを実行し、結果の JSON を書く。

    Args:
        args (argparse.Namespace): `parse_args` の結果。
        query_fn (QueryFn | None): テスト用の問い合わせの関数。None なら `make_query_fn` で作る。

    Returns:
        dict[str, Any]: 書いた内容。

    Raises:
        ValueError: `--item-id` の項目が無い場合。
        FileExistsError: 出力先が既にある場合。
    """
    spec = _endpoint_from_args(args)
    if args.output.exists():
        raise FileExistsError(f"出力先が既にあります: {args.output}。")
    by_id = {item.item_id: item for item in load_items(args.items)}
    if args.item_id not in by_id:
        raise UsageError(f"項目に無い識別子です: {args.item_id}。")
    if query_fn is None:
        query_fn = make_query_fn(spec, timeout_sec=args.timeout)
    result = {
        "endpoint": spec.name,
        "item_id": args.item_id,
        "measured_at": _utc_now(),
        **measure_latency(
            query_fn,
            build_request(spec, by_id[args.item_id]),
            warmup=args.warmup,
            repeats=args.repeats,
        ),
    }
    _write_json(args.output, result)
    return result


def load_command(
    args: argparse.Namespace, *, runner: Callable[..., dict[str, Any]] = run_load
) -> dict[str, Any]:
    """`load` サブコマンドを実行し、`result.json` とサーバーの出力 (`server.log` など) を書く。

    手元のサーバー (`sokuto` と `laya`) だけを対象とする。`--items` のファイルごとに問題セットを作り、
    セットの名前はファイル名の拡張子を除いた部分とする (`e2.jsonl` なら `e2`)。セットはこの順に送る。
    `--ports` を指定すると、起動のコマンドと `--base-url` の `{port}` をポートごとに置き換えて、
    ポートの数だけサーバーを起動する (`build_replica_targets`)。
    成功は、`parse_choice_response` が確率を読めた応答とする (`run` と `latency` と同じ)。

    Args:
        args (argparse.Namespace): `parse_args` の結果。
        runner (Callable[..., dict[str, Any]]): 測定の関数 (テスト用の差し替え)。`run_load` と同じ引数を受け取る。

    Returns:
        dict[str, Any]: `result.json` に書いた内容。

    Raises:
        ValueError: 接続先が手元のサーバーでない、起動のコマンドが無い、`--long-item-id` の項目が無い、
            `--long-items` と `--long-item-id` の片方だけを指定した、長い入力の `--long-repeats` が 1 未満、
            問題セットの名前が重複する、
            または `{port}` と `--ports` の指定が食い違う場合。
        FileExistsError: 出力先のディレクトリが既にある場合。
    """
    spec = _endpoint_from_args(args)
    if spec.kind not in LOCAL_ENDPOINT_KINDS:
        raise UsageError(
            f"load は手元のサーバー {list(LOCAL_ENDPOINT_KINDS)} だけを測れます: {spec.kind}。"
        )
    server_command = list(args.server_command)
    if server_command and server_command[0] == "--":
        server_command = server_command[1:]
    if not server_command:
        raise UsageError("サーバーの起動のコマンドを `--` の後に書いてください。")
    if (args.long_items is None) != (args.long_item_id is None):
        raise UsageError("--long-items と --long-item-id は、両方を指定してください。")
    if args.long_items is not None and args.long_repeats < 1:
        raise UsageError(
            f"--long-repeats は 1 以上にする必要があります: {args.long_repeats}。"
        )
    servers = build_replica_targets(
        server_command, str(spec.base_url), args.ports or []
    )
    long_payloads: list[dict[str, Any]] = []
    if args.long_items is not None:
        by_id = {item.item_id: item for item in load_items(args.long_items)}
        if args.long_item_id not in by_id:
            raise UsageError(f"長い入力の項目に無い識別子です: {args.long_item_id}。")
        long_payloads = [
            build_request(spec, by_id[args.long_item_id])
        ] * args.long_repeats
    plan = LoadPlan(
        main_groups=[
            (path.stem, [build_request(spec, item) for item in load_items(path)])
            for path in args.items
        ],
        long_payloads=long_payloads,
        warmup=args.warmup,
        concurrency=tuple(args.concurrency),
        idle_wait_sec=args.idle_wait,
        after_wait_sec=args.after_wait,
    )
    plan.validate()
    ready_path = args.ready_path or LOCAL_READY_PATHS[spec.kind]
    args.output_dir.mkdir(parents=True, exist_ok=False)

    def query_fn_factory(base_url: str) -> QueryFn:
        target = EndpointSpec(kind=spec.kind, model=spec.model, base_url=base_url)
        return make_query_fn(target, timeout_sec=args.timeout)

    def is_success(status_code: int, body: Any, payload: dict[str, Any]) -> bool:
        option_keys = list(payload["questions"][QUESTION_ID]["criteria"])
        return (
            parse_choice_response(status_code, body, option_keys).probabilities
            is not None
        )

    measured_at = _utc_now()
    measurement = runner(
        label=args.label,
        servers=servers,
        ready_path=ready_path,
        query_fn_factory=query_fn_factory,
        is_success=is_success,
        plan=plan,
        log_dir=args.output_dir,
        startup_timeout_sec=args.startup_timeout,
        sample_interval_sec=args.sample_interval,
    )
    result = {
        **measurement,
        "endpoint": spec.name,
        "ports": list(args.ports or []),
        "items": [str(path) for path in args.items],
        "long_items": None if args.long_items is None else str(args.long_items),
        "long_item_id": args.long_item_id,
        "measured_at": measured_at,
        "finished_at": _utc_now(),
    }
    _write_json(args.output_dir / "result.json", result)
    return result


def load_summary_command(args: argparse.Namespace) -> dict[str, Any]:
    """`load-summary` サブコマンドを実行し、複数回の `load` の結果を構成 (`label`) ごとにまとめて書く。

    Args:
        args (argparse.Namespace): `parse_args` の結果。

    Returns:
        dict[str, Any]: 書いた内容 (`aggregate_load_results` の値)。

    Raises:
        ValueError: 結果が不正な場合 (`aggregate_load_results` を参照)。
        FileExistsError: 出力先が既にある場合。
    """
    if args.output.exists():
        raise FileExistsError(f"出力先が既にあります: {args.output}。")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    aggregated = aggregate_load_results(results)
    _write_json(args.output, aggregated)
    return aggregated


def main(argv: Sequence[str] | None = None) -> int:
    """コマンドラインの入口。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    try:
        return _run_command(args)
    except (FileExistsError, UsageError) as error:
        exit_usage_error(str(error))


def _input_files(args: argparse.Namespace) -> list[Path]:
    """サブコマンドが読む入力のファイルを返す。

    Args:
        args (argparse.Namespace): `parse_args` の結果。

    Returns:
        list[Path]: 存在が必要な入力のファイル。省略できる引数が省略されている場合は含めない。
    """
    if args.command == "build":
        return [args.banking77] if args.set_name == "e2" else []
    if args.command == "run":
        return [args.items, *([args.ids_file] if args.ids_file else [])]
    if args.command == "summarize":
        return list(args.records)
    if args.command == "latency":
        return [args.items]
    if args.command == "load":
        return [*args.items, *([args.long_items] if args.long_items else [])]
    return list(args.results)


def _run_command(args: argparse.Namespace) -> int:
    """サブコマンドを実行する。

    Returns:
        int: 終了コード。

    Raises:
        FileExistsError: 出力先が既にある場合。`main` が引数の誤りとして扱う。
        UsageError: サブコマンドの引数の誤り。`main` が引数の誤りとして扱う。
    """
    for path in _input_files(args):
        if not path.is_file():
            exit_usage_error(f"入力のファイルが見つかりません: {path}。")
    if args.command == "build":
        key_style = args.key_style or ("label" if args.set_name == "e1" else "neutral")
        if args.set_name == "e1" and key_style != "label":
            exit_usage_error("e1 の候補のキーは label だけを指定できます。")
        problems = build_problems(
            args.set_name,
            variant=args.variant,
            banking77_path=args.banking77,
            limit=args.limit,
        )
        items = [problem.to_eval_item(key_style) for problem in problems]
        write_items(items, args.output)
        print(f"{len(items)} 件の項目を {args.output} に書き出し。")
    elif args.command == "run":
        info = run_command(args)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif args.command == "summarize":
        records: list[dict[str, Any]] = []
        for path in args.records:
            with path.open(encoding="utf-8") as handle:
                records.extend(json.loads(line) for line in handle if line.strip())
        summary = summarize_records(records, reference=args.reference)
        _write_json(args.output, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "latency":
        result = latency_command(args)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    elif args.command == "load":
        result = load_command(args)
        print(json.dumps(result["phases"], ensure_ascii=False, indent=2))
    else:
        aggregated = load_summary_command(args)
        print(json.dumps(aggregated, ensure_ascii=False, indent=2))
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
