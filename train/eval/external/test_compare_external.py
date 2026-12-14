"""他実装への評価の送信と集計 (`eval.external.compare_external`) のユニットテスト。

外部の API は呼ばない。通信は `httpx.MockTransport` か、偽の問い合わせ関数で置き換える。
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from common.exit_codes import CommandExit, UsageError
from eval.external.compare_external import (
    ChoiceOutcome,
    EndpointSpec,
    build_headers,
    build_problems,
    build_request,
    compare_with_reference,
    latency_command,
    load_command,
    load_summary_command,
    main,
    make_query_fn,
    measure_latency,
    outcomes_from_records,
    parse_args,
    parse_choice_response,
    query_with_retry,
    resolve_url,
    run_command,
    run_items,
    summarize_accuracy_calibration,
    summarize_order,
    summarize_records,
    summarize_repeats,
    unwrap_response,
    write_items,
)
from eval.external.external_metrics import (
    equal_width_ece,
    multiclass_brier,
    signed_calibration_error,
    smooth_ece,
    wilson_interval,
)
from eval.external.external_sets import ChoiceProblem, build_order_problems
from eval.harness.collect_model_outputs import EvalItem, load_items

ACCOUNT_ID = "account-0123"
"""テスト用の Workers AI のアカウントの ID。"""

API_TOKEN = "token-secret-value"
"""テスト用の API トークン。記録に残らないことを確かめる。"""

WORKERS_ENV = {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID, "CLOUDFLARE_AUTH_TOKEN": API_TOKEN}
"""Workers AI の環境変数。"""


def make_problem(problem_id: str, labels: list[str], gold: str) -> ChoiceProblem:
    """説明文がラベルの大文字である、`e2` の問題を作る。"""
    return ChoiceProblem(
        problem_id=problem_id,
        set_name="e2",
        state=f"{problem_id} の状態",
        instructions="分類してください。",
        options=tuple((label, label.upper()) for label in labels),
        gold_label=gold,
    )


def answer_body(probabilities: dict[str, float], **extra: Any) -> dict[str, Any]:
    """System One の Choice の応答の本文を作る。"""
    return {
        "model": "fake-model",
        "answers": {"q": {"type": "choice", "probabilities": probabilities}},
        "usage": {"input_tokens": 42},
        **extra,
    }


def label_preferring_query(preferred: str, weight: float = 0.7):
    """説明文が `preferred` の候補に `weight`、残りに均等に確率を配る偽の問い合わせ関数を作る。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        criteria: dict[str, str] = payload["questions"]["q"]["criteria"]
        rest = (1.0 - weight) / (len(criteria) - 1)
        probabilities = {
            key: weight if text == preferred else rest for key, text in criteria.items()
        }
        return 200, answer_body(probabilities)

    return query


def first_position_query(payload: dict[str, Any]) -> tuple[int, Any]:
    """先頭の候補に 0.7、残りに均等に確率を配る偽の問い合わせ関数。"""
    keys = list(payload["questions"]["q"]["criteria"])
    rest = 0.3 / (len(keys) - 1)
    return 200, answer_body(
        {key: 0.7 if index == 0 else rest for index, key in enumerate(keys)}
    )


class FakeClock:
    """呼ぶたびに `step` 秒ずつ進む時計。"""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class TestEndpointSpec:
    """`EndpointSpec` のテスト。"""

    @pytest.mark.parametrize(
        ("spec", "name"),
        [
            (EndpointSpec("sokuto", base_url="http://localhost:1"), "sokuto"),
            (
                EndpointSpec("laya", "multilingual", "http://localhost:2"),
                "laya:multilingual",
            ),
            (EndpointSpec("workers-ai", "clef-flash"), "workers-ai:clef-flash"),
        ],
        ids=["sokuto", "laya", "workers_ai"],
    )
    def test_valid_specs(self, spec: EndpointSpec, name: str) -> None:
        """正しい指定が検証を通り、名前にモデルが入ることを確かめる。"""
        spec.validate()
        assert spec.name == name

    @pytest.mark.parametrize(
        "spec",
        [
            EndpointSpec("jev", "jev-1.14.0"),
            EndpointSpec("sokuto"),
            EndpointSpec("sokuto", "tier2", "http://localhost:1"),
            EndpointSpec("laya", base_url="http://localhost:2"),
            EndpointSpec("workers-ai", "clef-pro"),
            EndpointSpec("workers-ai", "clef", "http://localhost:3"),
        ],
        ids=[
            "unknown_kind",
            "sokuto_without_url",
            "sokuto_with_model",
            "laya_without_model",
            "workers_ai_unknown_model",
            "workers_ai_with_url",
        ],
    )
    def test_rejects_invalid_specs(self, spec: EndpointSpec) -> None:
        """不正な組み合わせを ValueError にすることを確かめる。"""
        with pytest.raises(UsageError):
            spec.validate()


class TestRequestAndConnection:
    """本文、URL、ヘッダー、応答の包みと、`make_query_fn` のテスト。"""

    @pytest.mark.parametrize(
        ("spec", "model"),
        [
            (EndpointSpec("sokuto", base_url="http://h"), None),
            (EndpointSpec("laya", "multilingual", "http://h"), "multilingual"),
            (EndpointSpec("workers-ai", "clef-omni"), "clef-omni"),
        ],
        ids=["sokuto", "laya", "workers_ai"],
    )
    def test_build_request(self, spec: EndpointSpec, model: str | None) -> None:
        """質問を `q` に入れ、laya と workers-ai だけに `model` を足すことを確かめる。"""
        item = make_problem("p", ["a", "b"], "a").to_eval_item()
        payload = build_request(spec, item)
        assert payload["state"] == item.state
        assert payload["questions"] == {"q": item.question}
        assert payload.get("model") == model

    def test_resolve_url(self) -> None:
        """手元のサーバーと Workers AI の URL を確かめる。"""
        assert (
            resolve_url(EndpointSpec("sokuto", base_url="http://h:1/"), {})
            == "http://h:1/v1/systemone"
        )
        assert resolve_url(EndpointSpec("workers-ai", "clef"), WORKERS_ENV) == (
            f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/cloudflare/clef"
        )

    def test_headers_carry_token_only_for_workers_ai(self) -> None:
        """Workers AI だけに Bearer のトークンを付けることを確かめる。"""
        assert "Authorization" not in build_headers(
            EndpointSpec("laya", "multilingual", "http://h"), WORKERS_ENV
        )
        headers = build_headers(EndpointSpec("workers-ai", "clef"), WORKERS_ENV)
        assert headers["Authorization"] == f"Bearer {API_TOKEN}"

    @pytest.mark.parametrize(
        "env",
        [
            {},
            {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID},
            {"CLOUDFLARE_AUTH_TOKEN": API_TOKEN},
        ],
        ids=["none", "without_token", "without_account"],
    )
    def test_missing_credentials(self, env: dict[str, str]) -> None:
        """環境変数が無い場合を ValueError にし、値をエラー文に含めないことを確かめる。"""
        with pytest.raises(UsageError) as error:
            make_query_fn(EndpointSpec("workers-ai", "clef"), env=env)
        assert API_TOKEN not in str(error.value)
        assert ACCOUNT_ID not in str(error.value)

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ({"result": {"answers": {}}, "success": True}, {"answers": {}}),
            (
                {"success": False, "errors": [{"code": 1}]},
                {"success": False, "errors": [{"code": 1}]},
            ),
            (
                {"result": None, "success": False, "errors": [{"code": 2}]},
                {"result": None, "success": False, "errors": [{"code": 2}]},
            ),
            (None, None),
        ],
        ids=["success", "failure", "failure_with_result", "not_json"],
    )
    def test_unwrap_workers_ai(self, body: Any, expected: Any) -> None:
        """Workers AI の成功の包みだけを外すことを確かめる。"""
        assert unwrap_response(EndpointSpec("workers-ai", "clef"), body) == expected

    def test_unwrap_keeps_local_body(self) -> None:
        """手元のサーバーの応答は、`result` を持っていても変えないことを確かめる。"""
        body = {"result": 1}
        assert (
            unwrap_response(EndpointSpec("sokuto", base_url="http://h"), body) is body
        )

    def test_workers_ai_query_over_transport(self) -> None:
        """URL、ヘッダー、本文を送り、包みを外した応答を返すことを確かめる。"""
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(
                200, json={"result": answer_body({"o01": 1.0}), "success": True}
            )

        query = make_query_fn(
            EndpointSpec("workers-ai", "clef-flash"),
            env=WORKERS_ENV,
            transport=httpx.MockTransport(handler),
        )
        status, body = query({"model": "clef-flash", "state": "s", "questions": {}})
        assert status == 200
        assert body["answers"]["q"]["probabilities"] == {"o01": 1.0}
        assert str(seen[0].url).endswith(
            f"/accounts/{ACCOUNT_ID}/ai/run/@cf/cloudflare/clef-flash"
        )
        assert seen[0].headers["Authorization"] == f"Bearer {API_TOKEN}"
        assert json.loads(seen[0].content) == {
            "model": "clef-flash",
            "state": "s",
            "questions": {},
        }

    def test_transport_error_returns_status_zero(self) -> None:
        """接続の失敗を例外にせず、ステータス 0 で返すことを確かめる。"""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        query = make_query_fn(
            EndpointSpec("sokuto", base_url="http://h"),
            transport=httpx.MockTransport(handler),
        )
        status, body = query({})
        assert status == 0
        assert "ConnectError" in body["error"]["message"]

    def test_non_json_body_returns_none(self) -> None:
        """JSON でない本文を None で返すことを確かめる。"""
        query = make_query_fn(
            EndpointSpec("sokuto", base_url="http://h"),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(502, text="bad")
            ),
        )
        assert query({}) == (502, None)


class TestQueryWithRetry:
    """`query_with_retry` のテスト。"""

    @staticmethod
    def scripted(statuses: list[int]):
        """決めた順にステータスを返す偽の問い合わせ関数を作る。"""
        remaining = list(statuses)

        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            return remaining.pop(0), {"n": len(remaining)}

        return query

    def test_retries_with_doubling_wait(self) -> None:
        """429 と 503 を、待ち時間を倍にしながら再送することを確かめる。"""
        waits: list[float] = []
        attempt = query_with_retry(
            self.scripted([429, 503, 200]),
            {},
            max_retries=5,
            initial_wait_sec=1.5,
            sleep=waits.append,
            clock=FakeClock(0.25),
        )
        assert (attempt.status_code, attempt.attempts) == (200, 3)
        assert waits == [1.5, 3.0]
        assert attempt.latency_ms == pytest.approx(250.0)

    def test_gives_up_after_max_retries(self) -> None:
        """再送の上限に達したら、最後の応答を返すことを確かめる。"""
        waits: list[float] = []
        attempt = query_with_retry(
            self.scripted([429, 429, 429]),
            {},
            max_retries=2,
            initial_wait_sec=1.0,
            sleep=waits.append,
        )
        assert (attempt.status_code, attempt.attempts) == (429, 3)
        assert waits == [1.0, 2.0]

    @pytest.mark.parametrize(
        "status", [200, 400, 404], ids=["ok", "bad_request", "not_found"]
    )
    def test_does_not_retry_other_statuses(self, status: int) -> None:
        """再送の対象でないステータスは、1 回で返すことを確かめる。"""
        waits: list[float] = []
        attempt = query_with_retry(self.scripted([status]), {}, sleep=waits.append)
        assert (attempt.status_code, attempt.attempts, waits) == (status, 1, [])

    @pytest.mark.parametrize(
        ("max_retries", "initial_wait_sec"),
        [(-1, 1.0), (0, -0.5)],
        ids=["retries", "wait"],
    )
    def test_rejects_negative_arguments(
        self, max_retries: int, initial_wait_sec: float
    ) -> None:
        """負の上限と待ち時間を ValueError にすることを確かめる。"""
        with pytest.raises(UsageError):
            query_with_retry(
                self.scripted([200]),
                {},
                max_retries=max_retries,
                initial_wait_sec=initial_wait_sec,
            )


class TestParseChoiceResponse:
    """`parse_choice_response` のテスト。"""

    def test_normalizes_probabilities(self) -> None:
        """和で割った確率と、`model`、`input_tokens` を返すことを確かめる。"""
        parsed = parse_choice_response(
            200, answer_body({"o01": 0.6, "o02": 0.396}), ["o01", "o02"]
        )
        assert parsed.error == ""
        assert parsed.probabilities == pytest.approx(
            {"o01": 0.6 / 0.996, "o02": 0.396 / 0.996}
        )
        assert parsed.probability_sum == pytest.approx(0.996)
        assert (parsed.response_model, parsed.input_tokens) == ("fake-model", 42)

    @pytest.mark.parametrize(
        ("status", "body", "message"),
        [
            (
                429,
                {"error": {"code": "rate_limited", "message": "slow down"}},
                "HTTP 429",
            ),
            (200, {"answers": {}}, "answers.q.probabilities"),
            (200, answer_body({"o01": 1.0}), "一致しません"),
            (200, answer_body({"o01": 0.5, "o02": 0.4}), "和が 1 から離れています"),
            (200, answer_body({"o01": float("nan"), "o02": 0.5}), "0 以上 1 以下"),
            (200, answer_body({"o01": True, "o02": 0.0}), "0 以上 1 以下"),
            (200, answer_body({"o01": 1.5, "o02": -0.5}), "0 以上 1 以下"),
            (200, None, "answers.q.probabilities"),
        ],
        ids=[
            "http_error",
            "missing_answer",
            "key_mismatch",
            "sum_off",
            "nan",
            "bool",
            "out_of_range",
            "not_json",
        ],
    )
    def test_failures(self, status: int, body: Any, message: str) -> None:
        """失敗の理由を返し、確率を None にすることを確かめる。"""
        parsed = parse_choice_response(status, body, ["o01", "o02"])
        assert parsed.probabilities is None
        assert message in parsed.error

    def test_ignores_bool_input_tokens(self) -> None:
        """`usage.input_tokens` が真偽値なら、トークン数として読まないことを確かめる。"""
        body = answer_body({"o01": 1.0, "o02": 0.0}, usage={"input_tokens": True})
        parsed = parse_choice_response(200, body, ["o01", "o02"])
        assert parsed.error == ""
        assert parsed.input_tokens is None

    def test_keeps_metadata_on_failure(self) -> None:
        """失敗しても、読めた `model` と `input_tokens` を返すことを確かめる。"""
        parsed = parse_choice_response(200, answer_body({"o01": 1.0}), ["o01", "o02"])
        assert (parsed.response_model, parsed.input_tokens) == ("fake-model", 42)


class TestRunItems:
    """`run_items` と `outcomes_from_records` のテスト。"""

    def test_records_each_send(self) -> None:
        """送信ごとに記録を作り、繰り返しの番号と失敗を記録することを確かめる。"""
        items = [
            make_problem("p0", ["a", "b"], "a").to_eval_item(),
            make_problem("p1", ["b", "a"], "a").to_eval_item(),
        ]
        responses = [
            (200, answer_body({"o01": 0.8, "o02": 0.2})),
            (200, answer_body({"o01": 0.7, "o02": 0.3})),
            (400, {"error": {"code": "invalid_request", "message": "bad"}}),
            (200, answer_body({"o01": 0.1, "o02": 0.9})),
        ]

        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            return responses.pop(0)

        progress: list[tuple[int, int]] = []
        records = run_items(
            items,
            EndpointSpec("laya", "multilingual", "http://h"),
            query,
            repeats=2,
            progress=lambda done, total: progress.append((done, total)),
        )
        assert [(r["item_id"], r["repeat"], r["status"]) for r in records] == [
            ("p0", 0, "ok"),
            ("p0", 1, "ok"),
            ("p1", 0, "error"),
            ("p1", 1, "ok"),
        ]
        assert records[0]["endpoint"] == "laya:multilingual"
        assert records[0]["requested_model"] == "multilingual"
        assert records[0]["request"]["model"] == "multilingual"
        assert records[0]["probabilities"] == {"o01": 0.8, "o02": 0.2}
        assert records[2]["http_status"] == 400
        assert "invalid_request" in records[2]["error"]
        assert progress[-1] == (4, 4)

    def test_records_do_not_contain_token(self) -> None:
        """Workers AI の記録に、API トークンとアカウントの ID が残らないことを確かめる。"""
        query = make_query_fn(
            EndpointSpec("workers-ai", "clef"),
            env=WORKERS_ENV,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "result": answer_body({"o01": 0.5, "o02": 0.5}),
                        "success": True,
                    },
                )
            ),
        )
        records = run_items(
            [make_problem("p", ["a", "b"], "a").to_eval_item()],
            EndpointSpec("workers-ai", "clef"),
            query,
        )
        dumped = json.dumps(records, ensure_ascii=False)
        assert API_TOKEN not in dumped
        assert ACCOUNT_ID not in dumped
        assert records[0]["status"] == "ok"

    def test_failure_records_do_not_contain_credentials(self) -> None:
        """失敗の応答と接続の失敗でも、トークンとアカウントの ID が記録に残らないことを確かめる。"""
        responses = iter(
            [
                httpx.Response(
                    403,
                    json={
                        "success": False,
                        "errors": [
                            {
                                "message": f"account {ACCOUNT_ID} rejected Bearer {API_TOKEN}"
                            }
                        ],
                    },
                ),
                None,
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            response = next(responses)
            if response is None:
                raise httpx.ConnectError(
                    f"failed to reach {request.url}", request=request
                )
            return response

        spec = EndpointSpec("workers-ai", "clef")
        query = make_query_fn(
            spec, env=WORKERS_ENV, transport=httpx.MockTransport(handler)
        )
        records = run_items(
            [
                make_problem("p0", ["a", "b"], "a").to_eval_item(),
                make_problem("p1", ["a", "b"], "a").to_eval_item(),
            ],
            spec,
            query,
            max_retries=0,
        )
        assert [record["status"] for record in records] == ["error", "error"]
        assert "ConnectError" in records[1]["error"]
        dumped = json.dumps(records, ensure_ascii=False)
        assert API_TOKEN not in dumped
        assert ACCOUNT_ID not in dumped

    def test_run_json_does_not_contain_credentials(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Workers AI の実行の情報に、トークンとアカウントの ID が残らないことを確かめる。"""
        for name, value in WORKERS_ENV.items():
            monkeypatch.setenv(name, value)
        items_path = tmp_path / "items.jsonl"
        write_items([make_problem("p", ["a", "b"], "a").to_eval_item()], items_path)
        output_dir = tmp_path / "out"
        args = parse_args(
            [
                "run",
                "--items",
                str(items_path),
                "--endpoint",
                "workers-ai",
                "--model",
                "clef",
                "--output-dir",
                str(output_dir),
            ]
        )
        run_command(args, query_fn=first_position_query)
        text = (output_dir / "run.json").read_text(encoding="utf-8")
        assert API_TOKEN not in text
        assert ACCOUNT_ID not in text

    def test_rejects_items_without_option_keys(self) -> None:
        """`option_keys` の無い項目を ValueError にすることを確かめる。"""
        item = EvalItem("x", "s", {"type": "choice", "criteria": {"a": "A"}})
        with pytest.raises(ValueError):
            run_items(
                [item],
                EndpointSpec("sokuto", base_url="http://h"),
                first_position_query,
            )

    def test_rejects_zero_repeats(self) -> None:
        """送る回数 0 を ValueError にすることを確かめる。"""
        with pytest.raises(UsageError):
            run_items(
                [],
                EndpointSpec("sokuto", base_url="http://h"),
                first_position_query,
                repeats=0,
            )

    def test_outcomes_map_neutral_keys_to_labels(self) -> None:
        """中立な ID の確率を、提示の順のラベルに戻すことを確かめる。"""
        item = make_problem("p", ["b", "a", "c"], "a").to_eval_item()
        records = run_items(
            [item], EndpointSpec("sokuto", base_url="http://h"), first_position_query
        )
        outcome = outcomes_from_records(records)[0]
        assert outcome.probabilities == pytest.approx({"b": 0.7, "a": 0.15, "c": 0.15})
        assert (outcome.predicted_label, outcome.gold_label, outcome.correct) == (
            "b",
            "a",
            False,
        )
        assert (outcome.predicted_position, outcome.gold_position) == (0, 1)
        assert outcome.set_name == "e2"

    def test_outcomes_reject_missing_probabilities(self) -> None:
        """成功の記録の確率に候補のキーが欠けていれば、ValueError にすることを確かめる。"""
        item = make_problem("p", ["a", "b"], "a").to_eval_item()
        records = run_items(
            [item], EndpointSpec("sokuto", base_url="http://h"), first_position_query
        )
        records[0]["probabilities"] = {"o01": 1.0}
        with pytest.raises(ValueError):
            outcomes_from_records(records)

    def test_outcomes_skip_failures(self) -> None:
        """失敗した記録を除くことを確かめる。"""
        records = [{"status": "error", "item_id": "x", "meta": {}}]
        assert outcomes_from_records(records) == []


def outcome(
    item_id: str,
    probabilities: list[float],
    gold: int,
    *,
    base: str | None = None,
    shift: int | None = None,
    repeat: int = 0,
    labels: list[str] | None = None,
) -> ChoiceOutcome:
    """確率の並びから結果を作る。ラベルは既定で `l0`、`l1`、... とする。"""
    option_labels = labels or [f"l{index}" for index in range(len(probabilities))]
    return ChoiceOutcome(
        item_id=item_id,
        repeat=repeat,
        set_name="e2",
        base_problem_id=base,
        shift=shift,
        option_labels=tuple(option_labels),
        gold_label=option_labels[gold],
        probabilities=dict(zip(option_labels, probabilities, strict=True)),
    )


class TestSummaries:
    """集計の関数のテスト。"""

    def test_accuracy_and_calibration(self) -> None:
        """正解率、確信度、較正の指標を、指標の関数の値と突き合わせる。"""
        outcomes = [
            outcome("a", [0.75, 0.25], 0),
            outcome("b", [0.5, 0.5], 1),
            outcome("c", [0.25, 0.75], 0),
        ]
        summary = summarize_accuracy_calibration(outcomes, num_resamples=200)
        assert (summary["count"], summary["correct"]) == (3, 1)
        assert summary["accuracy"] == pytest.approx(1 / 3)
        assert summary["accuracy_ci"] == pytest.approx(list(wilson_interval(1, 3)))
        # 同率の b は提示の順で先の l0 を選び、不正解になる。
        assert summary["mean_confidence"] == pytest.approx((0.75 + 0.5 + 0.75) / 3)
        assert summary["signed_calibration_error"] == pytest.approx(
            signed_calibration_error([0.75, 0.5, 0.75], [1, 0, 0])
        )
        lower, upper = summary["signed_calibration_error_ci"]
        assert lower <= summary["signed_calibration_error"] <= upper
        assert summary["brier"] == pytest.approx(
            multiclass_brier([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]], [0, 1, 0])
        )
        assert set(summary) >= {
            "smooth_ece",
            "smooth_ece_sigma_005",
            "ece_10_bins",
            "ece_15_bins",
        }

    def test_calibration_uses_documented_bandwidths_and_bins(self) -> None:
        """smooth ECE の幅 (0.10、0.05) と等幅ビンの数 (10、15) を、指標の関数に渡すことを確かめる。

        確信度 0.62 (正解) と 0.68 (不正解) は、10 区間では同じ区間に、15 区間では別の区間に入る。
        """
        outcomes = [outcome("a", [0.62, 0.38], 0), outcome("b", [0.68, 0.32], 1)]
        summary = summarize_accuracy_calibration(outcomes, num_resamples=50)
        confidences = [0.62, 0.68]
        corrects = [1, 0]
        assert summary["smooth_ece"] == pytest.approx(
            smooth_ece(confidences, corrects, bandwidth=0.10)
        )
        assert summary["smooth_ece_sigma_005"] == pytest.approx(
            smooth_ece(confidences, corrects, bandwidth=0.05)
        )
        assert summary["smooth_ece"] != pytest.approx(summary["smooth_ece_sigma_005"])
        assert summary["ece_10_bins"] == pytest.approx(0.15)
        assert summary["ece_15_bins"] == pytest.approx(0.53)
        assert summary["ece_15_bins"] == pytest.approx(
            equal_width_ece(confidences, corrects, num_bins=15)
        )

    def test_accuracy_rejects_empty(self) -> None:
        """空の結果を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            summarize_accuracy_calibration([])

    def test_order_for_label_consistent_model(self) -> None:
        """ラベルで答えが決まるモデルは、シフトしても予測が変わらず、TVD が 0 になることを確かめる。"""
        problems = build_order_problems(
            [make_problem("p", ["a", "b", "c", "d"], "c")],
            [0, 1, 2, 3],
            gold_first=False,
        )
        records = run_items(
            [problem.to_eval_item() for problem in problems],
            EndpointSpec("sokuto", base_url="http://h"),
            label_preferring_query("C"),
        )
        summary = summarize_order(outcomes_from_records(records))
        assert (summary["num_problems"], summary["num_outcomes"]) == (1, 4)
        assert (summary["flip_count"], summary["flip_rate"]) == (0, 0.0)
        assert summary["mean_tvd"] == pytest.approx(0.0)
        assert summary["max_tvd"] == pytest.approx(0.0)
        assert summary["accuracy"] == 1.0
        assert summary["accuracy_by_gold_position"] == {
            "0": 1.0,
            "1": 1.0,
            "2": 1.0,
            "3": 1.0,
        }
        assert summary["selection_share_by_position"] == {
            "0": 0.25,
            "1": 0.25,
            "2": 0.25,
            "3": 0.25,
        }

    def test_order_for_position_biased_model(self) -> None:
        """先頭を選ぶモデルは、予測が変わり、正解が先頭のときだけ当たることを確かめる。

        先頭に 0.7、残りに 0.1 を配るため、シフトの組の TVD は 0.6 である。
        """
        problems = build_order_problems(
            [make_problem("p", ["a", "b", "c", "d"], "c")],
            [0, 1, 2, 3],
            gold_first=True,
        )
        records = run_items(
            [problem.to_eval_item() for problem in problems],
            EndpointSpec("sokuto", base_url="http://h"),
            first_position_query,
        )
        summary = summarize_order(outcomes_from_records(records))
        assert (summary["flip_count"], summary["flip_rate"]) == (1, 1.0)
        assert summary["mean_tvd"] == pytest.approx(0.6)
        assert summary["max_tvd"] == pytest.approx(0.6)
        assert summary["accuracy_by_gold_position"] == {
            "0": 1.0,
            "1": 0.0,
            "2": 0.0,
            "3": 0.0,
        }
        assert summary["selection_share_by_position"] == {"0": 1.0}
        assert summary["flip_rate_ci"] == pytest.approx(list(wilson_interval(1, 1)))

    @pytest.mark.parametrize(
        "outcomes",
        [
            [],
            [outcome("a", [1.0, 0.0], 0)],
            [outcome("a-r00", [1.0, 0.0], 0, base="a", shift=0)],
        ],
        ids=["empty", "without_shift", "single_shift"],
    )
    def test_order_rejects_invalid_input(self, outcomes: list[ChoiceOutcome]) -> None:
        """空、シフトの情報が無い、1 件しかない問題を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            summarize_order(outcomes)

    def test_repeats(self) -> None:
        """繰り返しの確率の揺れと、予測が変わった項目を数えることを確かめる。"""
        outcomes = [
            outcome("a", [0.75, 0.25], 0, repeat=0),
            outcome("a", [0.5, 0.5], 0, repeat=1),
            outcome("a", [0.625, 0.375], 0, repeat=2),
            outcome("b", [0.25, 0.75], 1, repeat=0),
            outcome("b", [0.75, 0.25], 1, repeat=1),
            outcome("c", [1.0, 0.0], 0, repeat=0),
        ]
        assert summarize_repeats(outcomes) == {
            "num_items": 2,
            "max_abs_difference": 0.5,
            "mean_max_abs_difference": 0.375,
            "top1_changed": 1,
        }

    def test_repeats_without_repetition(self) -> None:
        """繰り返しの無い結果では、件数 0 だけを返すことを確かめる。"""
        assert summarize_repeats([outcome("a", [1.0, 0.0], 0)]) == {"num_items": 0}

    def test_compare_with_reference(self) -> None:
        """共通の項目だけで McNemar 検定を行い、Holm 法で p 値を調整することを確かめる。"""
        right = [0.9, 0.1]
        wrong = [0.1, 0.9]
        reference = [outcome(f"i{n}", right, 0) for n in range(10)]
        other_a = [outcome(f"i{n}", wrong, 0) for n in range(9)] + [
            outcome("i9", right, 0)
        ]
        other_b = [outcome("i0", wrong, 0), outcome("x", right, 0)]
        comparisons = compare_with_reference(
            {"sokuto": reference, "laya": other_a, "clef": other_b, "empty": []},
            "sokuto",
        )
        assert [c["other"] for c in comparisons] == ["clef", "laya"]
        clef, laya = comparisons
        assert (
            clef["num_pairs"],
            clef["only_reference_correct"],
            clef["only_other_correct"],
        ) == (1, 1, 0)
        assert (laya["num_pairs"], laya["only_reference_correct"]) == (10, 9)
        assert clef["p_value"] == pytest.approx(1.0)
        assert laya["p_value"] == pytest.approx(2 / 2**9)
        assert laya["p_value_holm"] == pytest.approx(2 * laya["p_value"])
        assert clef["p_value_holm"] == pytest.approx(1.0)

    @pytest.mark.parametrize("repeated", ["reference", "other"])
    def test_compare_uses_first_send_only(self, repeated: str) -> None:
        """2 回目以降の送信の正誤を、比較に使わないことを確かめる。"""
        right = [0.9, 0.1]
        wrong = [0.1, 0.9]
        reference = [outcome("i0", right, 0)]
        other = [outcome("i0", wrong, 0)]
        if repeated == "reference":
            reference.append(outcome("i0", wrong, 0, repeat=1))
        else:
            other.append(outcome("i0", right, 0, repeat=1))
        (comparison,) = compare_with_reference(
            {"sokuto": reference, "laya": other}, "sokuto"
        )
        assert (
            comparison["only_reference_correct"],
            comparison["only_other_correct"],
        ) == (
            1,
            0,
        )

    def test_summarize_records_groups_by_endpoint_and_set(self) -> None:
        """接続先と問題セットごとに、主、順序、繰り返し、失敗、トークン数を集計することを確かめる。"""
        main_items = [
            make_problem(f"p{n}", ["a", "b", "c"], "c").to_eval_item() for n in range(4)
        ]
        order_items = [
            problem.to_eval_item()
            for problem in build_order_problems(
                [make_problem("q", ["a", "b", "c"], "c")], [0, 1, 2], gold_first=False
            )
        ]
        sokuto = EndpointSpec("sokuto", base_url="http://h")
        laya = EndpointSpec("laya", "multilingual", "http://h")
        records = run_items(
            main_items + order_items, sokuto, label_preferring_query("C")
        )
        records += run_items(main_items, laya, first_position_query, repeats=2)

        def failing(payload: dict[str, Any]) -> tuple[int, Any]:
            return 400, {"error": {"code": "bad"}}

        records += run_items(main_items[:1], laya, failing)
        summary = summarize_records(records, reference="sokuto", num_resamples=100)
        sokuto_e2 = summary["endpoints"]["sokuto"]["e2:neutral"]
        laya_e2 = summary["endpoints"]["laya:multilingual"]["e2:neutral"]
        assert (sokuto_e2["records"], sokuto_e2["failures"]) == (7, 0)
        assert sokuto_e2["input_tokens"] == 7 * 42
        assert sokuto_e2["input_tokens_missing"] == 0
        assert sokuto_e2["response_models"] == ["fake-model"]
        assert sokuto_e2["main"]["count"] == 4
        assert sokuto_e2["main"]["accuracy"] == 1.0
        assert sokuto_e2["order"]["num_outcomes"] == 3
        assert "repeats" not in sokuto_e2
        assert (laya_e2["records"], laya_e2["failures"]) == (9, 1)
        assert laya_e2["main"]["count"] == 4
        assert laya_e2["main"]["accuracy"] == 0.0
        assert laya_e2["repeats"]["num_items"] == 4
        assert "order" not in laya_e2
        (comparison,) = summary["comparisons"]["e2:neutral"]
        assert (comparison["other"], comparison["num_pairs"]) == (
            "laya:multilingual",
            4,
        )

    def test_summarize_records_separates_key_styles(self) -> None:
        """同じ接続先の、キーの付け方が違う記録を、別の集計にすることを確かめる。"""
        problems = [make_problem(f"p{n}", ["a", "b"], "a") for n in range(3)]
        spec = EndpointSpec("sokuto", base_url="http://h")
        records = run_items(
            [problem.to_eval_item("neutral") for problem in problems],
            spec,
            first_position_query,
        )
        records += run_items(
            [problem.to_eval_item("label") for problem in problems[:2]],
            spec,
            first_position_query,
        )
        summary = summarize_records(records, reference="sokuto", num_resamples=10)
        by_set = summary["endpoints"]["sokuto"]
        assert by_set["e2:neutral"]["main"]["count"] == 3
        assert by_set["e2:label"]["main"]["count"] == 2

    def test_summarize_records_rejects_duplicates(self) -> None:
        """同じ接続先、問題セット、項目、回の成功の記録が重なれば ValueError にすることを確かめる。

        失敗の記録と成功の記録が重なる場合 (送り直し) は、`test_summarize_records_groups_by_endpoint_and_set` で受け付ける。
        """
        records = run_items(
            [make_problem("p", ["a", "b"], "a").to_eval_item()],
            EndpointSpec("sokuto", base_url="http://h"),
            first_position_query,
        )
        with pytest.raises(ValueError):
            summarize_records(records + records, num_resamples=10)

    def test_summarize_records_counts_missing_tokens(self) -> None:
        """入力トークン数の無い記録の数を出すことを確かめる。"""
        items = [
            make_problem(f"p{n}", ["a", "b"], "a").to_eval_item() for n in range(2)
        ]
        records = run_items(
            items, EndpointSpec("sokuto", base_url="http://h"), first_position_query
        )
        records[1]["input_tokens"] = None
        summary = summarize_records(records, num_resamples=10)
        e2 = summary["endpoints"]["sokuto"]["e2:neutral"]
        assert (e2["input_tokens"], e2["input_tokens_missing"]) == (42, 1)

    def test_summarize_records_rejects_unknown_reference(self) -> None:
        """記録に無い基準の接続先を ValueError にすることを確かめる。"""
        records = run_items(
            [make_problem("p", ["a", "b"], "a").to_eval_item()],
            EndpointSpec("sokuto", base_url="http://h"),
            first_position_query,
        )
        with pytest.raises(ValueError):
            summarize_records(records, reference="soktuo", num_resamples=10)

    def test_summarize_records_without_reference(self) -> None:
        """基準を指定しない場合は、比較を出さないことを確かめる。"""
        records = run_items(
            [make_problem("p", ["a", "b"], "a").to_eval_item()],
            EndpointSpec("sokuto", base_url="http://h"),
            first_position_query,
        )
        assert summarize_records(records, num_resamples=10)["comparisons"] == {}


def latency_payload() -> dict[str, Any]:
    """遅延の測定に送る、候補 2 つの本文を作る。"""
    return build_request(
        EndpointSpec("sokuto", base_url="http://h"),
        make_problem("p", ["a", "b"], "a").to_eval_item(),
    )


class TestMeasureLatency:
    """`measure_latency` のテスト。"""

    def test_discards_warmup_and_failures(self) -> None:
        """ウォームアップと失敗を除いた回の所要時間を要約することを確かめる。"""
        statuses = [200, 200, 200, 500, 200]
        calls: list[int] = []

        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            calls.append(1)
            body = answer_body({"o01": 0.5, "o02": 0.5}, usage={"input_tokens": 17})
            return statuses.pop(0), body

        result = measure_latency(
            query, latency_payload(), warmup=2, repeats=3, clock=FakeClock(0.01)
        )
        assert len(calls) == 5
        assert (result["warmup_failures"], result["failures"]) == (0, 1)
        assert result["input_tokens"] == 17
        assert result["latencies_ms"] == pytest.approx([10.0, 10.0])
        assert result["summary"]["count"] == 2

    def test_counts_warmup_failures_and_invalid_answers(self) -> None:
        """ウォームアップの失敗を数え、確率が不正な 200 の応答を失敗に数えることを確かめる。

        ウォームアップは、HTTP の失敗と、確率が不正な 200 の応答の 2 回とも失敗に数える。
        """
        responses = [
            (401, {"error": {"code": "unauthorized"}}),
            (200, answer_body({"o01": 1.0})),
            (200, answer_body({"o01": 1.0})),
            (200, answer_body({"o01": 0.75, "o02": 0.25})),
        ]
        result = measure_latency(
            lambda payload: responses.pop(0), latency_payload(), warmup=2, repeats=2
        )
        assert (result["warmup_failures"], result["failures"]) == (2, 1)
        assert result["summary"]["count"] == 1

    def test_all_failures_yield_no_summary(self) -> None:
        """成功が無い場合は、要約を None にすることを確かめる。"""
        result = measure_latency(
            lambda payload: (503, None), latency_payload(), warmup=0, repeats=2
        )
        assert (result["failures"], result["summary"]) == (2, None)

    @pytest.mark.parametrize(
        ("warmup", "repeats"), [(-1, 1), (0, 0)], ids=["warmup", "repeats"]
    )
    def test_rejects_invalid_counts(self, warmup: int, repeats: int) -> None:
        """負のウォームアップと 0 回の測定を ValueError にすることを確かめる。"""
        with pytest.raises(UsageError):
            measure_latency(first_position_query, {}, warmup=warmup, repeats=repeats)


def write_banking_samples(path: Path, num_intents: int = 10) -> None:
    """合成の Banking77-ja の JSONL を書く。除かれることを確かめるため、受け皿の意図を 1 件含める。"""
    intents = [f"intent_{n}" for n in range(num_intents - 1)] + ["other_or_unsupported"]
    with path.open("w", encoding="utf-8") as handle:
        for intent in intents:
            row = {
                "sample_id": f"s_{intent}",
                "state": f"{intent} の発話",
                "target": intent,
                "intent_description": f"{intent} の説明。",
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class TestCommands:
    """問題の作成と、`run`・`latency` のサブコマンドのテスト。"""

    def test_build_e2_excludes_catch_all(self, tmp_path: Path) -> None:
        """`e2` が受け皿の意図を発話と候補の両方から除き、`order` が全シフトを作ることを確かめる。"""
        path = tmp_path / "banking.jsonl"
        write_banking_samples(path)
        main = build_problems("e2", banking77_path=path)
        assert len(main) == 9
        assert all("other_or_unsupported" not in problem.labels for problem in main)
        order = build_problems("e2", variant="order", banking77_path=path, limit=2)
        assert len(order) == 2 * 8
        assert order[0].meta["shift"] == 0

    @pytest.mark.parametrize(
        ("set_name", "variant", "limit"),
        [
            ("e1", "order", None),
            ("e3", "main", None),
            ("e2", "shuffle", None),
            ("e2", "main", 0),
        ],
        ids=["e1_order", "unknown_set", "unknown_variant", "zero_limit"],
    )
    def test_build_rejects_invalid_arguments(
        self, set_name: str, variant: str, limit: int | None
    ) -> None:
        """未定義の組み合わせを ValueError にすることを確かめる。"""
        with pytest.raises(UsageError):
            build_problems(set_name, variant=variant, limit=limit)

    def test_write_items_round_trip(self, tmp_path: Path) -> None:
        """書き出した項目を `load_items` で読め、既存のファイルを上書きしないことを確かめる。"""
        items = [make_problem("p", ["a", "b"], "b").to_eval_item()]
        path = tmp_path / "items.jsonl"
        write_items(items, path)
        assert load_items(path) == items
        with pytest.raises(FileExistsError):
            write_items(items, path)

    def test_run_command(self, tmp_path: Path) -> None:
        """記録と実行の情報を書き、識別子の一覧と件数の上限で項目を絞ることを確かめる。"""
        items_path = tmp_path / "items.jsonl"
        write_items(
            [make_problem(f"p{n}", ["a", "b"], "a").to_eval_item() for n in range(3)],
            items_path,
        )
        ids_path = tmp_path / "ids.txt"
        ids_path.write_text("p2\np0\n", encoding="utf-8")
        output_dir = tmp_path / "out"
        args = parse_args(
            [
                "run",
                "--items",
                str(items_path),
                "--endpoint",
                "sokuto",
                "--base-url",
                "http://h",
                "--output-dir",
                str(output_dir),
                "--ids-file",
                str(ids_path),
                "--limit",
                "1",
            ]
        )
        info = run_command(args, query_fn=first_position_query)
        records = [
            json.loads(line)
            for line in (output_dir / "records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert [record["item_id"] for record in records] == ["p2"]
        assert info["num_records"] == 1
        assert info["failures"] == 0
        assert info["response_models"] == ["fake-model"]
        assert json.loads((output_dir / "run.json").read_text(encoding="utf-8")) == info
        with pytest.raises(FileExistsError):
            run_command(args, query_fn=first_position_query)

    def test_run_command_rejects_unknown_ids(self, tmp_path: Path) -> None:
        """一覧に項目の無い識別子があれば ValueError にすることを確かめる。"""
        items_path = tmp_path / "items.jsonl"
        write_items([make_problem("p", ["a", "b"], "a").to_eval_item()], items_path)
        ids_path = tmp_path / "ids.txt"
        ids_path.write_text("missing\n", encoding="utf-8")
        args = parse_args(
            [
                "run",
                "--items",
                str(items_path),
                "--endpoint",
                "sokuto",
                "--base-url",
                "http://h",
                "--output-dir",
                str(tmp_path / "out"),
                "--ids-file",
                str(ids_path),
            ]
        )
        with pytest.raises(UsageError):
            run_command(args, query_fn=first_position_query)

    def test_latency_command(self, tmp_path: Path) -> None:
        """指定した項目の本文を送り、結果を書くことを確かめる。"""
        items_path = tmp_path / "items.jsonl"
        write_items([make_problem("p", ["a", "b"], "a").to_eval_item()], items_path)
        sent: list[dict[str, Any]] = []

        def query(payload: dict[str, Any]) -> tuple[int, Any]:
            sent.append(payload)
            return first_position_query(payload)

        output = tmp_path / "latency.json"
        argv = [
            "latency",
            "--items",
            str(items_path),
            "--item-id",
            "p",
            "--endpoint",
            "laya",
            "--model",
            "multilingual",
            "--base-url",
            "http://h",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--output",
            str(output),
        ]
        result = latency_command(parse_args(argv), query_fn=query)
        assert len(sent) == 4
        assert sent[0]["model"] == "multilingual"
        assert result["summary"]["count"] == 3
        assert json.loads(output.read_text(encoding="utf-8")) == result
        with pytest.raises(FileExistsError):
            latency_command(parse_args(argv), query_fn=query)
        bad = parse_args(
            [*argv[:4], "missing", *argv[5:-1], str(tmp_path / "other.json")]
        )
        with pytest.raises(UsageError):
            latency_command(bad, query_fn=query)


class TestMain:
    """`main` の `build` と `summarize` のテスト。"""

    def test_build_e2(self, tmp_path: Path) -> None:
        """`build` が、中立な ID の E2 の項目を書き出すことを確かめる。"""
        banking = tmp_path / "banking.jsonl"
        write_banking_samples(banking)
        output = tmp_path / "e2.jsonl"
        assert (
            main(
                [
                    "build",
                    "--set",
                    "e2",
                    "--banking77",
                    str(banking),
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        items = load_items(output)
        assert len(items) == 9
        assert items[0].meta["key_style"] == "neutral"
        assert list(items[0].question["criteria"]) == items[0].meta["option_keys"]
        assert items[0].meta["option_keys"][0] == "o01"

    def test_build_e2_with_label_keys(self, tmp_path: Path) -> None:
        """`--key-style label` で、意図名をキーにすることを確かめる。"""
        banking = tmp_path / "banking.jsonl"
        write_banking_samples(banking)
        output = tmp_path / "e2.jsonl"
        assert (
            main(
                [
                    "build",
                    "--set",
                    "e2",
                    "--key-style",
                    "label",
                    "--limit",
                    "2",
                    "--banking77",
                    str(banking),
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        items = load_items(output)
        assert len(items) == 2
        assert (
            items[0].label
            == items[0].meta["option_labels"][items[0].meta["gold_position"]]
        )

    def test_build_e1_rejects_neutral_keys(self, tmp_path: Path) -> None:
        """`e1` に中立な ID を指定すると、データを読む前に終了することを確かめる。"""
        output = tmp_path / "e1.jsonl"
        with pytest.raises(SystemExit) as raised:
            main(
                [
                    "build",
                    "--set",
                    "e1",
                    "--key-style",
                    "neutral",
                    "--output",
                    str(output),
                ]
            )
        assert raised.value.code == 2
        assert not output.exists()

    def test_summarize_reads_multiple_files(self, tmp_path: Path) -> None:
        """`summarize` が複数の記録を読み、基準との比較を含む集計を書くことを確かめる。"""
        items = [
            make_problem(f"p{n}", ["a", "b"], "a").to_eval_item() for n in range(3)
        ]
        paths = []
        for name, spec, query in [
            (
                "sokuto",
                EndpointSpec("sokuto", base_url="http://h"),
                first_position_query,
            ),
            (
                "laya",
                EndpointSpec("laya", "multilingual", "http://h"),
                label_preferring_query("B"),
            ),
        ]:
            path = tmp_path / f"{name}.jsonl"
            path.write_text(
                "".join(
                    json.dumps(record, ensure_ascii=False) + "\n"
                    for record in run_items(items, spec, query)
                ),
                encoding="utf-8",
            )
            paths.append(str(path))
        output = tmp_path / "summary.json"
        assert (
            main(
                [
                    "summarize",
                    "--reference",
                    "sokuto",
                    "--output",
                    str(output),
                    "--records",
                    *paths,
                ]
            )
            == 0
        )
        summary = json.loads(output.read_text(encoding="utf-8"))
        assert set(summary["endpoints"]) == {"sokuto", "laya:multilingual"}
        assert summary["endpoints"]["sokuto"]["e2:neutral"]["main"]["accuracy"] == 1.0
        assert (
            summary["endpoints"]["laya:multilingual"]["e2:neutral"]["main"]["accuracy"]
            == 0.0
        )
        (comparison,) = summary["comparisons"]["e2:neutral"]
        assert (comparison["num_pairs"], comparison["only_reference_correct"]) == (3, 3)


class TestLoadCommands:
    """負荷の測定の CLI (`load`、`load-summary`)。測定の本体 (`run_load`) は差し替える。"""

    @staticmethod
    def _write_sets(tmp_path: Path) -> tuple[Path, Path, Path]:
        """主な項目の 2 ファイルと、長い入力のファイルを書く。"""
        first = tmp_path / "e2.jsonl"
        second = tmp_path / "e1ja.jsonl"
        long_items = tmp_path / "latency.jsonl"
        write_items(
            [
                make_problem("p0", ["a", "b"], "a").to_eval_item(),
                make_problem("p1", ["c", "d"], "c").to_eval_item(),
            ],
            first,
        )
        write_items([make_problem("p2", ["e", "f", "g"], "e").to_eval_item()], second)
        write_items(
            [
                make_problem("lat-short", ["a", "b"], "a").to_eval_item(),
                make_problem("lat-long", ["x", "y"], "x").to_eval_item(),
            ],
            long_items,
        )
        return first, second, long_items

    @staticmethod
    def _argv(
        tmp_path: Path,
        first: Path,
        second: Path,
        long_items: Path | None,
        *,
        endpoint: list[str],
        extra: list[str] | None = None,
        command: list[str] | None = None,
    ) -> list[str]:
        """`load` の引数を組み立てる。"""
        argv = ["load", "--items", str(first), str(second), *endpoint]
        if long_items is not None:
            argv += ["--long-items", str(long_items), "--long-item-id", "lat-long"]
        argv += ["--label", "t2", "--output-dir", str(tmp_path / "out"), *(extra or [])]
        return [*argv, "--", *(command or ["server", "--port", "1"])]

    def test_load_command_builds_plan_and_writes_result(self, tmp_path: Path) -> None:
        """項目をつなぎ、段階の指定と起動の指定を測定の関数に渡し、結果を書くことを確かめる。"""
        first, second, long_items = self._write_sets(tmp_path)
        captured: dict[str, Any] = {}

        def runner(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"label": kwargs["label"], "phases": {}}

        argv = self._argv(
            tmp_path,
            first,
            second,
            long_items,
            endpoint=["--endpoint", "sokuto", "--base-url", "http://127.0.0.1:9"],
            extra=["--long-repeats", "3", "--warmup", "1", "--concurrency", "2", "1"],
        )
        result = load_command(parse_args(argv), runner=runner)
        plan = captured["plan"]
        assert [name for name, _ in plan.main_groups] == ["e2", "e1ja"]
        assert [
            [p["questions"]["q"]["criteria"] for p in payloads]
            for _, payloads in plan.main_groups
        ] == [
            [{"o01": "A", "o02": "B"}, {"o01": "C", "o02": "D"}],
            [{"o01": "E", "o02": "F", "o03": "G"}],
        ]
        assert "model" not in plan.main_groups[0][1][0]
        assert len(plan.long_payloads) == 3
        assert plan.long_payloads[0]["questions"]["q"]["criteria"] == {
            "o01": "X",
            "o02": "Y",
        }
        assert (plan.warmup, plan.concurrency) == (1, (2, 1))
        assert captured["servers"] == [
            (["server", "--port", "1"], "http://127.0.0.1:9")
        ]
        assert captured["ready_path"] == "/ready"
        assert captured["log_dir"] == tmp_path / "out"
        payload = plan.main_groups[0][1][0]
        assert captured["is_success"](
            200, answer_body({"o01": 0.6, "o02": 0.4}), payload
        )
        assert not captured["is_success"](200, answer_body({"o01": 1.0}), payload)
        assert not captured["is_success"](500, None, payload)
        assert result["endpoint"] == "sokuto"
        assert result["items"] == [str(first), str(second)]
        assert result["long_item_id"] == "lat-long"
        written = json.loads(
            (tmp_path / "out" / "result.json").read_text(encoding="utf-8")
        )
        assert written == result
        with pytest.raises(FileExistsError):
            load_command(parse_args(argv), runner=runner)

    def test_main_load_exits_with_usage_error_on_invalid_long_repeats(
        self, tmp_path: Path
    ) -> None:
        """`--long-repeats` が 1 未満の場合は、サーバーを起動せずに終了コード 2 で止まる。"""
        from eval.external import compare_external

        first, second, long_items = self._write_sets(tmp_path)
        argv = self._argv(
            tmp_path,
            first,
            second,
            long_items,
            endpoint=["--endpoint", "sokuto", "--base-url", "http://127.0.0.1:9"],
            extra=["--long-repeats", "0"],
        )

        with pytest.raises(SystemExit, match="--long-repeats") as raised:
            compare_external.main(argv)

        assert raised.value.code == 2
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        ("extra", "base_url", "message"),
        [
            (["--warmup", "-1"], "http://127.0.0.1:9", "warmup"),
            (["--ports", "18090", "18091"], "http://127.0.0.1:9", "{port}"),
            (["--ports", "18090", "18090"], "http://127.0.0.1:{port}", "重複"),
            (["--ports", "70000"], "http://127.0.0.1:{port}", "ポート番号は"),
        ],
        ids=[
            "negative-warmup",
            "ports-without-placeholder",
            "duplicate-ports",
            "port-out-of-range",
        ],
    )
    def test_main_load_exits_with_usage_error_on_invalid_plan(
        self, tmp_path: Path, extra: list[str], base_url: str, message: str
    ) -> None:
        """測定の計画とポートの指定の誤りは、サーバーを起動せずに終了コード 2 で止まる。"""
        from eval.external import compare_external

        first, second, _ = self._write_sets(tmp_path)
        command = ["server", "--port", "{port}"] if "{port}" in base_url else None
        argv = self._argv(
            tmp_path,
            first,
            second,
            None,
            endpoint=["--endpoint", "sokuto", "--base-url", base_url],
            extra=extra,
            command=command,
        )

        with pytest.raises(SystemExit, match=message) as raised:
            compare_external.main(argv)

        assert raised.value.code == 2
        assert not (tmp_path / "out").exists()

    def test_load_command_laya_defaults(self, tmp_path: Path) -> None:
        """Laya では `/health` を準備の確認に使い、本文に `model` を入れ、長い入力を省けることを確かめる。"""
        first, second, _ = self._write_sets(tmp_path)
        captured: dict[str, Any] = {}

        def runner(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"label": kwargs["label"], "phases": {}}

        argv = self._argv(
            tmp_path,
            first,
            second,
            None,
            endpoint=[
                "--endpoint",
                "laya",
                "--model",
                "multilingual",
                "--base-url",
                "http://127.0.0.1:9",
            ],
            command=["env", "LAYA_THREADS=4", "laya-serve"],
        )
        load_command(parse_args(argv), runner=runner)
        assert captured["ready_path"] == "/health"
        assert captured["plan"].main_groups[0][1][0]["model"] == "multilingual"
        assert captured["plan"].long_payloads == []
        assert captured["servers"] == [
            (["env", "LAYA_THREADS=4", "laya-serve"], "http://127.0.0.1:9")
        ]

    def test_load_command_passes_settings_and_query_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """準備の確認のパス、待ち時間、起動の待ちの上限、記録の間隔を渡し、
        問い合わせの関数を、渡されたベース URL の接続先から作ることを確かめる。"""
        first, second, _ = self._write_sets(tmp_path)
        captured: dict[str, Any] = {}
        specs: list[tuple[EndpointSpec, float]] = []

        def fake_make_query_fn(
            spec: EndpointSpec, *, timeout_sec: float, **_kwargs: Any
        ) -> Any:
            specs.append((spec, timeout_sec))
            return lambda payload: (200, None)

        monkeypatch.setattr(
            "eval.external.compare_external.make_query_fn", fake_make_query_fn
        )

        def runner(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"label": kwargs["label"], "phases": {}}

        argv = self._argv(
            tmp_path,
            first,
            second,
            None,
            endpoint=[
                "--endpoint",
                "laya",
                "--model",
                "multilingual",
                "--base-url",
                "http://127.0.0.1:9",
                "--timeout",
                "7.5",
            ],
            extra=[
                "--ready-path",
                "/ready-x",
                "--idle-wait",
                "0.25",
                "--after-wait",
                "0.5",
                "--startup-timeout",
                "12",
                "--sample-interval",
                "0.125",
            ],
        )
        load_command(parse_args(argv), runner=runner)
        assert captured["ready_path"] == "/ready-x"
        assert (captured["plan"].idle_wait_sec, captured["plan"].after_wait_sec) == (
            0.25,
            0.5,
        )
        assert (captured["startup_timeout_sec"], captured["sample_interval_sec"]) == (
            12.0,
            0.125,
        )
        query = captured["query_fn_factory"]("http://127.0.0.1:18092")
        assert query({"x": 1}) == (200, None)
        ((spec, timeout_sec),) = specs
        assert (spec.kind, spec.model, spec.base_url) == (
            "laya",
            "multilingual",
            "http://127.0.0.1:18092",
        )
        assert timeout_sec == 7.5

    def test_load_command_expands_ports(self, tmp_path: Path) -> None:
        """`--ports` で、起動のコマンドとベース URL の `{port}` をポートごとに置き換えることを確かめる。"""
        first, second, _ = self._write_sets(tmp_path)
        captured: dict[str, Any] = {}

        def runner(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"label": kwargs["label"], "phases": {}}

        argv = self._argv(
            tmp_path,
            first,
            second,
            None,
            endpoint=[
                "--endpoint",
                "laya",
                "--model",
                "multilingual",
                "--base-url",
                "http://127.0.0.1:{port}",
                "--ports",
                "18091",
                "18092",
            ],
            command=["env", "LAYA_PORT={port}", "laya-serve"],
        )
        result = load_command(parse_args(argv), runner=runner)
        assert captured["servers"] == [
            (["env", "LAYA_PORT=18091", "laya-serve"], "http://127.0.0.1:18091"),
            (["env", "LAYA_PORT=18092", "laya-serve"], "http://127.0.0.1:18092"),
        ]
        assert result["ports"] == [18091, 18092]

    @pytest.mark.parametrize(
        "case",
        [
            "workers-ai",
            "no-command",
            "unknown-long-id",
            "long-id-without-file",
            "file-without-long-id",
            "duplicate-set-names",
            "placeholder-without-ports",
            "zero-long-repeats",
            "negative-long-repeats",
        ],
    )
    def test_load_command_rejects_invalid(self, tmp_path: Path, case: str) -> None:
        """手元でない接続先、起動のコマンドの欠落、長い入力の指定の誤りを ValueError にすることを確かめる。"""
        first, second, long_items = self._write_sets(tmp_path)
        endpoint = ["--endpoint", "sokuto", "--base-url", "http://127.0.0.1:9"]
        argv = self._argv(tmp_path, first, second, long_items, endpoint=endpoint)
        if case == "workers-ai":
            argv = self._argv(
                tmp_path,
                first,
                second,
                long_items,
                endpoint=["--endpoint", "workers-ai", "--model", "clef"],
            )
        elif case == "no-command":
            argv = argv[: argv.index("--")]
        elif case == "unknown-long-id":
            argv[argv.index("lat-long")] = "missing"
        elif case == "duplicate-set-names":
            argv[argv.index(str(second))] = str(first)
        elif case == "placeholder-without-ports":
            argv[argv.index("http://127.0.0.1:9")] = "http://127.0.0.1:{port}"
        elif case == "zero-long-repeats":
            argv[argv.index("--label") : argv.index("--label")] = [
                "--long-repeats",
                "0",
            ]
        elif case == "negative-long-repeats":
            argv[argv.index("--label") : argv.index("--label")] = [
                "--long-repeats",
                "-1",
            ]
        elif case == "long-id-without-file":
            index = argv.index("--long-items")
            del argv[index : index + 2]
        else:
            index = argv.index("--long-item-id")
            del argv[index : index + 2]

        def runner(**_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("呼ばれないはずです。")

        with pytest.raises(UsageError):
            load_command(parse_args(argv), runner=runner)
        assert not (tmp_path / "out").exists()

    def test_load_summary_command(self, tmp_path: Path) -> None:
        """結果のファイルを読み、構成ごとにまとめて書くことを確かめる。"""
        paths = []
        for index, (label, startup) in enumerate([("a", 1.0), ("a", 3.0), ("b", 2.0)]):
            path = tmp_path / f"r{index}.json"
            path.write_text(
                json.dumps({"label": label, "startup_s": startup}), encoding="utf-8"
            )
            paths.append(str(path))
        output = tmp_path / "summary.json"
        assert main(["load-summary", "--results", *paths, "--output", str(output)]) == 0
        summary = json.loads(output.read_text(encoding="utf-8"))
        assert summary["a"]["metrics"]["startup_s"]["median"] == 2.0
        assert summary["b"]["runs"] == 1
        with pytest.raises(FileExistsError):
            load_summary_command(
                parse_args(
                    ["load-summary", "--results", *paths, "--output", str(output)]
                )
            )


def test_main_exits_with_usage_error_when_output_exists(tmp_path: Path) -> None:
    """出力先が既にある場合は、終了コード 2 で止まり、出力先を書き換えない。"""
    from eval.external import compare_external

    output = tmp_path / "summary.json"
    output.write_text("{}", encoding="utf-8")
    result = tmp_path / "result.json"
    result.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        compare_external.main(
            ["load-summary", "--results", str(result), "--output", str(output)]
        )

    assert raised.value.code == 2
    assert "既にあります" in str(raised.value)
    assert output.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["build", "--set", "e2", "--banking77", "{items}", "--limit", "0"],
            "limit",
        ),
        (["build", "--set", "e1", "--variant", "order"], "順序の評価がありません"),
        (["run", "--endpoint", "sokuto", "--items", "{items}"], "ベース URL"),
    ],
    ids=["limit", "e1-order", "sokuto-without-base-url"],
)
def test_main_exits_with_usage_error_on_invalid_arguments(
    tmp_path: Path, argv: list[str], message: str
) -> None:
    """引数の値の誤りは、問題セットを読まずに、`UsageError` の理由を示して終了コード 2 で止まる。"""
    from eval.external import compare_external

    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    output_args = (
        ["--output", str(tmp_path / "out.jsonl")] if argv[0] == "build" else []
    )
    if argv[0] == "run":
        output_args = ["--output-dir", str(tmp_path / "out")]

    with pytest.raises(SystemExit, match=message) as raised:
        compare_external.main(
            [*(item.format(items=items) for item in argv), *output_args]
        )

    assert raised.value.code == 2
    # argparse の誤り (数値のコード) ではなく、値の検査の理由の文で止まったことを確かめる。
    assert isinstance(raised.value, CommandExit)


@pytest.mark.parametrize(
    "extra",
    [["--repeats", "0"], ["--max-retries", "-1"]],
    ids=["repeats", "max-retries"],
)
def test_main_run_rejects_invalid_counts_before_creating_output(
    tmp_path: Path, extra: list[str]
) -> None:
    """`run` の回数の誤りは、出力先を作る前に、終了コード 2 で止まる。"""
    from eval.external import compare_external

    output_dir = tmp_path / "out"
    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    argv = [
        "run",
        "--endpoint",
        "sokuto",
        "--base-url",
        "http://127.0.0.1:9",
        "--items",
        str(items),
        "--output-dir",
        str(output_dir),
        *extra,
    ]

    with pytest.raises(SystemExit, match="回数|0 以上|1 以上") as raised:
        compare_external.main(argv)

    assert raised.value.code == 2
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["build", "--set", "e2", "--banking77", "{missing}", "--output", "{out}"],
        [
            "run",
            "--endpoint",
            "sokuto",
            "--base-url",
            "http://127.0.0.1:9",
            "--items",
            "{missing}",
            "--output-dir",
            "{out}",
        ],
        ["summarize", "--records", "{missing}", "--output", "{out}"],
        [
            "latency",
            "--endpoint",
            "sokuto",
            "--base-url",
            "http://127.0.0.1:9",
            "--items",
            "{missing}",
            "--item-id",
            "x",
            "--output",
            "{out}",
        ],
        [
            "load",
            "--endpoint",
            "sokuto",
            "--base-url",
            "http://127.0.0.1:9",
            "--items",
            "{missing}",
            "--label",
            "t",
            "--output-dir",
            "{out}",
            "--",
            "server",
        ],
        ["load-summary", "--results", "{missing}", "--output", "{out}"],
    ],
    ids=["build", "run", "summarize", "latency", "load", "load-summary"],
)
def test_main_exits_with_usage_error_when_input_file_is_missing(
    tmp_path: Path, argv: list[str]
) -> None:
    """サブコマンドが読む入力のファイルが無い場合は、何も書かずに終了コード 2 で止まる。"""
    from eval.external import compare_external

    resolved = [
        item.format(missing=tmp_path / "missing", out=tmp_path / "out") for item in argv
    ]

    with pytest.raises(SystemExit, match="入力のファイルが見つかりません") as raised:
        compare_external.main(resolved)

    assert raised.value.code == 2
    assert not (tmp_path / "out").exists()


def test_main_exits_with_usage_error_when_second_items_file_is_missing(
    tmp_path: Path,
) -> None:
    """`load` の `--items` を複数指定して、2 つ目だけが無い場合も、終了コード 2 で止まる。"""
    from eval.external import compare_external

    first = tmp_path / "first.jsonl"
    first.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="入力のファイルが見つかりません") as raised:
        compare_external.main(
            [
                "load",
                "--items",
                str(first),
                str(tmp_path / "missing.jsonl"),
                "--endpoint",
                "sokuto",
                "--base-url",
                "http://127.0.0.1:9",
                "--label",
                "t",
                "--output-dir",
                str(tmp_path / "out"),
                "--",
                "server",
            ]
        )

    assert raised.value.code == 2


@pytest.mark.parametrize(
    "option",
    ["--ids-file", "--long-items"],
)
def test_main_exits_with_usage_error_when_optional_input_file_is_missing(
    tmp_path: Path, option: str
) -> None:
    """省略できる入力のファイルは、指定した場合に限り、無ければ終了コード 2 で止まる。"""
    from eval.external import compare_external

    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    if option == "--ids-file":
        argv = ["run", "--items", str(items), "--output-dir", str(tmp_path / "out")]
    else:
        argv = [
            "load",
            "--items",
            str(items),
            "--long-item-id",
            "x",
            "--label",
            "t",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    argv += ["--endpoint", "sokuto", "--base-url", "http://127.0.0.1:9"]
    argv += [option, str(tmp_path / "missing")]
    if option == "--long-items":
        argv += ["--", "server"]

    with pytest.raises(SystemExit, match="入力のファイルが見つかりません") as raised:
        compare_external.main(argv)

    assert raised.value.code == 2
    assert not (tmp_path / "out").exists()


def test_main_build_for_e1_does_not_require_banking77(tmp_path: Path) -> None:
    """`build --set e1` は読まない `--banking77` が無くても、入力の誤りにしない。"""
    from eval.external import compare_external

    with pytest.raises(SystemExit, match="e1 には順序の評価がありません") as raised:
        compare_external.main(
            [
                "build",
                "--set",
                "e1",
                "--variant",
                "order",
                "--banking77",
                str(tmp_path / "missing.jsonl"),
                "--output",
                str(tmp_path / "out.jsonl"),
            ]
        )

    assert raised.value.code == 2


def test_default_banking77_path_does_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """既定の Banking77-ja のファイルは、実行したディレクトリによらず、見つかる。"""
    from eval.external import compare_external

    monkeypatch.chdir(tmp_path)

    assert compare_external.DEFAULT_BANKING77_PATH.is_absolute()
    assert compare_external.DEFAULT_BANKING77_PATH.is_file()
