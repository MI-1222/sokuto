"""推論サーバーを HTTP で呼ぶ関数のテスト。

httpx の通信を MockTransport に差し替え、サーバーを立てずに確かめる。
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from eval.harness.query import http_query_fn


def _patch_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[dict[str, Any]]:
    """httpx.Client に MockTransport を渡すよう差し替え、生成時の引数を記録する。"""
    created: list[dict[str, Any]] = []
    real_client = httpx.Client

    def fake_client(**kwargs: Any) -> httpx.Client:
        created.append(kwargs)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    return created


def test_http_query_fn_posts_payload_to_systemone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """リクエストボディを JSON で /v1/systemone へ送り、ステータスと JSON の応答を返す。"""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"answers": [{"decision": "a"}]})

    created = _patch_transport(monkeypatch, handler)
    query = http_query_fn("http://127.0.0.1:18080/", timeout_sec=5.0)

    status, body = query({"state": "入力文。"})
    query({"state": "2 件目。"})

    assert status == 200
    assert body == {"answers": [{"decision": "a"}]}
    assert created[0]["base_url"] == "http://127.0.0.1:18080"
    assert created[0]["timeout"] == 5.0
    assert len(created) == 1
    assert len(requests) == 2
    assert requests[0].method == "POST"
    assert requests[0].headers["content-type"] == "application/json"
    assert str(requests[0].url) == "http://127.0.0.1:18080/v1/systemone"
    assert json.loads(requests[0].content) == {"state": "入力文。"}


@pytest.mark.parametrize("status", [200, 502])
def test_http_query_fn_returns_none_for_non_json_body(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """JSON として読めない応答は、ステータスにかかわらず、ステータスと None を返す。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="<html>応答</html>")

    _patch_transport(monkeypatch, handler)
    query = http_query_fn("http://127.0.0.1:18080")

    assert query({}) == (status, None)


def test_http_query_fn_returns_error_status_with_json_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """200 以外の応答も、ステータスと JSON の本文をそのまま返す。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"error": "invalid_request"})

    _patch_transport(monkeypatch, handler)
    query = http_query_fn("http://127.0.0.1:18080")

    assert query({}) == (422, {"error": "invalid_request"})


def test_http_query_fn_raises_on_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """接続に失敗したときは、ステータスを返さず例外を送出する。"""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("接続できません。", request=request)

    _patch_transport(monkeypatch, handler)
    query = http_query_fn("http://127.0.0.1:18080")

    with pytest.raises(httpx.ConnectError):
        query({})
