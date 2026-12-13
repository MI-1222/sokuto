"""推論サーバーを呼ぶ関数の型と、HTTP で呼ぶ実装。

評価と出力前の確認は、推論の呼び出しを QueryFn として受け取る。
テストでは、サーバーを立てずに同じ形の関数を渡せる。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

QueryFn = Callable[[dict[str, Any]], tuple[int, Any]]
"""推論呼び出し関数の型。リクエストボディを受け取り、`(HTTP ステータス, JSON ボディ)` を返す。"""

SYSTEMONE_PATH = "/v1/systemone"
"""推論のリクエストを送るパス。"""


def http_query_fn(base_url: str, timeout_sec: float = 30.0) -> QueryFn:
    """`POST /v1/systemone` を送る推論呼び出し関数を生成する。

    生成した関数は、1 つの `httpx.Client` を使い回す。

    Args:
        base_url (str): サーバーのベース URL。
        timeout_sec (float): リクエストのタイムアウト秒数。

    Returns:
        QueryFn: 推論呼び出し関数。JSON として解析できない応答ボディは None を返す。
            接続の失敗やタイムアウトは、ステータスにせず `httpx.HTTPError` を送出する。
    """
    import httpx

    client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_sec)

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        resp = client.post(SYSTEMONE_PATH, json=payload)
        try:
            return resp.status_code, resp.json()
        except ValueError:
            return resp.status_code, None

    return query
