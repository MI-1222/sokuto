"""Python SDK の既定の接続先のテスト。

サーバーの既定のポート (3000) と、各クライアントの既定の接続先が一致することを検証する。
"""

import pytest

from sokuto.cascade.client import SokutoCascadeClient
from sokuto.schema.client import AsyncSokutoClient, SokutoClient

DEFAULT_SERVER_URL = "http://localhost:3000"
EXPLICIT_URL = "http://example.test:9999"


def test_sync_client_default_base_url_matches_server_port() -> None:
    """同期クライアントの既定の接続先が、サーバーの既定のポートに一致する。"""
    with SokutoClient() as client:
        request = client._client.build_request("POST", "/v1/systemone")

        assert client.base_url == DEFAULT_SERVER_URL
        assert str(request.url) == f"{DEFAULT_SERVER_URL}/v1/systemone"


@pytest.mark.anyio
async def test_async_client_default_base_url_matches_server_port() -> None:
    """非同期クライアントの既定の接続先が、サーバーの既定のポートに一致する。"""
    client = AsyncSokutoClient()
    try:
        request = client._client.build_request("POST", "/v1/systemone")

        assert client.base_url == DEFAULT_SERVER_URL
        assert str(request.url) == f"{DEFAULT_SERVER_URL}/v1/systemone"
    finally:
        await client._client.aclose()


@pytest.mark.anyio
async def test_cascade_client_default_sokuto_url_matches_server_port() -> None:
    """カスケードクライアントの既定の接続先が、サーバーの既定のポートに一致する。"""
    client = SokutoCascadeClient()
    try:
        request = client._client.build_request("POST", "/v1/systemone")

        assert client.sokuto_url == DEFAULT_SERVER_URL
        assert str(request.url) == f"{DEFAULT_SERVER_URL}/v1/systemone"
    finally:
        await client.close()


@pytest.mark.anyio
async def test_explicit_url_is_not_overridden() -> None:
    """明示した接続先は、どのクライアントでも既定値で上書きされない。"""
    with SokutoClient(base_url=f"{EXPLICIT_URL}/") as sync_client:
        assert sync_client.base_url == EXPLICIT_URL
        assert str(sync_client._client.base_url).rstrip("/") == EXPLICIT_URL

    async_client = AsyncSokutoClient(base_url=f"{EXPLICIT_URL}/")
    try:
        assert async_client.base_url == EXPLICIT_URL
        assert str(async_client._client.base_url).rstrip("/") == EXPLICIT_URL
    finally:
        await async_client._client.aclose()

    cascade_client = SokutoCascadeClient(sokuto_url=f"{EXPLICIT_URL}/")
    try:
        assert cascade_client.sokuto_url == EXPLICIT_URL
        assert str(cascade_client._client.base_url).rstrip("/") == EXPLICIT_URL
    finally:
        await cascade_client.close()
