/**
 * TypeScript SDK の既定の接続先のテスト。
 *
 * サーバーの既定のポート (3000) と、各クライアントの既定の接続先が一致することを検証する。
 */

import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { SokutoCascadeClient, SokutoClient } from "../src/index.js";
import type { SokutoRequest } from "../src/index.js";

const DEFAULT_SERVER_URL = "http://localhost:3000";
const originalFetch = globalThis.fetch;

/** 呼び出された URL を記録し、常に接続失敗として返す fetch に差し替える。 */
function stubFetchRecordingUrls(): string[] {
  const urls: string[] = [];
  globalThis.fetch = async (input) => {
    urls.push(String(input));
    throw new Error("接続先の記録のみを目的とした失敗。");
  };
  return urls;
}

describe("既定の接続先", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("SokutoClient の既定の接続先が、サーバーの既定のポートに一致すること", () => {
    const client = new SokutoClient();

    assert.equal(client.baseUrl, DEFAULT_SERVER_URL);
  });

  it("SokutoCascadeClient の既定の接続先が、サーバーの既定のポートに一致すること", () => {
    const client = new SokutoCascadeClient();

    assert.equal(client.baseUrl, DEFAULT_SERVER_URL);
    assert.equal(client.sokutoClient.baseUrl, DEFAULT_SERVER_URL);
  });

  it("SokutoClient の推論リクエストが、既定のポートへ送信されること", async () => {
    const urls = stubFetchRecordingUrls();
    const client = new SokutoClient();

    await client
      .predict({ state: "テスト", questions: {} } as unknown as SokutoRequest)
      .catch(() => undefined);

    assert.deepEqual(urls, [`${DEFAULT_SERVER_URL}/v1/systemone`]);
  });

  it("SokutoCascadeClient の推論リクエストが、既定のポートへ送信されること", async () => {
    const urls = stubFetchRecordingUrls();
    const client = new SokutoCascadeClient();

    await client
      .predictQuestion({ instruction: "テスト", state: "テスト" })
      .catch(() => undefined);

    assert.ok(urls.length > 0);
    for (const url of urls) {
      assert.ok(
        url.startsWith(`${DEFAULT_SERVER_URL}/`),
        `既定のポート以外へ送信されました: ${url}`,
      );
    }
  });

  it("明示した接続先が、既定値で上書きされないこと", () => {
    const client = new SokutoClient({ baseUrl: "http://example.test:9999/" });
    const cascade = new SokutoCascadeClient({
      baseUrl: "http://example.test:9999/",
    });

    assert.equal(client.baseUrl, "http://example.test:9999");
    assert.equal(cascade.baseUrl, "http://example.test:9999");
    assert.equal(cascade.sokutoClient.baseUrl, "http://example.test:9999");
  });
});
