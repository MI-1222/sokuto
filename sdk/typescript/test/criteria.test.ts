/**
 * 評価基準 (`criteria`) の型と、Score の候補の扱いを検証するテスト。
 *
 * 型の宣言はテストの実行では検査されないため、このファイルは型検査の対象にもする。
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  SokutoClient,
  evaluateGating,
  synthesizeTriagePrompt,
} from "../src/index.js";
import type {
  AnswerItem,
  Criteria,
  GatingDecision,
  QuestionSpec,
  SokutoRequest,
  StateBatchRequest,
} from "../src/index.js";

/** 合成した文面から、候補を列挙する行を取り出す。 */
function candidateLines(
  criteria: Criteria,
  topCandidates: Array<[string, number]> = [],
): string[] {
  const gating: GatingDecision = {
    route: "confirm_or_escalate",
    escalate: true,
    confidence: 0.5,
    isOod: false,
    reason: "確認",
    topCandidates,
  };
  const prompt = synthesizeTriagePrompt({
    state: "文脈",
    instruction: "指示",
    gating,
    criteria,
  });
  return prompt.userPrompt.split("\n").filter((line) => line.startsWith("- "));
}

describe("Score の上位候補", () => {
  const cases = [
    { name: "条件充足", probabilities: [0.05, 0.1, 0.7, 0.1, 0.05], index: "2" },
    { name: "双峰性", probabilities: [0.48, 0.02, 0.0, 0.02, 0.48], index: "2" },
    { name: "3 段階", probabilities: [0.05, 0.9, 0.05], index: "1" },
  ];
  for (const { name, probabilities, index } of cases) {
    it(`段階の添字で返ること (${name})`, () => {
      const decision = evaluateGating({ probabilities, questionType: "score" });
      assert.deepEqual(
        decision.topCandidates.map(([candidate]) => candidate),
        [index],
      );
    });
  }

  it("段階の添字で返ること (分散過大)", () => {
    const decision = evaluateGating({
      probabilities: [0.2, 0.2, 0.2, 0.2, 0.2],
      questionType: "score",
      config: { scoreVarThreshold: 0.1, bimodalityThreshold: 1.0 },
    });
    assert.ok(decision.reason.includes("分散過大"));
    assert.deepEqual(
      decision.topCandidates.map(([candidate]) => candidate),
      ["2"],
    );
  });
});

describe("Triage プロンプトの候補", () => {
  it("配列の段階を添字で列挙し、空の段階を補い、重複と非文字列の要素も残すこと", () => {
    const criteria: Criteria = [
      "低",
      null,
      "",
      "  ",
      { b: 1, a: "高" },
      [1, "x"],
      {},
      [],
      "低",
    ];
    assert.deepEqual(candidateLines(criteria), [
      "- 選択肢: `0` (低)",
      "- 選択肢: `1` (1)",
      "- 選択肢: `2` (2)",
      "- 選択肢: `3` (3)",
      '- 選択肢: `4` ({"a":"高","b":1})',
      '- 選択肢: `5` ([1,"x"])',
      "- 選択肢: `6` ({})",
      "- 選択肢: `7` ([])",
      "- 選択肢: `8` (低)",
    ]);
  });

  it("入れ子のオブジェクトのキーも辞書順に並べること", () => {
    const criteria: Criteria = [[{ d: null, c: { b: 2, a: 1 } }], "高"];
    assert.deepEqual(candidateLines(criteria), [
      '- 選択肢: `0` ([{"c":{"a":1,"b":2},"d":null}])',
      "- 選択肢: `1` (高)",
    ]);
  });

  it("整数の形のキーとサロゲートペアのキーも、文字コード順に並べること", () => {
    const criteria: Criteria = [
      { a: 3, "2": 2, "10": 1 },
      { "\u{1F600}": 2, "\uFF21": 1 },
      { skip: undefined, list: [undefined, 1], at: new Date(0) },
    ];
    assert.deepEqual(candidateLines(criteria), [
      '- 選択肢: `0` ({"10":1,"2":2,"a":3})',
      '- 選択肢: `1` ({"\uFF21":1,"\u{1F600}":2})',
      '- 選択肢: `2` ({"at":"1970-01-01T00:00:00.000Z","list":[null,1]})',
    ]);
  });

  it("添字の上位候補に、対応する段階の説明文が付くこと", () => {
    assert.deepEqual(candidateLines(["低", "中", "高"], [["1", 0.9]]), [
      "- 候補: `1` (中)",
    ]);
    assert.deepEqual(
      candidateLines(
        ["低", "中", "高"],
        [
          ["2", 0.5],
          ["0", 0.4],
        ],
      ),
      ["- 候補 A: `2` (高)", "- 候補 B: `0` (低)"],
    );
  });

  it("辞書でも配列でもない値は分解せず、候補を列挙しないこと", () => {
    for (const value of ["低高", 5, true]) {
      assert.deepEqual(candidateLines(value as unknown as Criteria), []);
    }
  });

  it("Choice の説明文の null、空文字、オブジェクトを表せること", () => {
    const criteria: Criteria = {
      a: null,
      b: "",
      c: { k: "値" },
      d: "説明",
    };
    assert.deepEqual(candidateLines(criteria), [
      "- 選択肢: `a`",
      "- 選択肢: `b`",
      '- 選択肢: `c` ({"k":"値"})',
      "- 選択肢: `d` (説明)",
    ]);
    assert.deepEqual(
      candidateLines(criteria, [
        ["a", 0.5],
        ["c", 0.4],
      ]),
      ["- 候補 A: `a`", '- 候補 B: `c` ({"k":"値"})'],
    );
  });
});

describe("リクエストと回答の型", () => {
  it("数値と真偽値の段階は型で拒否すること", () => {
    // @ts-expect-error 数値の段階は指定できない。
    const numeric: Criteria = [1, "高"];
    // @ts-expect-error 真偽値の説明文は指定できない。
    const boolean: Criteria = { a: true };
    assert.ok(numeric && boolean);
  });

  it("include_logits に false を指定した場合は false を送ること", async () => {
    const originalFetch = globalThis.fetch;
    const sent: Array<Record<string, unknown>> = [];
    try {
      globalThis.fetch = async (_input, init) => {
        sent.push(JSON.parse(String(init?.body)));
        return new Response(
          JSON.stringify({ model: "sokuto-test", answers: {} }),
          { status: 200 },
        );
      };
      const client = new SokutoClient();
      const request: SokutoRequest = {
        state: "本文",
        questions: { q1: { type: "noul", instructions: "確認" } },
        include_logits: false,
      };
      await client.predict(request);
      await client.evaluateBatch(request);
      assert.deepEqual(
        sent.map((body) => body.include_logits),
        [false, false],
      );
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("include_logits を省略した場合は送らないこと", async () => {
    const originalFetch = globalThis.fetch;
    const sent: Array<Record<string, unknown>> = [];
    try {
      globalThis.fetch = async (_input, init) => {
        sent.push(JSON.parse(String(init?.body)));
        return new Response(
          JSON.stringify({ model: "sokuto-test", answers: {} }),
          { status: 200 },
        );
      };
      const client = new SokutoClient();
      const request: SokutoRequest = {
        state: "本文",
        questions: { q1: { type: "noul", instructions: "確認" } },
      };
      await client.predict(request);
      await client.evaluateBatch(request);
      assert.equal(sent.length, 2);
      for (const body of sent) {
        assert.ok(!("include_logits" in body));
      }
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("非文字列の criteria と include_logits を送り、logits を受け取れること", async () => {
    interface Level {
      level: string;
    }
    const level: Level = { level: "低" };
    const question: QuestionSpec = {
      type: "score",
      instructions: "評価",
      criteria: [level, null, ["高"]],
    };
    const request: SokutoRequest = {
      state: "本文",
      questions: { q1: question },
      include_logits: true,
    };
    const batchRequest: StateBatchRequest = { ...request };

    const originalFetch = globalThis.fetch;
    const sent: unknown[] = [];
    try {
      globalThis.fetch = async (_input, init) => {
        sent.push(JSON.parse(String(init?.body)));
        return new Response(
          JSON.stringify({
            model: "sokuto-test",
            answers: { q1: { type: "score", score: 1, logits: [0.1, 0.2, 0.3] } },
          }),
          { status: 200 },
        );
      };
      const client = new SokutoClient();
      const single = await client.predict(request);
      const batch = await client.evaluateBatch(batchRequest);

      const answers: AnswerItem[] = [single.answers.q1, batch.answers.q1];
      for (const answer of answers) {
        assert.deepEqual(answer.logits, [0.1, 0.2, 0.3]);
      }
      assert.equal(sent.length, 2);
      for (const body of sent) {
        assert.deepEqual(body, {
          state: "本文",
          questions: {
            q1: {
              type: "score",
              instructions: "評価",
              criteria: [{ level: "低" }, null, ["高"]],
            },
          },
          include_logits: true,
        });
      }
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});
