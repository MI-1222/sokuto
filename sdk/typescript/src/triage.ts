/**
 * アンカリング思考汚染防止ニュートラル対比型 Triage プロンプト合成モジュール。
 *
 * 不確実な境界事例や未知ドメイン (OOD) を System 2 (フロンティア LLM) へ
 * 委託する際、単一候補への迎合 (Sycophancy) や誤判定追従を防ぐため、
 * 上位 2 候補を対等な対立構図として中立的に提示する Adversarial Balanced Guided CoT プロンプトを生成する。
 */

import type { Criteria, GatingDecision, TriagePrompt } from "./types.js";

/**
 * 2 つの文字列を、文字コード (コードポイント) の順に比較する。
 *
 * 既定の `sort` は UTF-16 の順で、サロゲートペアの文字の位置がサーバーと異なる。
 */
function compareByCodePoint(left: string, right: string): number {
  const leftPoints = Array.from(left, (char) => char.codePointAt(0) ?? 0);
  const rightPoints = Array.from(right, (char) => char.codePointAt(0) ?? 0);
  const shared = Math.min(leftPoints.length, rightPoints.length);
  for (let i = 0; i < shared; i++) {
    if (leftPoints[i] !== rightPoints[i]) {
      return leftPoints[i] - rightPoints[i];
    }
  }
  return leftPoints.length - rightPoints.length;
}

/**
 * 値を、オブジェクトのキーを文字コード順に並べた JSON 文字列にする。
 *
 * オブジェクトに詰め直すと整数の形のキーが数値順で先頭に並ぶため、文字列を直接組み立てる。
 * JSON にできない値 (未定義、関数) は `undefined` を返す。
 */
function canonicalJson(value: unknown): string | undefined {
  const toJson = (value as { toJSON?: unknown } | null | undefined)?.toJSON;
  const target: unknown =
    typeof toJson === "function" ? toJson.call(value) : value;
  if (Array.isArray(target)) {
    const items = Array.from(target, (item) => canonicalJson(item) ?? "null");
    return `[${items.join(",")}]`;
  }
  if (target !== null && typeof target === "object") {
    const record = target as Record<string, unknown>;
    const entries = Object.keys(record)
      .sort(compareByCodePoint)
      .flatMap((name) => {
        const text = canonicalJson(record[name]);
        return text === undefined ? [] : [`${JSON.stringify(name)}:${text}`];
      });
    return `{${entries.join(",")}}`;
  }
  return JSON.stringify(target);
}

/**
 * 評価基準の要素を、文面に載せる文字列にする。
 *
 * `null` と未定義は空文字、文字列以外はキーを文字コード順に並べた JSON 文字列とする。
 */
function criteriaText(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  return canonicalJson(value) ?? "";
}

/**
 * 評価基準から、候補名と説明文の対応を作る。
 *
 * 配列 (Score) は段階の添字を候補名とし、空の段階はサーバーと同じく添字を説明文とする。
 * オブジェクトでも配列でもない値 (文字列、数値など) は、候補が無いものとする。
 */
function describeCandidates(
  criteria: Criteria | null | undefined,
): Map<string, string> {
  if (!criteria || typeof criteria !== "object") {
    return new Map();
  }
  if (Array.isArray(criteria)) {
    return new Map(
      criteria.map((level, index) => {
        const text = criteriaText(level);
        return [String(index), text.trim() ? text : String(index)];
      }),
    );
  }
  return new Map(
    Object.entries(criteria).map(([key, value]) => [key, criteriaText(value)]),
  );
}

/**
 * アンカリング思考汚染を防ぐニュートラル対比型エスカレーションプロンプトを合成する。
 *
 * @param params 合成パラメータ。
 * @returns TriagePrompt 構造体。
 */
export function synthesizeTriagePrompt(params: {
  state: unknown;
  instruction: string;
  gating: GatingDecision;
  criteria?: Criteria | null;
  allowNoneOfTheAbove?: boolean;
  contextReducer?: (state: unknown) => string;
}): TriagePrompt {
  const allowNone = params.allowNoneOfTheAbove ?? true;

  // 1. システムプロンプト
  const systemPrompt = [
    "あなたは厳密かつ中立な論理検証エージェントです。",
    "機械学習モデルの事前判定において判断が拮抗した境界事例を中立・客観的に再検証します。",
    "【重要規則】",
    "- 機械学習モデルの予測や事前確率に一切迎合せず、与えられた事実のみに基づいて判断してください。",
    "- 提示された対立候補を批判的に比較検証し、十分な根拠がある場合のみ結論を下してください。",
    "- まず <thinking> タグ内で事実の照合と思考連鎖 (Chain-of-Thought) を展開し、その後に最終決定を出力してください。",
  ].join("\n");

  // 2. 文脈の文字列化 (contextReducer が指定されていれば優先適用)
  let stateStr: string;
  if (params.contextReducer) {
    stateStr = params.contextReducer(params.state);
  } else if (typeof params.state === "string") {
    stateStr = params.state;
  } else {
    stateStr = JSON.stringify(params.state, null, 2);
  }

  // 3. 候補の対立構造化 (Top-1 vs Top-2)
  const topCandidates = params.gating.topCandidates;
  const candidateSections: string[] = [];

  const criteriaMap = describeCandidates(params.criteria);
  const suffixOf = (name: string): string => {
    const desc = criteriaMap.get(name);
    return desc ? ` (${desc})` : "";
  };

  if (topCandidates.length >= 2) {
    const [candAName] = topCandidates[0];
    const [candBName] = topCandidates[1];
    candidateSections.push(`- 候補 A: \`${candAName}\`${suffixOf(candAName)}`);
    candidateSections.push(`- 候補 B: \`${candBName}\`${suffixOf(candBName)}`);
  } else if (topCandidates.length === 1) {
    const [candName] = topCandidates[0];
    candidateSections.push(`- 候補: \`${candName}\`${suffixOf(candName)}`);
  } else {
    for (const name of criteriaMap.keys()) {
      candidateSections.push(`- 選択肢: \`${name}\`${suffixOf(name)}`);
    }
  }

  const candidatesText = candidateSections.join("\n");

  // 4. OOD 警告
  let oodNotice = "";
  if (
    params.gating.isOod ||
    (allowNone && params.gating.route === "fallback")
  ) {
    oodNotice = [
      "",
      "【未知ドメイン警告】",
      "本事例はどの定義済み候補にも適合しない可能性 (Out-of-Distribution) が検知されています。",
      "提供された文脈がいずれの候補の成立要件も満たさない場合は、無理に選択せず 'none_of_the_above' (該当なし) を選択してください。",
      "",
    ].join("\n");
  }

  // 5. ユーザープロンプト
  const userPrompt = [
    "以下の判断タスクにおいて、判定が拮抗している候補を中立・批判的に検証してください。",
    "",
    `### 指示\n${params.instruction}`,
    "",
    `### 検証対象候補 (拮抗)\n${candidatesText}`,
    oodNotice,
    `### 根拠情報 (State)\n\`\`\`text\n${stateStr}\n\`\`\``,
    "",
    "### 要求事項",
    "1. <thinking> タグ内で、文脈の客観的事実と各候補の要件を 1 つずつ照合してください。",
    "2. 照合完了後、指定された JSON フォーマットで最終決定を出力してください。",
  ].join("\n");

  // 6. Structured Outputs スキーマ
  const allowedDecisions = topCandidates.map(([name]) => name);
  if (allowNone) {
    allowedDecisions.push("none_of_the_above");
  }

  const structuredSchema: Record<string, unknown> = {
    type: "object",
    properties: {
      thinking: {
        type: "string",
        description: "客観的事実に基づく中立・批判的なステップ思考過程。",
      },
      decision: {
        type: "string",
        enum: allowedDecisions.length > 0 ? allowedDecisions : undefined,
        description: "確定された最終決定ラベル。",
      },
      confidence: {
        type: "number",
        minimum: 0.0,
        maximum: 1.0,
        description: "自己評価確信度。",
      },
    },
    required: ["thinking", "decision"],
    additionalProperties: false,
  };

  return {
    systemPrompt,
    userPrompt,
    structuredSchema,
  };
}
