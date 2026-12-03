/**
 * カスケード統合 SDK 向け共通型定義モジュール。
 *
 * System 1 (sokuto) と System 2 (フロンティア自己回帰 LLM) のハイブリッド実行における
 * 3軸ゲーティング判定結果、サーキットブレーカー状態、対比プロンプト定義、
 * および統合実行結果インターフェースを提供する。
 */

/**
 * ゲーティング判定に基づく意思決定ルート種別。
 */
export type DecisionRoute = "auto_execute" | "confirm_or_escalate" | "fallback";

/**
 * 判定を出力した実行主体。
 */
export type CascadeSource = "system1" | "system2";

/**
 * 3軸 Pareto 最適ゲーティングの閾値設定。
 */
export interface GatingConfig {
  /** Top-Margin 判定閾値 (デフォルト: 0.15)。 */
  marginThreshold?: number;
  /** 正規化シャノンエントロピー上限値 (デフォルト: 0.65)。 */
  entropyThreshold?: number;
  /**
   * 正規化自由エネルギーの上限値。Choice で、サーバーの応答の `gating.energy` がこの値を超えたとき、
   * OOD とみなしエスカレーションする。`gating.energy` は、候補数 K の分 (T ln K) を補正した値で、
   * `computeFreeEnergy` の値とは尺度が違う。
   * 指定した場合は、サーバーの `gating.is_ood` に加えて常に適用する(どちらかが OOD を示せば OOD)。
   * 未指定の場合は、サーバーの応答に `gating.is_ood` があればその判定だけを使い、
   * 無い場合のみ -1.0 (sokuto-core の既定値) で判定する。配布モデルの較正値は、これと異なりうる。
   */
  energyThreshold?: number;
  /** Score 型における許容正規化分散上限値 (デフォルト: 0.50)。 */
  scoreVarThreshold?: number;
  /** Score 型における双峰性係数限界値 (デフォルト: 0.555)。 */
  bimodalityThreshold?: number;
  /**
   * 自由エネルギーの温度。SDK の判定では使わず、サーバーにも送らない。
   * `gating.energy` の温度は、サーバーの設定 (配布モデルの `calibration.json` など) で決まる。
   */
  energyTemperature?: number;
}

/**
 * 3軸 Pareto ゲーティングの判定結果および診断メトリクス。
 */
export interface GatingDecision {
  /** 確定されたルーティング種別。 */
  route: DecisionRoute;
  /** エスカレーション要否フラグ。 */
  escalate: boolean;
  /** 実効確信度 (0.0 <= conf <= 1.0)。 */
  confidence: number;
  /** 上位2候補差分 (Top-Margin)。 */
  topMargin?: number;
  /** 正規化シャノンエントロピー。 */
  normalizedEntropy?: number;
  /**
   * 正規化自由エネルギー。
   * `evaluateGating` の `freeEnergy` か、サーバーの応答の `gating.energy` (Choice のみ) の値。Choice の OOD 判定に使う。
   */
  freeEnergy?: number;
  /** 未知ドメイン (OOD) 検知フラグ。 */
  isOod: boolean;
  /** 判定根拠の説明文。 */
  reason: string;
  /** 確率上位候補と確率のペア配列。 */
  topCandidates: Array<[string, number]>;
}

/**
 * アンカリング思考汚染防止ニュートラル対比型プロンプト。
 */
export interface TriagePrompt {
  /** 中立検証を促すシステムプロンプト。 */
  systemPrompt: string;
  /** 対照形式のユーザープロンプト。 */
  userPrompt: string;
  /** 要求する構造化出力 JSON スキーマ。 */
  structuredSchema: Record<string, unknown>;
}

/**
 * カスケード推論の最終確定結果コンテナ。
 */
export interface CascadeResult<T = unknown> {
  /** 確定された判定値。 */
  decision: T;
  /** 判定元システム ("system1" または "system2")。 */
  source: CascadeSource;
  /** 判定時の 3 軸ゲーティング詳細。 */
  gating: GatingDecision;
  /** 処理所要時間 (ミリ秒)。 */
  latencyMs: number;
  /** System 2 への委任根拠理由。 */
  escalationReason?: string;
  /** System 2 が出力した思考連鎖 (CoT)。 */
  system2Thinking?: string;
  /** 推論を担当したモデル識別子。System 1 で確定した場合にのみ設定され、System 2 へエスカレーションした場合は未設定となる。 */
  modelName?: string;
  /** エスカレーション時に手元の State で再構成された対比型プロンプト。 */
  triagePrompt?: TriagePrompt;
  /** System 1 の生レスポンスデータ。 */
  rawS1Response?: Record<string, unknown>;
  /** System 2 の生レスポンスデータ。 */
  rawS2Response?: Record<string, unknown>;
}

/**
 * Choice の候補の説明文、または Score の評価段階に指定できる値。
 *
 * オブジェクトと配列は、サーバーが JSON 文字列に直して扱う。
 */
export type CriteriaElement = string | object | null;

/**
 * 評価基準。Choice は候補ラベルから説明文への対応、Score は低い順に並べた段階の配列。
 */
export type Criteria = Record<string, CriteriaElement> | CriteriaElement[];

/**
 * sokuto 質問定義スキーマ。
 */
export interface QuestionSpec {
  /** 質問の指示文 (Prompt)。 */
  instructions: string;
  /** プリミティブ種別 (choice, score, noul)。 */
  type: "choice" | "score" | "noul" | string;
  /** 評価基準または選択肢候補。 */
  criteria?: Criteria | null;
}

/** sokuto 推論リクエストペイロード。 */
export interface SokutoRequest {
  state: unknown;
  questions: Record<string, QuestionSpec>;
  model?: string;
  state_hash?: string;
  /**
   * 各回答に、温度適用前の生ロジット (`logits`) を含めるかどうか (既定は含めない)。
   * 較正や評価のための項目で、候補の絞り込みを経た回答と、State キャッシュを使う構成の回答には含まれない。
   */
  include_logits?: boolean;
}

/** sokuto 一括バッチ質問リクエストペイロード。 */
export interface StateBatchRequest {
  state: unknown;
  questions: Record<string, QuestionSpec>;
  model?: string;
  state_hash?: string;
  gating?: GatingConfig;
  auto_hierarchical?: boolean;
  /** 各回答に、温度適用前の生ロジット (`logits`) を含めるかどうか。意味は `SokutoRequest` と同じ。 */
  include_logits?: boolean;
}

/** sokuto 回答内ゲーティング詳細。 */
export interface AnswerGatingDetail {
  route?: DecisionRoute | string;
  confidence?: number;
  /** 正規化自由エネルギー (候補数 K の分を補正した値)。Choice だけに付く。 */
  energy?: number;
  /** サーバーは返さない。`energy` が無い場合の代わりとして、SDK が読む。 */
  free_energy?: number;
  margin?: number;
  entropy?: number;
  is_ood?: boolean;
  reason?: string;
  escalation?: {
    uncertainty_reason?: string;
    prompt_template?: string;
  };
}

/** sokuto 回答単体インターフェース。 */
export interface AnswerItem {
  /** 回答の種別。質問の `type` と一致する。 */
  type: "choice" | "score" | "noul";
  /** Choice 型: 採択された候補ラベル。 */
  choice?: string;
  /** Score 型: 加重平均スコア値。 */
  score?: number;
  /** Noul 型: 言明が真である確率。 */
  noul?: number;
  /** Choice / Score 型: 正規化確信度。 */
  confidence?: number;
  /**
   * Score 型: 評価段階の添字 (`"0"`, `"1"`, ...) から、`criteria` で指定した段階の説明文への対応。
   * オブジェクトと配列で指定した段階は JSON 文字列、空の段階は添字になる。説明文は重複しうる。
   */
  legend?: Record<string, string>;
  /**
   * Choice / Score 型: 確率分布。
   * キーは、Choice 型では候補ラベル、Score 型では `legend` と同じ評価段階の添字。
   */
  probabilities?: Record<string, number> | number[];
  /** 温度適用前の生ロジット (候補・段階の出現順)。`include_logits` を指定した場合に限り返る。 */
  logits?: number[];
  gating?: AnswerGatingDetail;
}

/** sokuto トークン使用統計情報。 */
export interface TokenUsage {
  /** 入力コンテキスト (State + Questions) のトークン総数。 */
  input_tokens: number;
  /** 生成トークン数 (文章生成を行わないため常に 0)。 */
  output_tokens: number;
}

/** リクエスト全体の集約ルーティングサマリー。 */
export interface SystemRoutingSummary {
  /** リクエスト全体の集約ルーティング (最悪値ルール)。 */
  aggregate_route: DecisionRoute;
  /** 後方互換性エイリアス。 */
  overall_route?: DecisionRoute;
  /** 自動実行質問数。 */
  auto_execute_count: number;
  /** 二次検証質問数。 */
  confirm_count: number;
  /** フォールバック質問数。 */
  fallback_count: number;
  /** エスカレーション要否フラグ。 */
  escalation_needed?: boolean;
}

/** sokuto 推論レスポンスペイロード。 */
export interface SokutoResponse {
  /** 判定に使用したモデルの名前。 */
  model: string;
  answers: Record<string, AnswerItem>;
  usage?: TokenUsage;
  routing?: SystemRoutingSummary;
  /**
   * State キャッシュの状態。サーバーの本文には無い。
   * `SokutoClient` が、応答ヘッダーの `X-Cache-Status` (無ければ `X-Cache`) の値を入れる。どちらも無い場合は `BYPASS`。
   */
  cache_status?: "HIT" | "MISS" | "BYPASS" | string;
  /** State のキャッシュキー。`SokutoClient` が応答ヘッダーの `X-State-Hash` の値を入れる。 */
  state_hash?: string;
}

/** sokuto 一括バッチ質問レスポンスペイロード。 */
export interface StateBatchResponse {
  /** 判定に使用したモデルの名前。 */
  model: string;
  answers: Record<string, AnswerItem>;
  usage: TokenUsage;
  routing?: SystemRoutingSummary;
  /** State の特徴量キャッシュがヒットしたかどうか。 */
  cache_hit: boolean;
  /** State のキャッシュキー。応答ヘッダーの `X-State-Hash` がある場合は、`SokutoClient` がその値で上書きする。 */
  state_hash?: string;
  /** State キャッシュの状態。意味は `SokutoResponse.cache_status` と同じ。 */
  cache_status?: "HIT" | "MISS" | "BYPASS" | string;
}
