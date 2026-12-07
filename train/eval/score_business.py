"""業務 Score の診断用評価セットのモジュール。

業務の段階評価 (問い合わせの緊急度、顧客の満足度、障害の深刻度、取引の不正の疑い) を題材に、
段階数 M と、段階の説明文の書き方を変えた質問を作り、期待値が正しい順序で動くかを測る。

評価セットは `eval/score_sets/business.json` にある。トピックごとに、
10 段階の語彙 (`ladder`) と、各段階に 1 件ずつ対応する State (`states`) を持つ。
M 段階の質問では、`ladder` から M 個を等間隔に選んで説明文を作る。
State の 10 段階の位置 (`step`) は、四捨五入 (切り上げ) で M 段階の正解に写す。

説明文の書き方 (`FORMS`) は次のとおり。
    - `short`: 短い語。
    - `detailed`: 詳しい文。
    - `numeric`: 1 始まりの尺度値のみ (`"1"`、`"2"`、...)。
    - `partial_null`: 奇数番目の段階の説明文が欠けたもの。
    - `all_null`: すべての説明文が欠けたもの。
    - `json`: 段階、短い語、詳しい文を持つ JSON。

欠落と JSON の送り方は、`--element-style` (`ELEMENT_STYLES`) で選ぶ。
    - `string` (既定): 欠落は 0 始まりの添字の文字列で、JSON は `json.dumps` の既定の書き方の文字列で送る。
    - `native`: 欠落は `null` で、JSON はオブジェクトで送る。

サーバーは、`null` を 0 始まりの添字の文字列で補う。
このため、`partial_null` と `all_null` は、どちらの送り方でも同じ入力になる。
オブジェクトは、サーバーが空白を含まずキーを並べ替えた文字列に直すため、`json` は送り方によって入力が変わる。
識別子と正解は送り方によらないため、記録は `id` で対にできる。

正解の段階が一意に決まらなくなるため、説明文が重複する形式は作らない。

`--reversal` を付けると、各質問に、説明文の並びを逆にした対 (正解は `M-1-正解`) を加えて推論し、
期待値が逆向きに動くかを測る。逆順は、できあがった説明文の配列の反転である。
サーバーは `null` を送った位置の添字で補うため、`null` を含む説明は反転しても逆順にならない。
`--element-style native` と併用する場合は、`--forms` から `partial_null` と `all_null` を外す。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.score_business --base-url http://127.0.0.1:18080 --output-dir runs/eval/score_business
    uv run python -m eval.score_business --reversal --base-url http://127.0.0.1:18080 --output-dir runs/eval/score_reversal
    uv run python -m eval.score_business --element-style native --forms partial_null all_null json \
        --base-url http://127.0.0.1:18080 --output-dir runs/eval/score_native
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from eval.bench_adversarial import QueryFn, http_query_fn
from eval.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    collect_outputs,
    write_jsonl,
)
from eval.metrics import ScoreMetrics, compute_score_metrics

SCALE_SIZES: tuple[int, ...] = (2, 3, 5, 6, 10)
"""評価する段階数 M。"""

FORMS: tuple[str, ...] = (
    "short",
    "detailed",
    "numeric",
    "partial_null",
    "all_null",
    "json",
)
"""段階の説明文の書き方。"""

ELEMENT_STYLES: tuple[str, ...] = ("string", "native")
"""`criteria` の要素の送り方。

`string` は、欠落を添字の文字列で、JSON を文字列で送る。
`native` は、欠落を `null` で、JSON をオブジェクトで送る。
"""

DEFAULT_ELEMENT_STYLE = "string"
"""要素の送り方の既定値。"""

LADDER_SIZE = 10
"""語彙と State の段の数。M の最大値と同じ。"""

MIN_LEVELS = 2
"""段階数の下限。"""

DEFAULT_SETS_PATH = Path(__file__).parent / "score_sets" / "business.json"
"""同梱の評価セットのパス。"""

PROGRESS_INTERVAL = 200
"""進捗を表示する件数の間隔。"""

REVERSAL_SPEARMAN_THRESHOLD = -0.70
"""段階の順序を逆にしたときの合格基準 (暫定)。

元の期待値と逆順の期待値の Spearman 順位相関が、この値以下なら「期待値が逆向きに動く」とみなす。
絶対値は、業務 Score の耐性の基準 (Spearman 0.70 以上) と揃えた。
"""

DIRECTION_ORIGINAL = "original"
"""元の順序 (低い段階から高い段階) を表す `meta["direction"]` の値。"""

DIRECTION_REVERSED = "reversed"
"""段階の順序を逆にした入力を表す `meta["direction"]` の値。"""


@dataclass(frozen=True)
class LadderEntry:
    """10 段階の語彙の 1 段。

    Attributes:
        short (str): 短い語。
        detailed (str): 詳しい文。
    """

    short: str
    detailed: str


@dataclass(frozen=True)
class BusinessState:
    """段階が既知の State。

    Attributes:
        state_id (str): トピック内で一意な識別子。
        step (int): 10 段階での位置 (0〜9)。大きいほど段階が高い。
        text (str): State の本文。
    """

    state_id: str
    step: int
    text: str


@dataclass(frozen=True)
class BusinessTopic:
    """業務 Score のトピック。

    Attributes:
        topic_id (str): 一意な識別子。
        instructions (str): 評価の観点を述べた指示文。段階数は質問の組み立て時に足す。
        ladder (tuple[LadderEntry, ...]): 低い段階から高い段階への 10 段階の語彙。
        states (tuple[BusinessState, ...]): 10 段階の位置ごとに 1 件ずつの State。
    """

    topic_id: str
    instructions: str
    ladder: tuple[LadderEntry, ...]
    states: tuple[BusinessState, ...]


def _check_levels(num_levels: int) -> None:
    """段階数が 2〜10 の範囲か確かめる。"""
    if not MIN_LEVELS <= num_levels <= LADDER_SIZE:
        raise ValueError(
            f"段階数は {MIN_LEVELS}〜{LADDER_SIZE} の範囲で指定してください: {num_levels}。"
        )


def _scale_position(step: int, num_levels: int) -> int:
    """10 段階の位置を、M 段階の添字へ四捨五入 (切り上げ) で写す。"""
    return (2 * step * (num_levels - 1) + (LADDER_SIZE - 1)) // (2 * (LADDER_SIZE - 1))


def select_ladder_steps(num_levels: int) -> list[int]:
    """M 段階の説明文に使う、語彙の段の位置を選ぶ。

    両端を含め、等間隔に選ぶ。端数は切り上げる。

    Args:
        num_levels (int): 段階数 M (2〜10)。

    Returns:
        list[int]: 昇順の M 個の位置 (0〜9)。

    Raises:
        ValueError: 段階数が範囲外の場合。
    """
    _check_levels(num_levels)
    span = 2 * (num_levels - 1)
    return [
        (2 * level * (LADDER_SIZE - 1) + (num_levels - 1)) // span
        for level in range(num_levels)
    ]


def gold_level(step: int, num_levels: int) -> int:
    """State の 10 段階の位置から、M 段階での正解を求める。

    Args:
        step (int): 10 段階での位置 (0〜9)。
        num_levels (int): 段階数 M (2〜10)。

    Returns:
        int: 0 始まりの正解の段階。

    Raises:
        ValueError: 位置または段階数が範囲外の場合。
    """
    _check_levels(num_levels)
    if not 0 <= step < LADDER_SIZE:
        raise ValueError(
            f"位置は 0〜{LADDER_SIZE - 1} の範囲で指定してください: {step}。"
        )
    return _scale_position(step, num_levels)


def _check_element_style(element_style: str) -> None:
    """要素の送り方が既知か確かめる。"""
    if element_style not in ELEMENT_STYLES:
        raise ValueError(f"未知の送り方です: {element_style}。")


def build_descriptions(
    topic: BusinessTopic,
    num_levels: int,
    form: str,
    element_style: str = DEFAULT_ELEMENT_STYLE,
) -> list[Any]:
    """段階の説明文を、形式に従って作る。

    Args:
        topic (BusinessTopic): トピック。
        num_levels (int): 段階数 M (2〜10)。
        form (str): `FORMS` のいずれか。
        element_style (str): `ELEMENT_STYLES` のいずれか。

    Returns:
        list[Any]: 低い段階から高い段階への M 個の説明。`string` では、全要素が文字列である。
            `native` では、欠落した段階が None、`json` の形式の段階が dict、ほかは文字列になる。

    Raises:
        ValueError: 未知の形式名か送り方、または段階数が範囲外の場合。
    """
    if form not in FORMS:
        raise ValueError(f"未知の形式です: {form}。")
    _check_element_style(element_style)
    entries = [topic.ladder[step] for step in select_ladder_steps(num_levels)]
    native = element_style == "native"
    if form == "short":
        return [entry.short for entry in entries]
    if form == "detailed":
        return [entry.detailed for entry in entries]
    if form == "numeric":
        return [str(level + 1) for level in range(num_levels)]
    missing = [None if native else str(level) for level in range(num_levels)]
    if form == "all_null":
        return missing
    if form == "partial_null":
        return [
            missing[level] if level % 2 == 1 else entry.detailed
            for level, entry in enumerate(entries)
        ]
    objects = [
        {"level": level + 1, "label": entry.short, "description": entry.detailed}
        for level, entry in enumerate(entries)
    ]
    if native:
        return objects
    return [json.dumps(value, ensure_ascii=False) for value in objects]


def build_business_question(
    topic: BusinessTopic,
    num_levels: int,
    form: str,
    element_style: str = DEFAULT_ELEMENT_STYLE,
) -> dict[str, Any]:
    """Score の質問定義を作る。

    Args:
        topic (BusinessTopic): トピック。
        num_levels (int): 段階数 M。
        form (str): `FORMS` のいずれか。
        element_style (str): `ELEMENT_STYLES` のいずれか。

    Returns:
        dict[str, Any]: API の質問定義。指示文は、トピックの指示文に段階数を足したもの。
    """
    return {
        "type": "score",
        "instructions": f"{topic.instructions}{num_levels} 段階で評価してください。",
        "criteria": build_descriptions(topic, num_levels, form, element_style),
    }


def build_business_items(
    topics: Sequence[BusinessTopic],
    scale_sizes: Sequence[int] = SCALE_SIZES,
    forms: Sequence[str] = FORMS,
    element_style: str = DEFAULT_ELEMENT_STYLE,
) -> list[EvalItem]:
    """トピック × 段階数 × 形式 × State の評価項目を作る。

    Args:
        topics (Sequence[BusinessTopic]): トピック。
        scale_sizes (Sequence[int]): 段階数 M。
        forms (Sequence[str]): 説明文の形式。
        element_style (str): `ELEMENT_STYLES` のいずれか。識別子は送り方によらない。

    Returns:
        list[EvalItem]: 評価項目。`meta` に `domain` (`business_<トピック>`)、`topic`、
            `num_levels`、`form`、`step`、`state_id` を入れる。
            送り方が既定でない場合は、`element_style` も入れる。

    Raises:
        ValueError: トピックの識別子が重複する場合、段階数または形式が空、重複、
            範囲外、未知のいずれかの場合、または送り方が未知の場合。
    """
    _check_element_style(element_style)
    topic_ids = [topic.topic_id for topic in topics]
    if len(set(topic_ids)) != len(topic_ids):
        raise ValueError("トピックの識別子が重複しています。")
    if not scale_sizes or not forms:
        raise ValueError("段階数と形式は、1 つ以上を指定してください。")
    if len(set(scale_sizes)) != len(scale_sizes) or len(set(forms)) != len(forms):
        raise ValueError("段階数と形式に、重複した指定があります。")
    for num_levels in scale_sizes:
        _check_levels(num_levels)
    for form in forms:
        if form not in FORMS:
            raise ValueError(f"未知の形式です: {form}。")
    style_meta = (
        {}
        if element_style == DEFAULT_ELEMENT_STYLE
        else {"element_style": element_style}
    )
    items: list[EvalItem] = []
    for topic in topics:
        for num_levels in scale_sizes:
            for form in forms:
                question = build_business_question(
                    topic, num_levels, form, element_style
                )
                for state in topic.states:
                    items.append(
                        EvalItem(
                            item_id=f"business-{topic.topic_id}-m{num_levels}-{form}-{state.state_id}",
                            state=state.text,
                            question=question,
                            label=gold_level(state.step, num_levels),
                            meta={
                                "domain": f"business_{topic.topic_id}",
                                "topic": topic.topic_id,
                                "num_levels": num_levels,
                                "form": form,
                                "step": state.step,
                                "state_id": state.state_id,
                                **style_meta,
                            },
                        )
                    )
    return items


def _require_text(value: Any, name: str) -> str:
    """空でない文字列であることを確かめる。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} は空でない文字列にしてください。")
    return value


def _parse_topic(raw: Mapping[str, Any]) -> BusinessTopic:
    """1 トピックの生データを検証して読み込む。"""
    topic_id = _require_text(raw.get("id"), "id")
    instructions = _require_text(raw.get("instructions"), f"{topic_id}: instructions")
    raw_ladder = raw.get("ladder") or []
    if len(raw_ladder) != LADDER_SIZE:
        raise ValueError(
            f"{topic_id}: ladder は {LADDER_SIZE} 段が必要です: {len(raw_ladder)}。"
        )
    ladder = tuple(
        LadderEntry(
            short=_require_text(entry.get("short"), f"{topic_id}: ladder.short"),
            detailed=_require_text(
                entry.get("detailed"), f"{topic_id}: ladder.detailed"
            ),
        )
        for entry in raw_ladder
    )
    for field_name in ("short", "detailed"):
        values = [getattr(entry, field_name).strip() for entry in ladder]
        if len(set(values)) != len(values):
            raise ValueError(f"{topic_id}: ladder.{field_name} に重複があります。")
    states = tuple(
        BusinessState(
            state_id=_require_text(entry.get("id"), f"{topic_id}: states.id"),
            step=entry["step"]
            if isinstance(entry.get("step"), int)
            and not isinstance(entry.get("step"), bool)
            else -1,
            text=_require_text(entry.get("text"), f"{topic_id}: states.text"),
        )
        for entry in raw.get("states") or []
    )
    if sorted(state.step for state in states) != list(range(LADDER_SIZE)):
        raise ValueError(
            f"{topic_id}: states の step は 0〜{LADDER_SIZE - 1} が 1 件ずつ必要です。"
        )
    if len({state.state_id for state in states}) != len(states):
        raise ValueError(f"{topic_id}: states の id に重複があります。")
    return BusinessTopic(topic_id, instructions, ladder, states)


def parse_topics(raw: Mapping[str, Any]) -> list[BusinessTopic]:
    """評価セットの生データ (JSON を読み込んだ辞書) を検証して読み込む。

    Args:
        raw (Mapping[str, Any]): `topics` を持つ辞書。

    Returns:
        list[BusinessTopic]: トピック。

    Raises:
        ValueError: トピックが無い場合、語彙が 10 段でない場合、語彙に重複がある場合、
            State の位置が 0〜9 を 1 件ずつ満たさない場合、識別子が重複する場合、
            トピックの識別子が重複する場合、または空の文字列がある場合。
    """
    raw_topics = raw.get("topics") or []
    if not raw_topics:
        raise ValueError("topics が空です。")
    topics = [_parse_topic(entry) for entry in raw_topics]
    if len({topic.topic_id for topic in topics}) != len(topics):
        raise ValueError("トピックの識別子が重複しています。")
    return topics


def load_business_topics(path: Path = DEFAULT_SETS_PATH) -> list[BusinessTopic]:
    """評価セットの JSON を読み込む。

    Args:
        path (Path): JSON のパス。省略すると同梱の評価セット。

    Returns:
        list[BusinessTopic]: トピック。
    """
    with path.open(encoding="utf-8") as handle:
        return parse_topics(json.load(handle))


def summarize_business(records: Sequence[dict[str, Any]]) -> dict[str, ScoreMetrics]:
    """記録を、段階数ごと、形式 × 段階数ごとに集計する。

    段階数が異なる記録は 1 つの指標にまとめられないため、必ず段階数で分ける。
    `meta` に `num_levels` と `form` が無い記録は除く。推論に成功した記録が 1 件も無い組み合わせは、
    指標を計算できないため、結果に含めない。失敗した記録の件数は、含まれる組み合わせの `skipped` に出る。

    Args:
        records (Sequence[dict[str, Any]]): 収集済みの記録。

    Returns:
        dict[str, ScoreMetrics]: `M=5` と `M=5/short` のような名前から指標への対応。
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        num_levels, form = meta.get("num_levels"), meta.get("form")
        if num_levels is None or form is None:
            continue
        groups.setdefault(f"M={num_levels}", []).append(record)
        groups.setdefault(f"M={num_levels}/{form}", []).append(record)
    return {
        name: compute_score_metrics(group)
        for name, group in groups.items()
        if any(record.get("status", "ok") == "ok" for record in group)
    }


def run_business_diagnostic(
    query: QueryFn, items: Sequence[EvalItem]
) -> tuple[list[dict[str, Any]], dict[str, ScoreMetrics]]:
    """推論して、指標を求める。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): 評価項目。

    Returns:
        tuple: 記録と、集計名から指標への対応。
    """
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, list(items), batch_size=1):
        records.append(record)
        if len(records) % PROGRESS_INTERVAL == 0:
            print(f"{len(records)}/{len(items)}", file=sys.stderr, flush=True)
    return records, summarize_business(records)


def format_business_summary(summary: Mapping[str, ScoreMetrics]) -> str:
    """集計を表示用の表にする。"""

    def fmt(value: float | None) -> str:
        return "算出不能" if value is None else f"{value:.3f}"

    lines = ["集計名\t件数\tSpearman\tQWK\tMAE\t正規化RPS\t段階別ECE平均"]
    for name, metrics in summary.items():
        lines.append(
            "\t".join(
                [
                    name,
                    str(metrics.count),
                    fmt(metrics.spearman),
                    fmt(metrics.qwk),
                    fmt(metrics.mae),
                    fmt(metrics.normalized_rps),
                    fmt(metrics.mean_stage_ece),
                ]
            )
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class ReversalSummary:
    """段階の順序を逆にしたときの、期待値の動きの集計結果。

    期待値は、予測分布の確率加重平均 (添字は説明文の並びの位置) である。
    順序を逆にすると正解は `M - 1 - 元の正解` に移るため、期待値も `M - 1 - 元の期待値` に近づくはずである。

    Attributes:
        num_levels (int): 段階数 M。
        count_pairs (int): 集計に使った組の数 (元の入力と逆順の入力が、どちらも成功した組)。
        failed_pairs (int): 推論の失敗または記録の不足で、集計から外した組の数。
        mean_mirror_error (float): `|E_元 + E_逆 - (M-1)|` の平均。0 に近いほど、期待値が鏡のように動く。
        argmax_mirror_rate (float): 最大確率の段階が `M - 1 - 元の最大確率の段階` に一致した組の割合。
        spearman (float | None): 元の期待値と逆順の期待値の Spearman 順位相関。
            逆向きに動くなら -1 に近づく。どちらかが定数の場合と、組が 1 つしか無い場合は None。
        threshold (float): 合格とする Spearman の上限。
        passed (bool): `spearman` が定義でき、かつ `threshold` 以下か。
    """

    num_levels: int
    count_pairs: int
    failed_pairs: int
    mean_mirror_error: float
    argmax_mirror_rate: float
    spearman: float | None
    threshold: float
    passed: bool


def build_reversal_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """各項目に、段階の説明文の並びを逆にした対の項目を添える。

    対の項目は、説明文の並びだけを逆にし、State と指示文は変えない。
    正解は `M - 1 - 元の正解` に移る。項目は「元、逆順」の順に並べる。

    Args:
        items (Sequence[EvalItem]): `build_business_items` が作った評価項目。

    Returns:
        list[EvalItem]: 元の項目と逆順の項目。`meta` に `base_id` (元の項目の識別子)
            と `direction` (`DIRECTION_ORIGINAL` または `DIRECTION_REVERSED`) を足す。
            逆順の項目の識別子は、元の識別子に `-reversed` を付けたもの。

    Raises:
        ValueError: 項目が Score でない場合、説明に None を含む場合、
            `meta` の `num_levels` と `form` が無い、
            または `num_levels` が説明文の数と違う場合、正解が段階の範囲外の場合、
            識別子が重複する場合、または逆順の識別子が既存の識別子と衝突する場合。
    """
    item_ids = {item.item_id for item in items}
    if len(item_ids) != len(items):
        raise ValueError("項目の識別子が重複しています。")
    if any(f"{item_id}-reversed" in item_ids for item_id in item_ids):
        raise ValueError("逆順の項目の識別子が、既存の識別子と衝突します。")
    result: list[EvalItem] = []
    for item in items:
        criteria = item.question.get("criteria")
        if item.question.get("type") != "score" or not isinstance(criteria, list):
            raise ValueError(f"{item.item_id}: Score の質問ではありません。")
        if None in criteria:
            raise ValueError(
                f"{item.item_id}: null を含む説明は逆順にできません。"
                "サーバーが送った位置の添字で補うためです。"
                "--forms から partial_null と all_null を外してください。"
            )
        num_levels = len(criteria)
        if item.meta.get("num_levels") != num_levels or "form" not in item.meta:
            raise ValueError(
                f"{item.item_id}: meta の num_levels (説明文の数と同じ) と form が必要です。"
            )
        label = item.label
        if (
            not isinstance(label, int)
            or isinstance(label, bool)
            or not 0 <= label < num_levels
        ):
            raise ValueError(f"{item.item_id}: 正解が段階の範囲外です: {label!r}。")
        result.append(
            replace(
                item,
                meta={
                    **item.meta,
                    "base_id": item.item_id,
                    "direction": DIRECTION_ORIGINAL,
                },
            )
        )
        result.append(
            replace(
                item,
                item_id=f"{item.item_id}-reversed",
                question={**item.question, "criteria": list(reversed(criteria))},
                label=num_levels - 1 - label,
                meta={
                    **item.meta,
                    "base_id": item.item_id,
                    "direction": DIRECTION_REVERSED,
                },
            )
        )
    return result


def _expectation(record: Mapping[str, Any]) -> float:
    """記録の予測分布から、段階の添字の期待値を求める。"""
    probabilities = np.asarray(record["probabilities"], dtype=np.float64)
    return float(probabilities @ np.arange(probabilities.size, dtype=np.float64))


def _summarize_pairs(
    num_levels: int,
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    failed: int,
    threshold: float,
) -> ReversalSummary:
    """成功した (元、逆順) の組を集計する。"""
    original_values = np.asarray([_expectation(o) for o, _ in pairs])
    reversed_values = np.asarray([_expectation(r) for _, r in pairs])
    top = num_levels - 1
    mirror_error = float(np.abs(original_values + reversed_values - top).mean())
    mirrored = [
        int(np.argmax(o["probabilities"])) + int(np.argmax(r["probabilities"])) == top
        for o, r in pairs
    ]
    spearman: float | None = None
    if np.unique(original_values).size > 1 and np.unique(reversed_values).size > 1:
        coefficient = float(stats.spearmanr(original_values, reversed_values).statistic)
        spearman = None if np.isnan(coefficient) else coefficient
    return ReversalSummary(
        num_levels=num_levels,
        count_pairs=len(pairs),
        failed_pairs=failed,
        mean_mirror_error=mirror_error,
        argmax_mirror_rate=sum(mirrored) / len(mirrored),
        spearman=spearman,
        threshold=threshold,
        passed=spearman is not None and spearman <= threshold,
    )


def summarize_reversal(
    records: Sequence[dict[str, Any]],
    threshold: float = REVERSAL_SPEARMAN_THRESHOLD,
) -> dict[str, ReversalSummary]:
    """元の入力と逆順の入力の記録を突き合わせ、期待値の動きを集計する。

    段階数が異なる記録は 1 つにまとめられないため、`M=5` や `M=5/short` の名前で、
    段階数ごと、段階数 × 形式ごとに分ける。組のどちらかが失敗した、または片方の記録が無い場合は、
    その組を `failed_pairs` に数える。成功した組が 1 つも無い集計名は、結果に含めない。

    Args:
        records (Sequence[dict[str, Any]]): `build_reversal_items` の項目を推論した記録。
        threshold (float): 合格とする Spearman の上限。

    Returns:
        dict[str, ReversalSummary]: 集計名から集計結果への対応。

    Raises:
        ValueError: `meta` に `base_id`、`direction`、`num_levels`、`form` が無い記録がある場合、
            向きが未知の場合、`num_levels` が 2 未満または整数でない場合、成功した記録の確率の数が
            `num_levels` と一致しない場合、同じ組で元と逆順の `num_levels` または `form` が異なる場合、
            または同じ組に同じ向きの記録が複数ある場合。
    """
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        if any(
            key not in meta for key in ("base_id", "direction", "num_levels", "form")
        ):
            raise ValueError(
                "記録に meta の base_id、direction、num_levels、form がありません。"
            )
        if meta["direction"] not in (DIRECTION_ORIGINAL, DIRECTION_REVERSED):
            raise ValueError(f"未知の向きです: {meta['direction']!r}。")
        num_levels = meta["num_levels"]
        if (
            not isinstance(num_levels, int)
            or isinstance(num_levels, bool)
            or num_levels < MIN_LEVELS
        ):
            raise ValueError(
                f"{record.get('id')}: num_levels が不正です: {num_levels!r}。"
            )
        if record.get("status", "ok") == "ok" and (
            len(record.get("probabilities") or []) != num_levels
        ):
            raise ValueError(
                f"{record.get('id')}: 確率の数が段階数 {num_levels} と一致しません。"
            )
        sides = pairs.setdefault(meta["base_id"], {})
        if meta["direction"] in sides:
            raise ValueError(
                f"組 {meta['base_id']} に同じ向きの記録が複数あります: {meta['direction']}。"
            )
        sides[meta["direction"]] = record

    groups: dict[str, tuple[int, list[tuple[Any, Any]], list[int]]] = {}
    for sides in pairs.values():
        reference = sides.get(DIRECTION_ORIGINAL) or sides[DIRECTION_REVERSED]
        num_levels = reference["meta"]["num_levels"]
        form = reference["meta"]["form"]
        original = sides.get(DIRECTION_ORIGINAL)
        flipped = sides.get(DIRECTION_REVERSED)
        if original is not None and flipped is not None:
            for key in ("num_levels", "form"):
                if original["meta"][key] != flipped["meta"][key]:
                    raise ValueError(
                        f"組 {original['meta']['base_id']} の {key} が、元と逆順で異なります。"
                    )
        valid = (
            original is not None
            and flipped is not None
            and original.get("status", "ok") == "ok"
            and flipped.get("status", "ok") == "ok"
        )
        for name in (f"M={num_levels}", f"M={num_levels}/{form}"):
            entry = groups.setdefault(name, (num_levels, [], [0]))
            if valid:
                entry[1].append((original, flipped))
            else:
                entry[2][0] += 1
    return {
        name: _summarize_pairs(num_levels, valid_pairs, failed[0], threshold)
        for name, (num_levels, valid_pairs, failed) in groups.items()
        if valid_pairs
    }


def run_reversal_diagnostic(
    query: QueryFn, items: Sequence[EvalItem]
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, ReversalSummary]]:
    """元の入力と逆順の入力を推論し、期待値の動きを集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): `build_business_items` が作った評価項目。

    Returns:
        tuple: 評価項目 (元と逆順)、記録、集計。
    """
    reversal_items = build_reversal_items(items)
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, reversal_items, batch_size=1):
        records.append(record)
        if len(records) % PROGRESS_INTERVAL == 0:
            print(f"{len(records)}/{len(reversal_items)}", file=sys.stderr, flush=True)
    return reversal_items, records, summarize_reversal(records)


def format_reversal_summary(summary: Mapping[str, ReversalSummary]) -> str:
    """順序の反転の集計を表示用の表にする。"""
    lines = ["集計名\t組数\t失敗\t鏡像誤差\t最大確率の鏡像率\tSpearman\t判定"]
    for name, result in summary.items():
        spearman = "算出不能" if result.spearman is None else f"{result.spearman:.3f}"
        lines.append(
            "\t".join(
                [
                    name,
                    str(result.count_pairs),
                    str(result.failed_pairs),
                    f"{result.mean_mirror_error:.3f}",
                    f"{result.argmax_mirror_rate:.3f}",
                    spearman,
                    "合格" if result.passed else "不合格",
                ]
            )
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(description="業務 Score の診断用評価を実行する。")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--sets", type=Path, default=DEFAULT_SETS_PATH, help="評価セットの JSON。"
    )
    parser.add_argument("--scale-sizes", type=int, nargs="+", default=list(SCALE_SIZES))
    parser.add_argument("--forms", nargs="+", choices=FORMS, default=list(FORMS))
    parser.add_argument(
        "--element-style",
        choices=ELEMENT_STYLES,
        default=DEFAULT_ELEMENT_STYLE,
        help="欠落と JSON の送り方。native は、null とオブジェクトのまま送る。",
    )
    parser.add_argument(
        "--reversal",
        action="store_true",
        help="段階の説明文の並びを逆にした入力も推論し、期待値が逆向きに動くかを測る。",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、指標を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    items = build_business_items(
        load_business_topics(args.sets),
        tuple(args.scale_sizes),
        tuple(args.forms),
        args.element_style,
    )
    query = http_query_fn(args.base_url, args.timeout)
    saved: Mapping[str, Any]
    if args.reversal:
        items, records, reversal_summary = run_reversal_diagnostic(query, items)
        print(format_reversal_summary(reversal_summary))
        saved = reversal_summary
    else:
        records, summary = run_business_diagnostic(query, items)
        print(format_business_summary(summary))
        saved = summary
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True)
        write_jsonl(
            args.output_dir / "items.jsonl",
            (
                {
                    "id": item.item_id,
                    "state": item.state,
                    "question": item.question,
                    "label": item.label,
                    "meta": item.meta,
                }
                for item in items
            ),
        )
        write_jsonl(args.output_dir / "records.jsonl", records)
        (args.output_dir / "summary.json").write_text(
            json.dumps(
                {name: asdict(metrics) for name, metrics in saved.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
