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
    - `partial_null`: 奇数番目の段階の説明文が欠け、0 始まりの添字で補ったもの。
    - `all_null`: すべての説明文が欠け、0 始まりの添字で補ったもの。
    - `json`: 段階、短い語、詳しい文を持つ JSON 文字列。

API の `criteria` は文字列の配列で `null` を受け付けないため、欠落は添字で補う。
また、サーバーは前後の空白を除いた説明文の重複を拒否するため、説明文が重複する形式は作らない。
添字は、ランタイムが段階に振る候補キー (`"0"`、`"1"`、...) と同じ書き方である。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.score_business --base-url http://127.0.0.1:18080 --output-dir runs/eval/score_business
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

LADDER_SIZE = 10
"""語彙と State の段の数。M の最大値と同じ。"""

MIN_LEVELS = 2
"""段階数の下限。"""

DEFAULT_SETS_PATH = Path(__file__).parent / "score_sets" / "business.json"
"""同梱の評価セットのパス。"""

PROGRESS_INTERVAL = 200
"""進捗を表示する件数の間隔。"""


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


def build_descriptions(topic: BusinessTopic, num_levels: int, form: str) -> list[str]:
    """段階の説明文を、形式に従って作る。

    Args:
        topic (BusinessTopic): トピック。
        num_levels (int): 段階数 M (2〜10)。
        form (str): `FORMS` のいずれか。

    Returns:
        list[str]: 低い段階から高い段階への M 個の説明文。

    Raises:
        ValueError: 未知の形式名、または段階数が範囲外の場合。
    """
    if form not in FORMS:
        raise ValueError(f"未知の形式です: {form}。")
    entries = [topic.ladder[step] for step in select_ladder_steps(num_levels)]
    if form == "short":
        return [entry.short for entry in entries]
    if form == "detailed":
        return [entry.detailed for entry in entries]
    if form == "numeric":
        return [str(level + 1) for level in range(num_levels)]
    if form == "all_null":
        return [str(level) for level in range(num_levels)]
    if form == "partial_null":
        return [
            str(level) if level % 2 == 1 else entry.detailed
            for level, entry in enumerate(entries)
        ]
    return [
        json.dumps(
            {
                "level": level + 1,
                "label": entry.short,
                "description": entry.detailed,
            },
            ensure_ascii=False,
        )
        for level, entry in enumerate(entries)
    ]


def build_business_question(
    topic: BusinessTopic, num_levels: int, form: str
) -> dict[str, Any]:
    """Score の質問定義を作る。

    Args:
        topic (BusinessTopic): トピック。
        num_levels (int): 段階数 M。
        form (str): `FORMS` のいずれか。

    Returns:
        dict[str, Any]: API の質問定義。指示文は、トピックの指示文に段階数を足したもの。
    """
    return {
        "type": "score",
        "instructions": f"{topic.instructions}{num_levels} 段階で評価してください。",
        "criteria": build_descriptions(topic, num_levels, form),
    }


def build_business_items(
    topics: Sequence[BusinessTopic],
    scale_sizes: Sequence[int] = SCALE_SIZES,
    forms: Sequence[str] = FORMS,
) -> list[EvalItem]:
    """トピック × 段階数 × 形式 × State の評価項目を作る。

    Args:
        topics (Sequence[BusinessTopic]): トピック。
        scale_sizes (Sequence[int]): 段階数 M。
        forms (Sequence[str]): 説明文の形式。

    Returns:
        list[EvalItem]: 評価項目。`meta` に `domain` (`business_<トピック>`)、`topic`、
            `num_levels`、`form`、`step`、`state_id` を入れる。

    Raises:
        ValueError: トピックの識別子が重複する場合、段階数または形式が空、重複、
            範囲外、未知のいずれかの場合。
    """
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
    items: list[EvalItem] = []
    for topic in topics:
        for num_levels in scale_sizes:
            for form in forms:
                question = build_business_question(topic, num_levels, form)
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
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、指標を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    items = build_business_items(
        load_business_topics(args.sets), tuple(args.scale_sizes), tuple(args.forms)
    )
    query = http_query_fn(args.base_url, args.timeout)
    records, summary = run_business_diagnostic(query, items)
    print(format_business_summary(summary))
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
                {name: asdict(metrics) for name, metrics in summary.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
