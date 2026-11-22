"""Choice の診断用評価セット (識別子と説明文の条件を変えた評価) のモジュール。

Banking77-ja の発話から、正解 1 件と不正解の候補を混ぜた Choice の質問を作り、
説明文の有無と候補識別子の種類を変えた条件ごとに、正解率と較正を比べる。

条件は次の 5 つである。

    - `full`: 識別子は意図名で、説明文がすべて有る。基準。
    - `none`: 識別子は意図名で、説明文がすべて `null`。
    - `half`: 識別子は意図名で、候補の半数の説明文が `null`。
    - `symbol_full`: 識別子は `A` から始まる記号で、説明文がすべて有る。
    - `symbol_none`: 識別子は記号で、説明文がすべて `null`。入力から意味を読み取れない場合。

候補と空欄の選び方は、発話の添字とシードから決まる。
同じ発話とシードでは、条件が違っても候補の集合が同じになる。
`half` の集計は、正解の説明文が空だった質問と、有った質問に分ける。
空欄の候補は選ばれにくく、分けないと偏りが平均に埋もれるためである。

較正誤差は、`eval.metrics.adaptive_ece` の等頻度ビンで求める。
等幅ビンで求めた過去の測定値とは、同じ入力でも値が一致しない。

使い方は次のとおり。
    ```bash
    sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.choice_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_diagnostic
    ```
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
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
from eval.metrics import adaptive_ece

CONDITIONS: tuple[str, ...] = ("full", "none", "half", "symbol_full", "symbol_none")
"""診断の条件。定義の詳細はモジュールの docstring を参照。"""

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
"""候補の選び方を変えるシードの既定値。"""

DEFAULT_NUM_CANDIDATES = 8
"""1 問あたりの候補数の既定値。正解 1 件と不正解の候補から成る。"""

DEFAULT_SAMPLES_PATH = Path("data/benchmarks/banking77_ja_test.jsonl")
"""Banking77-ja のテスト発話の既定の場所 (`train/` からの相対パス)。"""

INSTRUCTIONS = "顧客の問い合わせの意図を分類してください。"
"""全条件で共通の質問文。"""

SYMBOLS: tuple[str, ...] = tuple("ABCDEFGH")
"""記号の識別子。候補の並びの先頭から順に割り当てる。"""


@dataclass(frozen=True)
class ConditionQuestion:
    """1 つの条件の質問と、その正解。

    Attributes:
        criteria (dict[str, str | None]): 識別子から説明文への対応。空欄は `None`。
        gold (str): 正解の識別子。`criteria` のキーのいずれか。
        gold_empty (bool | None): 正解の説明文が空欄か。`half` 以外では `None`。
    """

    criteria: dict[str, str | None]
    gold: str
    gold_empty: bool | None = None


@dataclass(frozen=True)
class ConditionSummary:
    """1 つの条件の集計結果。

    Attributes:
        condition (str): 条件名。
        count (int): 集計に使った質問数。推論に失敗した質問は含まない。
        failed (int): 推論に失敗した質問数。
        accuracy (float): 正解率。
        mean_confidence (float): 選んだ候補の確率の平均。
        ece (float): 選んだ候補の確率を確信度とした、等頻度ビンの ECE。
        routes (dict[str, int]): ゲーティングの `route` ごとの件数。
        count_gold_empty (int | None): 正解の説明文が空欄だった質問数。`half` 以外では `None`。
        accuracy_gold_empty (float | None): 正解の説明文が空欄だった質問の正解率。該当が無ければ `None`。
        count_gold_filled (int | None): 正解の説明文が有った質問数。`half` 以外では `None`。
        accuracy_gold_filled (float | None): 正解の説明文が有った質問の正解率。該当が無ければ `None`。
    """

    condition: str
    count: int
    failed: int
    accuracy: float
    mean_confidence: float
    ece: float
    routes: dict[str, int]
    count_gold_empty: int | None = None
    accuracy_gold_empty: float | None = None
    count_gold_filled: int | None = None
    accuracy_gold_filled: float | None = None


def load_samples(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Banking77-ja の JSONL を読み込む。

    Args:
        path (Path): 発話の JSONL。各行に `sample_id`、`state`、`target`、`intent_description` を持つ。

    Returns:
        tuple[list[dict[str, Any]], dict[str, str]]: 発話の一覧と、意図名から説明文への対応。
            対応は、各意図の最初の行の説明文を採る。

    Raises:
        ValueError: 必須項目が無い行がある場合。
    """
    samples: list[dict[str, Any]] = []
    descriptions: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            missing = [
                key
                for key in ("sample_id", "state", "target", "intent_description")
                if key not in raw
            ]
            if missing:
                raise ValueError(
                    f"{line_number} 行目に必須項目がありません: {missing}。"
                )
            samples.append(raw)
            descriptions.setdefault(raw["target"], raw["intent_description"])
    return samples, descriptions


def build_candidates(
    target: str,
    descriptions: Mapping[str, str],
    rng: random.Random,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
) -> list[str]:
    """正解と、ランダムに選んだ不正解から、候補の並びを作る。

    Args:
        target (str): 正解の意図名。`descriptions` のキーである必要がある。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        rng (random.Random): 乱数生成器。同じ状態なら同じ並びになる。
        num_candidates (int): 候補数 (正解を含む)。2 以上。

    Returns:
        list[str]: 重複の無い意図名の並び。正解を 1 件含み、順序はシャッフル済み。

    Raises:
        ValueError: `num_candidates` が 2 未満、`target` が `descriptions` に無い、
            または不正解の候補が足りない場合。
    """
    if num_candidates < 2:
        raise ValueError(
            f"num_candidates は 2 以上にする必要があります: {num_candidates}。"
        )
    if target not in descriptions:
        raise ValueError(f"正解の意図が説明文の一覧にありません: {target}。")
    others = [intent for intent in descriptions if intent != target]
    if len(others) < num_candidates - 1:
        raise ValueError(
            f"不正解の候補が足りません: 必要 {num_candidates - 1} 件、有る {len(others)} 件。"
        )
    candidates = [*rng.sample(others, num_candidates - 1), target]
    rng.shuffle(candidates)
    return candidates


def build_condition_question(
    condition: str,
    candidates: Sequence[str],
    gold: str,
    descriptions: Mapping[str, str],
    rng: random.Random,
) -> ConditionQuestion:
    """条件に応じて、識別子と説明文の対応 (criteria) と正解の識別子を作る。

    Args:
        condition (str): `CONDITIONS` のいずれか。
        candidates (Sequence[str]): 候補の意図名の並び。`gold` を含む。
        gold (str): 正解の意図名。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        rng (random.Random): `half` で空欄にする候補を選ぶ乱数生成器。

    Returns:
        ConditionQuestion: 質問と正解。記号の識別子は、`candidates` の順に `SYMBOLS` を割り当てる。

    Raises:
        ValueError: 条件が未知である、`gold` が候補に無い、
            または記号の条件で候補数が `SYMBOLS` を超える場合。
    """
    if condition not in CONDITIONS:
        raise ValueError(f"未知の条件です: {condition}。")
    if gold not in candidates:
        raise ValueError(f"正解が候補に含まれていません: {gold}。")

    if condition == "full":
        return ConditionQuestion({k: descriptions[k] for k in candidates}, gold)
    if condition == "none":
        return ConditionQuestion({k: None for k in candidates}, gold)
    if condition == "half":
        empty = set(rng.sample(list(candidates), len(candidates) // 2))
        criteria = {k: (None if k in empty else descriptions[k]) for k in candidates}
        return ConditionQuestion(criteria, gold, gold_empty=gold in empty)

    if len(candidates) > len(SYMBOLS):
        raise ValueError(
            f"記号の識別子は {len(SYMBOLS)} 候補までです: {len(candidates)} 候補。"
        )
    symbol_of = dict(zip(candidates, SYMBOLS, strict=False))
    if condition == "symbol_full":
        return ConditionQuestion(
            {symbol_of[k]: descriptions[k] for k in candidates}, symbol_of[gold]
        )
    return ConditionQuestion({symbol_of[k]: None for k in candidates}, symbol_of[gold])


def build_diagnostic_items(
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
) -> list[EvalItem]:
    """発話、シード、条件の組ごとに、評価項目を作る。

    識別子は `<条件>-<シード>-<発話の添字>` で、`label` に正解の識別子を入れる。
    `meta` には `condition`、`seed`、`sample_id` を入れ、`half` では `gold_empty` も入れる。

    Args:
        samples (Sequence[Mapping[str, Any]]): 発話。`sample_id`、`state`、`target` を持つ。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        conditions (Sequence[str]): 作る条件。
        num_candidates (int): 候補数 (正解を含む)。

    Returns:
        list[EvalItem]: シード、発話、条件の順に並んだ評価項目。

    Raises:
        ValueError: 条件が未知の場合、または候補を作れない場合。
    """
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"未知の条件です: {unknown}。")
    items: list[EvalItem] = []
    for seed in seeds:
        for index, sample in enumerate(samples):
            rng = random.Random(f"{seed}-{index}")
            candidates = build_candidates(
                sample["target"], descriptions, rng, num_candidates
            )
            for condition in conditions:
                condition_rng = random.Random(f"{seed}-{index}-{condition}")
                question = build_condition_question(
                    condition, candidates, sample["target"], descriptions, condition_rng
                )
                meta: dict[str, Any] = {
                    "condition": condition,
                    "seed": seed,
                    "sample_id": sample["sample_id"],
                }
                if question.gold_empty is not None:
                    meta["gold_empty"] = question.gold_empty
                items.append(
                    EvalItem(
                        item_id=f"{condition}-{seed}-{index}",
                        state=sample["state"],
                        question={
                            "type": "choice",
                            "instructions": INSTRUCTIONS,
                            "criteria": question.criteria,
                        },
                        label=question.gold,
                        meta=meta,
                    )
                )
    return items


def _accuracy(records: Sequence[dict[str, Any]]) -> float | None:
    """記録の正解率を返す。記録が無ければ `None`。"""
    if not records:
        return None
    return sum(r["selected"] == r["label"] for r in records) / len(records)


def summarize_condition(
    condition: str, records: Sequence[dict[str, Any]]
) -> ConditionSummary:
    """1 つの条件の記録を集計する。

    Args:
        condition (str): 条件名。
        records (Sequence[dict[str, Any]]): `collect_outputs` の記録。
            `status` が `ok` 以外の記録は、`failed` に数えて他の集計から外す。

    Returns:
        ConditionSummary: 集計結果。

    Raises:
        ValueError: 推論に成功した記録が 1 件も無い場合。
    """
    succeeded = [r for r in records if r["status"] == "ok"]
    if not succeeded:
        raise ValueError(f"条件 {condition} に、推論に成功した記録がありません。")
    confidences = [max(r["probabilities"]) for r in succeeded]
    outcomes = [int(r["selected"] == r["label"]) for r in succeeded]
    accuracy = _accuracy(succeeded)
    assert accuracy is not None
    summary = ConditionSummary(
        condition=condition,
        count=len(succeeded),
        failed=len(records) - len(succeeded),
        accuracy=accuracy,
        mean_confidence=sum(confidences) / len(confidences),
        ece=adaptive_ece(confidences, outcomes),
        routes=dict(Counter(r["route"] for r in succeeded)),
    )
    if condition != "half":
        return summary
    empty = [r for r in succeeded if r["meta"]["gold_empty"]]
    filled = [r for r in succeeded if not r["meta"]["gold_empty"]]
    return replace(
        summary,
        count_gold_empty=len(empty),
        accuracy_gold_empty=_accuracy(empty),
        count_gold_filled=len(filled),
        accuracy_gold_filled=_accuracy(filled),
    )


def summarize_records(
    records: Sequence[dict[str, Any]],
) -> dict[str, ConditionSummary]:
    """記録を条件ごとに集計する。

    Args:
        records (Sequence[dict[str, Any]]): `meta["condition"]` を持つ記録。

    Returns:
        dict[str, ConditionSummary]: 条件名から集計結果への対応。`CONDITIONS` の順に並べる。
            記録の無い条件は含めない。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["meta"]["condition"], []).append(record)
    return {
        condition: summarize_condition(condition, grouped[condition])
        for condition in CONDITIONS
        if condition in grouped
    }


def run_diagnostic(
    query: QueryFn,
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, ConditionSummary]]:
    """評価項目を作り、推論して、条件ごとに集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        samples (Sequence[Mapping[str, Any]]): 発話。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        conditions (Sequence[str]): 測る条件。
        num_candidates (int): 候補数 (正解を含む)。

    Returns:
        tuple: 評価項目、記録、条件ごとの集計。
    """
    items = build_diagnostic_items(
        samples, descriptions, seeds, conditions, num_candidates
    )
    total = len(items)
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, items, batch_size=1):
        records.append(record)
        if len(records) % 500 == 0:
            print(f"{len(records)}/{total}", file=sys.stderr, flush=True)
    return items, records, summarize_records(records)


def _format_rate(value: float | None) -> str:
    """割合を百分率の文字列にする。値が無ければ `-`。"""
    return "-" if value is None else f"{value * 100:.1f}%"


def format_summaries(summaries: Mapping[str, ConditionSummary]) -> str:
    """集計結果を、条件ごとの 1 行に整形する。`half` は、正解の空欄別の行を続ける。"""
    lines = ["条件           件数  失敗  正解率  平均確率    ECE"]
    for summary in summaries.values():
        lines.append(
            f"{summary.condition:<12} {summary.count:>6} {summary.failed:>5} "
            f"{_format_rate(summary.accuracy):>7} {_format_rate(summary.mean_confidence):>8} "
            f"{_format_rate(summary.ece):>7}"
        )
        if summary.count_gold_empty is not None:
            lines.append(
                f"  正解の説明文が空   {summary.count_gold_empty:>6} "
                f"{_format_rate(summary.accuracy_gold_empty):>7}"
            )
            lines.append(
                f"  正解の説明文が有る {summary.count_gold_filled:>6} "
                f"{_format_rate(summary.accuracy_gold_filled):>7}"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Choice の説明文と識別子の条件を変えた診断用評価を実行する。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES_PATH)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="評価項目 (items.jsonl)、記録 (records.jsonl)、集計 (summary.json) の保存先。省略時は保存しない。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、条件ごとの集計を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    samples, descriptions = load_samples(args.samples)
    query = http_query_fn(args.base_url, args.timeout)
    items, records, summaries = run_diagnostic(
        query,
        samples,
        descriptions,
        args.seeds,
        args.conditions,
        args.num_candidates,
    )
    print(format_summaries(summaries))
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
                {name: asdict(s) for name, s in summaries.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
