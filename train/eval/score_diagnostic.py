"""Score の診断用評価セットのモジュール。

JGLUE JSTS の dev (validation) から、文ペアの意味的類似度を 6 段階で問う Score の質問を作り、
`eval.metrics.compute_score_metrics` で QWK、MAE、Spearman、RPS、ECE を求める。

JSTS の正解は、アノテータ平均 (0.0〜5.0 の実数) を四捨五入した 0〜5 の段階である。
学習用コンバータ (`data.converters.jglue_jsts`) と同じ State の書式、同じ段階の説明を使う。
質問文は、学習時に指示文をサンプリングする `similarity` のプールとは異なり、評価の再現性のため 1 種類に固定する。
JGLUE の test は正解が非公開のため、評価には dev だけを使う。

JSICK は、元データ SICK の NC 条項が及ぶ可能性が高いため、学習と同様に評価にも使わない。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.score_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/score_jsts
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from data.converters.jglue_jsts import JSTS_CRITERIA, JSTS_SCALE_MAX, JSTS_SCALE_MIN
from eval.bench_adversarial import QueryFn, http_query_fn
from eval.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    collect_outputs,
    write_jsonl,
)
from eval.metrics import ScoreMetrics, compute_score_metrics

JSTS_DOMAIN = "jsts"
"""層別用のドメイン名。記録の `meta["domain"]` に入れる。"""

JSTS_INSTRUCTIONS = "2 つの文の意味的な類似度を評価してください。"
"""JSTS の質問文。"""


def build_jsts_question() -> dict[str, Any]:
    """JSTS の Score の質問定義を作る。

    段階の説明は、学習用コンバータの `JSTS_CRITERIA` を段階の昇順に並べたものである。

    Returns:
        dict[str, Any]: API の質問定義。
    """
    return {
        "type": "score",
        "instructions": JSTS_INSTRUCTIONS,
        "criteria": [JSTS_CRITERIA[str(level)] for level in range(len(JSTS_CRITERIA))],
    }


def discretize_label(raw_label: float) -> int:
    """アノテータ平均の実数値を、0〜5 の段階の添字に四捨五入する。

    学習用コンバータと同じく、範囲外の値は端の段階に丸める。

    Args:
        raw_label (float): 0.0〜5.0 の類似度。

    Returns:
        int: 段階の添字。
    """
    return max(JSTS_SCALE_MIN, min(JSTS_SCALE_MAX, round(raw_label)))


def build_jsts_items(rows: Sequence[Mapping[str, Any]]) -> list[EvalItem]:
    """JSTS の行から、評価項目を作る。

    Args:
        rows (Sequence[Mapping[str, Any]]): `sentence1`、`sentence2`、`label` を持つ行。
            `sentence_pair_id` があれば識別子に使い、無ければ行の添字を使う。

    Returns:
        list[EvalItem]: 行と同じ順序の評価項目。

    Raises:
        ValueError: 識別子が重複する場合。
    """
    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(rows):
        raw_pair_id = row.get("sentence_pair_id")
        pair_id = str(index if raw_pair_id is None else raw_pair_id)
        item_id = f"jsts-dev-{pair_id}"
        if item_id in seen_ids:
            raise ValueError(f"識別子が重複しています: {item_id}。")
        seen_ids.add(item_id)
        raw_label = float(row["label"])
        items.append(
            EvalItem(
                item_id=item_id,
                state=f"文1: {row['sentence1']}\n文2: {row['sentence2']}",
                question=build_jsts_question(),
                label=discretize_label(raw_label),
                meta={
                    "domain": JSTS_DOMAIN,
                    "sentence_pair_id": pair_id,
                    "original_score": raw_label,
                },
            )
        )
    return items


def load_jsts_dev_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """JSTS の dev の行を読み込む。

    Args:
        path (Path | None): 行を 1 行 1 JSON で持つ JSONL。省略すると Hugging Face から
            `validation` を取得する。

    Returns:
        list[dict[str, Any]]: `sentence1`、`sentence2`、`label` などを持つ行。
    """
    if path is not None:
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    from datasets import Dataset, load_dataset

    dataset = load_dataset(
        "shunk031/JGLUE",
        data_dir="JSTS",
        revision="refs/convert/parquet",
        split="validation",
    )
    assert isinstance(dataset, Dataset)
    return [dict(row) for row in dataset]


def summarize_jsts(records: Sequence[dict[str, Any]]) -> ScoreMetrics:
    """JSTS の記録から Score の指標を求める。

    Args:
        records (Sequence[dict[str, Any]]): 収集済みの記録。

    Returns:
        ScoreMetrics: 6 段階の Score の指標。
    """
    return compute_score_metrics(records)


def run_jsts_diagnostic(
    query: QueryFn, rows: Sequence[Mapping[str, Any]]
) -> tuple[list[EvalItem], list[dict[str, Any]], ScoreMetrics]:
    """評価項目を作り、推論して、指標を求める。

    Args:
        query (QueryFn): 推論呼び出し関数。
        rows (Sequence[Mapping[str, Any]]): JSTS dev の行。

    Returns:
        tuple: 評価項目、記録、Score の指標。
    """
    items = build_jsts_items(rows)
    total = len(items)
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, items, batch_size=1):
        records.append(record)
        if len(records) % 500 == 0:
            print(f"{len(records)}/{total}", file=sys.stderr, flush=True)
    return items, records, summarize_jsts(records)


def format_jsts_summary(metrics: ScoreMetrics) -> str:
    """指標を表示用の文字列にする。"""

    def fmt(value: float | None) -> str:
        return "算出不能" if value is None else f"{value:.4f}"

    return "\n".join(
        [
            f"件数: {metrics.count} (除外 {metrics.skipped})",
            f"QWK: {fmt(metrics.qwk)}",
            f"Spearman: {fmt(metrics.spearman)}",
            f"MAE: {fmt(metrics.mae)}",
            f"正規化 RPS: {fmt(metrics.normalized_rps)}",
            f"段階別 ECE の平均: {fmt(metrics.mean_stage_ece)}",
        ]
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="JSTS dev の Score 診断用評価を実行する。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="JSTS dev の行の JSONL。省略時は Hugging Face から取得する。",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、指標を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    rows = load_jsts_dev_rows(args.samples)
    query = http_query_fn(args.base_url, args.timeout)
    items, records, metrics = run_jsts_diagnostic(query, rows)
    print(format_jsts_summary(metrics))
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
            json.dumps(asdict(metrics), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
