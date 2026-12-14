"""動的 INT8 のバッチ間のずれを測るモジュール。

動的 INT8 のモデルは、系列長を 4 で割った余りの行に本物のトークンが入るかどうかで、ロジットが変わる。
バッチの構成が変わると、足すパディングの量が変わるため、同じ質問でもロジットが変わりうる。
ランタイムは系列長を 4 の倍数にそろえる。そろえた後は、Apple M4 Pro の CPU では、単独推論とバッチ推論の差が 0 になる。
x86 では、そろえても差が残る (エクスポートの検査に使う小さなモデルでの測定で、配布モデルでは測っていない)。

`batch_size=1` の推論を基準にして、型が混ざったバッチ (バッチサイズ 2 から 8) の推論と比べ、
ずれが較正と判定を狂わせない範囲かを、暫定基準 (`BatchDriftCriteria`) で判定する。

比べる項目は次のとおり。

    - 判定の一致率: Choice は選択、Score は最大確率の段階、Noul は確率 0.5 以上かの真偽。
    - 確率の最大差: 確率の分布の全要素の、絶対差の最大値。
    - ロジットの最大差: 参考値。判定には使わない。
    - ゲーティングの `route` と OOD 判定 (`is_ood`) の、反転した件数。
    - 較正後 (温度適用後の確率) の Adaptive ECE の差。正解 (`label`) のある型だけで求める。

ECE の差は、型ごと (Score は段階数ごと) に、基準側とバッチ側の ECE の絶対差を取り、その最大値で判定する。
基準側とバッチ側で、失敗した質問や片方にしか無い質問がある場合は、不合格とする。

使い方は次のとおり。
    ```bash
    SOKUTO_ALLOW_CONTRACT_V1=1 sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.robustness.batch_drift --base-url http://127.0.0.1:18080 --output-dir runs/eval/batch_drift
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from common.verdict import format_verdict
from eval.harness.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    collect_outputs,
    write_jsonl,
)
from eval.harness.metrics import (
    NOUL_TRUE_THRESHOLD,
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
)
from eval.harness.query import QueryFn, http_query_fn
from eval.robustness.batch_drift_cases import build_drift_items

DEFAULT_BATCH_SIZES: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
"""基準 (`batch_size=1`) と比べるバッチサイズの既定値。"""


@dataclass(frozen=True)
class BatchDriftCriteria:
    """バッチ間のずれの合否の基準 (暫定)。

    Attributes:
        min_argmax_agreement (float): 判定の一致率の下限。
        max_probability_diff (float): 確率の最大差の上限。
        max_gating_flips (int): `route` または OOD 判定の反転件数の上限。
        max_ece_diff (float): 較正後の ECE の差の上限。
    """

    min_argmax_agreement: float = 1.0
    max_probability_diff: float = 0.01
    max_gating_flips: int = 0
    max_ece_diff: float = 0.005


@dataclass(frozen=True)
class BatchDriftReport:
    """1 つのバッチサイズについての、基準との比較結果。

    Attributes:
        batch_size (int): 比べたバッチサイズの上限。
        count (int): 両方で成功し、比較できた質問数。
        unmatched (int): どちらかで失敗した、または片方にしか無い質問数。
        mixed_groups (int): 型が混ざった組 (2 問以上) の数。0 の場合、混合バッチの検証になっていない。
        argmax_agreement (float | None): 判定の一致率。比較できた質問が無い場合は None。
        max_probability_diff (float): 確率の最大差。
        max_logit_diff (float | None): ロジットの最大差。両方にロジットがある質問が無い場合は None。
        route_flips (int): `route` が変わった件数。
        ood_flips (int): OOD 判定が変わった件数。
        ece_diffs (dict[str, float]): 型ごとの較正後の ECE の絶対差。
        passed (bool): 全基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    batch_size: int
    count: int
    unmatched: int
    mixed_groups: int
    argmax_agreement: float | None
    max_probability_diff: float
    max_logit_diff: float | None
    route_flips: int
    ood_flips: int
    ece_diffs: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    failures: tuple[str, ...] = ()


def _decision(record: dict[str, Any]) -> Any:
    """記録の判定を返す。Choice は選択、Score は最大確率の添字、Noul は真偽。"""
    if record["type"] == "choice":
        return record["selected"]
    if record["type"] == "score":
        return int(np.argmax(record["probabilities"]))
    return bool(record["probability"] >= NOUL_TRUE_THRESHOLD)


def _probability_vector(record: dict[str, Any]) -> np.ndarray:
    """記録の確率を 1 次元配列にして返す。Noul は真である確率の 1 要素。"""
    if record["type"] == "noul":
        return np.asarray([record["probability"]], dtype=np.float64)
    return np.asarray(record["probabilities"], dtype=np.float64)


def _flatten_logits(logits: Any) -> np.ndarray | None:
    """ロジットを 1 次元配列にする。無い場合は None。辞書は添字ではなくキー順で並べる。"""
    if logits is None:
        return None
    if isinstance(logits, dict):
        logits = [logits[key] for key in sorted(logits)]
    return np.asarray(logits, dtype=np.float64).ravel()


def _count_mixed_groups(records: Sequence[dict[str, Any]]) -> int:
    """型が 2 種類以上混ざった組の数を返す。"""
    types_by_group: dict[int, set[str]] = defaultdict(set)
    for record in records:
        if record.get("status") == "ok":
            types_by_group[record["group_index"]].add(record["type"])
    return sum(1 for types in types_by_group.values() if len(types) > 1)


def _ece_by_type(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """型ごと (Score は段階数ごと) の Adaptive ECE を返す。正解の無い型は含めない。"""
    result: dict[str, float] = {}
    labeled = [r for r in records if r.get("label") is not None]
    if any(r["type"] == "choice" for r in labeled):
        result["choice"] = compute_choice_metrics(labeled).adaptive_ece
    if any(r["type"] == "noul" for r in labeled):
        result["noul"] = compute_noul_metrics(labeled).adaptive_ece
    stages = sorted({len(r["probabilities"]) for r in labeled if r["type"] == "score"})
    for num_stages in stages:
        group = [
            r
            for r in labeled
            if r["type"] == "score" and len(r["probabilities"]) == num_stages
        ]
        result[f"score_m{num_stages}"] = compute_score_metrics(group).mean_stage_ece
    return result


def compare_runs(
    baseline: Sequence[dict[str, Any]],
    batched: Sequence[dict[str, Any]],
    batch_size: int,
    criteria: BatchDriftCriteria | None = None,
) -> BatchDriftReport:
    """基準の記録とバッチ推論の記録を `id` で突き合わせ、ずれを判定する。

    Args:
        baseline (Sequence[dict[str, Any]]): `batch_size=1` で収集した記録。
        batched (Sequence[dict[str, Any]]): バッチ推論で収集した記録。
        batch_size (int): `batched` の収集に使ったバッチサイズの上限。報告に記すだけで、計算には使わない。
        criteria (BatchDriftCriteria | None): 合否の基準。省略時は既定値。

    Returns:
        BatchDriftReport: 比較結果と合否。
    """
    criteria = criteria or BatchDriftCriteria()
    baseline_by_id = {r["id"]: r for r in baseline}
    batched_by_id = {r["id"]: r for r in batched}
    matched_ids = [
        item_id
        for item_id, record in baseline_by_id.items()
        if record.get("status") == "ok"
        and batched_by_id.get(item_id, {}).get("status") == "ok"
    ]
    unmatched = len(baseline_by_id.keys() | batched_by_id.keys()) - len(matched_ids)

    agreements = 0
    max_probability_diff = 0.0
    max_logit_diff: float | None = None
    route_flips = 0
    ood_flips = 0
    for item_id in matched_ids:
        base, other = baseline_by_id[item_id], batched_by_id[item_id]
        if base["type"] != other["type"] or len(_probability_vector(base)) != len(
            _probability_vector(other)
        ):
            unmatched += 1
            continue
        agreements += int(_decision(base) == _decision(other))
        max_probability_diff = max(
            max_probability_diff,
            float(np.abs(_probability_vector(base) - _probability_vector(other)).max()),
        )
        base_logits = _flatten_logits(base.get("logits"))
        other_logits = _flatten_logits(other.get("logits"))
        if (
            base_logits is not None
            and other_logits is not None
            and base_logits.shape == other_logits.shape
        ):
            diff = float(np.abs(base_logits - other_logits).max())
            max_logit_diff = (
                diff if max_logit_diff is None else max(max_logit_diff, diff)
            )
        route_flips += int(base.get("route") != other.get("route"))
        ood_flips += int(base.get("is_ood") != other.get("is_ood"))

    count = len(matched_ids)
    argmax_agreement = agreements / count if count else None
    ece_diffs: dict[str, float] = {}
    if count:
        base_ece = _ece_by_type([baseline_by_id[i] for i in matched_ids])
        other_ece = _ece_by_type([batched_by_id[i] for i in matched_ids])
        ece_diffs = {
            key: abs(base_ece[key] - other_ece[key])
            for key in base_ece.keys() & other_ece.keys()
        }

    failures: list[str] = []
    if unmatched:
        failures.append(f"比較できない質問が {unmatched} 件ある。")
    if argmax_agreement is None or argmax_agreement < criteria.min_argmax_agreement:
        failures.append(
            f"判定の一致率が {argmax_agreement} で、下限 {criteria.min_argmax_agreement} を下回る。"
        )
    if max_probability_diff > criteria.max_probability_diff:
        failures.append(
            f"確率の最大差が {max_probability_diff:.6f} で、上限 {criteria.max_probability_diff} を超える。"
        )
    if route_flips + ood_flips > criteria.max_gating_flips:
        failures.append(
            f"ゲーティングの反転が route {route_flips} 件、OOD {ood_flips} 件で、上限 {criteria.max_gating_flips} 件を超える。"
        )
    worst_ece = max(ece_diffs.values(), default=0.0)
    if worst_ece > criteria.max_ece_diff:
        failures.append(
            f"ECE の差が最大 {worst_ece:.6f} で、上限 {criteria.max_ece_diff} を超える。"
        )

    return BatchDriftReport(
        batch_size=batch_size,
        count=count,
        unmatched=unmatched,
        mixed_groups=_count_mixed_groups(batched),
        argmax_agreement=argmax_agreement,
        max_probability_diff=max_probability_diff,
        max_logit_diff=max_logit_diff,
        route_flips=route_flips,
        ood_flips=ood_flips,
        ece_diffs=ece_diffs,
        passed=not failures,
        failures=tuple(failures),
    )


def run_drift_test(
    query: QueryFn,
    items: Sequence[EvalItem],
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    criteria: BatchDriftCriteria | None = None,
) -> tuple[
    list[dict[str, Any]], dict[int, list[dict[str, Any]]], list[BatchDriftReport]
]:
    """基準とバッチ推論を収集し、バッチサイズごとに比較する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): 評価項目。同じ State の質問は連続して並べる。
        batch_sizes (Sequence[int]): 比べるバッチサイズ。2 以上。
        criteria (BatchDriftCriteria | None): 合否の基準。

    Returns:
        tuple: 基準の記録、バッチサイズごとの記録、バッチサイズごとの比較結果。

    Raises:
        ValueError: `batch_sizes` に 2 未満の値がある場合。
    """
    if any(size < 2 for size in batch_sizes):
        raise ValueError(
            f"batch_sizes は 2 以上にする必要があります: {list(batch_sizes)}。"
        )
    baseline = list(collect_outputs(query, items, batch_size=1))
    runs = {
        size: list(collect_outputs(query, items, batch_size=size))
        for size in batch_sizes
    }
    reports = [
        compare_runs(baseline, runs[size], size, criteria) for size in batch_sizes
    ]
    return baseline, runs, reports


def format_reports(reports: Sequence[BatchDriftReport]) -> str:
    """比較結果を、バッチサイズごとの 1 行と不合格の理由に整形する。"""
    lines = [
        "バッチ 比較数 混合組 一致率 確率差 ロジット差 route反転 OOD反転 ECE差(最大) 判定"
    ]
    for report in reports:
        agreement = (
            "-" if report.argmax_agreement is None else f"{report.argmax_agreement:.4f}"
        )
        logit = "-" if report.max_logit_diff is None else f"{report.max_logit_diff:.4f}"
        ece = max(report.ece_diffs.values(), default=0.0)
        lines.append(
            f"{report.batch_size:>5} {report.count:>6} {report.mixed_groups:>6} "
            f"{agreement:>6} {report.max_probability_diff:.6f} {logit:>9} "
            f"{report.route_flips:>8} {report.ood_flips:>7} {ece:.6f} "
            f"{format_verdict(report.passed)}"
        )
        lines.extend(f"      - {failure}" for failure in report.failures)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="動的 INT8 のバッチ間のずれを、batch_size=1 を基準に測る。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_BATCH_SIZES),
        help="基準と比べるバッチサイズ。2 以上。",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="収集した記録 (JSONL) と比較結果 (JSON) の保存先。省略時は保存しない。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """質問セットを収集して比較し、結果を表示する。不合格があれば終了コード 1 で終わる。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        exit_usage_error(f"保存先が既に存在します: {args.output_dir}。")
    query = http_query_fn(args.base_url, args.timeout)
    baseline, runs, reports = run_drift_test(
        query, build_drift_items(), args.batch_sizes
    )
    print(format_reports(reports))
    if args.output_dir is not None:
        write_jsonl(args.output_dir / "batch_size_1.jsonl", baseline)
        for size, records in runs.items():
            write_jsonl(args.output_dir / f"batch_size_{size}.jsonl", records)
        (args.output_dir / "report.json").write_text(
            json.dumps([asdict(r) for r in reports], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if not all(report.passed for report in reports):
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
