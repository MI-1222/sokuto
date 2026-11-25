"""診断用評価の一式の記録から、派生指標と、モデル間のずれを求めるモジュール。

各評価モジュール (`choice_diagnostic.py` など) が保存した `records.jsonl` を入力にする。
推論は行わず、外部 I/O も持たない。ファイルの読み書きは `diagnostic_suite.py` が担う。

- 派生指標: Choice の条件別の主指標と選択的分類、候補数 K ごとの主指標、Noul の較正、
  最大確率の 4 分位ごとの正解率、業務 Score の元の並びの指標。
- モデル間のずれ: 同じ評価を 2 つのモデル (INT8 と fp32 など) で実行した記録を `id` で突き合わせ、
  判定の一致率、確率の絶対差、正解率を比べる。

記録の判定と正誤は次のとおり決める。

- Choice: 最大確率の候補。正解は候補の識別子 (`label`) と一致するか。
- Score: 最大確率の段階の添字。正解は段階の添字 (`label`) と一致するか。
- Noul: `probability >= 0.5` を真とする。分布は `[1 - p, p]` と見なす。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from eval.metrics import (
    compute_choice_metrics,
    compute_noul_metrics,
    compute_selective_metrics,
)
from eval.score_business import format_business_summary, summarize_business

REVERSED_ID_SUFFIX = "-reversed"
"""業務 Score の段階の順序を反転した記録の識別子の接尾辞 (`score_business.py` の `--reversal`)。"""

NOUL_TRUE_THRESHOLD = 0.5
"""Noul を真と判定する確率の下限。ちょうど 0.5 は真とする (`metrics.py` と同じ)。"""


@dataclass(frozen=True)
class QuartileBin:
    """最大確率の 4 分位の 1 区間。

    Attributes:
        lower (float): 区間の下端。最初の区間は最大確率の最小値、ほかは分位点である。
        upper (float): 区間の上端。最後の区間は最大確率の最大値、ほかは分位点である。
        accuracy (float | None): 区間内の正解率。区間に記録が無い場合は None。
        count (int): 区間内の記録の件数。
    """

    lower: float
    upper: float
    accuracy: float | None
    count: int


@dataclass(frozen=True)
class DriftRow:
    """1 つの評価について、2 つのモデルの記録を突き合わせた結果。

    Attributes:
        name (str): 評価の名前 (出力ディレクトリ名)。
        count (int): 両方で推論に成功し、`id` で対応が取れた記録の件数。
        excluded_a (int): 1 つ目のモデルの記録のうち、突き合わせから除いた件数
            (もう片方に無い記録と、どちらかで推論に失敗した記録)。
        excluded_b (int): 2 つ目のモデルの記録のうち、突き合わせから除いた件数。
        same_items (bool): 2 つの実行の入力 (`items.jsonl`) がバイト単位で一致するか。
        decision_agreement (float): 判定が一致した記録の割合。
        mean_abs_diff (float): 記録ごとの確率の絶対差の平均 (候補で平均) を、記録で平均した値。
        max_abs_diff (float): 全記録・全候補での確率の絶対差の最大値。
        accuracy_a (float | None): 1 つ目のモデルの正解率。正解のある記録が無い場合は None。
        accuracy_b (float | None): 2 つ目のモデルの正解率。正解のある記録が無い場合は None。
    """

    name: str
    count: int
    excluded_a: int
    excluded_b: int
    same_items: bool
    decision_agreement: float
    mean_abs_diff: float
    max_abs_diff: float
    accuracy_a: float | None
    accuracy_b: float | None


def group_by_condition(
    records: Sequence[dict[str, Any]],
) -> dict[tuple[int | None, str | None], list[dict[str, Any]]]:
    """Choice の記録を、候補数と条件の組で分ける。

    候補数は `meta["num_candidates"]`、条件は `meta["condition"]` から読む。
    `meta` やキーが無い記録は、該当する要素を None とする。記録の順序は保つ。

    Args:
        records (Sequence[dict[str, Any]]): `choice_diagnostic.py` の記録。

    Returns:
        dict[tuple[int | None, str | None], list[dict[str, Any]]]: `(候補数, 条件)` から記録の並びへの対応。
    """
    groups: dict[tuple[int | None, str | None], list[dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        key = (meta.get("num_candidates"), meta.get("condition"))
        groups.setdefault(key, []).append(record)
    return groups


def confidence_quartiles(records: Sequence[dict[str, Any]]) -> tuple[QuartileBin, ...]:
    """Choice の記録を最大確率の 4 分位で分け、区間ごとの正解率を求める。

    Choice の記録 (`type` が `"choice"`) のうち、推論に成功し (`status` が `"ok"`)、
    正解 (`label`) がある記録だけを使う。
    最大確率の 25%、50%、75% の分位点 (`numpy.quantile` の既定の線形補間) を境界とし、
    `numpy.searchsorted` (左側) で区間に割り当てる。境界と等しい値は下の区間に入る。
    件数は 4 等分にならない場合がある。

    Args:
        records (Sequence[dict[str, Any]]): Choice の記録。

    Returns:
        tuple[QuartileBin, ...]: 最大確率の小さい順の 4 区間。

    Raises:
        ValueError: 使える記録が 1 件も無い場合。
    """
    usable = [
        record
        for record in records
        if record.get("type") == "choice"
        and record.get("status", "ok") == "ok"
        and record.get("label") is not None
    ]
    if not usable:
        raise ValueError("4 分位を求められる Choice の記録がありません。")
    confidences = np.array(
        [max(record["probabilities"]) for record in usable], dtype=np.float64
    )
    correct = np.array([_is_correct(record) for record in usable], dtype=np.bool_)
    inner_edges = np.quantile(confidences, [0.25, 0.5, 0.75])
    edges = [
        float(confidences.min()),
        *map(float, inner_edges),
        float(confidences.max()),
    ]
    indices = np.searchsorted(inner_edges, confidences)
    bins: list[QuartileBin] = []
    for index in range(4):
        in_bin = indices == index
        count = int(in_bin.sum())
        bins.append(
            QuartileBin(
                lower=edges[index],
                upper=edges[index + 1],
                accuracy=float(correct[in_bin].mean()) if count else None,
                count=count,
            )
        )
    return tuple(bins)


def business_base_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """業務 Score の記録から、段階の順序を反転していない元の並びの記録だけを取り出す。

    `score_business.py --reversal` の記録は、元の並びと、識別子が `-reversed` で終わる反転の並びを含む。
    元の並びの記録は、業務 Score の通常の指標 (`summarize_business`) の入力になる。

    Args:
        records (Sequence[dict[str, Any]]): `score_business.py` の記録。

    Returns:
        list[dict[str, Any]]: 識別子が `-reversed` で終わらない記録。順序は保つ。
    """
    return [
        record
        for record in records
        if not str(record.get("id", "")).endswith(REVERSED_ID_SUFFIX)
    ]


def compare_records(
    name: str,
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    *,
    same_items: bool,
) -> DriftRow:
    """同じ評価を 2 つのモデルで実行した記録を `id` で突き合わせる。

    両方で `status` が `"ok"` の記録だけを対象にする。対象の順序は `records_a` の順である。
    確率の差は、Choice と Score は `probabilities`、Noul は `[1 - p, p]` の要素ごとの絶対差である。
    正解率は、両方に正解 (`label`) がある記録だけで求める。

    Args:
        name (str): 評価の名前。
        records_a (Sequence[dict[str, Any]]): 1 つ目のモデルの記録。
        records_b (Sequence[dict[str, Any]]): 2 つ目のモデルの記録。
        same_items (bool): 入力が一致するか。呼び出し側が `items.jsonl` を比べて渡す。

    Returns:
        DriftRow: 突き合わせの結果。

    Raises:
        ValueError: 識別子が欠けているか重複している場合、対応の取れた記録が無い場合、
            または対応する記録の候補の並びか確率の数が異なる場合。
    """
    _check_unique_ids(name, "A", records_a)
    _check_unique_ids(name, "B", records_b)
    index_b = {record.get("id"): record for record in records_b}
    pairs = [
        (record, index_b[record.get("id")])
        for record in records_a
        if record.get("id") in index_b
        and record.get("status", "ok") == "ok"
        and index_b[record.get("id")].get("status", "ok") == "ok"
    ]
    if not pairs:
        raise ValueError(f"{name}: 対応の取れた記録がありません。")
    agreements: list[bool] = []
    mean_diffs: list[float] = []
    max_diff = 0.0
    correct_a: list[bool] = []
    correct_b: list[bool] = []
    for record_a, record_b in pairs:
        if record_a.get("candidates") != record_b.get("candidates"):
            raise ValueError(
                f"{name}: {record_a.get('id')} の候補の並びが異なります。"
                "確率を要素の位置で比べられません。"
            )
        dist_a, dist_b = _distribution(record_a), _distribution(record_b)
        if dist_a.shape != dist_b.shape:
            raise ValueError(
                f"{name}: {record_a.get('id')} の確率の数が異なります: "
                f"{dist_a.size} と {dist_b.size}。"
            )
        delta = np.abs(dist_a - dist_b)
        mean_diffs.append(float(delta.mean()))
        max_diff = max(max_diff, float(delta.max()))
        agreements.append(_decision(record_a) == _decision(record_b))
        if record_a.get("label") is not None and record_b.get("label") is not None:
            correct_a.append(_is_correct(record_a))
            correct_b.append(_is_correct(record_b))
    return DriftRow(
        name=name,
        count=len(pairs),
        excluded_a=len(records_a) - len(pairs),
        excluded_b=len(records_b) - len(pairs),
        same_items=same_items,
        decision_agreement=float(np.mean(agreements)),
        mean_abs_diff=float(np.mean(mean_diffs)),
        max_abs_diff=max_diff,
        accuracy_a=float(np.mean(correct_a)) if correct_a else None,
        accuracy_b=float(np.mean(correct_b)) if correct_b else None,
    )


def format_choice_condition_line(name: str, records: Sequence[dict[str, Any]]) -> str:
    """Choice の 1 条件の主指標、選択的分類、`route` の内訳を 1 行にする。

    正解率、Adaptive ECE、Brier、NLL、符号付き誤差、AURC、選択精度 95% と 98% での自動実行率、
    `route` ごとの件数を並べる。

    Args:
        name (str): 行の先頭に置く名前 (条件名)。
        records (Sequence[dict[str, Any]]): 1 条件の Choice の記録。

    Returns:
        str: 1 行の文字列。

    Raises:
        ValueError: 使える記録が無い場合 (`compute_choice_metrics` による)。
    """
    metrics = compute_choice_metrics(records)
    selective = compute_selective_metrics(records)
    points = " ".join(
        f"{point.target_accuracy:.2f}:{point.coverage * 100:.1f}%"
        for point in selective.operating_points
    )
    routes = dict(Counter(record.get("route") for record in records))
    return (
        f"{name:<12} acc={metrics.accuracy:.3f} aECE={metrics.adaptive_ece:.3f} "
        f"Brier={metrics.brier:.3f} NLL={metrics.nll:.3f} "
        f"signed={metrics.signed_calibration_error:+.3f} AURC={selective.aurc:.3f} "
        f"自動実行率[{points}] route={routes}"
    )


def format_choice_k_line(
    num_candidates: int | None, condition: str | None, records: Sequence[dict[str, Any]]
) -> str:
    """Choice の候補数 K と条件の組の主指標を 1 行にする。

    Args:
        num_candidates (int | None): 候補数。
        condition (str | None): 条件名。
        records (Sequence[dict[str, Any]]): その組の Choice の記録。

    Returns:
        str: 1 行の文字列。

    Raises:
        ValueError: 使える記録が無い場合 (`compute_choice_metrics` による)。
    """
    metrics = compute_choice_metrics(records)
    count_text = "-" if num_candidates is None else str(num_candidates)
    condition_text = "-" if condition is None else condition
    return (
        f"K={count_text:>2} {condition_text:<5} acc={metrics.accuracy:.3f} "
        f"aECE={metrics.adaptive_ece:.3f} "
        f"signed={metrics.signed_calibration_error:+.3f} NLL={metrics.nll:.3f}"
    )


def format_noul_line(name: str, records: Sequence[dict[str, Any]]) -> str:
    """Noul の評価 1 つの件数、正解率、AUC、Adaptive ECE、バイアス、正解の真の割合を 1 行にする。

    Args:
        name (str): 評価の名前。
        records (Sequence[dict[str, Any]]): Noul の記録。

    Returns:
        str: 1 行の文字列。AUC が求まらない場合は `-` と書く。

    Raises:
        ValueError: 使える記録が無い場合 (`compute_noul_metrics` による)。
    """
    metrics = compute_noul_metrics(records)
    auc_text = "-" if metrics.auc is None else f"{metrics.auc:.3f}"
    return (
        f"{name:<15} n={metrics.count} acc={metrics.accuracy:.3f} AUC={auc_text} "
        f"aECE={metrics.adaptive_ece:.3f} bias={metrics.bias:+.3f} "
        f"pos={metrics.positive_rate:.3f}"
    )


def format_quartile_line(name: str, bins: Sequence[QuartileBin]) -> str:
    """4 分位ごとの正解率を 1 行にする。

    区間は `[下端,上端] 正解率 (n=件数)` の形で、` / ` で区切る。記録の無い区間の正解率は `-` と書く。

    Args:
        name (str): 行の先頭に置く名前 (条件名)。
        bins (Sequence[QuartileBin]): `confidence_quartiles` の戻り値。

    Returns:
        str: 1 行の文字列。
    """
    parts = []
    for quartile in bins:
        accuracy = "-" if quartile.accuracy is None else f"{quartile.accuracy:.3f}"
        parts.append(
            f"[{quartile.lower:.2f},{quartile.upper:.2f}] {accuracy} (n={quartile.count})"
        )
    return f"{name} " + " / ".join(parts)


def format_drift_table(rows: Sequence[DriftRow | tuple[str, str]]) -> str:
    """モデル間のずれの表をタブ区切りの文字列にする。

    `DriftRow` は 1 行に、`(名前, 理由)` の組は記録が無い評価として `名前\\t(理由)` の 1 行にする。
    先頭に見出しの行を置く。正解率が None の場合は `-` と書く。
    `除外A/B` の列は、突き合わせから除いた記録の件数を `A の件数/B の件数` で書く。

    Args:
        rows (Sequence[DriftRow | tuple[str, str]]): 評価ごとの結果。

    Returns:
        str: 末尾に改行を含まない表。
    """
    lines = [
        "評価\t件数\t除外A/B\t入力一致\t判定一致\t確率差平均\t確率差最大\t正解率A\t正解率B"
    ]
    for row in rows:
        if isinstance(row, DriftRow):
            lines.append(
                "\t".join(
                    [
                        row.name,
                        str(row.count),
                        f"{row.excluded_a}/{row.excluded_b}",
                        "yes" if row.same_items else "NO",
                        f"{row.decision_agreement:.3f}",
                        f"{row.mean_abs_diff:.4f}",
                        f"{row.max_abs_diff:.3f}",
                        _format_optional(row.accuracy_a),
                        _format_optional(row.accuracy_b),
                    ]
                )
            )
        else:
            name, reason = row
            lines.append(f"{name}\t({reason})")
    return "\n".join(lines)


def format_business_base(records: Sequence[dict[str, Any]]) -> str:
    """業務 Score の元の並びの記録だけで、通常の指標の表を作る。

    `business_base_records` で反転の記録を除き、`score_business.summarize_business` と
    `format_business_summary` で集計する。

    Args:
        records (Sequence[dict[str, Any]]): `score_business.py` の記録 (反転の記録を含んでよい)。

    Returns:
        str: 業務 Score の指標の表。

    Raises:
        ValueError: 元の並びの記録が無い場合。
    """
    base = business_base_records(records)
    if not base:
        raise ValueError("業務 Score の元の並びの記録がありません。")
    return format_business_summary(summarize_business(base))


def _check_unique_ids(name: str, side: str, records: Sequence[dict[str, Any]]) -> None:
    """記録の識別子が、すべてあり、重複していないことを確かめる。

    Raises:
        ValueError: 識別子の無い記録か、識別子の重複がある場合。
    """
    seen: set[object] = set()
    for record in records:
        record_id = record.get("id")
        if record_id is None:
            raise ValueError(f"{name}: {side} に識別子の無い記録があります。")
        if record_id in seen:
            raise ValueError(f"{name}: {side} で識別子 {record_id} が重複しています。")
        seen.add(record_id)


def _decision(record: dict[str, Any]) -> bool | int:
    """記録の判定を返す。Noul は真偽、Choice と Score は最大確率の添字である。"""
    if record.get("type") == "noul":
        return float(record["probability"]) >= NOUL_TRUE_THRESHOLD
    return int(np.argmax(record["probabilities"]))


def _distribution(record: dict[str, Any]) -> np.ndarray:
    """記録の確率分布を返す。Noul は `[1 - p, p]` とする。"""
    if record.get("type") == "noul":
        probability = float(record["probability"])
        return np.array([1.0 - probability, probability], dtype=np.float64)
    return np.asarray(record["probabilities"], dtype=np.float64)


def _is_correct(record: dict[str, Any]) -> bool:
    """記録の判定が正解と一致するかを返す。正解があることを前提とする。"""
    decision = _decision(record)
    label = record["label"]
    if record.get("type") == "choice":
        return record["candidates"][decision] == label
    return decision == label


def _format_optional(value: float | None) -> str:
    """小数 3 桁で表示する。None は `-` とする。"""
    return "-" if value is None else f"{value:.3f}"
