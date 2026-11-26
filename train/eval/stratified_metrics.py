"""指標を候補数の区間とドメインで層別して計算するモジュール。

`eval.metrics` の関数を、記録の部分集合ごとに呼び出して、層ごとの指標を返す。
層は次の 2 つの軸で決まる。

    - サイズの区間: Choice は候補数 K の区間 (`CHOICE_K_BANDS`)、Score は段階数 M ごと。
      Noul には無い。
    - ドメイン: 記録の `meta["domain"]`。無い記録は `UNSPECIFIED_DOMAIN` として扱う。

各型について、次の層を返す。

    - 全体 (サイズ・ドメインとも指定なし): Choice と Noul のみ。
    - サイズの区間ごと: Choice と Score。
    - ドメインごと: Choice と Noul のみ。
    - サイズの区間とドメインの組: Choice と Score。

Score の段階数 M が異なる記録は、指標の意味が揃わないため 1 つの層にまとめない。
このため Score には、全体とドメインだけの層は存在しない。
層ごとの件数は小さくなりやすく、ECE は件数が少ないほど大きく振れる。
このため各層には、主要な指標のブートストラップ信頼区間 (`Stratum.intervals`) を付ける。
件数が `min_count` に満たない層は、`Stratum.is_reference` を真にして参考値と明示する。
参考値の指標は計算するが、基準の合否や層間の比較には使わない。

サイズの区間を持つ層には、`status` が `ok` で型が一致する記録だけを入れる。
推論に失敗した記録は候補数を持たないため、区間に分けられない。
全体の層とドメインごとの層には失敗した記録も入れ、それぞれの `skipped` に数える。
`label` が `None` の記録も `skipped` に数え、集計できる (`status` が `ok` で正解がある) 記録が 1 件も無い層は作らない。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from eval.metrics import (
    DEFAULT_NUM_BINS,
    DEFAULT_TARGET_ACCURACIES,
    ChoiceMetrics,
    NoulMetrics,
    ScoreMetrics,
    SelectiveMetrics,
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
    compute_selective_metrics,
)
from eval.significance import (
    DEFAULT_CONFIDENCE,
    DEFAULT_NUM_RESAMPLES,
    DEFAULT_SEED,
    ConfidenceInterval,
    IndexArray,
    bootstrap_intervals,
)

UNSPECIFIED_DOMAIN = "(未指定)"
"""`meta["domain"]` を持たない記録に割り当てるドメイン名。"""

TypeMetrics = ChoiceMetrics | ScoreMetrics | NoulMetrics
"""型ごとの指標のいずれか。"""

DEFAULT_MIN_COUNT = 30
"""層を参考値にしない最小の件数の既定値。これ未満の層は `Stratum.is_reference` が真になる。"""

INTERVAL_METRICS: dict[str, tuple[str, ...]] = {
    "choice": ("accuracy", "adaptive_ece", "brier", "nll"),
    "score": ("qwk", "mae", "spearman", "normalized_rps", "mean_stage_ece"),
    "noul": ("accuracy", "auc", "adaptive_ece"),
}
"""型ごとの、信頼区間を求める指標の名前。型ごとの指標クラスの属性名に対応する。"""


@dataclass(frozen=True)
class CandidateBand:
    """Choice の候補数 K の区間。両端を含む。

    Attributes:
        lower (int): 区間の下限。
        upper (int): 区間の上限。
    """

    lower: int
    upper: int

    @property
    def label(self) -> str:
        """区間の表示名。`2-5` の形式。"""
        return f"{self.lower}-{self.upper}"

    def contains(self, num_candidates: int) -> bool:
        """候補数が区間に含まれるかを返す。"""
        return self.lower <= num_candidates <= self.upper


CHOICE_K_BANDS: tuple[CandidateBand, ...] = (
    CandidateBand(2, 5),
    CandidateBand(6, 16),
    CandidateBand(17, 32),
    CandidateBand(33, 60),
)
"""Choice の候補数 K の区間。昇順で、互いに重ならない。"""


@dataclass(frozen=True)
class StratumKey:
    """層を識別するキー。

    Attributes:
        record_type (str): `"choice"`、`"score"`、`"noul"` のいずれか。
        size_group (str | None): Choice は K の区間の表示名 (`2-5`)、Score は `M=5` の形式。
            区間で分けない層と Noul は None。
        domain (str | None): ドメイン名。ドメインで分けない層は None。
    """

    record_type: str
    size_group: str | None
    domain: str | None


@dataclass(frozen=True)
class Stratum:
    """1 つの層の指標。

    Attributes:
        key (StratumKey): 層のキー。
        metrics (TypeMetrics): 型ごとの指標。`key.record_type` に対応する型になる。
        selective (SelectiveMetrics): 層内の選択的分類の指標。
        is_reference (bool): 件数が `min_count` に満たず、参考値として扱う層なら真。
        intervals (dict[str, ConfidenceInterval | None]): 指標名から信頼区間への対応。
            指標名は `INTERVAL_METRICS` を参照する。指標が定義できない場合は None。
            再標本化の回数が 0 の場合は空。
    """

    key: StratumKey
    metrics: TypeMetrics
    selective: SelectiveMetrics
    is_reference: bool = False
    intervals: dict[str, ConfidenceInterval | None] = field(default_factory=dict)


def candidate_band(num_candidates: int) -> CandidateBand:
    """Choice の候補数が属する区間を返す。

    Args:
        num_candidates (int): 候補数 K。

    Returns:
        CandidateBand: K を含む区間。

    Raises:
        ValueError: K が `CHOICE_K_BANDS` のどの区間にも含まれない場合。
    """
    for band in CHOICE_K_BANDS:
        if band.contains(num_candidates):
            return band
    raise ValueError(
        f"候補数 {num_candidates} が区間 "
        f"({', '.join(band.label for band in CHOICE_K_BANDS)}) のどれにも含まれません。"
    )


def record_domain(record: dict[str, Any]) -> str:
    """記録のドメイン名を返す。`meta["domain"]` が無い場合は `UNSPECIFIED_DOMAIN`。

    Raises:
        TypeError: `meta` がオブジェクトではない、または `domain` が文字列ではない場合。
    """
    meta = record.get("meta")
    if meta is None:
        return UNSPECIFIED_DOMAIN
    if not isinstance(meta, dict):
        raise TypeError(
            f"{record.get('id', '(id なし)')}: meta がオブジェクトではありません。"
        )
    domain = meta.get("domain")
    if domain is None:
        return UNSPECIFIED_DOMAIN
    if not isinstance(domain, str):
        raise TypeError(
            f"{record.get('id', '(id なし)')}: domain は文字列にする必要があります: {domain!r}。"
        )
    return domain


def _choice_group(record: dict[str, Any]) -> str:
    """Choice の記録が属する K の区間の表示名を返す。"""
    try:
        return candidate_band(len(record["candidates"])).label
    except ValueError as err:
        raise ValueError(f"{record.get('id', '(id なし)')}: {err}") from err


def _score_group(record: dict[str, Any]) -> str:
    """Score の記録が属する段階数の表示名を返す。"""
    return f"M={len(record['candidates'])}"


@dataclass(frozen=True)
class _TypeSpec:
    """型ごとの層別の設定。"""

    record_type: str
    compute: Callable[[list[dict[str, Any]], int], TypeMetrics]
    group_of: Callable[[dict[str, Any]], str] | None
    """記録をサイズの区間に分ける関数。Noul は None。"""
    pooled: bool
    """サイズの区間をまたいだ層 (全体、ドメインのみ) を作るか。"""


_TYPE_SPECS: tuple[_TypeSpec, ...] = (
    _TypeSpec("choice", compute_choice_metrics, _choice_group, pooled=True),
    _TypeSpec("score", compute_score_metrics, _score_group, pooled=False),
    _TypeSpec("noul", compute_noul_metrics, None, pooled=True),
)


def _group_sort_key(label: str) -> tuple[int, str]:
    """区間の表示名を、下限または段階数の昇順に並べるキーを返す。"""
    digits = "".join(ch if ch.isdigit() else " " for ch in label).split()
    return (int(digits[0]) if digits else 0, label)


def _has_valid_record(records: Sequence[dict[str, Any]]) -> bool:
    """集計に使える記録 (`status` が `ok` かつ正解あり) が 1 件以上あるかを返す。"""
    return any(
        record.get("status", "ok") == "ok" and record.get("label") is not None
        for record in records
    )


def _is_valid_record(record: dict[str, Any], record_type: str) -> bool:
    """記録が指定した型で、`status` が `ok` かつ正解を持つかを返す。"""
    return (
        record.get("type") == record_type
        and record.get("status", "ok") == "ok"
        and record.get("label") is not None
    )


def _stratum_intervals(
    members: Sequence[dict[str, Any]],
    spec: _TypeSpec,
    num_bins: int,
    num_resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, ConfidenceInterval | None]:
    """層の記録を再標本化して、主要な指標の信頼区間を求める。"""
    valid = [r for r in members if _is_valid_record(r, spec.record_type)]
    names = INTERVAL_METRICS[spec.record_type]

    def statistics(indices: IndexArray) -> dict[str, float | None]:
        metrics = spec.compute([valid[i] for i in indices], num_bins)
        return {name: getattr(metrics, name) for name in names}

    return bootstrap_intervals(len(valid), statistics, num_resamples, confidence, seed)


def compute_stratified_metrics(
    records: Iterable[dict[str, Any]],
    num_bins: int = DEFAULT_NUM_BINS,
    target_accuracies: Sequence[float] = DEFAULT_TARGET_ACCURACIES,
    min_count: int = DEFAULT_MIN_COUNT,
    num_resamples: int = DEFAULT_NUM_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> list[Stratum]:
    """記録を K の区間とドメインで層別して、層ごとの指標を計算する。

    返す順序は、型 (Choice、Score、Noul)、全体、サイズの区間ごと、ドメインごと、
    区間とドメインの組の順である。区間は下限の昇順、ドメインは名前順に並ぶ。

    Args:
        records (Iterable[dict[str, Any]]): 収集済みの記録。
        num_bins (int): Adaptive ECE のビン数。
        target_accuracies (Sequence[float]): 選択的分類で自動実行率を求める選択精度。
        min_count (int): 参考値にしない最小の件数。集計に使った件数がこれ未満の層は参考値になる。
        num_resamples (int): 信頼区間のブートストラップの再標本化の回数。0 なら区間を求めない。
        confidence (float): 信頼区間の信頼水準。
        seed (int): ブートストラップの乱数のシード。層ごとに同じ値で始めるため、層の並びに依存しない。

    Returns:
        list[Stratum]: 層ごとの指標。対象の記録が 1 件も無い場合は空のリスト。

    Raises:
        ValueError: Choice の候補数が区間の範囲外、各指標の入力が不正、
            または `min_count` が負、`num_resamples` が負の場合。
        TypeError: `meta` または `domain` の形式が不正な場合。
    """
    if min_count < 0 or num_resamples < 0:
        raise ValueError(
            f"min_count と num_resamples は 0 以上にする必要があります: {min_count}、{num_resamples}。"
        )
    materialized = list(records)
    strata: list[Stratum] = []

    def add(key: StratumKey, members: list[dict[str, Any]], spec: _TypeSpec) -> None:
        if not _has_valid_record(members):
            return
        metrics = spec.compute(members, num_bins)
        strata.append(
            Stratum(
                key=key,
                metrics=metrics,
                selective=compute_selective_metrics(members, target_accuracies),
                is_reference=metrics.count < min_count,
                intervals=(
                    _stratum_intervals(
                        members, spec, num_bins, num_resamples, confidence, seed
                    )
                    if num_resamples > 0
                    else {}
                ),
            )
        )

    for spec in _TYPE_SPECS:
        of_type = [r for r in materialized if r.get("type") == spec.record_type]
        members = [r for r in of_type if r.get("status", "ok") == "ok"]
        domains = sorted({record_domain(record) for record in of_type})
        if spec.group_of is None:
            groups: dict[str, list[dict[str, Any]]] = {}
        else:
            groups = {}
            for record in members:
                groups.setdefault(spec.group_of(record), []).append(record)
        group_labels = sorted(groups, key=_group_sort_key)

        if spec.pooled:
            add(StratumKey(spec.record_type, None, None), of_type, spec)
        for label in group_labels:
            add(StratumKey(spec.record_type, label, None), groups[label], spec)
        if spec.pooled:
            for domain in domains:
                in_domain = [r for r in of_type if record_domain(r) == domain]
                add(StratumKey(spec.record_type, None, domain), in_domain, spec)
        for label in group_labels:
            for domain in domains:
                cell = [r for r in groups[label] if record_domain(r) == domain]
                add(StratumKey(spec.record_type, label, domain), cell, spec)
    return strata
