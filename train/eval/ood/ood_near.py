"""Near-OOD の評価セット (Banking77-ja の未知意図と、正解の欠落) のモジュール。

Banking77-ja の発話から、正解が候補に無い Choice の質問 (OOD) と、正解が候補に有る質問 (ID) を作り、
自由エネルギーなどのスコアで、両者をどれだけ見分けられるかを測る。
同じ銀行業務の語彙の中で、意図だけが候補に無い状況を作るため、最も判別が難しい Near-OOD にあたる。

シナリオは次の 2 つである。

    - `split`: 76 意図を、既知 (既定 50) と未知 (同 26) に分ける。候補は常に既知の意図だけから選ぶ。
      既知の意図の発話は ID、未知の意図の発話は OOD (候補のどれも正解ではない) になる。
      分割はシードごとに変わる。
    - `drop_gold`: 同じ発話に対し、正解を含む質問 (ID) と、正解を別の意図に置き換えた質問 (OOD) を対で作る。
      2 つの質問は、不正解の候補 K-1 件を共有する。発話と周辺の候補を揃えるため、正解の有無だけが違う。

`drop_gold` の OOD は、置き換えた意図が発話にも当てはまる場合がある (例: 似た意図が複数ある)。
その場合、OOD の質問に「正解」が残るため、OOD の再現率は実際より低く出る。

Banking77-ja の受け皿の意図は、既定で発話と候補の両方から除く (`eval.choice.choice_items` を参照)。
`--include-catch-all` を指定すると 77 意図になり、`split` の未知は 27 意図になる。

指標は次のとおり。合否の基準は置かず、値の記録にとどめる。

    - AUROC: OOD を陽性としたときの、自由エネルギー (`gating.energy`) による判別力。
      参考として、確率の最大値の小ささ (`1 - max(probabilities)`) による AUROC も出す。
    - サーバーの OOD 判定 (`is_ood`) による再現率と、ID の誤検知率。
    - ID の誤検知率が目標 (既定 5%) 以下になる自由エネルギーの閾値での、OOD の再現率。
    - ID の質問の正解率。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.ood.ood_near --base-url http://127.0.0.1:18080 --output-dir runs/eval/ood_near
    uv run python -m eval.ood.ood_near --scenarios drop_gold --no-descriptions --base-url http://127.0.0.1:18080
    ```
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from eval.choice.choice_items import (
    DEFAULT_NUM_CANDIDATES,
    DEFAULT_SAMPLES_PATH,
    INSTRUCTIONS,
    add_include_catch_all_argument,
    load_samples,
)
from eval.harness.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
)
from eval.harness.diagnostic_common import (
    collect_with_progress,
    make_ood_item,
    save_outputs,
)
from eval.harness.metrics import roc_auc
from eval.harness.query import QueryFn, http_query_fn

SCENARIOS: tuple[str, ...] = ("split", "drop_gold")
"""評価のシナリオ。定義の詳細はモジュールの docstring を参照。"""

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
"""候補の選び方と、既知・未知の分割を変えるシードの既定値。"""

DEFAULT_NUM_KNOWN_INTENTS = 50
"""`split` で既知とする意図の数の既定値。受け皿を除く Banking77 の 76 意図のうち 50 を既知、26 を未知とする。"""

DEFAULT_TARGET_FPR = 0.05
"""ID の誤検知率の目標。この率以下になる閾値での OOD の再現率を測る。"""

DOMAIN = "banking77"
"""評価項目の `meta["domain"]` に入れる値。"""


@dataclass(frozen=True)
class NearOodSummary:
    """1 つのシナリオの集計結果。

    Attributes:
        scenario (str): シナリオ名。
        count_id (int): 集計に使った ID の質問数。推論に失敗した質問は含まない。
        count_ood (int): 集計に使った OOD の質問数。推論に失敗した質問は含まない。
        failed (int): 推論に失敗した (遮断を含む) 質問数。
        id_accuracy (float | None): ID の質問の正解率。ID が無ければ `None`。
        auroc_energy (float | None): 自由エネルギーによる AUROC。
            エネルギーを持たない記録だけの場合、または ID か OOD が無い場合は `None`。
        auroc_max_probability (float | None): `1 - max(probabilities)` による AUROC。
        ood_recall (float | None): サーバーが OOD と判定した OOD の質問の割合。
        id_false_positive_rate (float | None): サーバーが OOD と判定した ID の質問の割合。
        target_fpr (float): `recall_at_target_fpr` を求めた ID の誤検知率の目標。
        recall_at_target_fpr (float | None): 自由エネルギーの閾値での、OOD の再現率。
            閾値は、ID の誤検知率が `target_fpr` 以下になる最小のスコアである。
    """

    scenario: str
    count_id: int
    count_ood: int
    failed: int
    id_accuracy: float | None
    auroc_energy: float | None
    auroc_max_probability: float | None
    ood_recall: float | None
    id_false_positive_rate: float | None
    target_fpr: float
    recall_at_target_fpr: float | None


def split_intents(
    intents: Sequence[str], seed: int, num_known: int = DEFAULT_NUM_KNOWN_INTENTS
) -> tuple[list[str], list[str]]:
    """意図を、既知と未知に分ける。

    Args:
        intents (Sequence[str]): 意図名の一覧。
        seed (int): 分割のシード。同じシードと同じ意図の一覧なら、同じ分割になる。
        num_known (int): 既知にする意図の数。1 以上、意図の総数未満。

    Returns:
        tuple[list[str], list[str]]: 既知の意図と、未知の意図。互いに重複せず、合わせて全意図になる。

    Raises:
        ValueError: `num_known` が 1 以上、意図の総数未満でない場合。
    """
    if not 1 <= num_known < len(intents):
        raise ValueError(
            f"num_known は 1 以上、意図の総数 ({len(intents)}) 未満にする必要があります: {num_known}。"
        )
    shuffled = list(intents)
    random.Random(f"split-{seed}").shuffle(shuffled)
    return shuffled[:num_known], shuffled[num_known:]


def _make_item(
    *,
    scenario: str,
    seed: int,
    index: int,
    sample: Mapping[str, Any],
    candidates: Sequence[str],
    descriptions: Mapping[str, str],
    is_ood: bool,
    with_descriptions: bool,
) -> EvalItem:
    """Near-OOD の識別子と質問文で、1 つの評価項目を作る。"""
    return make_ood_item(
        scenario=scenario,
        seed=seed,
        item_id=f"{scenario}-{seed}-{index}-{'ood' if is_ood else 'id'}",
        sample=sample,
        candidate_domain=DOMAIN,
        candidates=candidates,
        descriptions=descriptions,
        instructions=INSTRUCTIONS,
        is_ood=is_ood,
        with_descriptions=with_descriptions,
    )


def build_near_ood_items(
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    scenario: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    num_known: int = DEFAULT_NUM_KNOWN_INTENTS,
    *,
    with_descriptions: bool = True,
) -> list[EvalItem]:
    """シナリオに従って、ID と OOD の評価項目を作る。

    項目の識別子は `<シナリオ>-<シード>-<発話の添字>-<id または ood>` とする。
    `label` は ID で正解の識別子、OOD で `None` とする。
    `meta` には `scenario`、`seed`、`sample_id`、`domain`、`num_candidates`、`is_ood`、
    `target` (発話の本来の意図)、`with_descriptions` を入れる。

    Args:
        samples (Sequence[Mapping[str, Any]]): 発話。`sample_id`、`state`、`target` を持つ。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        scenario (str): `SCENARIOS` のいずれか。
        seeds (Sequence[int]): 候補の選び方と、`split` の分割を変えるシード。
        num_candidates (int): 1 問あたりの候補数 K。2 以上。
        num_known (int): `split` で既知とする意図の数。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。

    Returns:
        list[EvalItem]: シード、発話の順に並んだ評価項目。`split` は 1 発話につき 1 件、
            `drop_gold` は ID と OOD の 2 件。

    Raises:
        ValueError: シナリオが未知、`seeds` に重複がある、`num_candidates` が 2 未満、
            候補にできる意図が足りない、または発話の意図が `descriptions` に無い場合。
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"未知のシナリオです: {scenario}。")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds に重複があります: {list(seeds)}。")
    if num_candidates < 2:
        raise ValueError(
            f"num_candidates は 2 以上にする必要があります: {num_candidates}。"
        )
    missing = sorted({s["target"] for s in samples} - set(descriptions))
    if missing:
        raise ValueError(f"発話の意図が説明文の一覧にありません: {missing}。")
    if scenario == "split" and num_candidates > num_known:
        raise ValueError(
            f"候補数 ({num_candidates}) が既知の意図の数 ({num_known}) を超えています。"
        )
    if scenario == "drop_gold" and num_candidates > len(descriptions) - 1:
        raise ValueError(
            f"不正解の候補が足りません: 必要 {num_candidates} 件、有る {len(descriptions) - 1} 件。"
        )

    items: list[EvalItem] = []
    for seed in seeds:
        known: list[str] = []
        known_set: set[str] = set()
        if scenario == "split":
            known, _ = split_intents(list(descriptions), seed, num_known)
            known_set = set(known)
        for index, sample in enumerate(samples):
            target = sample["target"]
            rng = random.Random(f"{scenario}-{seed}-{index}")
            common = {
                "scenario": scenario,
                "seed": seed,
                "index": index,
                "sample": sample,
                "descriptions": descriptions,
                "with_descriptions": with_descriptions,
            }
            if scenario == "split":
                is_ood = target not in known_set
                if is_ood:
                    candidates = rng.sample(known, num_candidates)
                else:
                    others = [name for name in known if name != target]
                    candidates = [*rng.sample(others, num_candidates - 1), target]
                    rng.shuffle(candidates)
                items.append(_make_item(candidates=candidates, is_ood=is_ood, **common))
                continue
            others = [name for name in descriptions if name != target]
            picked = rng.sample(others, num_candidates)
            in_dist = [*picked[: num_candidates - 1], target]
            rng.shuffle(in_dist)
            out_dist = list(picked)
            rng.shuffle(out_dist)
            items.append(_make_item(candidates=in_dist, is_ood=False, **common))
            items.append(_make_item(candidates=out_dist, is_ood=True, **common))
    return items


def recall_at_false_positive_rate(
    id_scores: Sequence[float],
    ood_scores: Sequence[float],
    target_fpr: float,
) -> float | None:
    """ID の誤検知率が目標以下になる閾値での、OOD の再現率を求める。

    スコアが閾値を超えた質問を OOD と判定する。
    閾値は、ID の誤検知数が `floor(target_fpr * ID の件数)` 以下になる最小のスコアとする。
    同じスコアは同時に判定されるため、誤検知率が目標を超えることはない。

    Args:
        id_scores (Sequence[float]): ID の質問の OOD らしさ (大きいほど OOD)。
        ood_scores (Sequence[float]): OOD の質問の OOD らしさ。
        target_fpr (float): ID の誤検知率の目標。0 以上 1 未満。

    Returns:
        float | None: OOD の再現率 (0.0 から 1.0)。ID か OOD が無ければ `None`。

    Raises:
        ValueError: `target_fpr` が 0 以上 1 未満でない場合。
    """
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError(
            f"target_fpr は 0 以上 1 未満にする必要があります: {target_fpr}。"
        )
    if not id_scores or not ood_scores:
        return None
    ordered = sorted(id_scores)
    allowed = math.floor(target_fpr * len(ordered) + 1e-9)
    threshold = ordered[len(ordered) - 1 - allowed]
    return sum(1 for score in ood_scores if score > threshold) / len(ood_scores)


def _rate(flags: Sequence[bool]) -> float | None:
    """真偽の並びの真の割合を返す。空なら `None`。"""
    return sum(flags) / len(flags) if flags else None


def _auroc(id_scores: Sequence[float], ood_scores: Sequence[float]) -> float | None:
    """OOD を陽性とした AUROC を返す。ID か OOD が無ければ `None`。"""
    scores = np.array([*id_scores, *ood_scores], dtype=np.float64)
    positives = np.array(
        [False] * len(id_scores) + [True] * len(ood_scores), dtype=np.bool_
    )
    return roc_auc(scores, positives)


def summarize_near_ood(
    scenario: str,
    records: Sequence[Mapping[str, Any]],
    target_fpr: float = DEFAULT_TARGET_FPR,
) -> NearOodSummary:
    """1 つのシナリオの記録を集計する。

    Args:
        scenario (str): シナリオ名。集計結果にそのまま入れる。
        records (Sequence[Mapping[str, Any]]): `collect_outputs` の記録。
            `meta["is_ood"]` を持つこと。`status` が `ok` でない記録は `failed` に数える。
        target_fpr (float): ID の誤検知率の目標。

    Returns:
        NearOodSummary: 集計結果。

    Raises:
        ValueError: 記録が空の場合。
    """
    if not records:
        raise ValueError("集計する記録がありません。")
    ok = [r for r in records if r.get("status") == "ok"]
    id_records = [r for r in ok if not r["meta"]["is_ood"]]
    ood_records = [r for r in ok if r["meta"]["is_ood"]]

    def energies(group: Sequence[Mapping[str, Any]]) -> list[float]:
        return [
            float(r["gating"]["energy"])
            for r in group
            if r.get("gating") and r["gating"].get("energy") is not None
        ]

    def unconfidence(group: Sequence[Mapping[str, Any]]) -> list[float]:
        return [1.0 - max(r["probabilities"]) for r in group]

    def flags(group: Sequence[Mapping[str, Any]]) -> list[bool]:
        return [bool(r["is_ood"]) for r in group if r.get("is_ood") is not None]

    id_energy, ood_energy = energies(id_records), energies(ood_records)
    return NearOodSummary(
        scenario=scenario,
        count_id=len(id_records),
        count_ood=len(ood_records),
        failed=len(records) - len(ok),
        id_accuracy=_rate([r["selected"] == r["label"] for r in id_records]),
        auroc_energy=_auroc(id_energy, ood_energy),
        auroc_max_probability=_auroc(
            unconfidence(id_records), unconfidence(ood_records)
        ),
        ood_recall=_rate(flags(ood_records)),
        id_false_positive_rate=_rate(flags(id_records)),
        target_fpr=target_fpr,
        recall_at_target_fpr=recall_at_false_positive_rate(
            id_energy, ood_energy, target_fpr
        ),
    )


def run_near_ood(
    query: QueryFn,
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    scenarios: Sequence[str] = SCENARIOS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    num_known: int = DEFAULT_NUM_KNOWN_INTENTS,
    *,
    with_descriptions: bool = True,
    target_fpr: float = DEFAULT_TARGET_FPR,
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, NearOodSummary]]:
    """評価項目を作り、推論して、シナリオごとに集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        samples (Sequence[Mapping[str, Any]]): 発話。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        scenarios (Sequence[str]): 測るシナリオ。
        seeds (Sequence[int]): 候補の選び方と分割を変えるシード。
        num_candidates (int): 1 問あたりの候補数。
        num_known (int): `split` で既知とする意図の数。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。
        target_fpr (float): ID の誤検知率の目標。

    Returns:
        tuple: 評価項目、記録、シナリオごとの集計。
    """
    if len(set(scenarios)) != len(scenarios):
        raise ValueError(f"scenarios に重複があります: {list(scenarios)}。")
    items: list[EvalItem] = []
    for scenario in scenarios:
        items.extend(
            build_near_ood_items(
                samples,
                descriptions,
                scenario,
                seeds,
                num_candidates,
                num_known,
                with_descriptions=with_descriptions,
            )
        )
    records = collect_with_progress(query, items)
    summaries = {
        scenario: summarize_near_ood(
            scenario,
            [r for r in records if r["meta"]["scenario"] == scenario],
            target_fpr,
        )
        for scenario in scenarios
    }
    return items, records, summaries


def _format_rate(value: float | None) -> str:
    """割合を百分率の文字列にする。値が無ければ `-`。"""
    return "-" if value is None else f"{value * 100:.1f}%"


def _format_auroc(value: float | None) -> str:
    """AUROC を小数 3 桁の文字列にする。値が無ければ `-`。"""
    return "-" if value is None else f"{value:.3f}"


def format_summary(summary: NearOodSummary) -> str:
    """1 つのシナリオの集計を、複数行の文字列に整形する。"""
    return "\n".join(
        [
            (
                f"[{summary.scenario}] ID {summary.count_id} 件、"
                f"OOD {summary.count_ood} 件、失敗 {summary.failed} 件"
            ),
            f"  ID の正解率                 {_format_rate(summary.id_accuracy):>7}",
            f"  AUROC (自由エネルギー)      {_format_auroc(summary.auroc_energy):>7}",
            f"  AUROC (確率の最大値)        {_format_auroc(summary.auroc_max_probability):>7}",
            f"  サーバー判定の OOD 再現率   {_format_rate(summary.ood_recall):>7}",
            f"  サーバー判定の ID 誤検知率  {_format_rate(summary.id_false_positive_rate):>7}",
            (
                f"  誤検知率 {summary.target_fpr * 100:.0f}% での再現率  "
                f"{_format_rate(summary.recall_at_target_fpr):>7}"
            ),
        ]
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Banking77-ja の未知意図と正解の欠落で、Near-OOD の検出力を測る。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES_PATH)
    add_include_catch_all_argument(parser)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--num-known", type=int, default=DEFAULT_NUM_KNOWN_INTENTS)
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR)
    parser.add_argument(
        "--no-descriptions",
        action="store_true",
        help="説明文をすべて null にする。識別子 (意図名) だけを手掛かりにする条件。",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="評価項目 (items.jsonl)、記録 (records.jsonl)、集計 (summary.json) の保存先。省略時は保存しない。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """評価を実行し、シナリオごとの集計を表示する。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        exit_usage_error(f"保存先が既に存在します: {args.output_dir}。")
    if not args.samples.is_file():
        exit_usage_error(f"発話の JSONL が見つかりません: {args.samples}。")
    samples, descriptions = load_samples(
        args.samples, include_catch_all=args.include_catch_all
    )
    query = http_query_fn(args.base_url, args.timeout)
    items, records, summaries = run_near_ood(
        query,
        samples,
        descriptions,
        args.scenarios,
        args.seeds,
        args.num_candidates,
        args.num_known,
        with_descriptions=not args.no_descriptions,
        target_fpr=args.target_fpr,
    )
    print("\n\n".join(format_summary(s) for s in summaries.values()))
    if args.output_dir is not None:
        save_outputs(
            args.output_dir,
            items,
            records,
            {name: asdict(s) for name, s in summaries.items()},
        )
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
