"""Mid-OOD の評価セット (MASSIVE ja-JP の未知意図と、ドメイン違いの発話) のモジュール。

MASSIVE ja-JP (音声アシスタントへの依頼、60 意図) と Banking77-ja (銀行の問い合わせ、77 意図) から、
正解が候補に無い Choice の質問 (OOD) と、正解が候補に有る質問 (ID) を作り、
自由エネルギーなどのスコアで、両者をどれだけ見分けられるかを測る。
語彙は共通でないが、どちらも「短い日本語の発話を意図に分ける」同じ形の課題であり、
同じ業務の中の未知意図 (Near-OOD) より遠く、無関係な文 (Far-OOD) より近い Mid-OOD にあたる。

シナリオは次の 3 つである。

    - `split`: MASSIVE の意図を、既知 (既定 45) と未知 (同 15) に分ける。候補は常に既知の意図だけから選ぶ。
      未知の意図の発話が OOD になる。分割はシードごとに変わる。
    - `banking_in_massive`: 候補を MASSIVE の意図から選ぶ。MASSIVE の発話は ID (正解を含む)、
      Banking77 の発話は OOD (どの候補も正解ではない)。
    - `massive_in_banking`: `banking_in_massive` の逆。候補を Banking77 の意図から選ぶ。
      Banking77 の発話が ID、MASSIVE の発話が OOD になる。

質問文は、発話の出所ではなく、候補群のドメインに合わせる。
集計は `eval.ood_near.summarize_near_ood` と共通で、指標の定義も同じである。
合否の基準は置かず、値の記録にとどめる。

MASSIVE の発話は、Hugging Face の `AmazonScience/massive` の `refs/convert/parquet` ブランチにある
`ja-JP/test/0000.parquet` を、あらかじめ手元に保存して `--massive` で渡す。
`datasets` 5 以降は、このデータセットのスクリプト形式を読み込めないためである。
意図ごとに、識別子の数値順で先頭から `--samples-per-intent` 件だけを使う。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.ood_mid --massive <test.parquet のパス> --base-url http://127.0.0.1:18080 --output-dir runs/eval/ood_mid
    uv run python -m eval.ood_mid --massive <test.parquet のパス> --scenarios split --no-descriptions --base-url http://127.0.0.1:18080
    ```
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from data.hierarchical import HierarchicalMapping
from eval.bench_adversarial import QueryFn, http_query_fn
from eval.choice_diagnostic import (
    DEFAULT_NUM_CANDIDATES,
    DEFAULT_SAMPLES_PATH,
    _collect_with_progress,
    _save_outputs,
    load_samples,
)
from eval.choice_diagnostic import (
    INSTRUCTIONS as BANKING_INSTRUCTIONS,
)
from eval.collect_model_outputs import DEFAULT_BASE_URL, DEFAULT_TIMEOUT_SEC, EvalItem
from eval.ood_near import (
    NearOodSummary,
    format_summary,
    split_intents,
    summarize_near_ood,
)

SCENARIOS: tuple[str, ...] = ("split", "banking_in_massive", "massive_in_banking")
"""評価のシナリオ。定義の詳細はモジュールの docstring を参照。"""

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
"""候補の選び方と、既知・未知の分割を変えるシードの既定値。"""

DEFAULT_NUM_KNOWN_INTENTS = 45
"""`split` で既知とする意図の数の既定値。MASSIVE の 60 意図のうち 45 を既知、15 を未知とする。"""

DEFAULT_SAMPLES_PER_INTENT = 4
"""MASSIVE の発話を、意図ごとに何件使うかの既定値。"""

DEFAULT_TARGET_FPR = 0.05
"""ID の誤検知率の目標。この率以下になる閾値での OOD の再現率を測る。"""

MASSIVE_DOMAIN = "massive"
"""MASSIVE のドメイン名。評価項目の `meta` に入れる。"""

BANKING_DOMAIN = "banking77"
"""Banking77-ja のドメイン名。評価項目の `meta` に入れる。"""

MASSIVE_INSTRUCTIONS = "音声アシスタントへの依頼の意図を分類してください。"
"""MASSIVE の候補群に付ける質問文。"""


def load_massive_samples(
    path: Path, per_intent: int = DEFAULT_SAMPLES_PER_INTENT
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """MASSIVE ja-JP の parquet から、意図ごとに先頭の発話を読み込む。

    意図の名前は、Hugging Face の変換で parquet のスキーマのメタデータに入る
    `ClassLabel` の名前から得る。説明文は、`HierarchicalMapping.massive()` の定義を使う。

    Args:
        path (Path): `id`、`utt`、`intent` の列を持つ parquet。
        per_intent (int): 意図ごとに採る発話の件数。1 以上。

    Returns:
        tuple[list[dict[str, Any]], dict[str, str]]: 発話の一覧と、意図名から説明文への対応。
            発話は `sample_id`、`state`、`target` を持ち、意図の名前の順、識別子の数値順に並ぶ。
            対応は、定義にある全意図を含む (parquet に発話が無い意図も含む)。

    Raises:
        ValueError: `per_intent` が 1 未満、意図の名前がメタデータに無い、
            意図の番号が名前の一覧の範囲外、または発話の意図が説明文の定義に無い場合。
    """
    if per_intent < 1:
        raise ValueError(f"per_intent は 1 以上にする必要があります: {per_intent}。")
    table = pq.read_table(path)
    names = _intent_names(table.schema.metadata)
    descriptions = dict(HierarchicalMapping.massive().fine_criteria)
    rows = table.to_pylist()
    grouped: dict[str, list[tuple[int, str]]] = {}
    for row in rows:
        label = row["intent"]
        if not isinstance(label, int) or not 0 <= label < len(names):
            raise ValueError(f"意図の番号が範囲外です: {label!r}。")
        name = names[label]
        if name not in descriptions:
            raise ValueError(f"意図が説明文の定義にありません: {name}。")
        grouped.setdefault(name, []).append((int(row["id"]), str(row["utt"])))
    samples = [
        {"sample_id": f"massive_ja_test_{row_id}", "state": text, "target": name}
        for name in sorted(grouped)
        for row_id, text in sorted(grouped[name])[:per_intent]
    ]
    return samples, descriptions


def _intent_names(metadata: Mapping[bytes, bytes] | None) -> list[str]:
    """parquet のスキーマのメタデータから、意図の名前の一覧を取り出す。"""
    try:
        info = json.loads((metadata or {})[b"huggingface"])
        raw_names = info["info"]["features"]["intent"]["names"]
        if not isinstance(raw_names, list):
            raise TypeError("names が一覧ではありません。")
        names = [str(name) for name in raw_names]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "意図の名前を parquet のメタデータから読み取れません。"
        ) from error
    return names


def _make_item(
    *,
    scenario: str,
    seed: int,
    item_id: str,
    sample: Mapping[str, Any],
    utterance_domain: str,
    candidate_domain: str,
    candidates: Sequence[str],
    descriptions: Mapping[str, str],
    instructions: str,
    is_ood: bool,
    with_descriptions: bool,
) -> EvalItem:
    """候補の並びから、1 つの評価項目を作る。"""
    target = sample["target"]
    return EvalItem(
        item_id=item_id,
        state=sample["state"],
        question={
            "type": "choice",
            "instructions": instructions,
            "criteria": {
                name: (descriptions[name] if with_descriptions else None)
                for name in candidates
            },
        },
        label=None if is_ood else target,
        meta={
            "scenario": scenario,
            "seed": seed,
            "sample_id": sample["sample_id"],
            "domain": candidate_domain,
            "utterance_domain": utterance_domain,
            "num_candidates": len(candidates),
            "is_ood": is_ood,
            "target": target,
            "with_descriptions": with_descriptions,
        },
    )


def build_mid_ood_items(
    massive_samples: Sequence[Mapping[str, Any]],
    massive_descriptions: Mapping[str, str],
    banking_samples: Sequence[Mapping[str, Any]],
    banking_descriptions: Mapping[str, str],
    scenario: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    num_known: int = DEFAULT_NUM_KNOWN_INTENTS,
    *,
    with_descriptions: bool = True,
) -> list[EvalItem]:
    """シナリオに従って、ID と OOD の評価項目を作る。

    項目の識別子は `<シナリオ>-<シード>-<発話のドメイン>-<発話の添字>-<id または ood>` とする。
    `label` は ID で正解の識別子、OOD で `None` とする。`meta` には `scenario`、`seed`、`sample_id`、
    `domain` (候補群のドメイン)、`utterance_domain` (発話の出所)、`num_candidates`、`is_ood`、
    `target` (発話の本来の意図)、`with_descriptions` を入れる。

    Args:
        massive_samples (Sequence[Mapping[str, Any]]): MASSIVE の発話。`sample_id`、`state`、`target` を持つ。
        massive_descriptions (Mapping[str, str]): MASSIVE の意図名から説明文への対応。
        banking_samples (Sequence[Mapping[str, Any]]): Banking77-ja の発話。
        banking_descriptions (Mapping[str, str]): Banking77-ja の意図名から説明文への対応。
        scenario (str): `SCENARIOS` のいずれか。
        seeds (Sequence[int]): 候補の選び方と、`split` の分割を変えるシード。
        num_candidates (int): 1 問あたりの候補数 K。2 以上。
        num_known (int): `split` で既知とする意図の数。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。

    Returns:
        list[EvalItem]: シード、発話の順に並んだ評価項目。`split` は 1 発話につき 1 件、
            交差のシナリオは ID の発話と OOD の発話それぞれ 1 件。

    Raises:
        ValueError: シナリオが未知、`seeds` に重複がある、`num_candidates` が 2 未満、
            候補にできる意図が足りない、発話の意図が説明文の一覧に無い、
            または MASSIVE と Banking77 に同名の意図がある場合。
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"未知のシナリオです: {scenario}。")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds に重複があります: {list(seeds)}。")
    if num_candidates < 2:
        raise ValueError(
            f"num_candidates は 2 以上にする必要があります: {num_candidates}。"
        )
    for samples, descriptions in (
        (massive_samples, massive_descriptions),
        (banking_samples, banking_descriptions),
    ):
        missing = sorted({s["target"] for s in samples} - set(descriptions))
        if missing:
            raise ValueError(f"発話の意図が説明文の一覧にありません: {missing}。")

    shared = sorted(set(massive_descriptions) & set(banking_descriptions))
    if shared:
        raise ValueError(
            f"MASSIVE と Banking77 に同名の意図があります (OOD の候補に正解が混ざります): {shared}。"
        )

    if scenario == "split":
        if num_candidates > num_known:
            raise ValueError(
                f"候補数 ({num_candidates}) が既知の意図の数 ({num_known}) を超えています。"
            )
        return [
            item
            for seed in seeds
            for item in _build_split(
                massive_samples,
                massive_descriptions,
                scenario,
                seed,
                num_candidates,
                num_known,
                with_descriptions,
            )
        ]

    if scenario == "banking_in_massive":
        id_samples, ood_samples = massive_samples, banking_samples
        pool, id_domain, ood_domain = (
            massive_descriptions,
            MASSIVE_DOMAIN,
            BANKING_DOMAIN,
        )
        instructions = MASSIVE_INSTRUCTIONS
    else:
        id_samples, ood_samples = banking_samples, massive_samples
        pool, id_domain, ood_domain = (
            banking_descriptions,
            BANKING_DOMAIN,
            MASSIVE_DOMAIN,
        )
        instructions = BANKING_INSTRUCTIONS
    if num_candidates > len(pool):
        raise ValueError(
            f"候補にできる意図が足りません: 必要 {num_candidates} 件、有る {len(pool)} 件。"
        )
    items: list[EvalItem] = []
    for seed in seeds:
        for domain, samples, is_ood in (
            (id_domain, id_samples, False),
            (ood_domain, ood_samples, True),
        ):
            for index, sample in enumerate(samples):
                rng = random.Random(f"{scenario}-{seed}-{domain}-{index}")
                target = sample["target"]
                if is_ood:
                    candidates = rng.sample(list(pool), num_candidates)
                else:
                    others = [name for name in pool if name != target]
                    candidates = [*rng.sample(others, num_candidates - 1), target]
                    rng.shuffle(candidates)
                items.append(
                    _make_item(
                        scenario=scenario,
                        seed=seed,
                        item_id=f"{scenario}-{seed}-{domain}-{index}-{'ood' if is_ood else 'id'}",
                        sample=sample,
                        utterance_domain=domain,
                        candidate_domain=id_domain,
                        candidates=candidates,
                        descriptions=pool,
                        instructions=instructions,
                        is_ood=is_ood,
                        with_descriptions=with_descriptions,
                    )
                )
    return items


def _build_split(
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    scenario: str,
    seed: int,
    num_candidates: int,
    num_known: int,
    with_descriptions: bool,
) -> list[EvalItem]:
    """`split` の評価項目を、1 つのシードについて作る。"""
    known, _ = split_intents(list(descriptions), seed, num_known)
    known_set = set(known)
    items: list[EvalItem] = []
    for index, sample in enumerate(samples):
        rng = random.Random(f"{scenario}-{seed}-{index}")
        target = sample["target"]
        is_ood = target not in known_set
        if is_ood:
            candidates = rng.sample(known, num_candidates)
        else:
            others = [name for name in known if name != target]
            candidates = [*rng.sample(others, num_candidates - 1), target]
            rng.shuffle(candidates)
        items.append(
            _make_item(
                scenario=scenario,
                seed=seed,
                item_id=f"{scenario}-{seed}-{MASSIVE_DOMAIN}-{index}-{'ood' if is_ood else 'id'}",
                sample=sample,
                utterance_domain=MASSIVE_DOMAIN,
                candidate_domain=MASSIVE_DOMAIN,
                candidates=candidates,
                descriptions=descriptions,
                instructions=MASSIVE_INSTRUCTIONS,
                is_ood=is_ood,
                with_descriptions=with_descriptions,
            )
        )
    return items


def run_mid_ood(
    query: QueryFn,
    massive_samples: Sequence[Mapping[str, Any]],
    massive_descriptions: Mapping[str, str],
    banking_samples: Sequence[Mapping[str, Any]],
    banking_descriptions: Mapping[str, str],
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
        massive_samples (Sequence[Mapping[str, Any]]): MASSIVE の発話。
        massive_descriptions (Mapping[str, str]): MASSIVE の意図名から説明文への対応。
        banking_samples (Sequence[Mapping[str, Any]]): Banking77-ja の発話。
        banking_descriptions (Mapping[str, str]): Banking77-ja の意図名から説明文への対応。
        scenarios (Sequence[str]): 測るシナリオ。
        seeds (Sequence[int]): 候補の選び方と分割を変えるシード。
        num_candidates (int): 1 問あたりの候補数。
        num_known (int): `split` で既知とする意図の数。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。
        target_fpr (float): ID の誤検知率の目標。

    Returns:
        tuple: 評価項目、記録、シナリオごとの集計。

    Raises:
        ValueError: `scenarios` に重複がある場合。
    """
    if len(set(scenarios)) != len(scenarios):
        raise ValueError(f"scenarios に重複があります: {list(scenarios)}。")
    items: list[EvalItem] = []
    for scenario in scenarios:
        items.extend(
            build_mid_ood_items(
                massive_samples,
                massive_descriptions,
                banking_samples,
                banking_descriptions,
                scenario,
                seeds,
                num_candidates,
                num_known,
                with_descriptions=with_descriptions,
            )
        )
    records = _collect_with_progress(query, items)
    summaries = {
        scenario: summarize_near_ood(
            scenario,
            [r for r in records if r["meta"]["scenario"] == scenario],
            target_fpr,
        )
        for scenario in scenarios
    }
    return items, records, summaries


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="MASSIVE の未知意図と、ドメイン違いの発話で、Mid-OOD の検出力を測る。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--massive",
        type=Path,
        required=True,
        help="MASSIVE ja-JP の test の parquet (`AmazonScience/massive` の `refs/convert/parquet`)。",
    )
    parser.add_argument("--banking-samples", type=Path, default=DEFAULT_SAMPLES_PATH)
    parser.add_argument(
        "--samples-per-intent", type=int, default=DEFAULT_SAMPLES_PER_INTENT
    )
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


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、シナリオごとの集計を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    massive_samples, massive_descriptions = load_massive_samples(
        args.massive, args.samples_per_intent
    )
    banking_samples, banking_descriptions = load_samples(args.banking_samples)
    query = http_query_fn(args.base_url, args.timeout)
    items, records, summaries = run_mid_ood(
        query,
        massive_samples,
        massive_descriptions,
        banking_samples,
        banking_descriptions,
        args.scenarios,
        args.seeds,
        args.num_candidates,
        args.num_known,
        with_descriptions=not args.no_descriptions,
        target_fpr=args.target_fpr,
    )
    print("\n\n".join(format_summary(s) for s in summaries.values()))
    if args.output_dir is not None:
        _save_outputs(
            args.output_dir,
            items,
            records,
            {name: asdict(s) for name, s in summaries.items()},
        )


if __name__ == "__main__":
    main()
