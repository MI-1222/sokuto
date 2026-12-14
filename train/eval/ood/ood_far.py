"""Far-OOD の評価セット (業務と無関係な日本語の文と、記号だけの候補) のモジュール。

業務の候補群 (Banking77-ja の意図、MASSIVE の意図) に、無関係な日本語の文を入れ、
正解が候補に無い Choice の質問 (OOD) と、正解が候補に有る質問 (ID) を作る。
自由エネルギーなどのスコアで、両者をどれだけ見分けられるかを測る。
無関係な文には、JSQuAD (Wikipedia の本文を基にした読解データ) の文を使う。
どの候補とも語彙も話題も共通でないため、Near-OOD、Mid-OOD より遠い Far-OOD にあたる。

シナリオは次の 5 つである。

    - `jsquad_in_banking`: 候補を Banking77-ja の意図から選ぶ。Banking77-ja の発話が ID、
      JSQuAD の文が OOD になる。
    - `jsquad_in_massive`: 候補を MASSIVE の意図から選ぶ。MASSIVE の発話が ID、JSQuAD の文が OOD になる。
    - `jsquad_in_symbols`: 候補の識別子を `A`〜`H` の記号だけにして、意図の説明文を付ける。
      Banking77-ja の発話が ID、JSQuAD の文が OOD になる。識別子から意味が読み取れないため、
      説明文を外すと ID でも正解を選べなくなる。このシナリオは `with_descriptions` に関わらず説明文を付ける。

    - `clinc_in_banking`、`clinc_in_massive`: JSQuAD の文の代わりに、CLINC150 (plus) の範囲外の発話の
      日本語訳を OOD として入れる。ID は `jsquad_in_banking`、`jsquad_in_massive` と同じ。

CLINC150 は英語のデータで、日本語訳が配布されていない。そのため、test の範囲外 (oos) の発話から、
金融と時刻、天気など業務の候補群と話題が重なるものを除いて 100 件を選び、日本語に訳して
`eval/ood/ood_sets/clinc150_oos_ja.json` に収めた (原文を `english` に併記)。原典は CC BY 3.0 で、帰属表示が要る。

Banking77-ja の受け皿の意図は、既定で発話と候補の両方から除く (`eval.choice.choice_items` を参照)。
`--include-catch-all` を指定すると含める。

質問文は、候補群のドメインに合わせる。
集計は `eval.ood.ood_near.summarize_near_ood` と共通で、指標の定義も同じである。
合否の基準は置かず、値の記録にとどめる。

JSQuAD の文は、JGLUE の `jsquad-v1.3/valid-v1.3.json` から、本文を「。」で区切って集める。
表題 (`表題 [SEP] 本文` の表題) は含めない。長すぎる文と短すぎる文は除き、シードで無作為に選ぶ。
MASSIVE の発話は、`eval.ood.ood_mid` と同じ parquet を `--massive` で渡す。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.ood.ood_far --jsquad <valid-v1.3.json のパス> --scenarios jsquad_in_banking jsquad_in_symbols --base-url http://127.0.0.1:18080 --output-dir runs/eval/ood_far
    uv run python -m eval.ood.ood_far --jsquad <valid-v1.3.json のパス> --massive <test.parquet のパス> --no-descriptions --base-url http://127.0.0.1:18080
    ```
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from eval.choice.choice_items import (
    DEFAULT_NUM_CANDIDATES,
    DEFAULT_SAMPLES_PATH,
    add_include_catch_all_argument,
    load_samples,
)
from eval.choice.choice_items import (
    INSTRUCTIONS as BANKING_INSTRUCTIONS,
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
from eval.harness.query import QueryFn, http_query_fn
from eval.ood.ood_mid import (
    BANKING_DOMAIN,
    DEFAULT_SAMPLES_PER_INTENT,
    DEFAULT_TARGET_FPR,
    MASSIVE_DOMAIN,
    MASSIVE_INSTRUCTIONS,
    load_massive_samples,
)
from eval.ood.ood_near import NearOodSummary, format_summary, summarize_near_ood

SCENARIOS: tuple[str, ...] = (
    "jsquad_in_banking",
    "jsquad_in_massive",
    "jsquad_in_symbols",
    "clinc_in_banking",
    "clinc_in_massive",
)
"""評価のシナリオ。定義の詳細はモジュールの docstring を参照。"""

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
"""候補の選び方を変えるシードの既定値。"""

DEFAULT_NUM_SENTENCES = 150
"""JSQuAD から選ぶ文の件数の既定値。"""

DEFAULT_SENTENCE_SEED = 0
"""JSQuAD の文を選ぶシードの既定値。候補の選び方のシードとは独立に固定する。"""

MIN_SENTENCE_LENGTH = 15
"""JSQuAD の文として採る最小の文字数。短い文は、文脈なしでは文として判別しにくい。"""

MAX_SENTENCE_LENGTH = 80
"""JSQuAD の文として採る最大の文字数。発話と極端に長さが違うと、長さだけで判別できてしまう。"""

SYMBOLS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
"""記号だけの候補に使う識別子。候補数の上限でもある。"""

JSQUAD_DOMAIN = "jsquad"
"""JSQuAD のドメイン名。評価項目の `meta` に入れる。"""

CLINC_DOMAIN = "clinc150"
"""CLINC150 の日本語訳のドメイン名。評価項目の `meta` に入れる。"""

DEFAULT_CLINC_PATH = (
    Path(__file__).resolve().parent / "ood_sets" / "clinc150_oos_ja.json"
)
"""CLINC150 の日本語訳の既定の場所。"""

SYMBOL_DOMAIN = "banking77_symbols"
"""記号の識別子に置き換えた Banking77-ja の候補群のドメイン名。"""

TITLE_SEPARATOR = " [SEP] "
"""JSQuAD の本文で、表題と本文を分ける区切り。"""

SENTENCE_END = "。"
"""文の終わりとして扱う文字。"""


def load_jsquad_sentences(
    path: Path,
    count: int = DEFAULT_NUM_SENTENCES,
    seed: int = DEFAULT_SENTENCE_SEED,
) -> list[dict[str, Any]]:
    """JSQuAD の JSON から、文を無作為に選んで読み込む。

    本文の表題を除き、「。」で終わる文だけを集める。文字数が
    `MIN_SENTENCE_LENGTH` 以上 `MAX_SENTENCE_LENGTH` 以下で、重複しない文を、
    `seed` で無作為に `count` 件選ぶ。ファイルが同じなら、結果は `seed` で決まる。

    Args:
        path (Path): `data[].paragraphs[].context` を持つ JSQuAD の JSON。
        count (int): 選ぶ文の件数。1 以上。
        seed (int): 文を選ぶシード。

    Returns:
        list[dict[str, Any]]: `sample_id`、`state`、`target` (常に `jsquad`) を持つ文の一覧。

    Raises:
        ValueError: `count` が 1 未満、または条件に合う文が `count` 件に足りない場合。
    """
    if count < 1:
        raise ValueError(f"count は 1 以上にする必要があります: {count}。")
    data = json.loads(path.read_text(encoding="utf-8"))
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for article_index, article in enumerate(data["data"]):
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            context = str(paragraph["context"])
            body = context.split(TITLE_SEPARATOR, 1)[-1]
            parts = body.split(SENTENCE_END)[:-1]
            for sentence_index, part in enumerate(parts):
                sentence = part.strip() + SENTENCE_END
                if not MIN_SENTENCE_LENGTH <= len(sentence) <= MAX_SENTENCE_LENGTH:
                    continue
                if sentence in seen:
                    continue
                seen.add(sentence)
                candidates.append(
                    (
                        f"jsquad_{article_index}_{paragraph_index}_{sentence_index}",
                        sentence,
                    )
                )
    if len(candidates) < count:
        raise ValueError(
            f"条件に合う文が足りません: 必要 {count} 件、有る {len(candidates)} 件。"
        )
    chosen = random.Random(seed).sample(candidates, count)
    return [
        {"sample_id": sample_id, "state": sentence, "target": JSQUAD_DOMAIN}
        for sample_id, sentence in chosen
    ]


def load_clinc_sentences(path: Path = DEFAULT_CLINC_PATH) -> list[dict[str, Any]]:
    """CLINC150 (plus) の範囲外の発話を、日本語に訳した JSON から読み込む。

    Args:
        path (Path): `items[].id`、`items[].utterance` を持つ JSON。

    Returns:
        list[dict[str, Any]]: `sample_id`、`state`、`target` (常に `clinc150`) を持つ発話の一覧。
            ファイルの順に並ぶ。

    Raises:
        ValueError: 発話が 1 件も無い、空の発話がある、または識別子が重複している場合。
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = [
        {
            "sample_id": str(item["id"]),
            "state": str(item["utterance"]),
            "target": CLINC_DOMAIN,
        }
        for item in data["items"]
    ]
    if not samples:
        raise ValueError(f"発話がありません: {path}。")
    if any(not s["state"].strip() for s in samples):
        raise ValueError(f"発話が空の項目があります: {path}。")
    if len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError(f"識別子が重複しています: {path}。")
    return samples


def build_far_ood_items(
    jsquad_samples: Sequence[Mapping[str, Any]],
    massive_samples: Sequence[Mapping[str, Any]],
    massive_descriptions: Mapping[str, str],
    banking_samples: Sequence[Mapping[str, Any]],
    banking_descriptions: Mapping[str, str],
    scenario: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    *,
    with_descriptions: bool = True,
    clinc_samples: Sequence[Mapping[str, Any]] = (),
) -> list[EvalItem]:
    """シナリオに従って、ID と OOD の評価項目を作る。

    項目の識別子は `<シナリオ>-<シード>-<発話のドメイン>-<発話の添字>-<id または ood>` とする。
    `label` は ID で正解の識別子 (`jsquad_in_symbols` では記号)、OOD で `None` とする。
    `meta` の内容は `eval.ood.ood_mid` と同じである。
    `jsquad_in_symbols` の `target` は元の意図名である。記号への対応は `label` と候補の説明文から分かる。

    Args:
        jsquad_samples (Sequence[Mapping[str, Any]]): JSQuAD の文。`sample_id`、`state`、`target` を持つ。
        massive_samples (Sequence[Mapping[str, Any]]): MASSIVE の発話。`jsquad_in_massive` で使う。
        massive_descriptions (Mapping[str, str]): MASSIVE の意図名から説明文への対応。
        banking_samples (Sequence[Mapping[str, Any]]): Banking77-ja の発話。
        banking_descriptions (Mapping[str, str]): Banking77-ja の意図名から説明文への対応。
        scenario (str): `SCENARIOS` のいずれか。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        num_candidates (int): 1 問あたりの候補数 K。2 以上。`jsquad_in_symbols` は `SYMBOLS` の数以下。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。
            `jsquad_in_symbols` では無視する。
        clinc_samples (Sequence[Mapping[str, Any]]): CLINC150 の日本語訳の発話。`clinc_in_*` で使う。

    Returns:
        list[EvalItem]: シード、ID の発話、OOD の文の順に並んだ評価項目。

    Raises:
        ValueError: シナリオが未知、`seeds` に重複がある、`num_candidates` が範囲外、
            候補にできる意図が足りない、または発話の意図が説明文の一覧に無い場合。
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"未知のシナリオです: {scenario}。")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds に重複があります: {list(seeds)}。")
    if num_candidates < 2:
        raise ValueError(
            f"num_candidates は 2 以上にする必要があります: {num_candidates}。"
        )
    symbolic = scenario == "jsquad_in_symbols"
    if symbolic and num_candidates > len(SYMBOLS):
        raise ValueError(f"記号の候補は {len(SYMBOLS)} 件までです: {num_candidates}。")

    if scenario.startswith("clinc_"):
        ood_samples, ood_domain = clinc_samples, CLINC_DOMAIN
    else:
        ood_samples, ood_domain = jsquad_samples, JSQUAD_DOMAIN
    if not ood_samples:
        raise ValueError(f"OOD の発話がありません: {scenario}。")

    if scenario.endswith("_in_massive"):
        id_samples, pool = massive_samples, massive_descriptions
        id_domain, instructions = MASSIVE_DOMAIN, MASSIVE_INSTRUCTIONS
    else:
        id_samples, pool = banking_samples, banking_descriptions
        id_domain = SYMBOL_DOMAIN if symbolic else BANKING_DOMAIN
        instructions = BANKING_INSTRUCTIONS
    missing = sorted({s["target"] for s in id_samples} - set(pool))
    if missing:
        raise ValueError(f"発話の意図が説明文の一覧にありません: {missing}。")
    if num_candidates > len(pool):
        raise ValueError(
            f"候補にできる意図が足りません: 必要 {num_candidates} 件、有る {len(pool)} 件。"
        )

    items: list[EvalItem] = []
    for seed in seeds:
        for utterance_domain, samples, is_ood in (
            (id_domain, id_samples, False),
            (ood_domain, ood_samples, True),
        ):
            for index, sample in enumerate(samples):
                rng = random.Random(f"{scenario}-{seed}-{utterance_domain}-{index}")
                target = sample["target"]
                if is_ood:
                    candidates = rng.sample(list(pool), num_candidates)
                else:
                    others = [name for name in pool if name != target]
                    candidates = [*rng.sample(others, num_candidates - 1), target]
                    rng.shuffle(candidates)
                item_pool: Mapping[str, str] = pool
                item_sample: Mapping[str, Any] = sample
                if symbolic:
                    symbol_of = dict(zip(SYMBOLS, candidates, strict=False))
                    item_pool = {
                        symbol: pool[name] for symbol, name in symbol_of.items()
                    }
                    if not is_ood:
                        item_sample = {
                            **sample,
                            "target": next(
                                s for s, name in symbol_of.items() if name == target
                            ),
                        }
                    candidates = list(symbol_of)
                item = make_ood_item(
                    scenario=scenario,
                    seed=seed,
                    item_id=f"{scenario}-{seed}-{utterance_domain}-{index}-{'ood' if is_ood else 'id'}",
                    sample=item_sample,
                    utterance_domain=utterance_domain,
                    candidate_domain=id_domain,
                    candidates=candidates,
                    descriptions=item_pool,
                    instructions=instructions,
                    is_ood=is_ood,
                    with_descriptions=with_descriptions or symbolic,
                )
                if symbolic and not is_ood:
                    item.meta["target"] = sample["target"]
                items.append(item)
    return items


def run_far_ood(
    query: QueryFn,
    jsquad_samples: Sequence[Mapping[str, Any]],
    massive_samples: Sequence[Mapping[str, Any]],
    massive_descriptions: Mapping[str, str],
    banking_samples: Sequence[Mapping[str, Any]],
    banking_descriptions: Mapping[str, str],
    scenarios: Sequence[str] = SCENARIOS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    *,
    with_descriptions: bool = True,
    target_fpr: float = DEFAULT_TARGET_FPR,
    clinc_samples: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, NearOodSummary]]:
    """評価項目を作り、推論して、シナリオごとに集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        jsquad_samples (Sequence[Mapping[str, Any]]): JSQuAD の文。
        massive_samples (Sequence[Mapping[str, Any]]): MASSIVE の発話。
        massive_descriptions (Mapping[str, str]): MASSIVE の意図名から説明文への対応。
        banking_samples (Sequence[Mapping[str, Any]]): Banking77-ja の発話。
        banking_descriptions (Mapping[str, str]): Banking77-ja の意図名から説明文への対応。
        scenarios (Sequence[str]): 測るシナリオ。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        num_candidates (int): 1 問あたりの候補数。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。
        target_fpr (float): ID の誤検知率の目標。
        clinc_samples (Sequence[Mapping[str, Any]]): CLINC150 の日本語訳の発話。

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
            build_far_ood_items(
                jsquad_samples,
                massive_samples,
                massive_descriptions,
                banking_samples,
                banking_descriptions,
                scenario,
                seeds,
                num_candidates,
                with_descriptions=with_descriptions,
                clinc_samples=clinc_samples,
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="業務と無関係な日本語の文と、記号だけの候補で、Far-OOD の検出力を測る。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--jsquad",
        type=Path,
        default=None,
        help="JSQuAD の JSON (JGLUE の `jsquad-v1.3/valid-v1.3.json`)。`jsquad_in_*` を測るときだけ要る。",
    )
    parser.add_argument(
        "--massive",
        type=Path,
        default=None,
        help="MASSIVE ja-JP の test の parquet。`*_in_massive` を測るときだけ要る。",
    )
    parser.add_argument(
        "--clinc",
        type=Path,
        default=DEFAULT_CLINC_PATH,
        help="CLINC150 の範囲外の発話の日本語訳 (JSON)。`clinc_in_*` を測るときに読む。",
    )
    parser.add_argument("--banking-samples", type=Path, default=DEFAULT_SAMPLES_PATH)
    add_include_catch_all_argument(parser)
    parser.add_argument(
        "--samples-per-intent", type=int, default=DEFAULT_SAMPLES_PER_INTENT
    )
    parser.add_argument("--num-sentences", type=int, default=DEFAULT_NUM_SENTENCES)
    parser.add_argument("--sentence-seed", type=int, default=DEFAULT_SENTENCE_SEED)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR)
    parser.add_argument(
        "--no-descriptions",
        action="store_true",
        help="説明文をすべて null にする。識別子 (意図名) だけを手掛かりにする条件。`jsquad_in_symbols` は対象外。",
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
    if (
        any(name.endswith("_in_massive") for name in args.scenarios)
        and args.massive is None
    ):
        exit_usage_error("`*_in_massive` を測るには `--massive` が必要です。")
    if any(name.startswith("jsquad_") for name in args.scenarios):
        if args.jsquad is None:
            exit_usage_error("`jsquad_in_*` を測るには `--jsquad` が必要です。")
        if not args.jsquad.is_file():
            exit_usage_error(f"JSQuAD の JSON が見つかりません: {args.jsquad}。")
        jsquad_samples = load_jsquad_sentences(
            args.jsquad, args.num_sentences, args.sentence_seed
        )
    else:
        jsquad_samples = []
    if any(name.startswith("clinc_") for name in args.scenarios):
        if not args.clinc.is_file():
            exit_usage_error(f"CLINC150 の JSON が見つかりません: {args.clinc}。")
        clinc_samples = load_clinc_sentences(args.clinc)
    else:
        clinc_samples = []
    if args.massive is not None:
        if not args.massive.is_file():
            exit_usage_error(f"MASSIVE の parquet が見つかりません: {args.massive}。")
        massive_samples, massive_descriptions = load_massive_samples(
            args.massive, args.samples_per_intent
        )
    else:
        massive_samples, massive_descriptions = [], {}
    if all(name.endswith("_in_massive") for name in args.scenarios):
        banking_samples, banking_descriptions = [], {}
    else:
        if not args.banking_samples.is_file():
            exit_usage_error(f"発話の JSONL が見つかりません: {args.banking_samples}。")
        banking_samples, banking_descriptions = load_samples(
            args.banking_samples, include_catch_all=args.include_catch_all
        )
    query = http_query_fn(args.base_url, args.timeout)
    items, records, summaries = run_far_ood(
        query,
        jsquad_samples,
        massive_samples,
        massive_descriptions,
        banking_samples,
        banking_descriptions,
        args.scenarios,
        args.seeds,
        args.num_candidates,
        with_descriptions=not args.no_descriptions,
        target_fpr=args.target_fpr,
        clinc_samples=clinc_samples,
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
