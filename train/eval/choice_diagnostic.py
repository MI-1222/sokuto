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

受け皿の意図 (`CATCH_ALL_INTENT`) は、既定で発話と候補の両方から除く。説明文が「上記のいずれにも該当しないその他の問い合わせ」で、
どの発話にも当てはまりうるため、不正解の候補に入ると正解率と較正が、OOD の評価に入ると検出の指標が歪む。
受け皿を含めていた過去の記録を再現する場合は、`--include-catch-all` を指定する。
同じ指定は、発話の読み込みを共有する OOD の評価 (`eval.ood_near`、`eval.ood_mid`、`eval.ood_far`) にもある。

`half` の集計は、正解の説明文が空だった質問と、有った質問に分ける。
空欄の候補は選ばれにくく、分けないと偏りが平均に埋もれるためである。

空欄の候補の書き方 (`--blank-style`) は、サーバーに送る説明文だけを変える。
推論側の入力の作り方を変えずに、別の書き方を説明文として送って効果を比べられる。

    - `identifier`: 空欄のまま送る。基準で、入力の文字列はサーバーが決める。
      現行の推論サーバーは ASCII の記号的でない識別子を語に区切るため、
      区切った結果が衝突する候補を除き、`split` と同じ入力になる。
      空欄の候補に識別子がそのまま入るのは、区切りに対応していないサーバーに限る。
    - `split`: `data.identifier.resolve_choice_description` の規則で語に区切った識別子を送る。
      日本語や記号的な識別子など、区切った結果が識別子と変わらない候補は空欄のまま送る。
    - `placeholder`: 比較のための対照。すべての空欄の候補に、識別子と定型文を送る。

書き換えは条件の質問を作った後に行うため、候補の選び方、項目の識別子、
`half` の空欄の記録は、書き方を変えても同じになる。
`identifier` 以外では、`meta["blank_style"]` に書き方を残す。

候補の順序を入れ替える診断 (`--permutations`) は、同じ質問の候補を並べ替え、
候補ごとの確率がどれだけ動くかを測る。説明文と識別子の対応は変えず、並びだけを変える。

較正誤差は、`eval.metrics.adaptive_ece` の等頻度ビンで求める。
等幅ビンで求めた過去の測定値とは、同じ入力でも値が一致しない。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.choice_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_diagnostic
    uv run python -m eval.choice_diagnostic --candidate-counts 8 16 32 --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_candidate_counts
    uv run python -m eval.choice_diagnostic --permutations 3 --conditions full none --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_permutation
    uv run python -m eval.choice_diagnostic --key-styles snake_case camel_case ja_short abbrev sequential --conditions none half --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_key_styles
    uv run python -m eval.choice_diagnostic --blank-style split --conditions none half --base-url http://127.0.0.1:18080 --output-dir runs/eval/choice_blank_split
    ```
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from common.verdict import format_verdict
from data.identifier import RUST_WHITESPACE, resolve_choice_description
from eval.choice_keysets import (
    DEFAULT_KEY_STYLE,
    KEY_STYLES,
    get_banking77_key_map,
    validate_key_map,
)
from eval.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
)
from eval.diagnostic_common import collect_with_progress, save_outputs
from eval.metrics import adaptive_ece
from eval.query import QueryFn, http_query_fn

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

CATCH_ALL_INTENT = "other_or_unsupported"
"""Banking77-ja の受け皿の意図。他のどの意図にも該当しない問い合わせを表し、既定で評価から除く。"""

INCLUDE_CATCH_ALL_OPTION = "--include-catch-all"
"""受け皿の意図を評価に含めるコマンドライン引数の名前。"""

SYMBOLS: tuple[str, ...] = (*string.ascii_uppercase, *(f"A{c}" for c in "ABCDEF"))
"""記号の識別子 (`A` から `Z`、続けて `AA` から `AF` の 32 個)。候補の並びの先頭から順に割り当てる。"""

SWEEP_CANDIDATE_COUNTS: tuple[int, ...] = (8, 16, 32)
"""候補数 K を変えた評価で使う候補数。`SYMBOLS` の個数以下にする。"""

BLANK_STYLES: tuple[str, ...] = ("identifier", "split", "placeholder")
"""説明文が空の候補の書き方の一覧。定義はモジュールの docstring を参照。"""

DEFAULT_BLANK_STYLE = "identifier"
"""空欄の候補の書き方の既定値。説明文を空欄のまま送る。"""

PLACEHOLDER_SUFFIX = " (説明なし)"
"""`placeholder` で、識別子の後ろに足す定型文。"""

PERMUTATION_TOLERANCE = 0.0065
"""候補の順序を入れ替えたときの、確率の変動の平均の許容値 (確率の差の絶対値で 0.65%)。"""

DEFAULT_NUM_PERMUTATIONS = 3
"""元の並びに加えて試す、入れ替えた並びの数の既定値。"""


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


def load_samples(
    path: Path, *, include_catch_all: bool = False
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Banking77-ja の JSONL を読み込む。

    Args:
        path (Path): 発話の JSONL。各行に `sample_id`、`state`、`target`、`intent_description` を持つ。
        include_catch_all (bool): `True` の場合、受け皿の意図 (`CATCH_ALL_INTENT`) の発話と説明文も読み込む。

    Returns:
        tuple[list[dict[str, Any]], dict[str, str]]: 発話の一覧と、意図名から説明文への対応。
            対応は、各意図の最初の行の説明文を採る。

    Raises:
        ValueError: 必須項目が無い行がある場合。読み込まない受け皿の行も検査する。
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
            if raw["target"] == CATCH_ALL_INTENT and not include_catch_all:
                continue
            samples.append(raw)
            descriptions.setdefault(raw["target"], raw["intent_description"])
    return samples, descriptions


def add_include_catch_all_argument(parser: argparse.ArgumentParser) -> None:
    """受け皿の意図を評価に含める引数 (`INCLUDE_CATCH_ALL_OPTION`) を追加する。

    値は `include_catch_all` に入り、`load_samples` の同名の引数にそのまま渡す。

    Args:
        parser (argparse.ArgumentParser): Banking77-ja の発話を読み込む評価の引数解析器。
    """
    parser.add_argument(
        INCLUDE_CATCH_ALL_OPTION,
        action="store_true",
        help=f"Banking77-ja の受け皿の意図 ({CATCH_ALL_INTENT}) を、発話と候補に含める。過去の記録の再現用。",
    )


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


def _resolve_display_keys(
    candidates: Sequence[str], key_map: Mapping[str, str] | None
) -> dict[str, str]:
    """候補の意図名から表示用識別子への対応を検証して返す。"""
    if key_map is None:
        return {k: k for k in candidates}
    missing = [k for k in candidates if k not in key_map]
    if missing:
        raise ValueError(f"key_map に候補のキーが欠落しています: {missing}。")
    display_of: dict[str, str] = {}
    seen: dict[str, str] = {}
    for candidate in candidates:
        mapped = key_map[candidate].strip()
        if not mapped:
            raise ValueError(f"候補 {candidate} の置換後識別子が空です。")
        if mapped in seen:
            raise ValueError(
                f"置換後識別子 {mapped!r} が {seen[mapped]} と {candidate} で重複しています。"
            )
        seen[mapped] = candidate
        display_of[candidate] = key_map[candidate]
    return display_of


def build_condition_question(
    condition: str,
    candidates: Sequence[str],
    gold: str,
    descriptions: Mapping[str, str],
    rng: random.Random,
    key_map: Mapping[str, str] | None = None,
) -> ConditionQuestion:
    """条件に応じて、識別子と説明文の対応 (criteria) と正解の識別子を作る。

    Args:
        condition (str): `CONDITIONS` のいずれか。
        candidates (Sequence[str]): 候補の意図名の並び。`gold` を含む。
        gold (str): 正解の意図名。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        rng (random.Random): `half` で空欄にする候補を選ぶ乱数生成器。
        key_map (Mapping[str, str] | None): 意図名から表示用の識別子への対応表。
            `None` の場合は意図名をそのまま使う。`symbol_full` と `symbol_none` では無視する。

    Returns:
        ConditionQuestion: 質問と正解。記号の識別子は、`candidates` の順に `SYMBOLS` を割り当てる。

    Raises:
        ValueError: 条件が未知である、`gold` が候補に無い、`key_map` に欠落・空文字・重複がある、
            または記号の条件で候補数が `SYMBOLS` を超える場合。
    """
    if condition not in CONDITIONS:
        raise ValueError(f"未知の条件です: {condition}。")
    if gold not in candidates:
        raise ValueError(f"正解が候補に含まれていません: {gold}。")

    if condition in ("full", "none", "half"):
        display_of = _resolve_display_keys(candidates, key_map)
        gold_key = display_of[gold]
        if condition == "full":
            return ConditionQuestion(
                {display_of[k]: descriptions[k] for k in candidates}, gold_key
            )
        if condition == "none":
            return ConditionQuestion(
                {display_of[k]: None for k in candidates}, gold_key
            )
        empty = set(rng.sample(list(candidates), len(candidates) // 2))
        criteria = {
            display_of[k]: (None if k in empty else descriptions[k]) for k in candidates
        }
        return ConditionQuestion(criteria, gold_key, gold_empty=gold in empty)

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


def _check_blank_style(blank_style: str) -> None:
    """空欄の候補の書き方が `BLANK_STYLES` に有ることを確かめる。"""
    if blank_style not in BLANK_STYLES:
        raise ValueError(f"未知の空欄の書き方です: {blank_style}。")


def apply_blank_style(
    criteria: Mapping[str, str | None], blank_style: str
) -> dict[str, str | None]:
    """説明文が空の候補を、指定した書き方に置き換えた criteria を作る。

    空欄は、説明文が `None` か、`data.identifier.RUST_WHITESPACE` の文字だけの場合である。
    説明文の有る候補は、どの書き方でも変えない。

    Args:
        criteria (Mapping[str, str | None]): 識別子から説明文への対応。変更しない。
        blank_style (str): `BLANK_STYLES` のいずれか。
            `identifier` は何も変えない。
            `split` は `data.identifier.resolve_choice_description` の結果が識別子と違う候補だけ、
            その結果を説明文にする。
            `placeholder` は、空欄の候補の説明文をすべて「識別子 + `PLACEHOLDER_SUFFIX`」にする。

    Returns:
        dict[str, str | None]: `criteria` と同じ順序の新しい対応。

    Raises:
        ValueError: 書き方が未知の場合。
    """
    _check_blank_style(blank_style)
    rewritten = dict(criteria)
    if blank_style == "split":
        for key, description in criteria.items():
            resolved = resolve_choice_description(key, description)
            # 区切っても識別子と同じ候補は、サーバーが同じ文字列を使うため元の値を保つ。
            if resolved != key:
                rewritten[key] = resolved
    elif blank_style == "placeholder":
        for key, description in criteria.items():
            if description is None or not description.strip(RUST_WHITESPACE):
                rewritten[key] = f"{key}{PLACEHOLDER_SUFFIX}"
    return rewritten


def _resolve_key_maps(
    descriptions: Mapping[str, str],
    key_styles: Sequence[str] | None,
    key_maps: Mapping[str, Mapping[str, str]] | None,
) -> tuple[tuple[str, ...], dict[str, dict[str, str]], bool]:
    """評価する識別子形式の一覧、対応表、`item_id` 接頭辞の有無を解決する。"""
    if key_styles is None and key_maps is None:
        return (
            (DEFAULT_KEY_STYLE,),
            {DEFAULT_KEY_STYLE: {k: k for k in descriptions}},
            False,
        )

    if key_styles is None:
        assert key_maps is not None
        if not key_maps:
            raise ValueError("key_maps が空です。")
        resolved_styles = tuple(key_maps.keys())
    else:
        if not key_styles:
            raise ValueError("key_styles が空です。")
        if len(set(key_styles)) != len(key_styles):
            raise ValueError("key_styles に重複があります。")
        resolved_styles = tuple(key_styles)

    intents = list(descriptions)
    resolved_maps: dict[str, dict[str, str]] = {}
    for style in resolved_styles:
        if key_maps is not None and style in key_maps:
            custom_map = dict(key_maps[style])
            validate_key_map(custom_map, intents)
            resolved_maps[style] = custom_map
        elif style == DEFAULT_KEY_STYLE:
            resolved_maps[style] = {k: k for k in intents}
        elif style in KEY_STYLES:
            resolved_maps[style] = get_banking77_key_map(style, intents)
        else:
            raise ValueError(f"未知の識別子形式です: {style}。")
    return resolved_styles, resolved_maps, True


def build_diagnostic_items(
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    num_candidates: int | Sequence[int] = DEFAULT_NUM_CANDIDATES,
    *,
    key_styles: Sequence[str] | None = None,
    key_maps: Mapping[str, Mapping[str, str]] | None = None,
    blank_style: str = DEFAULT_BLANK_STYLE,
) -> list[EvalItem]:
    """発話、シード、条件、識別子形式の組ごとに、評価項目を作る。

    識別子は `key_styles` と `key_maps` が共に未指定のとき `<条件>-<シード>-<発話の添字>`、
    指定されたときは `<識別子形式>-<条件>-<シード>-<発話の添字>` とし、`label` に正解の識別子を入れる。
    `num_candidates` に整数の並びを渡したときは、識別子の先頭に `k<候補数>-` を付ける。
    `meta` には `condition`、`key_style`、`seed`、`sample_id`、`domain`、`num_candidates` を入れ、
    `half` では `gold_empty` も入れる。`blank_style` が `DEFAULT_BLANK_STYLE` 以外の場合は、
    空欄の候補の説明文を書き換え、`meta` に `blank_style` も入れる。
    書き換えても、識別子 (`item_id`)、正解、`gold_empty` は変わらない。

    Args:
        samples (Sequence[Mapping[str, Any]]): 発話。`sample_id`、`state`、`target` を持つ。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        conditions (Sequence[str]): 作る条件。
        num_candidates (int | Sequence[int]): 候補数 K (正解を含む)。
            並びを渡すと、候補数ごとに同じ発話・シード・条件の項目を作る。
        key_styles (Sequence[str] | None): 評価する識別子形式の並び。
            省略時 (`None`) は `key_maps` のキー、または `DEFAULT_KEY_STYLE` のみを使う。
        key_maps (Mapping[str, Mapping[str, str]] | None): 識別子形式ごとの意図名対応表。
            指定しない形式は Banking77-ja の既定辞書から解決する。
        blank_style (str): 空欄の候補の書き方。`BLANK_STYLES` のいずれか。

    Returns:
        list[EvalItem]: 候補数、識別子形式、シード、発話、条件の順に並んだ評価項目。

    Raises:
        ValueError: 条件や識別子形式が未知・空・重複の場合、候補数の並びが空・重複の場合、
            空欄の書き方が未知の場合、または候補や対応表が不正な場合。
    """
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"未知の条件です: {unknown}。")
    _check_blank_style(blank_style)
    resolved_styles, resolved_maps, include_style_in_id = _resolve_key_maps(
        descriptions, key_styles, key_maps
    )
    include_count_in_id = not isinstance(num_candidates, int)
    counts = (
        [num_candidates] if isinstance(num_candidates, int) else list(num_candidates)
    )
    if not counts:
        raise ValueError("num_candidates の並びが空です。")
    if len(set(counts)) != len(counts):
        raise ValueError("num_candidates の並びに重複があります。")
    items: list[EvalItem] = []
    for count, key_style in itertools.product(counts, resolved_styles):
        key_map = resolved_maps[key_style]
        for seed in seeds:
            for index, sample in enumerate(samples):
                rng = random.Random(f"{seed}-{index}")
                candidates = build_candidates(
                    sample["target"], descriptions, rng, count
                )
                for condition in conditions:
                    condition_rng = random.Random(f"{seed}-{index}-{condition}")
                    question = build_condition_question(
                        condition,
                        candidates,
                        sample["target"],
                        descriptions,
                        condition_rng,
                        key_map=key_map,
                    )
                    meta: dict[str, Any] = {
                        "condition": condition,
                        "key_style": key_style,
                        "seed": seed,
                        "sample_id": sample["sample_id"],
                        "domain": "banking77",
                        "num_candidates": count,
                    }
                    if question.gold_empty is not None:
                        meta["gold_empty"] = question.gold_empty
                    # 既定の書き方では項目を変えず、過去の記録と突き合わせられるようにする。
                    if blank_style != DEFAULT_BLANK_STYLE:
                        meta["blank_style"] = blank_style
                    item_id = (
                        f"{key_style}-{condition}-{seed}-{index}"
                        if include_style_in_id
                        else f"{condition}-{seed}-{index}"
                    )
                    if include_count_in_id:
                        item_id = f"k{count}-{item_id}"
                    items.append(
                        EvalItem(
                            item_id=item_id,
                            state=sample["state"],
                            question={
                                "type": "choice",
                                "instructions": INSTRUCTIONS,
                                "criteria": apply_blank_style(
                                    question.criteria, blank_style
                                ),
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
        sample_detail = next(
            (r.get("detail") for r in records if r.get("detail")), None
        )
        suffix = f" (失敗例: {sample_detail})" if sample_detail else ""
        raise ValueError(
            f"条件 {condition} に、推論に成功した記録がありません{suffix}。"
        )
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

    Raises:
        ValueError: 複数の `key_style` または候補数が混在している場合、または
            候補数を持つ記録と持たない記録が混在している場合。
    """
    counts = {
        r["meta"]["num_candidates"]
        for r in records
        if r.get("meta") and "num_candidates" in r["meta"]
    }
    has_count = sum(
        1 for r in records if r.get("meta") and "num_candidates" in r["meta"]
    )
    if counts and has_count != len(records):
        raise ValueError("候補数を持つ記録と持たない記録が混在しています。")
    if len(counts) > 1:
        raise ValueError(
            "複数の候補数が混在しています。group_by_candidate_count を使用してください。"
        )
    styles = {
        r["meta"]["key_style"]
        for r in records
        if r.get("meta") and "key_style" in r["meta"]
    }
    if len(styles) > 1:
        raise ValueError(
            "複数の key_style が混在しています。summarize_by_key_style を使用してください。"
        )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["meta"]["condition"], []).append(record)
    return {
        condition: summarize_condition(condition, grouped[condition])
        for condition in CONDITIONS
        if condition in grouped
    }


def summarize_by_key_style(
    records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, ConditionSummary]]:
    """記録を識別子形式と条件ごとに集計する。

    Args:
        records (Sequence[dict[str, Any]]): `meta["condition"]` を持つ記録。
            `meta["key_style"]` が無い記録は `DEFAULT_KEY_STYLE` として扱う。

    Returns:
        dict[str, dict[str, ConditionSummary]]: 識別子形式名から条件別集計への対応。
            `KEY_STYLES` の順に並べ、記録の無い形式は含めない。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        style = record.get("meta", {}).get("key_style", DEFAULT_KEY_STYLE)
        grouped.setdefault(style, []).append(record)
    ordered_styles = [style for style in KEY_STYLES if style in grouped]
    ordered_styles.extend(style for style in grouped if style not in KEY_STYLES)
    return {style: summarize_records(grouped[style]) for style in ordered_styles}


def group_by_candidate_count(
    records: Sequence[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """記録を候補数 K ごとに分ける。集計は、分けた記録ごとに行う。

    Args:
        records (Sequence[dict[str, Any]]): `meta["num_candidates"]` を持つ記録。

    Returns:
        dict[int, list[dict[str, Any]]]: 候補数から記録への対応。候補数の昇順に並べる。

    Raises:
        ValueError: `meta["num_candidates"]` が無い記録がある場合。
    """
    grouped: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        if "num_candidates" not in meta:
            raise ValueError("記録に meta['num_candidates'] がありません。")
        grouped.setdefault(meta["num_candidates"], []).append(record)
    return dict(sorted(grouped.items()))


@dataclass(frozen=True)
class PermutationSummary:
    """候補の順序を入れ替えたときの確率の変動の集計結果。

    変動は、同じ候補について、元の並びの確率と入れ替えた並びの確率の差の絶対値である。
    入れ替えた並び同士は比べない。

    Attributes:
        count_questions (int): 集計に使った質問数 (元の並びと、入れ替えた並びがすべて成功した質問)。
        failed_questions (int): 推論の失敗または記録の不足で、集計から外した質問数。
        tolerance (float): 許容する変動。
        mean_delta (float): 全質問、全候補、全入れ替えにわたる変動の平均。合否の判定に使う。
        max_delta (float): 変動の最大。
        within_threshold_rate (float): 質問内の変動の最大が許容値以下だった質問の割合。
        argmax_flip_rate (float): 並びによって選んだ候補が変わった質問の割合。
        accuracy_range (float): 並びの種類ごとの正解率の、最大と最小の差。
        passed (bool): 変動の平均が許容値以下か。
    """

    count_questions: int
    failed_questions: int
    tolerance: float
    mean_delta: float
    max_delta: float
    within_threshold_rate: float
    argmax_flip_rate: float
    accuracy_range: float
    passed: bool


def build_permutation_items(
    items: Sequence[EvalItem], num_permutations: int = DEFAULT_NUM_PERMUTATIONS
) -> list[EvalItem]:
    """質問ごとに、候補の並びだけを変えた質問を作る。

    説明文と識別子の対応、State、正解は変えない。
    並びは `item_id` から決まり、同じ入力なら同じ並びになる。
    作る並びは互いに異なり、元の並びとも異なる。

    Args:
        items (Sequence[EvalItem]): 元の質問。`question["criteria"]` に 2 候補以上を持つ。
        num_permutations (int): 質問ごとに作る並びの数。1 以上。

    Returns:
        list[EvalItem]: 入れ替えた質問。`item_id` は `perm<番号>-<元の item_id>` で、番号は 1 から始まる。
            `meta` には元の `meta` に加えて `base_id` (元の `item_id`) と `permutation_index` を入れる。

    Raises:
        ValueError: `num_permutations` が 1 未満、候補が 2 件未満、作れる並びの数を超える、
            または元の質問の `item_id` が重複している場合。
    """
    if num_permutations < 1:
        raise ValueError(
            f"num_permutations は 1 以上にする必要があります: {num_permutations}。"
        )
    duplicated = [
        i for i, n in Counter(item.item_id for item in items).items() if n > 1
    ]
    if duplicated:
        raise ValueError(f"元の質問の item_id が重複しています: {duplicated}。")
    permuted: list[EvalItem] = []
    for item in items:
        criteria: dict[str, Any] = item.question["criteria"]
        keys = list(criteria)
        if len(keys) < 2:
            raise ValueError(
                f"候補が 2 件未満の質問は並べ替えられません: {item.item_id}。"
            )
        if math.factorial(len(keys)) - 1 < num_permutations:
            raise ValueError(
                f"{len(keys)} 候補では、元と異なる並びを {num_permutations} 通りは作れず並べ替えられません: "
                f"{item.item_id}。"
            )
        rng = random.Random(f"permutation-{item.item_id}")
        seen = {tuple(keys)}
        orders: list[list[str]] = []
        while len(orders) < num_permutations:
            order = list(keys)
            rng.shuffle(order)
            if tuple(order) in seen:
                continue
            seen.add(tuple(order))
            orders.append(order)
        for number, order in enumerate(orders, start=1):
            permuted.append(
                EvalItem(
                    item_id=f"perm{number}-{item.item_id}",
                    state=item.state,
                    question={
                        **item.question,
                        "criteria": {key: criteria[key] for key in order},
                    },
                    label=item.label,
                    meta={
                        **item.meta,
                        "base_id": item.item_id,
                        "permutation_index": number,
                    },
                )
            )
    return permuted


def summarize_permutation(
    records: Sequence[dict[str, Any]], tolerance: float = PERMUTATION_TOLERANCE
) -> PermutationSummary:
    """元の並びと入れ替えた並びの記録を、質問ごとに突き合わせて集計する。

    Args:
        records (Sequence[dict[str, Any]]): `meta["base_id"]` と `meta["permutation_index"]` を持つ記録。
            元の並びの記録は、`permutation_index` を 0 とする。
        tolerance (float): 許容する変動。

    Returns:
        PermutationSummary: 集計結果。元の並びと入れ替えた並びの記録が揃わない質問、
            または推論に失敗した記録を含む質問は、集計から外して `failed_questions` に数える。

    Raises:
        ValueError: 集計できる質問が 1 件も無い場合、並べ替えの情報 (`base_id`、`permutation_index`) が無い記録がある場合、
            同じ質問に元の並びの記録が複数ある場合、または同じ質問の記録の間で候補の集合が一致しない場合。
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        if "base_id" not in meta or "permutation_index" not in meta:
            raise ValueError(
                "記録に meta['base_id'] と meta['permutation_index'] がありません。"
            )
        groups.setdefault(meta["base_id"], []).append(record)

    deltas: list[float] = []
    question_max_deltas: list[float] = []
    flips: list[bool] = []
    outcomes_by_index: dict[int, list[bool]] = {}
    failed = 0
    for base_id, group in groups.items():
        originals = [r for r in group if r["meta"]["permutation_index"] == 0]
        if len(originals) > 1:
            raise ValueError(f"質問 {base_id} に元の並びの記録が複数あります。")
        original = originals[0] if originals else None
        if (
            original is None
            or len(group) < 2
            or any(r["status"] != "ok" for r in group)
        ):
            failed += 1
            continue
        original_probabilities = dict(
            zip(original["candidates"], original["probabilities"], strict=True)
        )
        question_deltas: list[float] = []
        for record in group:
            if set(record["candidates"]) != set(original_probabilities):
                raise ValueError(
                    f"質問 {base_id} の記録の間で候補の集合が一致しません。"
                )
            if record is original:
                continue
            question_deltas.extend(
                abs(probability - original_probabilities[name])
                for name, probability in zip(
                    record["candidates"], record["probabilities"], strict=True
                )
            )
        deltas.extend(question_deltas)
        question_max_deltas.append(max(question_deltas))
        flips.append(len({r["selected"] for r in group}) > 1)
        for record in group:
            outcomes_by_index.setdefault(
                record["meta"]["permutation_index"], []
            ).append(record["selected"] == record["label"])

    if not question_max_deltas:
        raise ValueError("並べ替えの比較ができる質問がありません。")
    accuracies = [sum(v) / len(v) for v in outcomes_by_index.values()]
    count = len(question_max_deltas)
    mean_delta = sum(deltas) / len(deltas)
    return PermutationSummary(
        count_questions=count,
        failed_questions=failed,
        tolerance=tolerance,
        mean_delta=mean_delta,
        max_delta=max(question_max_deltas),
        within_threshold_rate=sum(d <= tolerance for d in question_max_deltas) / count,
        argmax_flip_rate=sum(flips) / count,
        accuracy_range=max(accuracies) - min(accuracies),
        passed=mean_delta <= tolerance,
    )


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
    records = collect_with_progress(query, items)
    return items, records, summarize_records(records)


def run_key_style_diagnostic(
    query: QueryFn,
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    *,
    key_styles: Sequence[str] = KEY_STYLES,
    key_maps: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[
    list[EvalItem], list[dict[str, Any]], dict[str, dict[str, ConditionSummary]]
]:
    """識別子形式ごとの評価項目を作り、推論して、形式・条件ごとに集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        samples (Sequence[Mapping[str, Any]]): 発話。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        conditions (Sequence[str]): 測る条件。
        num_candidates (int): 候補数 (正解を含む)。
        key_styles (Sequence[str]): 評価する識別子形式の並び。
        key_maps (Mapping[str, Mapping[str, str]] | None): 任意の並列キー辞書。

    Returns:
        tuple: 評価項目、記録、識別子形式ごとの条件別集計。
    """
    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds,
        conditions,
        num_candidates,
        key_styles=key_styles,
        key_maps=key_maps,
    )
    records = collect_with_progress(query, items)
    return items, records, summarize_by_key_style(records)


def run_permutation_diagnostic(
    query: QueryFn,
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[str] = CONDITIONS,
    num_candidates: int | Sequence[int] = DEFAULT_NUM_CANDIDATES,
    num_permutations: int = DEFAULT_NUM_PERMUTATIONS,
    *,
    key_styles: Sequence[str] | None = None,
    blank_style: str = DEFAULT_BLANK_STYLE,
    tolerance: float = PERMUTATION_TOLERANCE,
) -> tuple[list[EvalItem], list[dict[str, Any]], PermutationSummary]:
    """元の並びと入れ替えた並びの質問を作り、推論して、確率の変動を集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        samples (Sequence[Mapping[str, Any]]): 発話。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seeds (Sequence[int]): 候補の選び方を変えるシード。
        conditions (Sequence[str]): 測る条件。
        num_candidates (int | Sequence[int]): 候補数 (正解を含む)。
        num_permutations (int): 質問ごとに試す、入れ替えた並びの数。
        key_styles (Sequence[str] | None): 評価する識別子形式の並び。
        blank_style (str): 空欄の候補の書き方。元の並びと入れ替えた並びの両方に適用する。
        tolerance (float): 許容する変動。

    Returns:
        tuple: 評価項目 (元の並びと入れ替えた並び)、記録、集計。
    """
    base_items = [
        replace(
            item, meta={**item.meta, "base_id": item.item_id, "permutation_index": 0}
        )
        for item in build_diagnostic_items(
            samples,
            descriptions,
            seeds,
            conditions,
            num_candidates,
            key_styles=key_styles,
            blank_style=blank_style,
        )
    ]
    items = [*base_items, *build_permutation_items(base_items, num_permutations)]
    records = collect_with_progress(query, items)
    return items, records, summarize_permutation(records, tolerance)


def format_permutation_summary(summary: PermutationSummary) -> str:
    """順序入れ替えの集計結果を、項目ごとの行に整形する。"""
    verdict = format_verdict(summary.passed)
    return "\n".join(
        [
            f"質問数 {summary.count_questions} (集計から外した質問 {summary.failed_questions})",
            (
                f"確率の変動の平均 {summary.mean_delta * 100:.3f}%"
                f" (許容 {summary.tolerance * 100:.2f}%: {verdict})、"
                f"最大 {summary.max_delta * 100:.3f}%"
            ),
            f"変動の最大が許容内の質問の割合 {_format_rate(summary.within_threshold_rate)}",
            f"選んだ候補が変わった質問の割合 {_format_rate(summary.argmax_flip_rate)}",
            f"並びごとの正解率の差 {summary.accuracy_range * 100:.2f}pt",
        ]
    )


def format_key_style_summaries(
    summaries_by_style: Mapping[str, Mapping[str, ConditionSummary]],
) -> str:
    """識別子形式ごとの集計結果を、形式見出し付きで表に整形する。"""
    return "\n\n".join(
        f"[{style}]\n{format_summaries(summaries)}"
        for style, summaries in summaries_by_style.items()
    )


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
    add_include_catch_all_argument(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    parser.add_argument(
        "--key-styles",
        nargs="+",
        choices=KEY_STYLES,
        default=None,
        help="並列キーセットの識別子形式。省略時は基準の snake_case のみを評価する。",
    )
    parser.add_argument(
        "--blank-style",
        choices=BLANK_STYLES,
        default=DEFAULT_BLANK_STYLE,
        help="説明文が空の候補の書き方。identifier は空欄のまま、split は語に区切った識別子、"
        "placeholder は識別子と定型文を送る。",
    )
    parser.add_argument("--num-candidates", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument(
        "--candidate-counts",
        type=int,
        nargs="+",
        default=None,
        help="候補数 K を変えて評価する (例: 8 16 32)。指定時は --num-candidates を無視する。",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=None,
        help="候補の順序を入れ替えた並びの数。指定時は、元の並びと比べた確率の変動を測る。",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="評価項目 (items.jsonl)、記録 (records.jsonl)、集計 (summary.json) の保存先。省略時は保存しない。",
    )
    return parser.parse_args(argv)


def _summarize_for_report(
    records: Sequence[dict[str, Any]], key_styles: Sequence[str] | None
) -> tuple[str, dict[str, Any]]:
    """記録を集計し、表示用の文字列と `summary.json` 用の辞書を返す。"""
    if key_styles is None:
        summaries = summarize_records(records)
        return format_summaries(summaries), {
            name: asdict(s) for name, s in summaries.items()
        }
    summaries_by_style = summarize_by_key_style(records)
    return format_key_style_summaries(summaries_by_style), {
        style: {name: asdict(s) for name, s in summaries.items()}
        for style, summaries in summaries_by_style.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、条件ごとの集計を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    samples, descriptions = load_samples(
        args.samples, include_catch_all=args.include_catch_all
    )
    query = http_query_fn(args.base_url, args.timeout)
    if args.permutations is not None:
        items, records, permutation_summary = run_permutation_diagnostic(
            query,
            samples,
            descriptions,
            args.seeds,
            args.conditions,
            args.num_candidates
            if args.candidate_counts is None
            else args.candidate_counts,
            args.permutations,
            key_styles=args.key_styles,
            blank_style=args.blank_style,
        )
        print(format_permutation_summary(permutation_summary))
        if args.output_dir is not None:
            save_outputs(args.output_dir, items, records, asdict(permutation_summary))
        return
    items = build_diagnostic_items(
        samples,
        descriptions,
        args.seeds,
        args.conditions,
        args.num_candidates if args.candidate_counts is None else args.candidate_counts,
        key_styles=args.key_styles,
        blank_style=args.blank_style,
    )
    records = collect_with_progress(query, items)
    if args.candidate_counts is None:
        text, summary_payload = _summarize_for_report(records, args.key_styles)
        print(text)
    else:
        sections: list[str] = []
        summary_payload = {}
        for count, group in group_by_candidate_count(records).items():
            text, payload = _summarize_for_report(group, args.key_styles)
            sections.append(f"[K={count}]\n{text}")
            summary_payload[f"K={count}"] = payload
        print("\n\n".join(sections))
    if args.output_dir is not None:
        save_outputs(args.output_dir, items, records, summary_payload)


if __name__ == "__main__":
    main()
