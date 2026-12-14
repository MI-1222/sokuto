"""Choice の診断用評価の問題 (Banking77-ja の発話、候補、条件) を組み立てるモジュール。

Banking77-ja の発話から、正解 1 件と不正解の候補を混ぜた Choice の質問を作る。
Choice の診断 (`eval.choice.choice_diagnostic`) のほか、OOD の評価 (`eval.ood`) と、
外部の実装との比較 (`eval.external`) が、発話の読み込みと質問の組み立てに使う。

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
受け皿を含めていた過去の記録を再現する場合は、`--include-catch-all` (`add_include_catch_all_argument`) を指定する。
同じ指定は、発話の読み込みを共有する OOD の評価 (`eval.ood.ood_near`、`eval.ood.ood_mid`、`eval.ood.ood_far`) にもある。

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
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data.identifier import RUST_WHITESPACE, resolve_choice_description
from eval.choice.choice_keysets import (
    DEFAULT_KEY_STYLE,
    KEY_STYLES,
    get_banking77_key_map,
    validate_key_map,
)
from eval.harness.collect_model_outputs import EvalItem

CONDITIONS: tuple[str, ...] = ("full", "none", "half", "symbol_full", "symbol_none")
"""診断の条件。定義の詳細はモジュールの docstring を参照。"""


DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
"""候補の選び方を変えるシードの既定値。"""


DEFAULT_NUM_CANDIDATES = 8
"""1 問あたりの候補数の既定値。正解 1 件と不正解の候補から成る。"""


DEFAULT_SAMPLES_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "benchmarks"
    / "banking77_ja_test.jsonl"
)
"""Banking77-ja のテスト発話の既定の場所。実行したディレクトリによらず、`train/data/benchmarks/` を指す。"""


INSTRUCTIONS = "顧客の問い合わせの意図を分類してください。"
"""全条件で共通の質問文。"""


CATCH_ALL_INTENT = "other_or_unsupported"
"""Banking77-ja の受け皿の意図。他のどの意図にも該当しない問い合わせを表し、既定で評価から除く。"""


INCLUDE_CATCH_ALL_OPTION = "--include-catch-all"
"""受け皿の意図を評価に含めるコマンドライン引数の名前。"""


SYMBOLS: tuple[str, ...] = (*string.ascii_uppercase, *(f"A{c}" for c in "ABCDEF"))
"""記号の識別子 (`A` から `Z`、続けて `AA` から `AF` の 32 個)。候補の並びの先頭から順に割り当てる。"""


BLANK_STYLES: tuple[str, ...] = ("identifier", "split", "placeholder")
"""説明文が空の候補の書き方の一覧。定義はモジュールの docstring を参照。"""


DEFAULT_BLANK_STYLE = "identifier"
"""空欄の候補の書き方の既定値。説明文を空欄のまま送る。"""


PLACEHOLDER_SUFFIX = " (説明なし)"
"""`placeholder` で、識別子の後ろに足す定型文。"""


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
