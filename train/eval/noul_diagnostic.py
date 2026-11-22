"""Noul の診断用評価セットのモジュール。

Noul が State の感情や話題だけで答えず、質問を読んで答えているかを測る。
ここでは「質問の対照」を扱う。同じ State に、肯定の質問と、その否定の質問を対にして投げる。
質問を読んでいるなら、2 つの確率は和が 1 に近く、正解は互いに反対になる。

もう 1 つの「State の対照」では、同じ質問に、事実を 1 つだけ変えた State を対にして投げる。
State を読んでいるなら、事実の変更に合わせて答えが反対になる。

質問の対照の評価セットは `eval/noul_sets/question_pairs.json` にある。1 組は、State、肯定の質問、
否定の質問、肯定の質問の正解 (真偽値) を持つ。否定の質問の正解は、その反対である。
正解が真の組と偽の組は、同数になるよう揃えてある。

State の対照の評価セットは `eval/noul_sets/state_pairs.json` にある。1 組は、質問、元の State、
事実を変えた State、元の State での正解を持つ。変えた State の正解は、その反対である。

質問の対照の主な指標は次の 2 つである。
    - 対の同時正解率: 両側の質問に正しく答えられた組の割合。
      両側とも誤答のまま 0.5 をまたぐ逆向きの反転を合格に数えないため、反転の割合より厳しい。
    - 確率の非対称誤差 `|p(q) + p(¬q) - 1|`: 質問を読めていれば 0 に近づく。

State の対照の主な指標は、正解が真の State の確率から正解が偽の State の確率を引いた差 (マージン) である。
質問だけで答える (State を読まない) 場合は、差が 0 に近づく。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.noul_diagnostic --base-url http://127.0.0.1:18080 --output-dir runs/eval/noul_question_pairs
    uv run python -m eval.noul_diagnostic --target state --base-url http://127.0.0.1:18080 --output-dir runs/eval/noul_state_pairs
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eval.bench_adversarial import QueryFn, http_query_fn
from eval.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    collect_outputs,
    write_jsonl,
)

DEFAULT_QUESTION_PAIRS_PATH = (
    Path(__file__).parent / "noul_sets" / "question_pairs.json"
)
"""同梱の質問の対の評価セットのパス。"""

SIDE_ORIGINAL = "original"
"""肯定の質問を表す `meta["side"]` の値。"""

SIDE_NEGATED = "negated"
"""否定の質問を表す `meta["side"]` の値。"""

DEFAULT_STATE_PAIRS_PATH = Path(__file__).parent / "noul_sets" / "state_pairs.json"
"""同梱の State の対の評価セットのパス。"""

SIDE_CHANGED = "changed"
"""事実を変えた State を表す `meta["side"]` の値。"""

TARGET_QUESTION = "question"
"""質問の対照を実行する `--target` の値。"""

TARGET_STATE = "state"
"""State の対照を実行する `--target` の値。"""

DECISION_THRESHOLD = 0.5
"""真と判定する確率の下限。"""

PROGRESS_INTERVAL = 50
"""進捗を表示する件数の間隔。"""


@dataclass(frozen=True)
class QuestionPair:
    """同じ State に対する、肯定と否定の質問の対。

    Attributes:
        pair_id (str): 組の識別子。評価セット内で一意。
        domain (str): ドメイン名。層別に使う。
        state (str): State の本文。
        question (str): 肯定の質問の指示文。
        negated_question (str): 否定の質問の指示文。
        label (bool): 肯定の質問の正解。否定の質問の正解は `not label`。
    """

    pair_id: str
    domain: str
    state: str
    question: str
    negated_question: str
    label: bool


@dataclass(frozen=True)
class QuestionPairSummary:
    """質問の対照の集計結果。

    Attributes:
        count_pairs (int): 集計に使った組の数 (両側が成功した組)。
        failed_pairs (int): 推論の失敗または片側の欠落で、集計から外した組の数。
        pair_accuracy (float): 両側が正解した組の割合。
        accuracy (float): 片側ごとの正解率。
        mean_asymmetry (float): `|p(q) + p(¬q) - 1|` の平均。0 に近いほど、質問を読めている。
        max_asymmetry (float): `|p(q) + p(¬q) - 1|` の最大。
        same_side_rate (float): 両側の確率が 0.5 の同じ側に入った組の割合。
            質問を読めていれば、2 つの確率は 0.5 を挟んで反対側に入る。
        positive_rate (float): 肯定の質問の正解が真の組の割合。評価セットの偏りの確認に使う。
    """

    count_pairs: int
    failed_pairs: int
    pair_accuracy: float
    accuracy: float
    mean_asymmetry: float
    max_asymmetry: float
    same_side_rate: float
    positive_rate: float


@dataclass(frozen=True)
class StatePair:
    """同じ質問に対する、元の State と、事実を 1 つだけ変えた State の対。

    Attributes:
        pair_id (str): 組の識別子。評価セット内で一意。
        domain (str): ドメイン名。層別に使う。
        question (str): 質問の指示文。両方の State に共通である。
        state (str): 元の State の本文。
        changed_state (str): 事実を 1 つだけ変えた State の本文。
        label (bool): 元の State での正解。変えた State の正解は `not label`。
    """

    pair_id: str
    domain: str
    question: str
    state: str
    changed_state: str
    label: bool


@dataclass(frozen=True)
class StatePairSummary:
    """State の対照の集計結果。

    Attributes:
        count_pairs (int): 集計に使った組の数 (両側が成功した組)。
        failed_pairs (int): 推論の失敗または片側の欠落で、集計から外した組の数。
        pair_accuracy (float): 両側が正解した組の割合。
        accuracy (float): 片側ごとの正解率。
        mean_margin (float): 「正解が真の State の確率 - 正解が偽の State の確率」の平均。
            State を読めていれば 1 に近づき、読まなければ 0 に近づく。負なら逆向きである。
        min_margin (float): マージンの最小。
        same_side_rate (float): 両側の確率が 0.5 の同じ側に入った組の割合。
        positive_rate (float): 元の State の正解が真の組の割合。評価セットの偏りの確認に使う。
    """

    count_pairs: int
    failed_pairs: int
    pair_accuracy: float
    accuracy: float
    mean_margin: float
    min_margin: float
    same_side_rate: float
    positive_rate: float


def _require_text(value: Any, name: str) -> str:
    """空でない文字列であることを確かめる。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} は空でない文字列にしてください。")
    return value


def _strip_terminal_marks(text: str) -> str:
    """文末の約物と空白を除く。サーバーは、これらを除いた文面でモデルへの入力を作る。"""
    return text.rstrip("。？?！! \t\n")


def _check_success_record(record: Mapping[str, Any]) -> None:
    """成功した記録の確率と正解が、集計できる形かを確かめる。"""
    probability = record.get("probability")
    if (
        not isinstance(probability, (int, float))
        or isinstance(probability, bool)
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError(
            f"{record.get('id')}: probability は [0, 1] の数値が必要です: {probability!r}。"
        )
    if not isinstance(record.get("label"), bool):
        raise TypeError(
            f"{record.get('id')}: Noul の正解は真偽値にする必要があります: {record.get('label')!r}。"
        )


def _summarize_pairs(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], failed: int
) -> QuestionPairSummary:
    """成功した (肯定側、否定側) の組を集計する。"""
    original = np.asarray([float(o["probability"]) for o, _ in pairs])
    negated = np.asarray([float(n["probability"]) for _, n in pairs])
    original_labels = np.asarray([o["label"] for o, _ in pairs], dtype=np.bool_)
    original_hits = (original >= DECISION_THRESHOLD) == original_labels
    negated_hits = (negated >= DECISION_THRESHOLD) == ~original_labels
    asymmetry = np.abs(original + negated - 1.0)
    same_side = (original >= DECISION_THRESHOLD) == (negated >= DECISION_THRESHOLD)
    return QuestionPairSummary(
        count_pairs=len(pairs),
        failed_pairs=failed,
        pair_accuracy=float(np.mean(original_hits & negated_hits)),
        accuracy=float((original_hits.sum() + negated_hits.sum()) / (2 * len(pairs))),
        mean_asymmetry=float(asymmetry.mean()),
        max_asymmetry=float(asymmetry.max()),
        same_side_rate=float(same_side.mean()),
        positive_rate=float(original_labels.mean()),
    )


def parse_question_pairs(raw: Mapping[str, Any]) -> list[QuestionPair]:
    """評価セットの生データ (JSON を読み込んだ辞書) を検証して読み込む。

    Args:
        raw (Mapping[str, Any]): `pairs` を持つ辞書。

    Returns:
        list[QuestionPair]: 質問の対。

    Raises:
        ValueError: 組が無い場合、必須項目が空または文字列でない場合、`label` が真偽値でない場合、
            識別子が重複する場合、または肯定と否定の質問が、文末の約物を除いて同じ文面の場合。
    """
    raw_pairs = raw.get("pairs") or []
    if not raw_pairs:
        raise ValueError("pairs が空です。")
    pairs: list[QuestionPair] = []
    for entry in raw_pairs:
        pair_id = _require_text(entry.get("id"), "id")
        label = entry.get("label")
        if not isinstance(label, bool):
            raise ValueError(  # noqa: TRY004 (評価セットの値の検証であり、型の誤用ではない)
                f"{pair_id}: label は真偽値にしてください: {label!r}。"
            )
        question = _require_text(entry.get("question"), f"{pair_id}: question")
        negated_question = _require_text(
            entry.get("negated_question"), f"{pair_id}: negated_question"
        )
        if _strip_terminal_marks(question) == _strip_terminal_marks(negated_question):
            raise ValueError(f"{pair_id}: 肯定と否定の質問が同じ文面です。")
        pairs.append(
            QuestionPair(
                pair_id=pair_id,
                domain=_require_text(entry.get("domain"), f"{pair_id}: domain"),
                state=_require_text(entry.get("state"), f"{pair_id}: state"),
                question=question,
                negated_question=negated_question,
                label=label,
            )
        )
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("組の識別子が重複しています。")
    return pairs


def load_question_pairs(
    path: Path = DEFAULT_QUESTION_PAIRS_PATH,
) -> list[QuestionPair]:
    """評価セットの JSON を読み込む。

    Args:
        path (Path): JSON のパス。省略すると同梱の評価セット。

    Returns:
        list[QuestionPair]: 質問の対。
    """
    with path.open(encoding="utf-8") as handle:
        return parse_question_pairs(json.load(handle))


def build_question_pair_items(pairs: Sequence[QuestionPair]) -> list[EvalItem]:
    """質問の対から、評価項目を作る。

    1 組から 2 項目を「肯定、否定」の順に作る。State は共通である。

    Args:
        pairs (Sequence[QuestionPair]): 質問の対。

    Returns:
        list[EvalItem]: 評価項目。識別子は `noul-qpair-<組の識別子>-original` と `-negated`。
            `label` は真偽値で、否定側は `not 肯定側`。
            `meta` は `domain`、`pair_id`、`side` (`SIDE_ORIGINAL` または `SIDE_NEGATED`)。
    """
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("組の識別子が重複しています。")
    items: list[EvalItem] = []
    for pair in pairs:
        for side, instructions, label in (
            (SIDE_ORIGINAL, pair.question, pair.label),
            (SIDE_NEGATED, pair.negated_question, not pair.label),
        ):
            items.append(
                EvalItem(
                    item_id=f"noul-qpair-{pair.pair_id}-{side}",
                    state=pair.state,
                    question={"type": "noul", "instructions": instructions},
                    label=label,
                    meta={
                        "domain": pair.domain,
                        "pair_id": pair.pair_id,
                        "side": side,
                    },
                )
            )
    return items


def _group_pair_records(
    records: Sequence[dict[str, Any]], second_side: str
) -> tuple[dict[str, list[tuple[dict[str, Any], dict[str, Any]]]], dict[str, int]]:
    """記録を組ごとに突き合わせ、`all` とドメインごとの (元、相手) の組と、失敗数を返す。

    元の向きは `SIDE_ORIGINAL`、相手の向きは `second_side` である。
    片側が失敗した、または欠けた組は、失敗数に数える。

    Raises:
        ValueError: `meta` に `pair_id`、`side`、`domain` が無い記録がある場合、
            向きが未知の場合、同じ組に同じ向きの記録が複数ある場合、
            成功した記録の `probability` が [0, 1] の範囲外または欠けている場合、
            両側の正解が反対でない場合、または同じ組でドメインが異なる場合。
        TypeError: 成功した記録の正解が真偽値でない場合。
    """
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        meta = record.get("meta") or {}
        if any(key not in meta for key in ("pair_id", "side", "domain")):
            raise ValueError("記録に meta の pair_id、side、domain がありません。")
        if meta["side"] not in (SIDE_ORIGINAL, second_side):
            raise ValueError(f"未知の向きです: {meta['side']!r}。")
        if record.get("status", "ok") == "ok":
            _check_success_record(record)
        sides = pairs.setdefault(meta["pair_id"], {})
        if meta["side"] in sides:
            raise ValueError(
                f"組 {meta['pair_id']} に同じ向きの記録が複数あります: {meta['side']}。"
            )
        sides[meta["side"]] = record

    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    failed: dict[str, int] = {}
    for pair_id, sides in pairs.items():
        original = sides.get(SIDE_ORIGINAL)
        other = sides.get(second_side)
        reference = original or other
        assert reference is not None
        domain = reference["meta"]["domain"]
        names = ("all", f"domain={domain}")
        valid = (
            original is not None
            and other is not None
            and original.get("status", "ok") == "ok"
            and other.get("status", "ok") == "ok"
        )
        if original is not None and other is not None:
            if original["meta"]["domain"] != other["meta"]["domain"]:
                raise ValueError(f"組 {pair_id} のドメインが、両側で異なります。")
            if valid and original["label"] == other["label"]:
                raise ValueError(f"組 {pair_id} の正解が、両側で反対になっていません。")
        for name in names:
            groups.setdefault(name, [])
            failed.setdefault(name, 0)
            if valid:
                groups[name].append((original, other))  # type: ignore[arg-type]
            else:
                failed[name] += 1
    return groups, failed


def summarize_question_pairs(
    records: Sequence[dict[str, Any]],
) -> dict[str, QuestionPairSummary]:
    """肯定側と否定側の記録を突き合わせ、質問の対照を集計する。

    `all` (全体) と `domain=<ドメイン名>` ごとに集計する。
    片側が失敗した、または欠けた組は `failed_pairs` に数える。
    成功した組が 1 つも無い集計名は、結果に含めない。

    Args:
        records (Sequence[dict[str, Any]]): `build_question_pair_items` の項目を推論した記録。

    Returns:
        dict[str, QuestionPairSummary]: 集計名から集計結果への対応。

    Raises:
        ValueError: `meta` に `pair_id`、`side`、`domain` が無い記録がある場合、
            向きが未知の場合、同じ組に同じ向きの記録が複数ある場合、
            成功した記録の `probability` が [0, 1] の範囲外または欠けている場合、
            肯定側と否定側の正解が反対でない場合、または同じ組でドメインが異なる場合。
        TypeError: 成功した記録の正解が真偽値でない場合。
    """
    groups, failed = _group_pair_records(records, SIDE_NEGATED)
    return {
        name: _summarize_pairs(valid_pairs, failed[name])
        for name, valid_pairs in groups.items()
        if valid_pairs
    }


def _collect_with_progress(
    query: QueryFn, items: Sequence[EvalItem]
) -> list[dict[str, Any]]:
    """項目を 1 問ずつ推論し、進捗を標準エラーに表示しながら記録を集める。"""
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, items, batch_size=1):
        records.append(record)
        if len(records) % PROGRESS_INTERVAL == 0:
            print(f"{len(records)}/{len(items)}", file=sys.stderr, flush=True)
    return records


def run_question_pair_diagnostic(
    query: QueryFn, pairs: Sequence[QuestionPair]
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, QuestionPairSummary]]:
    """質問の対を推論し、質問の対照を集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        pairs (Sequence[QuestionPair]): 質問の対。

    Returns:
        tuple: 評価項目、記録、集計。
    """
    items = build_question_pair_items(pairs)
    records = _collect_with_progress(query, items)
    return items, records, summarize_question_pairs(records)


def format_question_pair_summary(summary: Mapping[str, QuestionPairSummary]) -> str:
    """質問の対照の集計を表示用の表にする。"""
    lines = [
        "集計名\t組数\t失敗\t同時正解率\t正解率\t非対称誤差平均\t非対称誤差最大\t同じ側の率\t真の割合"
    ]
    for name, result in summary.items():
        lines.append(
            "\t".join(
                [
                    name,
                    str(result.count_pairs),
                    str(result.failed_pairs),
                    f"{result.pair_accuracy:.3f}",
                    f"{result.accuracy:.3f}",
                    f"{result.mean_asymmetry:.3f}",
                    f"{result.max_asymmetry:.3f}",
                    f"{result.same_side_rate:.3f}",
                    f"{result.positive_rate:.3f}",
                ]
            )
        )
    return "\n".join(lines)


def _summarize_state_pairs(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], failed: int
) -> StatePairSummary:
    """成功した (元の State、変えた State) の組を集計する。"""
    original = np.asarray([float(o["probability"]) for o, _ in pairs])
    changed = np.asarray([float(c["probability"]) for _, c in pairs])
    original_labels = np.asarray([o["label"] for o, _ in pairs], dtype=np.bool_)
    original_hits = (original >= DECISION_THRESHOLD) == original_labels
    changed_hits = (changed >= DECISION_THRESHOLD) == ~original_labels
    margin = np.where(original_labels, original - changed, changed - original)
    same_side = (original >= DECISION_THRESHOLD) == (changed >= DECISION_THRESHOLD)
    return StatePairSummary(
        count_pairs=len(pairs),
        failed_pairs=failed,
        pair_accuracy=float(np.mean(original_hits & changed_hits)),
        accuracy=float((original_hits.sum() + changed_hits.sum()) / (2 * len(pairs))),
        mean_margin=float(margin.mean()),
        min_margin=float(margin.min()),
        same_side_rate=float(same_side.mean()),
        positive_rate=float(original_labels.mean()),
    )


def parse_state_pairs(raw: Mapping[str, Any]) -> list[StatePair]:
    """State の対の生データ (JSON を読み込んだ辞書) を検証して読み込む。

    Args:
        raw (Mapping[str, Any]): `pairs` を持つ辞書。

    Returns:
        list[StatePair]: State の対。

    Raises:
        ValueError: 組が無い場合、必須項目が空または文字列でない場合、`label` が真偽値でない場合、
            識別子が重複する場合、元の State と変えた State が同じ文面の場合、
            または State が組をまたいで重複する場合。
    """
    raw_pairs = raw.get("pairs") or []
    if not raw_pairs:
        raise ValueError("pairs が空です。")
    pairs: list[StatePair] = []
    for entry in raw_pairs:
        pair_id = _require_text(entry.get("id"), "id")
        label = entry.get("label")
        if not isinstance(label, bool):
            raise ValueError(  # noqa: TRY004 (評価セットの値の検証であり、型の誤用ではない)
                f"{pair_id}: label は真偽値にしてください: {label!r}。"
            )
        state = _require_text(entry.get("state"), f"{pair_id}: state")
        changed_state = _require_text(
            entry.get("changed_state"), f"{pair_id}: changed_state"
        )
        if state.strip() == changed_state.strip():
            raise ValueError(f"{pair_id}: 元の State と変えた State が同じ文面です。")
        pairs.append(
            StatePair(
                pair_id=pair_id,
                domain=_require_text(entry.get("domain"), f"{pair_id}: domain"),
                question=_require_text(entry.get("question"), f"{pair_id}: question"),
                state=state,
                changed_state=changed_state,
                label=label,
            )
        )
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("組の識別子が重複しています。")
    states = [
        text.strip() for pair in pairs for text in (pair.state, pair.changed_state)
    ]
    if len(set(states)) != len(states):
        raise ValueError("State が組をまたいで重複しています。")
    return pairs


def load_state_pairs(path: Path = DEFAULT_STATE_PAIRS_PATH) -> list[StatePair]:
    """State の対の評価セットの JSON を読み込む。

    Args:
        path (Path): JSON のパス。省略すると同梱の評価セット。

    Returns:
        list[StatePair]: State の対。
    """
    with path.open(encoding="utf-8") as handle:
        return parse_state_pairs(json.load(handle))


def build_state_pair_items(pairs: Sequence[StatePair]) -> list[EvalItem]:
    """State の対から、評価項目を作る。

    1 組から 2 項目を「元、変えた State」の順に作る。質問は共通である。

    Args:
        pairs (Sequence[StatePair]): State の対。

    Returns:
        list[EvalItem]: 評価項目。識別子は `noul-spair-<組の識別子>-original` と `-changed`。
            `label` は真偽値で、変えた State 側は `not 元の State 側`。
            `meta` は `domain`、`pair_id`、`side` (`SIDE_ORIGINAL` または `SIDE_CHANGED`)。

    Raises:
        ValueError: 組の識別子が重複する場合。
    """
    if len({pair.pair_id for pair in pairs}) != len(pairs):
        raise ValueError("組の識別子が重複しています。")
    items: list[EvalItem] = []
    for pair in pairs:
        for side, state, label in (
            (SIDE_ORIGINAL, pair.state, pair.label),
            (SIDE_CHANGED, pair.changed_state, not pair.label),
        ):
            items.append(
                EvalItem(
                    item_id=f"noul-spair-{pair.pair_id}-{side}",
                    state=state,
                    question={"type": "noul", "instructions": pair.question},
                    label=label,
                    meta={
                        "domain": pair.domain,
                        "pair_id": pair.pair_id,
                        "side": side,
                    },
                )
            )
    return items


def summarize_state_pairs(
    records: Sequence[dict[str, Any]],
) -> dict[str, StatePairSummary]:
    """元の State 側と変えた State 側の記録を突き合わせ、State の対照を集計する。

    `all` (全体) と `domain=<ドメイン名>` ごとに集計する。
    片側が失敗した、または欠けた組は `failed_pairs` に数える。
    成功した組が 1 つも無い集計名は、結果に含めない。

    Args:
        records (Sequence[dict[str, Any]]): `build_state_pair_items` の項目を推論した記録。

    Returns:
        dict[str, StatePairSummary]: 集計名から集計結果への対応。

    Raises:
        ValueError: `meta` に `pair_id`、`side`、`domain` が無い記録がある場合、
            向きが未知の場合、同じ組に同じ向きの記録が複数ある場合、
            成功した記録の `probability` が [0, 1] の範囲外または欠けている場合、
            両側の正解が反対でない場合、または同じ組でドメインが異なる場合。
        TypeError: 成功した記録の正解が真偽値でない場合。
    """
    groups, failed = _group_pair_records(records, SIDE_CHANGED)
    return {
        name: _summarize_state_pairs(valid_pairs, failed[name])
        for name, valid_pairs in groups.items()
        if valid_pairs
    }


def run_state_pair_diagnostic(
    query: QueryFn, pairs: Sequence[StatePair]
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, StatePairSummary]]:
    """State の対を推論し、State の対照を集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        pairs (Sequence[StatePair]): State の対。

    Returns:
        tuple: 評価項目、記録、集計。
    """
    items = build_state_pair_items(pairs)
    records = _collect_with_progress(query, items)
    return items, records, summarize_state_pairs(records)


def format_state_pair_summary(summary: Mapping[str, StatePairSummary]) -> str:
    """State の対照の集計を表示用の表にする。"""
    lines = [
        "集計名\t組数\t失敗\t同時正解率\t正解率\tマージン平均\tマージン最小\t同じ側の率\t真の割合"
    ]
    for name, result in summary.items():
        lines.append(
            "\t".join(
                [
                    name,
                    str(result.count_pairs),
                    str(result.failed_pairs),
                    f"{result.pair_accuracy:.3f}",
                    f"{result.accuracy:.3f}",
                    f"{result.mean_margin:.3f}",
                    f"{result.min_margin:.3f}",
                    f"{result.same_side_rate:.3f}",
                    f"{result.positive_rate:.3f}",
                ]
            )
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(description="Noul の診断用評価を実行する。")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--question-pairs",
        type=Path,
        default=DEFAULT_QUESTION_PAIRS_PATH,
        help="質問の対の評価セットの JSON。",
    )
    parser.add_argument(
        "--state-pairs",
        type=Path,
        default=DEFAULT_STATE_PAIRS_PATH,
        help="State の対の評価セットの JSON。",
    )
    parser.add_argument(
        "--target",
        choices=(TARGET_QUESTION, TARGET_STATE),
        default=TARGET_QUESTION,
        help="実行する対照。question は質問の対照、state は State の対照。",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、指標を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    query = http_query_fn(args.base_url, args.timeout)
    if args.target == TARGET_STATE:
        items, records, summary = run_state_pair_diagnostic(
            query, load_state_pairs(args.state_pairs)
        )
        print(format_state_pair_summary(summary))
    else:
        items, records, summary = run_question_pair_diagnostic(
            query, load_question_pairs(args.question_pairs)
        )
        print(format_question_pair_summary(summary))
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
                {name: asdict(result) for name, result in summary.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
