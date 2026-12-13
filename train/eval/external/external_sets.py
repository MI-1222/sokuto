"""他実装との比較に使う、日本語の Choice の問題セットのモジュール。

System One 互換の判定 API (sokuto、Laya、Clef 系など) に同じ問題を送るため、次の 3 つのセットを作る。

    - `e1`: MASSIVE ja の intent の 20 択。
      Laya の公称値のハーネス (`research/eval/laya_eval.py` の `build_suite`) と同じ作り方である。発話は日本語、指示文と候補は英語のため、Laya の公称値の再現の確認に使い、
      日本語の比較の主な値にはしない。
    - `e1-ja`: MASSIVE ja の intent の 20 択で、指示文と候補の説明文を日本語にしたもの。
      `e1` で使う先頭の行を除いた行から選ぶ。
    - `e2`: Banking77-ja の 8 択。診断用評価 (`eval.choice.choice_diagnostic`) の条件 `full`、シード 0 と同じ候補の選び方である。
      受け皿の意図 (`other_or_unsupported`) は、診断用評価の既定と同じく、発話と候補の両方から除く。
      配布モデルは、この意図の候補を正解でなくてもほぼ必ず選び、正解率と較正が歪むためである。

候補のキーは、既定で中立な ID (`o01`、`o02`、...) とし、ID は提示の位置の順に振る。
実装によっては候補のキーを並べ替えるため (Gemini Decision 1 は UTF-8 のバイト順にする)、
キーに意味のある名前を使うと、提示の順序を変えられない。`e1` だけは、公称値と同じにするため、ラベル名をキーにする。

順序の評価では、候補の並びを巡回シフトする。ID は位置に固定したまま、ID と説明文の対応を入れ替える。
`e2` は 8 通りのシフトで、すべての候補が全ての位置に 1 回ずつ来る。
`e1-ja` は、正解を先頭に置いた並びを基準に 5 通りのシフト (0、4、9、14、19) をかけ、正解を先頭、中ほど、末尾に置く。
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from eval.harness.collect_model_outputs import EvalItem

SetName = Literal["e1", "e1-ja", "e2"]
"""問題セットの名前。"""

SET_NAMES: tuple[str, ...] = ("e1", "e1-ja", "e2")
"""問題セットの名前の一覧。"""

KeyStyle = Literal["neutral", "label"]
"""候補のキーの付け方。`neutral` は位置の順の中立な ID、`label` はラベル名である。"""

KEY_STYLES: tuple[str, ...] = ("neutral", "label")
"""候補のキーの付け方の一覧。"""

MASSIVE_DATASET = "mteb/amazon_massive_intent"
"""MASSIVE の intent のデータセット (Hugging Face Hub)。Laya の公称値と同じである。"""

MASSIVE_CONFIG = "ja"
"""MASSIVE の日本語の設定名。"""

MASSIVE_SPLIT = "test"
"""MASSIVE の分割。"""

E1_SEED = 13
"""`e1` の乱数のシード。Laya の公称値と同じである。"""

E1_NUM_QUESTIONS = 100
"""`e1` の問題数。Laya の公称値と同じく、test の先頭から採る。"""

E1_NUM_OPTIONS = 20
"""`e1` と `e1-ja` の候補数 (正解を含む)。"""

E1_INSTRUCTIONS = "What is the user asking for in `utterance`?"
"""`e1` の指示文。Laya の公称値と同じである。"""

E1JA_SEED = 42
"""`e1-ja` の行と候補の選び方の乱数のシード。"""

E1JA_NUM_QUESTIONS = 300
"""`e1-ja` の問題数。"""

E1JA_SKIP_LEADING = E1_NUM_QUESTIONS
"""`e1-ja` で選ばない、test の先頭の行の数。`e1` と重ならないようにする。"""

E1JA_INSTRUCTIONS = "音声アシスタントへの依頼の意図を分類してください。"
"""`e1-ja` の指示文。"""

E1JA_ORDER_QUESTIONS = 100
"""`e1-ja` の順序の評価に使う問題数。`e1-ja` の問題の先頭から採る。"""

E1JA_SHIFTS: tuple[int, ...] = (0, 4, 9, 14, 19)
"""`e1-ja` の順序の評価の巡回シフトの幅。正解を先頭に置いた並びを基準とする。"""

E2_SEED = 0
"""`e2` の候補の選び方のシード。診断用評価の既定のシードの先頭と同じである。"""

E2_NUM_CANDIDATES = 8
"""`e2` の候補数 (正解を含む)。"""

E2_SHIFTS: tuple[int, ...] = tuple(range(E2_NUM_CANDIDATES))
"""`e2` の順序の評価の巡回シフトの幅。全ての位置を 1 回ずつ通る。"""


@dataclass(frozen=True)
class ChoiceProblem:
    """候補の提示の順序を持つ、Choice の問題。

    Attributes:
        problem_id (str): 問題の識別子。セットの中で一意とする。
        set_name (str): 問題セットの名前 (`SET_NAMES` のいずれか)。
        state (Any): 判断の材料。文字列かオブジェクト。
        instructions (str): 質問の指示文。
        options (tuple[tuple[str, str], ...]): 候補のラベルと説明文の組を、提示の順に並べたもの。
        gold_label (str): 正解の候補のラベル。`options` に含まれる。
        meta (dict[str, Any]): 出所などの付帯情報。評価項目の `meta` に引き継ぐ。
    """

    problem_id: str
    set_name: str
    state: Any
    instructions: str
    options: tuple[tuple[str, str], ...]
    gold_label: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        """候補のラベルの、提示の順の一覧。"""
        return [label for label, _ in self.options]

    @property
    def gold_position(self) -> int:
        """正解の候補の、提示の位置 (0 始まり)。"""
        return self.labels.index(self.gold_label)

    def to_eval_item(self, key_style: KeyStyle = "neutral") -> EvalItem:
        """API に送る評価項目に変換する。

        `question` は `type`、`instructions`、`criteria` を持ち、`criteria` はキーから説明文への対応を提示の順に並べる。
        `label` は正解のキーである。`meta` には問題の `meta` に加えて、`set`、`problem_id`、`key_style`、
        `option_labels` (提示の順のラベル)、`option_keys` (提示の順のキー)、`gold_position` を入れる。

        Args:
            key_style (KeyStyle): 候補のキーの付け方。

        Returns:
            EvalItem: 評価項目。識別子は `problem_id` である。

        Raises:
            ValueError: `key_style` が未知の場合。
        """
        if key_style not in KEY_STYLES:
            raise ValueError(f"未知のキーの付け方です: {key_style}。")
        labels = self.labels
        keys = neutral_keys(len(labels)) if key_style == "neutral" else labels
        criteria = {
            key: description
            for key, (_, description) in zip(keys, self.options, strict=True)
        }
        gold_position = self.gold_position
        return EvalItem(
            item_id=self.problem_id,
            state=self.state,
            question={
                "type": "choice",
                "instructions": self.instructions,
                "criteria": criteria,
            },
            label=keys[gold_position],
            meta={
                **self.meta,
                "set": self.set_name,
                "problem_id": self.problem_id,
                "key_style": key_style,
                "option_labels": labels,
                "option_keys": list(keys),
                "gold_position": gold_position,
            },
        )


def neutral_keys(count: int) -> list[str]:
    """位置の順の中立な候補の ID を作る。

    ID は `o` と 1 始まりの番号で、番号は 2 桁以上のゼロ埋めとする (`o01`、`o02`、...)。
    候補数が 100 以上なら、桁数を候補数に合わせる。同じ桁数のため、文字列の順と位置の順が一致する。

    Args:
        count (int): 候補数。1 以上。

    Returns:
        list[str]: ID の一覧。

    Raises:
        ValueError: `count` が 1 未満の場合。
    """
    if count < 1:
        raise ValueError(f"count は 1 以上にする必要があります: {count}。")
    width = max(2, len(str(count)))
    return [f"o{number:0{width}d}" for number in range(1, count + 1)]


def render_massive_label(key: str) -> str:
    """MASSIVE の意図のラベルを、Laya の公称値と同じ英語の候補の説明文にする。

    `_` を空白に、`.` を `: ` に置き換える。

    Args:
        key (str): 意図のラベル (`alarm_set` など)。

    Returns:
        str: 説明文 (`alarm set` など)。
    """
    return key.replace("_", " ").replace(".", ": ")


def build_e1_problems(
    rows: Sequence[Mapping[str, str]],
    num_questions: int = E1_NUM_QUESTIONS,
    num_options: int = E1_NUM_OPTIONS,
    seed: int = E1_SEED,
) -> list[ChoiceProblem]:
    """`e1` の問題を、Laya の公称値のハーネスと同じ手順で作る。

    ラベルは全行の `label_text` の集合を昇順に並べたものとする。乱数は 1 つの `random.Random(seed)` を全問題で使う。
    先頭の `num_questions` 行について、正解と、正解以外のラベルから `rng.sample` で選んだ `num_options - 1` 個を並べ、
    `rng.shuffle` で混ぜる。正解以外のラベルが足りない場合は、あるだけを使う (Laya と同じ)。
    State は `{"utterance": 発話}`、候補の説明文は `render_massive_label` の値である。

    Args:
        rows (Sequence[Mapping[str, str]]): MASSIVE ja の test の行。各行は `text` と `label_text` を持つ。
        num_questions (int): 問題数。1 以上。行が足りない場合は、全行を使う。
        num_options (int): 候補数 (正解を含む)。2 以上。
        seed (int): 乱数のシード。

    Returns:
        list[ChoiceProblem]: 行の順の問題。識別子は `e1-<行の添字 3 桁>`、`meta` は `row_index` を持つ。

    Raises:
        ValueError: `num_questions` が 1 未満、または `num_options` が 2 未満の場合。
    """
    _check_counts(num_questions=num_questions, num_options=num_options)
    labels = sorted({row["label_text"] for row in rows})
    rng = random.Random(seed)
    problems: list[ChoiceProblem] = []
    for row_index, row in enumerate(list(rows)[:num_questions]):
        gold = row["label_text"]
        pool = [label for label in labels if label != gold]
        keys = [gold, *rng.sample(pool, min(num_options - 1, len(pool)))]
        rng.shuffle(keys)
        problems.append(
            ChoiceProblem(
                problem_id=f"e1-{row_index:03d}",
                set_name="e1",
                state={"utterance": row["text"]},
                instructions=E1_INSTRUCTIONS,
                options=tuple((key, render_massive_label(key)) for key in keys),
                gold_label=gold,
                meta={"row_index": row_index},
            )
        )
    return problems


def build_e1ja_problems(
    rows: Sequence[Mapping[str, str]],
    descriptions: Mapping[str, str],
    num_questions: int = E1JA_NUM_QUESTIONS,
    num_options: int = E1_NUM_OPTIONS,
    seed: int = E1JA_SEED,
    skip_leading: int = E1JA_SKIP_LEADING,
) -> list[ChoiceProblem]:
    """`e1-ja` の問題を作る。

    1 つの `random.Random(seed)` で、先頭の `skip_leading` 行を除いた行から `num_questions` 行を `rng.sample` で選ぶ。
    選んだ順のまま、各行について正解と、正解以外のラベルから選んだ `num_options - 1` 個を並べ、`rng.shuffle` で混ぜる。
    ラベルは全行の `label_text` の集合を昇順に並べたものとする。State は発話の文字列、候補の説明文は日本語である。

    Args:
        rows (Sequence[Mapping[str, str]]): MASSIVE ja の test の行。各行は `text` と `label_text` を持つ。
        descriptions (Mapping[str, str]): ラベルから日本語の説明文への対応。全行のラベルを含む。
        num_questions (int): 問題数。1 以上。
        num_options (int): 候補数 (正解を含む)。2 以上。
        seed (int): 乱数のシード。
        skip_leading (int): 選ばない先頭の行の数。0 以上。

    Returns:
        list[ChoiceProblem]: 選んだ順の問題。識別子は `e1-ja-<行の添字 4 桁>`、`meta` は `row_index` を持つ。

    Raises:
        ValueError: 件数の引数が範囲外、選べる行が `num_questions` より少ない、
            正解以外のラベルが `num_options - 1` より少ない、または説明文の無いラベルがある場合。
    """
    _check_counts(num_questions=num_questions, num_options=num_options)
    if skip_leading < 0:
        raise ValueError(
            f"skip_leading は 0 以上にする必要があります: {skip_leading}。"
        )
    labels = sorted({row["label_text"] for row in rows})
    missing = [label for label in labels if label not in descriptions]
    if missing:
        raise ValueError(f"説明文の無いラベルがあります: {missing}。")
    if len(labels) - 1 < num_options - 1:
        raise ValueError(
            f"正解以外のラベルが足りません: 必要 {num_options - 1} 個、有る {len(labels) - 1} 個。"
        )
    candidates = range(skip_leading, len(rows))
    if len(candidates) < num_questions:
        raise ValueError(
            f"選べる行が足りません: 必要 {num_questions} 行、有る {len(candidates)} 行。"
        )
    rng = random.Random(seed)
    problems: list[ChoiceProblem] = []
    for row_index in rng.sample(candidates, num_questions):
        row = rows[row_index]
        gold = row["label_text"]
        pool = [label for label in labels if label != gold]
        keys = [gold, *rng.sample(pool, num_options - 1)]
        rng.shuffle(keys)
        problems.append(
            ChoiceProblem(
                problem_id=f"e1-ja-{row_index:04d}",
                set_name="e1-ja",
                state=row["text"],
                instructions=E1JA_INSTRUCTIONS,
                options=tuple((key, descriptions[key]) for key in keys),
                gold_label=gold,
                meta={"row_index": row_index},
            )
        )
    return problems


def build_e2_problems(
    samples: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    seed: int = E2_SEED,
    num_candidates: int = E2_NUM_CANDIDATES,
) -> list[ChoiceProblem]:
    """`e2` の問題を、診断用評価の条件 `full` と同じ候補の選び方で作る。

    候補は `eval.choice.choice_diagnostic.build_diagnostic_items` (条件 `full`、シードは `seed` だけ) の並びを使う。
    同じ発話とシードなら、診断用評価と同じ候補が同じ順に並ぶ。

    Args:
        samples (Sequence[Mapping[str, Any]]): Banking77-ja の発話。`sample_id`、`state`、`target` を持つ。
        descriptions (Mapping[str, str]): 意図名から説明文への対応。
        seed (int): 候補の選び方のシード。
        num_candidates (int): 候補数 (正解を含む)。2 以上。

    Returns:
        list[ChoiceProblem]: 発話の順の問題。識別子は `e2-<発話の添字 3 桁>`、`meta` は `sample_id` を持つ。

    Raises:
        ValueError: 候補数が範囲外、または候補が足りない場合。
    """
    from eval.choice.choice_diagnostic import INSTRUCTIONS, build_diagnostic_items

    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[seed],
        conditions=["full"],
        num_candidates=num_candidates,
    )
    problems: list[ChoiceProblem] = []
    for index, item in enumerate(items):
        criteria: dict[str, str] = item.question["criteria"]
        problems.append(
            ChoiceProblem(
                problem_id=f"e2-{index:03d}",
                set_name="e2",
                state=item.state,
                instructions=INSTRUCTIONS,
                options=tuple(criteria.items()),
                gold_label=str(item.label),
                meta={"sample_id": item.meta["sample_id"]},
            )
        )
    return problems


def rotate_gold_to_front(problem: ChoiceProblem) -> ChoiceProblem:
    """候補の巡回の順を保ったまま、正解が先頭に来るように並びを回す。

    Args:
        problem (ChoiceProblem): 元の問題。

    Returns:
        ChoiceProblem: 並びだけを変えた問題。識別子と `meta` は変えない。
    """
    position = problem.gold_position
    options = problem.options[position:] + problem.options[:position]
    return replace(problem, options=options)


def cyclic_shift(problem: ChoiceProblem, shift: int) -> ChoiceProblem:
    """候補の並びを `shift` 個だけ後ろへ巡回シフトする。

    位置 `p` の候補を、位置 `(p + shift) mod K` へ移す。

    Args:
        problem (ChoiceProblem): 元の問題。
        shift (int): シフトの幅。0 以上、候補数 K 未満。

    Returns:
        ChoiceProblem: 識別子を `<元の識別子>-r<幅 2 桁>` とした問題。`meta` に `base_problem_id` と `shift` を足す。

    Raises:
        ValueError: `shift` が範囲外の場合。
    """
    count = len(problem.options)
    if not 0 <= shift < count:
        raise ValueError(
            f"shift は 0 以上、候補数 {count} 未満にする必要があります: {shift}。"
        )
    options = problem.options[count - shift :] + problem.options[: count - shift]
    return replace(
        problem,
        problem_id=f"{problem.problem_id}-r{shift:02d}",
        options=options,
        meta={**problem.meta, "base_problem_id": problem.problem_id, "shift": shift},
    )


def build_order_problems(
    problems: Sequence[ChoiceProblem],
    shifts: Sequence[int],
    *,
    gold_first: bool,
) -> list[ChoiceProblem]:
    """問題ごとに、巡回シフトした並びの問題を作る。

    Args:
        problems (Sequence[ChoiceProblem]): 元の問題。
        shifts (Sequence[int]): シフトの幅の一覧。空でなく、重複しない。
        gold_first (bool): 真なら、シフトの前に `rotate_gold_to_front` で正解を先頭に置く。

    Returns:
        list[ChoiceProblem]: 問題の順、その中でシフトの順に並べた問題。

    Raises:
        ValueError: `shifts` が空、重複がある、または範囲外の値を含む場合。
    """
    if not shifts:
        raise ValueError("shifts が空です。")
    if len(set(shifts)) != len(shifts):
        raise ValueError(f"shifts に重複があります: {list(shifts)}。")
    shifted: list[ChoiceProblem] = []
    for problem in problems:
        base = rotate_gold_to_front(problem) if gold_first else problem
        shifted.extend(cyclic_shift(base, shift) for shift in shifts)
    return shifted


def _check_counts(*, num_questions: int, num_options: int) -> None:
    """問題数と候補数の下限を検証する。

    Raises:
        ValueError: `num_questions` が 1 未満、または `num_options` が 2 未満の場合。
    """
    if num_questions < 1:
        raise ValueError(
            f"num_questions は 1 以上にする必要があります: {num_questions}。"
        )
    if num_options < 2:
        raise ValueError(f"num_options は 2 以上にする必要があります: {num_options}。")


def load_massive_rows() -> list[dict[str, str]]:
    """MASSIVE ja の test を、Hugging Face のデータセットから読み込む。

    Returns:
        list[dict[str, str]]: データセットの順の行。各行は `text` と `label_text` を持つ。
    """
    from datasets import load_dataset

    dataset = load_dataset(MASSIVE_DATASET, MASSIVE_CONFIG, split=MASSIVE_SPLIT)
    return [
        {"text": str(row["text"]), "label_text": str(row["label_text"])}
        for row in dataset
    ]


def load_massive_descriptions() -> dict[str, str]:
    """MASSIVE の意図の日本語の説明文を返す。

    説明文は、Mid-OOD の評価 (`eval.ood.ood_mid`) と同じ `HierarchicalMapping.massive()` の定義である。

    Returns:
        dict[str, str]: 意図のラベルから説明文への対応。
    """
    from data.hierarchical import HierarchicalMapping

    return dict(HierarchicalMapping.massive().fine_criteria)


def load_banking77_ja(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Banking77-ja の発話と説明文を、受け皿の意図を除いて読み込む。

    Args:
        path (Path): 発話の JSONL。

    Returns:
        tuple[list[dict[str, Any]], dict[str, str]]: 発話の一覧と、意図名から説明文への対応。
    """
    from eval.choice.choice_diagnostic import load_samples

    return load_samples(path)
