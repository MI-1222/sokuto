"""他実装との比較に使う問題セットのユニットテスト。"""

import hashlib
import json
import random
from typing import Any

import pytest

from eval.choice.choice_diagnostic import INSTRUCTIONS, build_diagnostic_items
from eval.external.external_sets import (
    E1_INSTRUCTIONS,
    E1JA_INSTRUCTIONS,
    E2_SHIFTS,
    ChoiceProblem,
    build_e1_problems,
    build_e1ja_problems,
    build_e2_problems,
    build_order_problems,
    cyclic_shift,
    load_massive_rows,
    neutral_keys,
    render_massive_label,
    rotate_gold_to_front,
)

SYNTHETIC_MASSIVE_ROWS: list[dict[str, str]] = [
    {"text": "朝七時に起こして", "label_text": "alarm_set"},
    {"text": "音楽をかけて", "label_text": "play_music"},
    {"text": "明日の天気は", "label_text": "weather_query"},
    {"text": "電気をつけて", "label_text": "iot_hue_lighton"},
    {"text": "アラームを確認して", "label_text": "alarm_query"},
    {"text": "富士山の高さは", "label_text": "qa_factoid"},
]
"""Laya の手順との一致を確かめる、合成の MASSIVE の行。"""

LAYA_REFERENCE_OPTIONS: list[tuple[list[str], int]] = [
    (["qa_factoid", "alarm_set", "weather_query", "play_music"], 1),
    (["iot_hue_lighton", "weather_query", "play_music", "alarm_set"], 2),
    (["iot_hue_lighton", "qa_factoid", "weather_query", "alarm_set"], 2),
    (["alarm_query", "weather_query", "iot_hue_lighton", "alarm_set"], 2),
]
"""Laya の `research/eval/laya_eval.py` の `build_suite` (0.5.12) の手順で、上の行から作った候補と正解の位置。

引数は `per_lang=4`、`n_opts=4`、`seed=13` である。
"""

LAYA_MASSIVE_JA_E1_SHA256 = (
    "19c1b4022ebe0042de8974dee1e35b06ea017a610193c4ed84537a66b7c59c60"
)
"""Laya の `build_suite` の手順で MASSIVE ja の test から作った 100 問の、State、候補、正解の位置の SHA-256。

`[{"state": ..., "criteria": ..., "gold": ...}, ...]` を、`ensure_ascii=False`、区切り `(",", ":")` で JSON にした値である。
"""

JAPANESE_DESCRIPTIONS: dict[str, str] = {
    label: f"{label} の説明。"
    for label in sorted({row["label_text"] for row in SYNTHETIC_MASSIVE_ROWS})
}
"""合成の行のラベルに対応する、日本語の説明文。"""


def make_problem(labels: list[str], gold: str) -> ChoiceProblem:
    """ラベルの並びから、説明文がラベルの大文字である問題を作る。"""
    return ChoiceProblem(
        problem_id="p",
        set_name="e2",
        state="状態",
        instructions="指示。",
        options=tuple((label, label.upper()) for label in labels),
        gold_label=gold,
        meta={"source": "test"},
    )


class TestNeutralKeys:
    """`neutral_keys` のテスト。"""

    @pytest.mark.parametrize(
        ("count", "first", "last", "length"),
        [
            (1, "o01", "o01", 1),
            (8, "o01", "o08", 8),
            (99, "o01", "o99", 99),
            (100, "o001", "o100", 100),
        ],
        ids=["single", "eight", "two_digits_max", "three_digits"],
    )
    def test_pads_numbers(self, count: int, first: str, last: str, length: int) -> None:
        """番号を 2 桁以上でゼロ埋めし、文字列の順と位置の順が一致することを確かめる。"""
        keys = neutral_keys(count)
        assert (keys[0], keys[-1], len(keys)) == (first, last, length)
        assert keys == sorted(keys)

    def test_rejects_zero(self) -> None:
        """候補数 0 を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            neutral_keys(0)


class TestRenderMassiveLabel:
    """`render_massive_label` のテスト。"""

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("alarm_set", "alarm set"),
            ("iot_hue_lightoff", "iot hue lightoff"),
            ("a.b_c", "a: b c"),
        ],
        ids=["underscore", "multiple_underscores", "dot"],
    )
    def test_replaces_separators(self, key: str, expected: str) -> None:
        """`_` を空白に、`.` を `: ` に置き換えることを確かめる。"""
        assert render_massive_label(key) == expected


class TestBuildE1Problems:
    """`build_e1_problems` のテスト。"""

    def test_matches_laya_reference(self) -> None:
        """Laya の手順で作った候補の並びと正解の位置に一致することを確かめる。"""
        problems = build_e1_problems(
            SYNTHETIC_MASSIVE_ROWS, num_questions=4, num_options=4, seed=13
        )
        assert [(p.labels, p.gold_position) for p in problems] == LAYA_REFERENCE_OPTIONS

    def test_item_matches_laya_question(self) -> None:
        """評価項目の State と質問が、Laya のハーネスの形と一致することを確かめる。"""
        problem = build_e1_problems(
            SYNTHETIC_MASSIVE_ROWS, num_questions=1, num_options=4, seed=13
        )[0]
        item = problem.to_eval_item("label")
        assert item.item_id == "e1-000"
        assert item.state == {"utterance": "朝七時に起こして"}
        assert item.question == {
            "type": "choice",
            "instructions": E1_INSTRUCTIONS,
            "criteria": {
                "qa_factoid": "qa factoid",
                "alarm_set": "alarm set",
                "weather_query": "weather query",
                "play_music": "play music",
            },
        }
        assert item.label == "alarm_set"
        assert problem.meta == {"row_index": 0}

    def test_uses_all_rows_when_short(self) -> None:
        """問題数が行数より多い場合は、全行を使うことを確かめる。"""
        problems = build_e1_problems(
            SYNTHETIC_MASSIVE_ROWS, num_questions=10, num_options=3
        )
        assert len(problems) == len(SYNTHETIC_MASSIVE_ROWS)

    @pytest.mark.parametrize(
        ("num_questions", "num_options"),
        [(0, 20), (100, 1)],
        ids=["no_questions", "one_option"],
    )
    def test_rejects_invalid_counts(self, num_questions: int, num_options: int) -> None:
        """問題数 0 と候補数 1 を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            build_e1_problems(
                SYNTHETIC_MASSIVE_ROWS,
                num_questions=num_questions,
                num_options=num_options,
            )

    @pytest.mark.slow
    def test_matches_laya_reference_on_massive_ja(self) -> None:
        """MASSIVE ja の test で、Laya の手順で作った 100 問とハッシュが一致することを確かめる。

        Hugging Face のキャッシュ (`HF_HOME`) にある `mteb/amazon_massive_intent` を読む。
        """
        problems = build_e1_problems(load_massive_rows())
        payload: list[dict[str, Any]] = []
        for problem in problems:
            item = problem.to_eval_item("label")
            payload.append(
                {
                    "state": item.state,
                    "criteria": item.question["criteria"],
                    "gold": problem.gold_position,
                }
            )
        blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        assert len(payload) == 100
        assert hashlib.sha256(blob.encode()).hexdigest() == LAYA_MASSIVE_JA_E1_SHA256


class TestBuildE1jaProblems:
    """`build_e1ja_problems` のテスト。"""

    def test_follows_documented_procedure(self) -> None:
        """行の選び方と候補の並びが、docstring の手順と一致することを確かめる。"""
        problems = build_e1ja_problems(
            SYNTHETIC_MASSIVE_ROWS,
            JAPANESE_DESCRIPTIONS,
            num_questions=3,
            num_options=3,
            seed=7,
            skip_leading=2,
        )
        labels = sorted(JAPANESE_DESCRIPTIONS)
        rng = random.Random(7)
        chosen = rng.sample(range(2, len(SYNTHETIC_MASSIVE_ROWS)), 3)
        expected: list[tuple[str, list[str]]] = []
        for index in chosen:
            gold = SYNTHETIC_MASSIVE_ROWS[index]["label_text"]
            options = [gold, *rng.sample([x for x in labels if x != gold], 2)]
            rng.shuffle(options)
            expected.append((f"e1-ja-{index:04d}", options))
        assert [(p.problem_id, p.labels) for p in problems] == expected

    def test_skips_leading_rows_and_uses_japanese(self) -> None:
        """先頭の行を選ばず、State が発話の文字列で、説明文と指示文が日本語であることを確かめる。"""
        problems = build_e1ja_problems(
            SYNTHETIC_MASSIVE_ROWS,
            JAPANESE_DESCRIPTIONS,
            num_questions=4,
            num_options=3,
            skip_leading=2,
        )
        assert len(problems) == 4
        for problem in problems:
            row_index = problem.meta["row_index"]
            assert row_index >= 2
            row = SYNTHETIC_MASSIVE_ROWS[row_index]
            assert problem.state == row["text"]
            assert problem.gold_label == row["label_text"]
            assert problem.instructions == E1JA_INSTRUCTIONS
            assert problem.set_name == "e1-ja"
            assert len(set(problem.labels)) == 3
            assert problem.gold_label in problem.labels
            assert all(
                text == JAPANESE_DESCRIPTIONS[label] for label, text in problem.options
            )

    def test_is_deterministic(self) -> None:
        """同じシードで同じ問題になることを確かめる。"""
        first = build_e1ja_problems(
            SYNTHETIC_MASSIVE_ROWS,
            JAPANESE_DESCRIPTIONS,
            num_questions=3,
            num_options=4,
            skip_leading=1,
        )
        second = build_e1ja_problems(
            SYNTHETIC_MASSIVE_ROWS,
            JAPANESE_DESCRIPTIONS,
            num_questions=3,
            num_options=4,
            skip_leading=1,
        )
        assert first == second

    @pytest.mark.parametrize(
        ("kwargs", "descriptions"),
        [
            ({"num_questions": 5, "skip_leading": 2}, JAPANESE_DESCRIPTIONS),
            (
                {"num_questions": 1, "num_options": 7, "skip_leading": 0},
                JAPANESE_DESCRIPTIONS,
            ),
            ({"num_questions": 0}, JAPANESE_DESCRIPTIONS),
            ({"num_questions": 1, "num_options": 1}, JAPANESE_DESCRIPTIONS),
            ({"num_questions": 1, "skip_leading": -1}, JAPANESE_DESCRIPTIONS),
            (
                {"num_questions": 1, "skip_leading": 0, "num_options": 2},
                {"alarm_set": "説明。"},
            ),
        ],
        ids=[
            "too_few_rows",
            "too_few_labels",
            "no_questions",
            "one_option",
            "negative_skip",
            "missing_description",
        ],
    )
    def test_rejects_invalid_input(
        self, kwargs: dict[str, int], descriptions: dict[str, str]
    ) -> None:
        """件数の不足、範囲外の引数、説明文の欠落を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            build_e1ja_problems(SYNTHETIC_MASSIVE_ROWS, descriptions, **kwargs)


class TestBuildE2Problems:
    """`build_e2_problems` のテスト。"""

    @staticmethod
    def samples_and_descriptions() -> tuple[list[dict[str, Any]], dict[str, str]]:
        """10 意図、各 1 発話の合成の Banking77-ja を返す。"""
        intents = [f"intent_{index}" for index in range(10)]
        samples = [
            {"sample_id": f"s{index}", "state": f"発話 {index}", "target": intent}
            for index, intent in enumerate(intents)
        ]
        return samples, {intent: f"{intent} の説明。" for intent in intents}

    def test_matches_choice_diagnostic_full_condition(self) -> None:
        """診断用評価の条件 `full`・シード 0 と、同じ候補が同じ順に並ぶことを確かめる。"""
        samples, descriptions = self.samples_and_descriptions()
        problems = build_e2_problems(samples, descriptions)
        reference = build_diagnostic_items(
            samples, descriptions, seeds=[0], conditions=["full"], num_candidates=8
        )
        assert len(problems) == len(reference) == 10
        for index, (problem, item) in enumerate(zip(problems, reference, strict=True)):
            assert problem.problem_id == f"e2-{index:03d}"
            assert problem.set_name == "e2"
            assert problem.labels == list(item.question["criteria"])
            assert dict(problem.options) == item.question["criteria"]
            assert problem.gold_label == item.label
            assert problem.state == item.state
            assert problem.instructions == INSTRUCTIONS
            assert problem.meta == {"sample_id": samples[index]["sample_id"]}

    def test_rejects_too_many_candidates(self) -> None:
        """候補数が意図の数を超える場合を ValueError にすることを確かめる。"""
        samples, descriptions = self.samples_and_descriptions()
        with pytest.raises(ValueError):
            build_e2_problems(samples, descriptions, num_candidates=11)


class TestChoiceProblem:
    """`ChoiceProblem` のテスト。"""

    def test_gold_position(self) -> None:
        """正解の提示の位置を返すことを確かめる。"""
        assert make_problem(["a", "b", "c"], "c").gold_position == 2

    def test_neutral_item(self) -> None:
        """中立な ID のキーで、位置の順に説明文を並べることを確かめる。"""
        item = make_problem(["b", "a", "c"], "a").to_eval_item("neutral")
        assert item.item_id == "p"
        assert item.state == "状態"
        assert list(item.question["criteria"].items()) == [
            ("o01", "B"),
            ("o02", "A"),
            ("o03", "C"),
        ]
        assert item.question["type"] == "choice"
        assert item.question["instructions"] == "指示。"
        assert item.label == "o02"
        assert item.meta == {
            "source": "test",
            "set": "e2",
            "problem_id": "p",
            "key_style": "neutral",
            "option_labels": ["b", "a", "c"],
            "option_keys": ["o01", "o02", "o03"],
            "gold_position": 1,
        }

    def test_label_item(self) -> None:
        """ラベル名のキーでは、ラベルをそのままキーにすることを確かめる。"""
        item = make_problem(["b", "a"], "a").to_eval_item("label")
        assert list(item.question["criteria"]) == ["b", "a"]
        assert item.label == "a"
        assert item.meta["option_keys"] == ["b", "a"]
        assert item.meta["key_style"] == "label"

    def test_rejects_unknown_key_style(self) -> None:
        """未知のキーの付け方を ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            make_problem(["a", "b"], "a").to_eval_item("symbol")  # ty: ignore[invalid-argument-type]


class TestShifts:
    """`rotate_gold_to_front`、`cyclic_shift`、`build_order_problems` のテスト。"""

    def test_rotate_gold_to_front_keeps_cyclic_order(self) -> None:
        """巡回の順を保ったまま、正解を先頭に置くことを確かめる。"""
        rotated = rotate_gold_to_front(make_problem(["a", "b", "c", "d"], "c"))
        assert rotated.labels == ["c", "d", "a", "b"]
        assert rotated.problem_id == "p"
        assert rotated.options[0] == ("c", "C")

    @pytest.mark.parametrize(
        ("shift", "expected"),
        [
            (0, ["a", "b", "c", "d"]),
            (1, ["d", "a", "b", "c"]),
            (3, ["b", "c", "d", "a"]),
        ],
        ids=["zero", "one", "three"],
    )
    def test_cyclic_shift_moves_backward(self, shift: int, expected: list[str]) -> None:
        """位置 p の候補が位置 (p + shift) mod K へ移ることを確かめる。"""
        shifted = cyclic_shift(make_problem(["a", "b", "c", "d"], "a"), shift)
        assert shifted.labels == expected
        assert shifted.problem_id == f"p-r{shift:02d}"
        assert shifted.meta == {
            "source": "test",
            "base_problem_id": "p",
            "shift": shift,
        }
        assert shifted.gold_position == shift

    @pytest.mark.parametrize("shift", [-1, 4], ids=["negative", "equal_to_count"])
    def test_cyclic_shift_rejects_out_of_range(self, shift: int) -> None:
        """範囲外のシフトを ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            cyclic_shift(make_problem(["a", "b", "c", "d"], "a"), shift)

    def test_order_problems_with_gold_first(self) -> None:
        """正解を先頭に置いてからシフトし、正解の位置がシフトの幅になることを確かめる。"""
        problems = build_order_problems(
            [make_problem(["a", "b", "c", "d"], "c")], [0, 2], gold_first=True
        )
        assert [p.labels for p in problems] == [
            ["c", "d", "a", "b"],
            ["a", "b", "c", "d"],
        ]
        assert [p.gold_position for p in problems] == [0, 2]

    def test_all_shifts_visit_every_position(self) -> None:
        """`e2` の全シフトで、各候補が全ての位置に 1 回ずつ来ることを確かめる。"""
        labels = [f"l{index}" for index in range(8)]
        problems = build_order_problems(
            [make_problem(labels, "l3")], E2_SHIFTS, gold_first=False
        )
        for label in labels:
            positions = sorted(p.labels.index(label) for p in problems)
            assert positions == list(range(8))

    @pytest.mark.parametrize(
        "shifts", [[], [0, 0], [0, 4]], ids=["empty", "duplicated", "out_of_range"]
    )
    def test_order_problems_reject_invalid_shifts(self, shifts: list[int]) -> None:
        """空、重複、範囲外のシフトを ValueError にすることを確かめる。"""
        with pytest.raises(ValueError):
            build_order_problems(
                [make_problem(["a", "b", "c", "d"], "a")], shifts, gold_first=False
            )
