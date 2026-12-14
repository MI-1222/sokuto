"""業務 Score の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論結果を通した集計を検証する。
"""

import json
from collections.abc import Callable
from typing import Any

import pytest

from eval.harness.collect_model_outputs import EvalItem
from eval.score import score_business
from eval.score.score_business import (
    FORMS,
    LADDER_SIZE,
    SCALE_SIZES,
    BusinessState,
    BusinessTopic,
    LadderEntry,
    build_business_items,
    build_business_question,
    build_descriptions,
    build_reversal_items,
    format_reversal_summary,
    gold_level,
    load_business_topics,
    parse_topics,
    run_business_diagnostic,
    run_reversal_diagnostic,
    select_ladder_steps,
    summarize_business,
    summarize_reversal,
)


def make_topic() -> BusinessTopic:
    """検証用の小さなトピックを作る。"""
    return BusinessTopic(
        topic_id="demo",
        instructions="検証用の評価をしてください。",
        ladder=tuple(
            LadderEntry(short=f"短{i}", detailed=f"詳しい文{i}") for i in range(10)
        ),
        states=tuple(
            BusinessState(state_id=f"d{i}", step=i, text=f"状態{i}") for i in range(10)
        ),
    )


@pytest.mark.parametrize(
    ("num_levels", "expected"),
    [
        (2, [0, 9]),
        (3, [0, 5, 9]),
        (5, [0, 2, 5, 7, 9]),
        (6, [0, 2, 4, 5, 7, 9]),
        (10, list(range(10))),
    ],
    ids=["M2", "M3", "M5", "M6", "M10"],
)
def test_select_ladder_steps_spreads_evenly(
    num_levels: int, expected: list[int]
) -> None:
    """語彙の段が、両端を含めて等間隔 (四捨五入は切り上げ) に選ばれることの確認。"""
    assert select_ladder_steps(num_levels) == expected


@pytest.mark.parametrize("num_levels", [0, 1, 11])
def test_select_ladder_steps_rejects_out_of_range(num_levels: int) -> None:
    """段階数が 2〜10 の範囲外の場合に ValueError となることの確認。"""
    with pytest.raises(ValueError):
        select_ladder_steps(num_levels)


@pytest.mark.parametrize(
    ("step", "num_levels", "expected"),
    [
        (0, 2, 0),
        (4, 2, 0),
        (5, 2, 1),
        (9, 2, 1),
        (2, 3, 0),
        (3, 3, 1),
        (7, 3, 2),
        (0, 10, 0),
        (6, 10, 6),
        (9, 10, 9),
        (3, 5, 1),
        (4, 5, 2),
    ],
    ids=[
        "M2-t0",
        "M2-t4",
        "M2-t5",
        "M2-t9",
        "M3-t2",
        "M3-t3",
        "M3-t7",
        "M10-t0",
        "M10-t6",
        "M10-t9",
        "M5-t3",
        "M5-t4",
    ],
)
def test_gold_level_maps_step_to_level(
    step: int, num_levels: int, expected: int
) -> None:
    """10 段階の位置が、M 段階の正解へ四捨五入 (切り上げ) で写ることの確認。"""
    assert gold_level(step, num_levels) == expected


@pytest.mark.parametrize(
    ("step", "num_levels"),
    [(-1, 5), (10, 5), (3, 1), (3, 11)],
    ids=["neg", "over", "M1", "M11"],
)
def test_gold_level_rejects_out_of_range(step: int, num_levels: int) -> None:
    """位置または段階数が範囲外の場合に ValueError となることの確認。"""
    with pytest.raises(ValueError):
        gold_level(step, num_levels)


@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_gold_level_is_monotonic_and_covers_all_levels(num_levels: int) -> None:
    """正解が単調に増え、0 から M-1 のすべての段階が現れることの確認。"""
    levels = [gold_level(step, num_levels) for step in range(LADDER_SIZE)]
    assert levels == sorted(levels)
    assert set(levels) == set(range(num_levels))


@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_gold_level_matches_selected_step(num_levels: int) -> None:
    """選ばれた語彙の段の位置では、その段の添字が正解になることの確認。"""
    for level, step in enumerate(select_ladder_steps(num_levels)):
        assert gold_level(step, num_levels) == level


def test_build_descriptions_short_and_detailed_use_selected_steps() -> None:
    """短い語と詳しい文が、選ばれた段の語彙になることの確認。"""
    topic = make_topic()
    assert build_descriptions(topic, 3, "short") == ["短0", "短5", "短9"]
    assert build_descriptions(topic, 3, "detailed") == [
        "詳しい文0",
        "詳しい文5",
        "詳しい文9",
    ]


def test_build_descriptions_numeric_is_one_origin_scale() -> None:
    """数値のみの形式が、1 始まりの尺度値になることの確認。"""
    assert build_descriptions(make_topic(), 5, "numeric") == ["1", "2", "3", "4", "5"]


def test_build_descriptions_all_null_fills_with_zero_origin_index() -> None:
    """全部欠落の形式が、0 始まりの添字で補われることの確認。"""
    assert build_descriptions(make_topic(), 4, "all_null") == ["0", "1", "2", "3"]


def test_build_descriptions_partial_null_fills_odd_levels_with_index() -> None:
    """一部欠落の形式が、奇数番目の段階だけ添字で補われることの確認。"""
    descriptions = build_descriptions(make_topic(), 5, "partial_null")
    assert descriptions == ["詳しい文0", "1", "詳しい文5", "3", "詳しい文9"]


def test_build_descriptions_json_contains_level_label_and_description() -> None:
    """JSON の形式が、段階、短い語、詳しい文を持つ JSON 文字列になることの確認。"""
    descriptions = build_descriptions(make_topic(), 2, "json")
    assert [json.loads(text) for text in descriptions] == [
        {"level": 1, "label": "短0", "description": "詳しい文0"},
        {"level": 2, "label": "短9", "description": "詳しい文9"},
    ]
    assert "短0" in descriptions[0]


def test_forms_exclude_duplicate_form() -> None:
    """正解の段階が一意に決まらなくなる、重複ありの形式を含まないことの確認。"""
    assert "duplicate" not in FORMS


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_are_unique_after_trim(num_levels: int, form: str) -> None:
    """どの組み合わせでも、前後の空白を除いた説明文が空でなく、重複しないことの確認。"""
    descriptions = build_descriptions(make_topic(), num_levels, form)
    assert len({text.strip() for text in descriptions}) == num_levels
    assert all(text.strip() for text in descriptions)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_length_matches_levels(num_levels: int, form: str) -> None:
    """どの形式でも説明の件数が段階数と一致することの確認。"""
    assert len(build_descriptions(make_topic(), num_levels, form)) == num_levels


def test_build_descriptions_rejects_unknown_form() -> None:
    """未知の形式名で ValueError となることの確認。"""
    with pytest.raises(ValueError):
        build_descriptions(make_topic(), 5, "unknown")


def test_build_business_question_has_score_type_and_levels_in_instructions() -> None:
    """質問が Score 型で、指示文に段階数が入ることの確認。"""
    question = build_business_question(make_topic(), 5, "short")
    assert question["type"] == "score"
    assert (
        question["instructions"]
        == "検証用の評価をしてください。5 段階で評価してください。"
    )
    assert question["criteria"] == ["短0", "短2", "短5", "短7", "短9"]


def test_build_business_items_counts_and_meta() -> None:
    """件数、正解、層別用の情報が入ることの確認。"""
    topics = [make_topic()]
    items = build_business_items(topics)
    assert len(items) == len(SCALE_SIZES) * len(FORMS) * 10
    ids = [item.item_id for item in items]
    assert len(set(ids)) == len(ids)
    sample = next(
        item
        for item in items
        if item.meta["num_levels"] == 5
        and item.meta["form"] == "short"
        and item.meta["step"] == 7
    )
    assert sample.state == "状態7"
    assert sample.label == 3
    assert sample.meta["domain"] == "business_demo"
    assert sample.meta["topic"] == "demo"
    assert len(sample.question["criteria"]) == 5


def test_build_business_items_respects_filters() -> None:
    """段階数と形式の絞り込みが効くことの確認。"""
    items = build_business_items(
        [make_topic()], scale_sizes=(3,), forms=("short", "json")
    )
    assert len(items) == 2 * 10
    assert {item.meta["num_levels"] for item in items} == {3}
    assert {item.meta["form"] for item in items} == {"short", "json"}


def test_build_business_items_empty_topics_returns_empty() -> None:
    """トピックが空なら項目も空になることの確認。"""
    assert build_business_items([]) == []


def test_build_business_items_rejects_duplicate_topic_ids() -> None:
    """トピックの識別子が重複する場合に ValueError となることの確認。"""
    with pytest.raises(ValueError):
        build_business_items([make_topic(), make_topic()])


def raw_topic() -> dict[str, Any]:
    """検証用の生データを作る。"""
    return {
        "id": "demo",
        "instructions": "検証用の評価をしてください。",
        "ladder": [{"short": f"短{i}", "detailed": f"詳{i}"} for i in range(10)],
        "states": [{"id": f"d{i}", "step": i, "text": f"状態{i}"} for i in range(10)],
    }


def test_parse_topics_reads_valid_data() -> None:
    """正しいデータを読み込めることの確認。"""
    topics = parse_topics({"version": 1, "topics": [raw_topic()]})
    assert len(topics) == 1
    assert topics[0].topic_id == "demo"
    assert topics[0].ladder[3].short == "短3"
    assert topics[0].states[4].step == 4


def _drop_ladder(topic: dict[str, Any]) -> None:
    topic["ladder"].pop()


def _dup_ladder_short(topic: dict[str, Any]) -> None:
    topic["ladder"][3]["short"] = topic["ladder"][2]["short"]


def _dup_ladder_detailed(topic: dict[str, Any]) -> None:
    topic["ladder"][3]["detailed"] = topic["ladder"][2]["detailed"]


def _empty_text(topic: dict[str, Any]) -> None:
    topic["states"][0]["text"] = ""


def _dup_step(topic: dict[str, Any]) -> None:
    topic["states"][1]["step"] = 0


def _bad_step(topic: dict[str, Any]) -> None:
    topic["states"][1]["step"] = 10


def _dup_state_id(topic: dict[str, Any]) -> None:
    topic["states"][1]["id"] = "d0"


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_ladder,
        _dup_ladder_short,
        _dup_ladder_detailed,
        _empty_text,
        _dup_step,
        _bad_step,
        _dup_state_id,
    ],
    ids=[
        "ladder-size",
        "ladder-short-dup",
        "ladder-detailed-dup",
        "empty-text",
        "step-dup",
        "step-range",
        "state-id-dup",
    ],
)
def test_parse_topics_rejects_invalid_data(mutate: Any) -> None:
    """語彙の件数、重複、空の State、位置の不正などで ValueError となることの確認。"""
    topic = raw_topic()
    mutate(topic)
    with pytest.raises(ValueError):
        parse_topics({"version": 1, "topics": [topic]})


def test_parse_topics_rejects_missing_topics() -> None:
    """トピックが無い場合に ValueError となることの確認。"""
    with pytest.raises(ValueError):
        parse_topics({"version": 1, "topics": []})


def test_bundled_business_set_is_valid() -> None:
    """同梱の評価セットが検証を通り、規模が想定どおりであることの確認。"""
    topics = load_business_topics()
    assert len(topics) >= 4
    for topic in topics:
        assert len(topic.ladder) == LADDER_SIZE
        assert sorted(state.step for state in topic.states) == list(range(LADDER_SIZE))
    items = build_business_items(topics)
    assert {item.meta["num_levels"] for item in items} == set(SCALE_SIZES)
    assert {item.meta["form"] for item in items} == set(FORMS)


def make_record(
    item_id: str, num_levels: int, form: str, label: int, gold_prob: bool
) -> dict:
    """疑似の記録を作る。正解の段階に確率を集める、または段階 0 に集める。"""
    probabilities = [0.0] * num_levels
    probabilities[label if gold_prob else 0] = 1.0
    return {
        "id": item_id,
        "type": "score",
        "status": "ok",
        "label": label,
        "meta": {"domain": "business_demo", "num_levels": num_levels, "form": form},
        "candidates": [str(level) for level in range(num_levels)],
        "probabilities": probabilities,
    }


def test_summarize_business_groups_by_levels_and_form() -> None:
    """段階数ごとと、形式×段階数ごとに指標が分かれることの確認。"""
    records = []
    for index, label in enumerate([0, 1, 2, 3, 4]):
        records.append(make_record(f"a{index}", 5, "short", label, True))
        records.append(make_record(f"b{index}", 5, "numeric", label, False))
    for index, label in enumerate([0, 1, 0, 1]):
        records.append(make_record(f"c{index}", 2, "short", label, True))
    result = summarize_business(records)
    assert set(result) == {"M=2", "M=5", "M=5/short", "M=5/numeric", "M=2/short"}
    assert result["M=5/short"].count == 5
    assert result["M=5"].count == 10
    assert result["M=5/short"].mae == pytest.approx(0.0)
    assert result["M=5/numeric"].mae > result["M=5/short"].mae


def test_summarize_business_ignores_records_without_form_meta() -> None:
    """形式や段階数が無い記録は集計から除かれることの確認。"""
    record = make_record("x", 5, "short", 2, True)
    record["meta"] = {}
    assert summarize_business([record]) == {}


def _dup_ladder_trimmed(topic: dict[str, Any]) -> None:
    topic["ladder"][3]["short"] = f" {topic['ladder'][2]['short']} "


def _bool_step(topic: dict[str, Any]) -> None:
    topic["states"][0]["step"] = False
    topic["states"][1]["step"] = True


@pytest.mark.parametrize(
    "mutate", [_dup_ladder_trimmed, _bool_step], ids=["ladder-trim", "bool"]
)
def test_parse_topics_rejects_trimmed_duplicate_and_bool_step(mutate: Any) -> None:
    """前後の空白だけが違う語彙の重複と、真偽値の位置が ValueError となることの確認。"""
    topic = raw_topic()
    mutate(topic)
    with pytest.raises(ValueError):
        parse_topics({"version": 1, "topics": [topic]})


def test_parse_topics_rejects_duplicate_topic_ids() -> None:
    """トピックの識別子が重複する場合に、読み込みの時点で ValueError となることの確認。"""
    with pytest.raises(ValueError):
        parse_topics({"version": 1, "topics": [raw_topic(), raw_topic()]})


@pytest.mark.parametrize(
    ("scale_sizes", "forms"),
    [
        ((5, 5), ("short",)),
        ((5,), ("short", "short")),
        ((1,), ("short",)),
        ((11,), ("short",)),
        ((5,), ("unknown",)),
        ((), ("short",)),
        ((5,), ()),
    ],
    ids=[
        "dup-sizes",
        "dup-forms",
        "M1",
        "M11",
        "unknown-form",
        "empty-sizes",
        "empty-forms",
    ],
)
def test_build_business_items_rejects_invalid_filters(
    scale_sizes: tuple[int, ...], forms: tuple[str, ...]
) -> None:
    """段階数や形式の、重複、範囲外、未知、空の指定で ValueError となることの確認。"""
    with pytest.raises(ValueError):
        build_business_items([make_topic()], scale_sizes=scale_sizes, forms=forms)


def test_bundled_business_set_has_unique_descriptions_and_neutral_middle() -> None:
    """同梱の評価セットで、全組み合わせの説明文が重複せず、満足度の中央段階が中立であることの確認。"""
    topics = load_business_topics()
    for topic in topics:
        for num_levels in SCALE_SIZES:
            for form in FORMS:
                descriptions = build_descriptions(topic, num_levels, form)
                assert len({text.strip() for text in descriptions}) == num_levels, (
                    topic.topic_id,
                    num_levels,
                    form,
                )
    satisfaction = next(topic for topic in topics if topic.topic_id == "satisfaction")
    for num_levels in (3, 5):
        middle_step = select_ladder_steps(num_levels)[num_levels // 2]
        assert satisfaction.ladder[middle_step].short == "どちらともいえない"


def make_oracle_server() -> Any:
    """質問の段階数と正解を State の位置から復元して、正解に確率を集める疑似サーバーを作る。"""
    items = {item.state: item for item in build_business_items(load_business_topics())}

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for question_id, question in payload["questions"].items():
            levels = len(question["criteria"])
            step = next(
                item.meta["step"]
                for item in items.values()
                if item.state == payload["state"]
            )
            gold = gold_level(step, levels)
            probabilities = {
                str(level): 1.0 if level == gold else 0.0 for level in range(levels)
            }
            answers[question_id] = {
                "type": "score",
                "score": float(gold),
                "confidence": 1.0,
                "probabilities": probabilities,
                "legend": {str(level): f"段階 {level}" for level in range(levels)},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_business_diagnostic_end_to_end_with_fake_server() -> None:
    """疑似のサーバーを通して全項目が集計され、完全に当たる場合に MAE が 0 になることの確認。"""
    items = build_business_items(
        load_business_topics(), scale_sizes=(3, 5), forms=("short",)
    )
    records, summary = run_business_diagnostic(make_oracle_server(), items)
    assert len(records) == len(items)
    assert set(summary) == {"M=3", "M=5", "M=3/short", "M=5/short"}
    assert summary["M=5"].mae == pytest.approx(0.0)
    assert summary["M=3"].count == 4 * 10


def test_summarize_business_skips_groups_without_valid_records() -> None:
    """全件が失敗した組み合わせが、例外にならず集計から除かれることの確認。"""
    records = [make_record(f"a{i}", 5, "short", i % 5, True) for i in range(5)]
    failed = make_record("e0", 5, "json", 0, True)
    failed["status"] = "error"
    result = summarize_business([*records, failed])
    assert "M=5/json" not in result
    assert result["M=5/short"].count == 5
    assert result["M=5"].skipped == 1


def test_main_rejects_existing_output_dir_before_inference(tmp_path: Any) -> None:
    """保存先が既に存在する場合に、推論の前に終了することの確認。"""
    with pytest.raises(SystemExit, match="既に存在") as raised:
        score_business.main(["--output-dir", str(tmp_path)])
    assert raised.value.code == 2


def test_main_saves_three_output_files(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` に items.jsonl、records.jsonl、summary.json が保存されることの確認。"""
    monkeypatch.setattr(
        score_business, "http_query_fn", lambda *_: make_oracle_server()
    )
    output_dir = tmp_path / "out"
    assert (
        score_business.main(
            ["--scale-sizes", "3", "--forms", "short", "--output-dir", str(output_dir)]
        )
        == 0
    )
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "items.jsonl",
        "records.jsonl",
        "summary.json",
    ]
    items = (output_dir / "items.jsonl").read_text("utf-8").splitlines()
    records = (output_dir / "records.jsonl").read_text("utf-8").splitlines()
    assert items
    assert len(records) == len(items)
    assert [json.loads(line)["id"] for line in records] == [
        json.loads(line)["id"] for line in items
    ]
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert set(summary) == {"M=3", "M=3/short"}
    assert summary["M=3"]["count"] == len(items)


@pytest.mark.parametrize("run", [run_business_diagnostic, run_reversal_diagnostic])
def test_run_diagnostic_reports_progress_every_progress_interval(
    monkeypatch: pytest.MonkeyPatch, run: Callable[..., Any]
) -> None:
    """推論の進捗は、PROGRESS_INTERVAL (200 件) ごとに表示する。"""
    intervals: list[int] = []

    def fake_collect(query: Any, items: Any, interval: int) -> list[dict[str, Any]]:
        intervals.append(interval)
        return []

    monkeypatch.setattr(score_business, "collect_with_progress", fake_collect)
    run(make_oracle_server(), [])

    assert intervals == [200]


def make_pair_records(
    base_id: str,
    num_levels: int,
    original: list[float],
    flipped: list[float],
    form: str = "short",
) -> list[dict]:
    """元の入力と逆順の入力の疑似の記録を、確率を直接指定して作る。"""
    records = []
    for direction, probabilities in (
        ("original", original),
        ("reversed", flipped),
    ):
        records.append(
            {
                "id": base_id if direction == "original" else f"{base_id}-reversed",
                "type": "score",
                "status": "ok",
                "label": 0,
                "meta": {
                    "base_id": base_id,
                    "direction": direction,
                    "num_levels": num_levels,
                    "form": form,
                },
                "candidates": [str(i) for i in range(num_levels)],
                "probabilities": probabilities,
            }
        )
    return records


META = {"num_levels": 2, "form": "short"}
"""`build_reversal_items` の検証用の `meta`。"""


def test_build_reversal_items_adds_reversed_twin() -> None:
    """各項目の直後に、説明文の並びと正解だけが逆になった対が並ぶことの確認。"""
    items = build_business_items([make_topic()], scale_sizes=(3,), forms=("short",))
    result = build_reversal_items(items)
    assert len(result) == 2 * len(items)
    original, flipped = result[0], result[1]
    assert original.meta["direction"] == "original"
    assert flipped.meta["direction"] == "reversed"
    assert flipped.meta["base_id"] == original.item_id == original.meta["base_id"]
    assert flipped.item_id == f"{original.item_id}-reversed"
    assert flipped.question["criteria"] == original.question["criteria"][::-1]
    assert flipped.question["instructions"] == original.question["instructions"]
    assert flipped.state == original.state
    assert flipped.label == 2 - original.label


def test_build_reversal_items_reverses_every_form() -> None:
    """全形式で、逆順の説明文が元の説明文を反転したものになることの確認。"""
    items = build_business_items([make_topic()], scale_sizes=(5,))
    for original, flipped in zip(
        build_reversal_items(items)[::2], build_reversal_items(items)[1::2]
    ):
        assert flipped.question["criteria"][::-1] == original.question["criteria"]


def test_build_reversal_items_empty_returns_empty() -> None:
    """空の入力に対して空を返すことの確認。"""
    assert build_reversal_items([]) == []


@pytest.mark.parametrize(
    "broken",
    [
        EvalItem("x", "s", {"type": "choice", "criteria": ["a", "b"]}, 0, META),
        EvalItem("x", "s", {"type": "score", "criteria": ["a", "b"]}, 2, META),
        EvalItem("x", "s", {"type": "score", "criteria": ["a", "b"]}, None, META),
        EvalItem("x", "s", {"type": "score", "criteria": ["a", "b"]}, True, META),
        EvalItem("x", "s", {"type": "score", "criteria": ["a", "b"]}, 0),
        EvalItem(
            "x", "s", {"type": "score", "criteria": ["a", "b"]}, 0, {"form": "short"}
        ),
        EvalItem(
            "x",
            "s",
            {"type": "score", "criteria": ["a", "b"]},
            0,
            {"num_levels": 3, "form": "short"},
        ),
    ],
    ids=[
        "not_score",
        "label_out_of_range",
        "label_missing",
        "label_bool",
        "meta_missing",
        "num_levels_missing",
        "num_levels_mismatch",
    ],
)
def test_build_reversal_items_rejects_invalid_item(broken: EvalItem) -> None:
    """Score でない項目と、正解が範囲外または無い項目を拒否することの確認。"""
    with pytest.raises(ValueError):
        build_reversal_items([broken])


def test_build_reversal_items_rejects_duplicate_ids() -> None:
    """項目の識別子の重複を拒否することの確認。"""
    item = EvalItem("x", "s", {"type": "score", "criteria": ["a", "b"]}, 0, META)
    with pytest.raises(ValueError, match="重複"):
        build_reversal_items([item, item])


def test_build_reversal_items_rejects_reversed_id_collision() -> None:
    """逆順の識別子が、既存の識別子と衝突する場合に拒否することの確認。"""
    question = {"type": "score", "criteria": ["a", "b"]}
    items = [
        EvalItem("x", "s", question, 0, META),
        EvalItem("x-reversed", "s", question, 0, META),
    ]
    with pytest.raises(ValueError, match="衝突"):
        build_reversal_items(items)


def test_summarize_reversal_perfect_mirror_passes() -> None:
    """期待値が鏡のように動く場合に、誤差 0、鏡像率 1、Spearman -1 で合格となることの確認。"""
    records: list[dict] = []
    for index in range(3):
        original = [0.0] * 3
        original[index] = 1.0
        records += make_pair_records(f"b{index}", 3, original, original[::-1])
    result = summarize_reversal(records)["M=3"]
    assert result.count_pairs == 3
    assert result.mean_mirror_error == pytest.approx(0.0)
    assert result.argmax_mirror_rate == pytest.approx(1.0)
    assert result.spearman == pytest.approx(-1.0)
    assert result.passed


def test_summarize_reversal_ignoring_descriptions_fails() -> None:
    """説明文の並びを無視して同じ分布を返す場合に、Spearman が +1 で不合格となることの確認。"""
    records: list[dict] = []
    for index in range(3):
        same = [0.0] * 3
        same[index] = 1.0
        records += make_pair_records(f"b{index}", 3, same, same)
    result = summarize_reversal(records)["M=3"]
    assert result.spearman == pytest.approx(1.0)
    assert result.mean_mirror_error == pytest.approx(4 / 3)
    assert result.argmax_mirror_rate == pytest.approx(1 / 3)
    assert not result.passed


def test_summarize_reversal_constant_expectation_is_unrated() -> None:
    """期待値が定数で Spearman が定義できない場合に、None で不合格となることの確認。"""
    records = make_pair_records("b0", 3, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0])
    records += make_pair_records("b1", 3, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0])
    result = summarize_reversal(records)["M=3"]
    assert result.spearman is None
    assert not result.passed


def test_summarize_reversal_groups_by_levels_and_form() -> None:
    """段階数ごとと、形式 × 段階数ごとに集計が分かれることの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1], "short")
    records += make_pair_records("b", 3, [0, 0, 1], [1, 0, 0], "short")
    records += make_pair_records("c", 2, [1, 0], [0, 1], "numeric")
    records += make_pair_records("d", 2, [0, 1], [1, 0], "numeric")
    assert set(summarize_reversal(records)) == {
        "M=3",
        "M=3/short",
        "M=2",
        "M=2/numeric",
    }


def test_summarize_reversal_counts_failed_and_missing_pairs() -> None:
    """推論に失敗した組と、片方しか無い組が failed_pairs に数えられることの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    records += make_pair_records("b", 3, [0, 0, 1], [1, 0, 0])
    broken = make_pair_records("c", 3, [0, 1, 0], [0, 1, 0])
    broken[1]["status"] = "error"
    records += broken
    records += make_pair_records("d", 3, [0, 1, 0], [0, 1, 0])[:1]
    result = summarize_reversal(records)["M=3"]
    assert result.count_pairs == 2
    assert result.failed_pairs == 2


def test_summarize_reversal_omits_group_without_valid_pairs() -> None:
    """成功した組が無い集計名が結果に含まれないことの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    records[1]["status"] = "error"
    assert summarize_reversal(records) == {}


def test_summarize_reversal_rejects_record_without_meta() -> None:
    """対の情報が無い記録を拒否することの確認。"""
    with pytest.raises(ValueError, match="meta"):
        summarize_reversal([{"id": "x", "meta": {}}])


def test_summarize_reversal_rejects_duplicate_direction() -> None:
    """同じ組に同じ向きの記録が複数ある場合に拒否することの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    with pytest.raises(ValueError, match="複数"):
        summarize_reversal([*records, records[0]])


def test_run_reversal_diagnostic_oracle_server_follows_descriptions() -> None:
    """説明文の並びに追従する疑似サーバーで、全組が合格することの確認。

    疑似サーバーは、説明文の並びから正解の位置を `gold_level` で復元するため、
    逆順の入力では位置が鏡像になる。
    """
    items = build_business_items(
        load_business_topics(), scale_sizes=(3, 5), forms=("short", "numeric")
    )
    inner = make_oracle_server()
    original_criteria = {tuple(item.question["criteria"]) for item in items}

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        status, body = inner(payload)
        for question_id, question in payload["questions"].items():
            criteria = question["criteria"]
            if tuple(criteria) not in original_criteria:
                answer = body["answers"][question_id]
                probabilities = answer["probabilities"]
                levels = len(probabilities)
                answer["probabilities"] = {
                    str(level): probabilities[str(levels - 1 - level)]
                    for level in range(levels)
                }
        return status, body

    reversal_items, records, summary = run_reversal_diagnostic(query, items)
    assert len(reversal_items) == len(records) == 2 * len(items)
    assert set(summary) == {
        "M=3",
        "M=5",
        "M=3/short",
        "M=5/short",
        "M=3/numeric",
        "M=5/numeric",
    }
    assert all(result.passed for result in summary.values())
    assert all(
        result.mean_mirror_error == pytest.approx(0.0) for result in summary.values()
    )


def test_main_reversal_saves_reversal_summary(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--reversal` で逆順の項目も保存され、summary.json に順序の反転の集計が入ることの確認。"""
    monkeypatch.setattr(
        score_business, "http_query_fn", lambda *_: make_oracle_server()
    )
    output_dir = tmp_path / "out"
    assert (
        score_business.main(
            [
                "--scale-sizes",
                "3",
                "--forms",
                "short",
                "--reversal",
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert set(summary) == {"M=3", "M=3/short"}
    assert summary["M=3"]["count_pairs"] == 40
    saved_items = [
        json.loads(line)
        for line in (output_dir / "items.jsonl").read_text("utf-8").splitlines()
    ]
    for original, flipped in zip(saved_items[::2], saved_items[1::2]):
        assert flipped["id"] == f"{original['id']}-reversed"
        assert flipped["question"]["criteria"] == original["question"]["criteria"][::-1]
        assert flipped["label"] == 2 - original["label"]
    records = [
        json.loads(line)
        for line in (output_dir / "records.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(records) == 80
    assert summary["M=3"]["spearman"] == pytest.approx(1.0)
    assert summary["M=3"]["passed"] is False
    lines = (output_dir / "items.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 80


def test_summarize_reversal_group_values_are_independent() -> None:
    """段階数ごとの集計が、他の段階数の記録と混ざらないことの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    records += make_pair_records("b", 3, [0, 0, 1], [1, 0, 0])
    records += make_pair_records("c", 2, [1, 0], [1, 0], "numeric")
    records += make_pair_records("d", 2, [0, 1], [0, 1], "numeric")
    result = summarize_reversal(records)
    assert result["M=3"].count_pairs == 2
    assert result["M=3"].passed
    assert result["M=2"].count_pairs == 2
    assert result["M=2"].spearman == pytest.approx(1.0)
    assert not result["M=2"].passed


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(1.0, True), (0.99, False), (-0.7, False)],
    ids=["equal", "just_below", "default"],
)
def test_summarize_reversal_threshold_is_inclusive(
    threshold: float, expected: bool
) -> None:
    """Spearman が +1 の記録で、基準と等しい場合だけ合格となり、基準を引数で変えられることの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [1, 0, 0])
    records += make_pair_records("b", 3, [0, 0, 1], [0, 0, 1])
    result = summarize_reversal(records, threshold=threshold)["M=3"]
    assert result.spearman == pytest.approx(1.0)
    assert result.passed is expected


@pytest.mark.parametrize(
    "mutate",
    [
        lambda records: records[0]["meta"].update(direction="sideways"),
        lambda records: records[0]["meta"].update(num_levels=None),
        lambda records: records[0].update(probabilities=[]),
    ],
    ids=["unknown_direction", "num_levels_none", "empty_probabilities"],
)
def test_summarize_reversal_rejects_malformed_record(mutate: Any) -> None:
    """向きが未知、段階数が不正、確率の数が不一致の記録を、ValueError で拒否することの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    mutate(records)
    with pytest.raises(ValueError):
        summarize_reversal(records)


def test_format_reversal_summary_shows_verdict_and_unrated() -> None:
    """表に、合格と不合格の表示、算出不能の表示、ヘッダーが出ることの確認。"""
    passed = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    passed += make_pair_records("b", 3, [0, 0, 1], [1, 0, 0])
    unrated = make_pair_records("c", 2, [1, 0], [1, 0], "numeric")
    text = format_reversal_summary(summarize_reversal([*passed, *unrated]))
    lines = text.splitlines()
    assert lines[0].startswith("集計名\t組数")
    by_name = {line.split("\t")[0]: line for line in lines[1:]}
    assert by_name["M=3"].endswith("-1.000\t合格")
    assert by_name["M=2"].endswith("算出不能\t不合格")


def test_summarize_reversal_rejects_pair_with_different_levels() -> None:
    """元と逆順で段階数が異なる組を拒否することの確認。"""
    original = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])[0]
    flipped = make_pair_records("a", 5, [1, 0, 0, 0, 0], [0, 0, 0, 0, 1])[1]
    with pytest.raises(ValueError, match="num_levels"):
        summarize_reversal([original, flipped])


def test_summarize_reversal_uses_expectation_for_soft_distributions() -> None:
    """非ワンホットの分布で、期待値から鏡像誤差が求まることの確認。

    元の期待値は 0.3、逆順は 1.3 (M=3 で上限 2) なので、鏡像誤差は |0.3 + 1.3 - 2| = 0.4 になる。
    """
    records = make_pair_records("a", 3, [0.7, 0.3, 0.0], [0.0, 0.7, 0.3])
    records += make_pair_records("b", 3, [0.0, 0.3, 0.7], [0.3, 0.7, 0.0])
    result = summarize_reversal(records)["M=3"]
    assert result.mean_mirror_error == pytest.approx(0.4)
    assert result.argmax_mirror_rate == pytest.approx(0.0)


def test_summarize_reversal_single_pair_has_no_spearman() -> None:
    """組が 1 つだけの場合に、Spearman が None で不合格となることの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    result = summarize_reversal(records)["M=3"]
    assert result.count_pairs == 1
    assert result.spearman is None
    assert not result.passed


def test_summarize_reversal_counts_reversed_only_pair_as_failed() -> None:
    """逆順の記録しか無い組が、failed_pairs に数えられることの確認。"""
    records = make_pair_records("a", 3, [1, 0, 0], [0, 0, 1])
    records += make_pair_records("b", 3, [0, 0, 1], [1, 0, 0])
    records += make_pair_records("c", 3, [0, 1, 0], [0, 1, 0])[1:]
    result = summarize_reversal(records)["M=3"]
    assert result.count_pairs == 2
    assert result.failed_pairs == 1


def test_summarize_reversal_empty_returns_empty() -> None:
    """空の入力に対して空を返すことの確認。"""
    assert summarize_reversal([]) == {}


def test_build_descriptions_native_all_null_sends_null() -> None:
    """JSON の値で送る場合に、全部欠落の形式がすべて null になることの確認。"""
    descriptions = build_descriptions(make_topic(), 4, "all_null", "native")
    assert descriptions == [None, None, None, None]


@pytest.mark.parametrize(
    ("num_levels", "expected"),
    [
        (2, ["詳しい文0", None]),
        (3, ["詳しい文0", None, "詳しい文9"]),
        (5, ["詳しい文0", None, "詳しい文5", None, "詳しい文9"]),
    ],
    ids=["M2", "M3", "M5"],
)
def test_build_descriptions_native_partial_null_sends_null_for_odd_levels(
    num_levels: int, expected: list[str | None]
) -> None:
    """JSON の値で送る場合に、奇数番目の段階だけが null になることの確認。"""
    descriptions = build_descriptions(
        make_topic(), num_levels, "partial_null", "native"
    )
    assert descriptions == expected


def test_build_descriptions_native_json_sends_objects() -> None:
    """JSON の値で送る場合に、JSON の形式がオブジェクトになることの確認。"""
    assert build_descriptions(make_topic(), 2, "json", "native") == [
        {"level": 1, "label": "短0", "description": "詳しい文0"},
        {"level": 2, "label": "短9", "description": "詳しい文9"},
    ]


@pytest.mark.parametrize("form", ["short", "detailed", "numeric"])
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_native_keeps_plain_forms(
    num_levels: int, form: str
) -> None:
    """欠落も JSON も含まない形式は、送り方を変えても同じ説明文になることの確認。"""
    topic = make_topic()
    assert build_descriptions(topic, num_levels, form, "native") == build_descriptions(
        topic, num_levels, form, "string"
    )


@pytest.mark.parametrize("form", ["partial_null", "all_null"])
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_native_null_filled_with_index_equals_string(
    num_levels: int, form: str
) -> None:
    """null を 0 始まりの添字で補うと、文字列で送る説明文と一致することの確認。

    サーバーの補い方と同じ規則で、2 通りの送り方の推論結果を比べる前提になる。
    """
    for topic in load_business_topics():
        native = build_descriptions(topic, num_levels, form, "native")
        filled = [
            str(level) if value is None else value for level, value in enumerate(native)
        ]
        assert None in native
        assert filled == build_descriptions(topic, num_levels, form, "string")


@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_native_json_has_same_content_as_string(
    num_levels: int,
) -> None:
    """オブジェクトと JSON 文字列の内容が一致することの確認。"""
    for topic in load_business_topics():
        native = build_descriptions(topic, num_levels, "json", "native")
        encoded = build_descriptions(topic, num_levels, "json", "string")
        assert native == [json.loads(text) for text in encoded]


@pytest.mark.parametrize("element_style", ["", "Native", "unknown"])
def test_build_descriptions_rejects_unknown_element_style(element_style: str) -> None:
    """未知の送り方で ValueError となることの確認。"""
    with pytest.raises(ValueError):
        build_descriptions(make_topic(), 5, "short", element_style)


def test_build_business_items_rejects_unknown_element_style_without_topics() -> None:
    """トピックが空でも、未知の送り方で ValueError となることの確認。"""
    with pytest.raises(ValueError):
        build_business_items([], element_style="unknown")


def test_build_business_items_native_keeps_ids_and_marks_meta() -> None:
    """送り方を変えても識別子、State、正解が変わらず、`meta` にだけ印が付くことの確認。"""
    topics = [make_topic()]
    plain = build_business_items(topics, element_style="string")
    native = build_business_items(topics, element_style="native")
    assert [(i.item_id, i.state, i.label) for i in native] == [
        (i.item_id, i.state, i.label) for i in plain
    ]
    assert all("element_style" not in item.meta for item in plain)
    assert all(item.meta["element_style"] == "native" for item in native)
    assert [item.meta for item in build_business_items(topics)] == [
        item.meta for item in plain
    ]
    sample = next(
        item
        for item in native
        if item.meta["num_levels"] == 3 and item.meta["form"] == "all_null"
    )
    assert sample.question["criteria"] == [None, None, None]


def test_build_reversal_items_reverses_native_objects() -> None:
    """オブジェクトで送る説明の並びも、逆順になることの確認。"""
    items = build_business_items(
        [make_topic()],
        scale_sizes=(3,),
        forms=("json",),
        element_style="native",
    )
    result = build_reversal_items(items)
    for original, flipped in zip(result[::2], result[1::2]):
        assert flipped.question["criteria"] == original.question["criteria"][::-1]
        assert flipped.meta["element_style"] == "native"


@pytest.mark.parametrize(
    ("extra_args", "form", "is_expected"),
    [
        ([], "all_null", lambda c: c == ["0", "1", "2"]),
        (["--element-style", "native"], "all_null", lambda c: c == [None] * 3),
        (
            ["--element-style", "native"],
            "partial_null",
            lambda c: (
                [value is None for value in c] == [False, True, False]
                and isinstance(c[0], str)
                and isinstance(c[2], str)
            ),
        ),
        (
            ["--element-style", "native"],
            "json",
            lambda c: (
                all(isinstance(value, dict) for value in c)
                and [value["level"] for value in c] == [1, 2, 3]
            ),
        ),
    ],
    ids=["default", "native-all-null", "native-partial-null", "native-json"],
)
def test_main_sends_criteria_in_selected_element_style(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    form: str,
    is_expected: Callable[[list[Any]], bool],
) -> None:
    """`--element-style` の指定どおりの `criteria` が、サーバーに送られ保存されることの確認。"""
    sent: list[list[Any]] = []
    inner = make_oracle_server()

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        sent.extend(question["criteria"] for question in payload["questions"].values())
        return inner(payload)

    monkeypatch.setattr(score_business, "http_query_fn", lambda *_: query)
    output_dir = tmp_path / "out"
    assert (
        score_business.main(
            [
                "--scale-sizes",
                "3",
                "--forms",
                form,
                "--output-dir",
                str(output_dir),
                *extra_args,
            ]
        )
        == 0
    )
    assert len(sent) == 40
    assert all(is_expected(criteria) for criteria in sent)
    saved = [
        json.loads(line)
        for line in (output_dir / "items.jsonl").read_text("utf-8").splitlines()
    ]
    assert [item["question"]["criteria"] for item in saved] == sent


@pytest.mark.parametrize("form", ["partial_null", "all_null"])
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_main_reversal_rejects_null_levels_before_inference(
    monkeypatch: pytest.MonkeyPatch, num_levels: int, form: str
) -> None:
    """null を含む説明の逆順を、推論の前に引数の誤り (終了コード 2) として拒否することの確認。

    サーバーは null を送った位置の添字で補うため、並びを反転しても補った内容は逆順にならない。
    """
    sent: list[dict[str, Any]] = []
    inner = make_oracle_server()

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        sent.append(payload)
        return inner(payload)

    monkeypatch.setattr(score_business, "http_query_fn", lambda *_: query)
    with pytest.raises(SystemExit, match="逆順にできません") as raised:
        score_business.main(
            [
                "--reversal",
                "--element-style",
                "native",
                "--scale-sizes",
                str(num_levels),
                "--forms",
                form,
            ]
        )
    assert raised.value.code == 2
    assert sent == []


def test_main_reversal_sends_native_objects(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--reversal` と `native` の併用で、`json` の元と逆順がオブジェクトのまま送られることの確認。"""
    sent: list[list[Any]] = []
    inner = make_oracle_server()

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        sent.extend(question["criteria"] for question in payload["questions"].values())
        return inner(payload)

    monkeypatch.setattr(score_business, "http_query_fn", lambda *_: query)
    output_dir = tmp_path / "out"
    assert (
        score_business.main(
            [
                "--reversal",
                "--element-style",
                "native",
                "--scale-sizes",
                "3",
                "--forms",
                "json",
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    assert len(sent) == 80
    for original, flipped in zip(sent[::2], sent[1::2]):
        assert [value["level"] for value in original] == [1, 2, 3]
        assert flipped == original[::-1]
    records = [
        json.loads(line)
        for line in (output_dir / "records.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(records) == 80
    assert all(record["status"] == "ok" for record in records)
    assert all(record["meta"]["element_style"] == "native" for record in records)
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert set(summary) == {"M=3", "M=3/json"}


def test_main_fails_with_code_one_for_unreadable_sets(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """評価セットの JSON が壊れている場合は、引数の誤りではなく、処理の失敗 (終了コード 1) になる。"""
    broken = tmp_path / "sets.json"
    broken.write_text("{", encoding="utf-8")

    def refuse(*_args: object) -> object:
        raise AssertionError("推論を始めてはいけません。")

    monkeypatch.setattr(score_business, "http_query_fn", refuse)

    with pytest.raises(json.JSONDecodeError):
        score_business.main(["--sets", str(broken)])


def test_main_exits_with_usage_error_when_sets_are_missing(tmp_path: Any) -> None:
    """評価セットの JSON が無い場合は、推論せずに終了コード 2 で止まる。"""

    with pytest.raises(
        SystemExit, match="評価セットの JSON が見つかりません"
    ) as raised:
        score_business.main(["--sets", str(tmp_path / "missing.json")])

    assert raised.value.code == 2
