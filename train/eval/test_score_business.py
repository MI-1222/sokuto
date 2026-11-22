"""業務 Score の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論結果を通した集計を検証する。
"""

import json
from typing import Any

import pytest

from eval import score_business
from eval.score_business import (
    FORMS,
    LADDER_SIZE,
    SCALE_SIZES,
    BusinessState,
    BusinessTopic,
    LadderEntry,
    build_business_items,
    build_business_question,
    build_descriptions,
    gold_level,
    load_business_topics,
    parse_topics,
    run_business_diagnostic,
    select_ladder_steps,
    summarize_business,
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
    """サーバーが重複を拒否するため、重複ありの形式を含まないことの確認。"""
    assert "duplicate" not in FORMS


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("num_levels", SCALE_SIZES)
def test_build_descriptions_are_unique_after_trim(num_levels: int, form: str) -> None:
    """どの組み合わせでも、前後の空白を除いた説明文が重複しないことの確認 (サーバーの契約)。"""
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
    with pytest.raises(SystemExit, match="既に存在"):
        score_business.main(["--output-dir", str(tmp_path)])


def test_main_saves_three_output_files(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` に items.jsonl、records.jsonl、summary.json が保存されることの確認。"""
    monkeypatch.setattr(
        score_business, "http_query_fn", lambda *_: make_oracle_server()
    )
    output_dir = tmp_path / "out"
    score_business.main(
        ["--scale-sizes", "3", "--forms", "short", "--output-dir", str(output_dir)]
    )
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "items.jsonl",
        "records.jsonl",
        "summary.json",
    ]
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert set(summary) == {"M=3", "M=3/short"}
