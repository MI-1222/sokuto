"""Noul の CheckList 形式の診断用評価モジュールのユニットテスト。

サーバーを起動せず、評価項目の組み立てと、疑似の推論結果を通した集計を検証する。
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from eval.noul import noul_checklist
from eval.noul.noul_checklist import (
    CAPABILITIES,
    CAPABILITY_NEGATION,
    CAPABILITY_NUMERIC,
    ChecklistCase,
    build_checklist_items,
    format_checklist_summary,
    load_checklist,
    parse_checklist,
    run_checklist_diagnostic,
    summarize_checklist,
)

SERVER_PRESUMPTIVE_NEGATIVE_ENDINGS = (
    "ではないでしょうか",
    "じゃないでしょうか",
    "ではないですか",
    "じゃないですか",
    "ではありませんか",
    "じゃありませんか",
    "ではないか",
    "じゃないか",
)


def make_raw(**overrides: Any) -> dict[str, Any]:
    """検証用の生データの 1 件を作る。"""
    raw: dict[str, Any] = {
        "id": "c1",
        "capability": CAPABILITY_NEGATION,
        "state": "本文。",
        "question": "成り立つか。",
        "label": True,
    }
    raw.update(overrides)
    return raw


def make_case(
    case_id: str = "c1", capability: str = CAPABILITY_NEGATION, label: bool = True
) -> ChecklistCase:
    """検証用の件を作る。"""
    return ChecklistCase(
        case_id=case_id,
        capability=capability,
        state=f"{case_id} の本文。",
        question=f"{case_id} は成り立つか。",
        label=label,
    )


def make_record(
    case_id: str,
    probability: float | None,
    label: bool,
    capability: str = CAPABILITY_NEGATION,
    expect_uncertain: bool = False,
) -> dict[str, Any]:
    """検証用の記録を作る。`probability` が None なら失敗の記録にする。"""
    record: dict[str, Any] = {
        "id": f"noul-checklist-{case_id}",
        "status": "ok" if probability is not None else "error",
        "type": "noul",
        "label": label,
        "meta": {
            "capability": capability,
            "case_id": case_id,
            "expect_uncertain": expect_uncertain,
        },
    }
    if probability is not None:
        record["probability"] = probability
    return record


def test_parse_checklist_reads_fields() -> None:
    """生データから各項目を読み込めることの確認。"""
    case = parse_checklist({"cases": [make_raw()]})[0]
    assert case == ChecklistCase(
        case_id="c1",
        capability=CAPABILITY_NEGATION,
        state="本文。",
        question="成り立つか。",
        label=True,
    )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"cases": []}, "cases が空"),
        ({}, "cases が空"),
        ({"cases": [make_raw(id="")]}, "id は空でない"),
        ({"cases": [make_raw(capability="unknown")]}, "未知の切り口"),
        ({"cases": [make_raw(state=" ")]}, "state は空でない"),
        ({"cases": [make_raw(question=None)]}, "question は空でない"),
        ({"cases": [make_raw(label="true")]}, "label は真偽値"),
        ({"cases": [make_raw(), make_raw(state="別の本文。")]}, "識別子が重複"),
        ({"cases": [make_raw(), make_raw(id="c2")]}, "State と質問の組が重複"),
        (
            {"cases": [make_raw(), make_raw(id="c2", question="成り立つか？")]},
            "State と質問の組が重複",
        ),
        (
            {"cases": [make_raw(), make_raw(id="c2", question=" 成り立つか。")]},
            "State と質問の組が重複",
        ),
        ({"cases": [make_raw(label=1)]}, "label は真偽値"),
        ({"cases": [make_raw(question="。？")]}, "約物と空白だけ"),
    ],
    ids=[
        "empty",
        "missing",
        "blank-id",
        "unknown-capability",
        "blank-state",
        "null-question",
        "string-label",
        "duplicate-id",
        "duplicate-input",
        "duplicate-input-differing-terminal-mark",
        "duplicate-input-differing-leading-space",
        "integer-label",
        "question-only-marks",
    ],
)
def test_parse_checklist_rejects_invalid(raw: dict[str, Any], message: str) -> None:
    """不正な生データが、理由を示す例外になることの確認。"""
    with pytest.raises(ValueError, match=message):
        parse_checklist(raw)


def test_bundled_checklist_covers_every_capability_with_balanced_labels() -> None:
    """同梱の評価セットが、全切り口を含み、真の件が各切り口で 5 件であることの確認。

    `missing_info` は、真、矛盾する偽、保留を期待する件が 5 件ずつで、15 件である。
    `regression` は、真と偽が 1 件ずつの 2 件である。
    """
    cases = load_checklist()
    expected_counts = {"missing_info": (15, 5), "regression": (2, 1)}
    for capability in CAPABILITIES:
        group = [case for case in cases if case.capability == capability]
        expected_count, expected_true = expected_counts.get(capability, (10, 5))
        assert len(group) == expected_count, capability
        assert sum(case.label for case in group) == expected_true, capability
    contradicted = [
        case
        for case in cases
        if case.capability == "missing_info"
        and not case.label
        and not case.expect_uncertain
    ]
    assert len(contradicted) == 5


def test_bundled_checklist_questions_survive_server_normalization() -> None:
    """質問が、サーバーの正規化で別の文面に変わる語尾で終わっていないことの確認。"""
    for case in load_checklist():
        statement = case.question.rstrip("。？?！! ")
        assert not statement.endswith(SERVER_PRESUMPTIVE_NEGATIVE_ENDINGS), case.case_id


def test_build_checklist_items_keeps_label_and_meta() -> None:
    """評価項目が、質問の型、正解、メタ情報を持つことの確認。"""
    item = build_checklist_items([make_case(label=False)])[0]
    assert item.item_id == "noul-checklist-c1"
    assert item.question == {"type": "noul", "instructions": "c1 は成り立つか。"}
    assert item.label is False
    assert item.meta == {
        "capability": CAPABILITY_NEGATION,
        "case_id": "c1",
        "expect_uncertain": False,
    }


def test_build_checklist_items_passes_expect_uncertain_to_meta() -> None:
    """保留を期待する件が、メタ情報に引き継がれることの確認。"""
    case = ChecklistCase("c1", CAPABILITY_NEGATION, "本文。", "質問か。", False, True)
    assert build_checklist_items([case])[0].meta["expect_uncertain"] is True


def test_build_checklist_items_rejects_duplicate_ids() -> None:
    """識別子が重複する件で、例外になることの確認。"""
    with pytest.raises(ValueError, match="識別子が重複"):
        build_checklist_items([make_case(), make_case()])


def test_summarize_perfect_model() -> None:
    """全問正解のとき、正解率が 1 で誤答が無いことの確認。"""
    records = [make_record("a", 0.9, True), make_record("b", 0.1, False)]
    result = summarize_checklist(records)["all"]
    assert result.accuracy == 1.0
    assert result.wrong_ids == ()
    assert result.positive_rate == 0.5
    assert result.predicted_true_rate == 0.5
    assert result.ci_high == pytest.approx(1.0)
    assert 0.0 < result.ci_low < 1.0


def test_summarize_groups_by_capability_and_lists_wrong_ids() -> None:
    """切り口ごとに集計され、誤答の識別子が出ることの確認。"""
    records = [
        make_record("a", 0.9, True),
        make_record("b", 0.9, False),
        make_record("c", 0.2, False, CAPABILITY_NUMERIC),
    ]
    summary = summarize_checklist(records)
    assert set(summary) == {"all", "capability=negation", "capability=numeric"}
    assert summary["capability=negation"].accuracy == 0.5
    assert summary["capability=negation"].wrong_ids == ("b",)
    assert summary["capability=numeric"].accuracy == 1.0
    assert summary["all"].count == 3


def test_summarize_threshold_boundary_counts_half_as_true() -> None:
    """確率がちょうど 0.5 のとき、真と答えたと数えることの確認。"""
    result = summarize_checklist([make_record("a", 0.5, True)])["all"]
    assert result.accuracy == 1.0
    assert result.predicted_true_rate == 1.0


def test_summarize_counts_failed_records_outside_accuracy() -> None:
    """失敗した記録が、失敗に数えられ、正解率から外れることの確認。"""
    records = [make_record("a", 0.9, True), make_record("b", None, False)]
    result = summarize_checklist(records)["all"]
    assert (result.count, result.failed, result.accuracy) == (1, 1, 1.0)


def test_summarize_omits_group_without_successes() -> None:
    """成功した記録が無い切り口が、結果に含まれないことの確認。"""
    records = [
        make_record("a", 0.9, True),
        make_record("b", None, True, CAPABILITY_NUMERIC),
    ]
    assert "capability=numeric" not in summarize_checklist(records)


def test_summarize_returns_empty_when_nothing_succeeds() -> None:
    """全件が失敗したとき、空の結果になることの確認。"""
    assert summarize_checklist([make_record("a", None, True)]) == {}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["meta"].pop("case_id"), "meta の capability、case_id"),
        (lambda r: r["meta"].update(capability="unknown"), "未知の切り口"),
        (lambda r: r.update(probability=1.5), "probability は"),
        (lambda r: r.pop("probability"), "probability は"),
    ],
    ids=["no-case-id", "unknown-capability", "out-of-range", "missing-probability"],
)
def test_summarize_rejects_invalid_records(mutate: Any, message: str) -> None:
    """不正な記録が、理由を示す例外になることの確認。"""
    record = make_record("a", 0.9, True)
    mutate(record)
    with pytest.raises(ValueError, match=message):
        summarize_checklist([record])


def test_summarize_rejects_non_bool_label() -> None:
    """成功した記録の正解が真偽値でないとき、TypeError になることの確認。"""
    record = make_record("a", 0.9, True)
    record["label"] = 1
    with pytest.raises(TypeError):
        summarize_checklist([record])


def test_summarize_rejects_duplicate_records() -> None:
    """同じ件の記録が複数あるとき、例外になることの確認。"""
    with pytest.raises(ValueError, match="複数あります"):
        summarize_checklist([make_record("a", 0.9, True), make_record("a", 0.1, True)])


def make_server(mode: str) -> Any:
    """疑似サーバーを作る。

    `reader` は正解どおりに答え、保留を期待する件には 0.5 を返す。
    `binary` は保留を期待する件にも、偽 (0.05) と言い切る。
    `constant` は常に真に寄せて答える。
    """
    by_input = {(case.state, case.question): case for case in load_checklist()}

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for question_id, question in payload["questions"].items():
            case = by_input[(payload["state"], question["instructions"])]
            truth = True if mode == "constant" else case.label
            probability = 0.95 if truth else 0.05
            if mode == "reader" and case.expect_uncertain:
                probability = 0.5
            answers[question_id] = {
                "type": "noul",
                "noul": probability,
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_checklist_diagnostic_reader_scores_perfect() -> None:
    """正解どおりに答える疑似サーバーで、全切り口の正解率が 1 になることの確認。"""
    cases = load_checklist()
    items, records, summary = run_checklist_diagnostic(make_server("reader"), cases)
    assert len(items) == len(records) == len(cases)
    assert {name for name in summary if name != "all"} == {
        f"capability={c}" for c in CAPABILITIES
    }
    assert all(result.accuracy == 1.0 for result in summary.values())
    missing = summary["capability=missing_info"]
    assert (missing.uncertain_count, missing.uncertain_in_band_rate) == (5, 1.0)
    assert missing.binary_accuracy == pytest.approx(10 / 15)


def test_run_checklist_diagnostic_half_everywhere_does_not_score_perfect() -> None:
    """常に 0.5 を返す縮退したモデルが、`missing_info` で満点にならないことの確認。

    保留を期待する件は帯に入り、真の件も 0.5 以上で正解になるが、矛盾する偽の件は誤答になる。
    """

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers = {
            question_id: {"type": "noul", "noul": 0.5, "gating": {}}
            for question_id in payload["questions"]
        }
        return 200, {"answers": answers}

    _, _, summary = run_checklist_diagnostic(query, load_checklist())
    missing = summary["capability=missing_info"]
    assert missing.accuracy == pytest.approx(10 / 15)
    assert missing.uncertain_in_band_rate == 1.0
    assert summary["all"].accuracy == pytest.approx(31 / 57)


def test_run_checklist_diagnostic_binary_answers_fail_uncertain_cases() -> None:
    """保留を期待する件に偽と言い切る疑似サーバーで、帯の外と数え、二値では正解になることの確認。"""
    _, _, summary = run_checklist_diagnostic(make_server("binary"), load_checklist())
    missing = summary["capability=missing_info"]
    assert missing.accuracy == pytest.approx(10 / 15)
    assert missing.binary_accuracy == 1.0
    assert missing.uncertain_in_band_rate == 0.0
    assert len(missing.wrong_ids) == 5
    assert summary["all"].accuracy == pytest.approx(52 / 57)


def test_run_checklist_diagnostic_constant_true_scores_only_true_cases() -> None:
    """常に真と答える疑似サーバーで、正解は真の件だけになり、誤答が偽の件になることの確認。"""
    cases = load_checklist()
    _, _, summary = run_checklist_diagnostic(make_server("constant"), cases)
    assert summary["all"].accuracy == pytest.approx(26 / 57)
    assert summary["all"].predicted_true_rate == 1.0
    assert set(summary["all"].wrong_ids) == {c.case_id for c in cases if not c.label}


def test_format_checklist_summary_lists_wrong_ids() -> None:
    """表示用の表に、集計名と誤答の識別子が出ることの確認。"""
    summary = summarize_checklist([make_record("a", 0.9, False)])
    text = format_checklist_summary(summary)
    assert "capability=negation" in text
    assert text.splitlines()[1].endswith("a")


RELATIVE_DATE_WORDS = (
    "今日",
    "昨日",
    "明日",
    "今週",
    "先週",
    "来週",
    "今月",
    "先月",
    "来月",
    "今年",
    "去年",
    "来年",
    "一昨日",
    "明後日",
    "おととい",
    "あさって",
    "きのう",
    "きょう",
    "あした",
    "today",
    "yesterday",
    "tomorrow",
)


ALLOWED_RELATIVE_WORDS: dict[str, tuple[str, ...]] = {
    "regression-quickstart-churn-risk": ("先週",),
    "regression-quickstart-churn-risk-control": ("先週",),
}
"""実際の例の文面を保つため、相対日時の語を許す件。"""


def test_bundled_checklist_does_not_depend_on_run_date() -> None:
    """State と質問に相対日時の語が無く、実行日で正解が変わらないことの確認。

    サーバーは相対日時の語に日付を注記し、State の末尾に現在時刻を付ける。
    quickstart の文面をそのまま使う件だけ、「先週」を許す (`ALLOWED_RELATIVE_WORDS`)。
    解約の意思の有無で正解が決まり、日付の注記では変わらない。
    """
    for case in load_checklist():
        text = case.state + case.question
        allowed = ALLOWED_RELATIVE_WORDS.get(case.case_id, ())
        assert not re.search(r"20\d\d[年/-]", text), case.case_id
        assert not any(
            word in text.lower() and word not in allowed for word in RELATIVE_DATE_WORDS
        ), case.case_id


def test_summarize_wilson_interval_matches_known_values() -> None:
    """2 件中 2 件正解の Wilson 区間 (95%) が、既知の値と一致することの確認。"""
    result = summarize_checklist(
        [make_record("a", 0.9, True), make_record("b", 0.8, True)]
    )["all"]
    assert result.ci_low == pytest.approx(0.3424, abs=1e-4)
    assert result.ci_high == pytest.approx(1.0, abs=1e-9)
    assert result.mean_probability == pytest.approx(0.85)


def test_summarize_just_below_threshold_counts_as_false() -> None:
    """確率が 0.5 をわずかに下回るとき、偽と答えたと数えることの確認。"""
    result = summarize_checklist([make_record("a", 0.4999, True)])["all"]
    assert result.accuracy == 0.0
    assert result.predicted_true_rate == 0.0
    assert result.wrong_ids == ("a",)


@pytest.mark.parametrize("probability", [-0.1, True, "0.5", float("nan")])
def test_summarize_rejects_invalid_probability_values(probability: Any) -> None:
    """範囲外、真偽値、文字列、NaN の確率が、例外になることの確認。"""
    record = make_record("a", 0.9, True)
    record["probability"] = probability
    with pytest.raises(ValueError, match="probability は"):
        summarize_checklist([record])


def test_summarize_constant_true_groups_each_capability() -> None:
    """常に真と答える入力で、切り口ごとの正解率が、真の件の割合になることの確認。"""
    cases = load_checklist()
    _, _, summary = run_checklist_diagnostic(make_server("constant"), cases)
    for capability in CAPABILITIES:
        group = [case for case in cases if case.capability == capability]
        expected = sum(case.label for case in group) / len(group)
        assert summary[f"capability={capability}"].accuracy == pytest.approx(expected)


def test_format_checklist_summary_has_header_and_aligned_columns() -> None:
    """表示用の表が、ヘッダ行と同じ列数の行を出し、空の集計ではヘッダだけになることの確認。"""
    summary = summarize_checklist([make_record("a", 0.9, True)])
    lines = format_checklist_summary(summary).splitlines()
    assert lines[0].startswith("集計名\t件数")
    assert len(lines[1].split("\t")) == len(lines[0].split("\t"))
    assert lines[1].split("\t")[:4] == ["all", "1", "0", "1.000"]
    assert "保留の帯内率" in lines[0]
    assert lines[1].split("\t")[7:9] == ["0", "-"]
    assert format_checklist_summary({}).splitlines() == lines[:1]


def test_main_runs_with_custom_checklist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--checklist` で指定した評価セットを読み、結果をファイルに保存することの確認。"""
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({"cases": [make_raw(label=False)]}), encoding="utf-8")
    monkeypatch.setattr(
        noul_checklist,
        "http_query_fn",
        lambda *_: (
            lambda payload: (
                200,
                {
                    "answers": {
                        qid: {"type": "noul", "noul": 0.9, "gating": {}}
                        for qid in payload["questions"]
                    }
                },
            )
        ),
    )
    output_dir = tmp_path / "out"
    assert (
        noul_checklist.main(
            ["--checklist", str(custom), "--output-dir", str(output_dir)]
        )
        == 0
    )
    assert "capability=negation" in capsys.readouterr().out
    for name in ("items.jsonl", "records.jsonl"):
        lines = (output_dir / name).read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == ["noul-checklist-c1"], name
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all"]["accuracy"] == 0.0
    assert summary["all"]["wrong_ids"] == ["c1"]


def test_main_rejects_existing_output_dir(tmp_path: Path) -> None:
    """保存先が既に存在するとき、推論せずに終了することの確認。"""
    with pytest.raises(SystemExit) as raised:
        noul_checklist.main(["--output-dir", str(tmp_path)])
    assert raised.value.code == 2


def test_bundled_checklist_marks_unstated_facts_as_uncertain() -> None:
    """同梱の評価セットで、保留を期待する件が `missing_info` の偽の件だけであることの確認。"""
    cases = load_checklist()
    uncertain = [case for case in cases if case.expect_uncertain]
    assert len(uncertain) == 5
    assert all(
        case.capability == "missing_info" and not case.label for case in uncertain
    )


@pytest.mark.parametrize(
    ("probability", "in_band"),
    [
        (0.35, True),
        (0.5, True),
        (0.65, True),
        (0.3499, False),
        (0.6501, False),
        (0.05, False),
    ],
    ids=["lower-edge", "center", "upper-edge", "just-below", "just-above", "far"],
)
def test_summarize_uncertain_case_uses_band(probability: float, in_band: bool) -> None:
    """保留を期待する件が、0.5 ± 帯の両端を含めて帯の中かで判定されることの確認。"""
    record = make_record("a", probability, False, expect_uncertain=True)
    result = summarize_checklist([record])["all"]
    assert result.accuracy == (1.0 if in_band else 0.0)
    assert result.uncertain_in_band_rate == result.accuracy
    assert result.uncertain_count == 1
    assert result.wrong_ids == (() if in_band else ("a",))


def test_summarize_regular_case_ignores_band() -> None:
    """通常の件は、帯に入っていても真偽の一致で判定されることの確認。"""
    result = summarize_checklist([make_record("a", 0.5, False)])["all"]
    assert result.accuracy == 0.0
    assert result.uncertain_count == 0
    assert result.uncertain_in_band_rate is None


def test_summarize_binary_accuracy_counts_uncertain_cases_as_false_label() -> None:
    """二値の正解率が、保留を期待する件を、偽の正解として数えることの確認。"""
    records = [
        make_record("a", 0.5, False, expect_uncertain=True),
        make_record("b", 0.1, False, expect_uncertain=True),
        make_record("c", 0.9, True),
    ]
    result = summarize_checklist(records)["all"]
    assert result.accuracy == pytest.approx(2 / 3)
    assert result.binary_accuracy == pytest.approx(2 / 3)
    assert result.wrong_ids == ("b",)
    assert result.uncertain_in_band_rate == 0.5


def test_parse_checklist_reads_expect_uncertain() -> None:
    """`expect_uncertain` を読み込み、省略時は偽になることの確認。"""
    cases = parse_checklist(
        {
            "cases": [
                make_raw(id="a", label=False, expect_uncertain=True),
                make_raw(id="b", state="別の本文。"),
            ]
        }
    )
    assert [case.expect_uncertain for case in cases] == [True, False]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"label": True, "expect_uncertain": True}, "label は、偽"),
        ({"label": False, "expect_uncertain": "yes"}, "expect_uncertain は真偽値"),
    ],
    ids=["true-label", "non-bool"],
)
def test_parse_checklist_rejects_invalid_expect_uncertain(
    overrides: dict[str, Any], message: str
) -> None:
    """`expect_uncertain` の不正な組み合わせが、例外になることの確認。"""
    with pytest.raises(ValueError, match=message):
        parse_checklist({"cases": [make_raw(**overrides)]})


def test_summarize_rejects_non_bool_expect_uncertain_in_meta() -> None:
    """記録の `expect_uncertain` が真偽値でないとき、TypeError になることの確認。"""
    record = make_record("a", 0.9, True)
    record["meta"]["expect_uncertain"] = "yes"
    with pytest.raises(TypeError, match="expect_uncertain"):
        summarize_checklist([record])


def test_parse_checklist_normalizes_question_whitespace_and_marks() -> None:
    """質問の全角空白や、約物の前後の空白だけが違う件が、重複と見なされることの確認。"""
    raw = {
        "cases": [
            make_raw(),
            make_raw(id="c2", question="成り立つか\u3000。"),
        ]
    }
    with pytest.raises(ValueError, match="State と質問の組が重複"):
        parse_checklist(raw)


def test_bundled_checklist_regression_keeps_quickstart_churn_risk_state() -> None:
    """回帰の件が、クイックスタートの解約リスクの State を保ち、対照の State に解約の意思が無いことの確認。

    質問は、誤答を確認した当時の文面のまま残し、記録済みの結果と比べられるようにする。
    クイックスタートの現行の指示文とは照合しない。
    """
    group = {
        case.case_id: case
        for case in load_checklist()
        if case.capability == "regression"
    }
    target = group["regression-quickstart-churn-risk"]
    control = group["regression-quickstart-churn-risk-control"]
    quickstart = Path(__file__).parents[3] / "docs/getting-started/quickstart.md"
    assert quickstart.exists(), "quickstart.md が見つかりません。"
    text = quickstart.read_text(encoding="utf-8")
    assert target.state in text
    assert target.question == control.question
    target_sentences = target.state.split("。")
    control_sentences = control.state.split("。")
    removed = [s for s in target_sentences if s not in control_sentences]
    assert len(removed) == 1
    assert "解約" in removed[0]
    assert [s for s in target_sentences if s in control_sentences] == control_sentences
    assert (target.label, control.label) == (True, False)
    assert "解約" in target.state
    assert not any(word in control.state for word in ("解約", "契約解除", "乗り換え"))


def test_main_exits_with_usage_error_when_checklist_is_missing(tmp_path: Path) -> None:
    """評価セットの JSON が無い場合は、推論せずに終了コード 2 で止まる。"""

    with pytest.raises(
        SystemExit, match="CheckList の評価セットが見つかりません"
    ) as raised:
        noul_checklist.main(["--checklist", str(tmp_path / "missing.json")])

    assert raised.value.code == 2
