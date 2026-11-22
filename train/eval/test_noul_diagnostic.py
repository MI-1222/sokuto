"""Noul の診断用評価モジュールのユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論結果を通した集計を検証する。
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from eval import noul_diagnostic
from eval.noul_diagnostic import (
    SIDE_CHANGED,
    SIDE_NEGATED,
    SIDE_ORIGINAL,
    QuestionPair,
    StatePair,
    build_question_pair_items,
    build_state_pair_items,
    format_question_pair_summary,
    format_state_pair_summary,
    load_question_pairs,
    load_state_pairs,
    parse_question_pairs,
    parse_state_pairs,
    run_question_pair_diagnostic,
    run_state_pair_diagnostic,
    summarize_question_pairs,
    summarize_state_pairs,
)


def make_pair(
    pair_id: str = "p1", domain: str = "d1", label: bool = True
) -> QuestionPair:
    """検証用の質問の対を作る。"""
    return QuestionPair(
        pair_id=pair_id,
        domain=domain,
        state=f"{pair_id} の本文。",
        question=f"{pair_id} は成り立つか。",
        negated_question=f"{pair_id} は成り立たないか。",
        label=label,
    )


def make_raw(**overrides: Any) -> dict[str, Any]:
    """検証用の生データの 1 組を作る。"""
    raw: dict[str, Any] = {
        "id": "p1",
        "domain": "d1",
        "state": "本文。",
        "question": "成り立つか。",
        "negated_question": "成り立たないか。",
        "label": True,
    }
    raw.update(overrides)
    return raw


def make_record(
    pair_id: str,
    side: str,
    probability: float,
    label: bool,
    domain: str = "d1",
    status: str = "ok",
) -> dict[str, Any]:
    """検証用の記録を作る。"""
    record: dict[str, Any] = {
        "id": f"noul-qpair-{pair_id}-{side}",
        "status": status,
        "type": "noul",
        "label": label,
        "meta": {"domain": domain, "pair_id": pair_id, "side": side},
    }
    if status == "ok":
        record["probability"] = probability
    return record


def make_pair_records(
    pair_id: str,
    original: float,
    negated: float,
    label: bool = True,
    domain: str = "d1",
) -> list[dict[str, Any]]:
    """肯定側と否定側の記録を作る。否定側の正解は肯定側の反対。"""
    return [
        make_record(pair_id, SIDE_ORIGINAL, original, label, domain),
        make_record(pair_id, SIDE_NEGATED, negated, not label, domain),
    ]


def test_parse_question_pairs_reads_fields() -> None:
    """生データから、全項目が読み込まれることの確認。"""
    pairs = parse_question_pairs(
        {"pairs": [make_raw(), make_raw(id="p2", label=False)]}
    )
    assert [pair.pair_id for pair in pairs] == ["p1", "p2"]
    assert pairs[0] == QuestionPair(
        pair_id="p1",
        domain="d1",
        state="本文。",
        question="成り立つか。",
        negated_question="成り立たないか。",
        label=True,
    )
    assert pairs[1].label is False


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "pairs"),
        ({"pairs": []}, "pairs"),
        ({"pairs": [make_raw(id="")]}, "id"),
        ({"pairs": [make_raw(domain=" ")]}, "domain"),
        ({"pairs": [make_raw(state=1)]}, "state"),
        ({"pairs": [make_raw(question="")]}, "question"),
        ({"pairs": [make_raw(negated_question=None)]}, "negated_question"),
        ({"pairs": [make_raw(label="true")]}, "label"),
        ({"pairs": [make_raw(label=1)]}, "label"),
        ({"pairs": [make_raw(), make_raw()]}, "重複"),
        ({"pairs": [make_raw(negated_question="成り立つか。")]}, "同じ"),
        ({"pairs": [make_raw(negated_question="成り立つか？")]}, "同じ"),
    ],
    ids=[
        "no_key",
        "empty",
        "empty_id",
        "blank_domain",
        "state_not_str",
        "empty_question",
        "none_negated",
        "label_str",
        "label_int",
        "duplicate_id",
        "same_question",
        "same_question_other_mark",
    ],
)
def test_parse_question_pairs_rejects_invalid(
    raw: dict[str, Any], message: str
) -> None:
    """不正な生データを ValueError で拒否することの確認。"""
    with pytest.raises(ValueError, match=message):
        parse_question_pairs(raw)


def test_bundled_question_pairs_are_valid_and_balanced() -> None:
    """同梱の評価セットが読み込め、30 組以上で、正解が真の組と偽の組が同数であることの確認。"""
    pairs = load_question_pairs()
    assert len(pairs) >= 30
    assert sum(pair.label for pair in pairs) * 2 == len(pairs)
    domains: dict[str, list[bool]] = {}
    for pair in pairs:
        domains.setdefault(pair.domain, []).append(pair.label)
    assert len(domains) >= 5
    for labels in domains.values():
        assert sum(labels) * 2 == len(labels)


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
"""サーバーが肯定命題へ正規化する、推量確認の否定疑問の語尾。

`crates/sokuto-server/src/guardrails/sanitization.rs` の `PRESUMPTIVE_NEGATIVE_ENDINGS` と同じ内容。
"""


def test_bundled_negated_questions_survive_server_normalization() -> None:
    """否定の質問が、サーバーの正規化で肯定の文面に戻る語尾で終わっていないことの確認。

    「〜ではないか」はサーバーが「〜」へ正規化するため、肯定の質問と同じ入力になってしまう。
    """
    for pair in load_question_pairs():
        statement = pair.negated_question.rstrip("。？?！! ")
        assert not statement.endswith(SERVER_PRESUMPTIVE_NEGATIVE_ENDINGS), pair.pair_id


def test_bundled_question_pairs_have_unique_states() -> None:
    """同梱の評価セットで、State が組ごとに異なることの確認。

    疑似サーバーが State から組を引くため、State の重複は集計の取り違えにつながる。
    """
    pairs = load_question_pairs()
    assert len({pair.state for pair in pairs}) == len(pairs)


def test_build_question_pair_items_makes_two_items_per_pair() -> None:
    """1 組から、肯定と否定の 2 項目が、同じ State で作られることの確認。"""
    items = build_question_pair_items(
        [make_pair(label=True), make_pair("p2", label=False)]
    )
    assert [item.item_id for item in items] == [
        "noul-qpair-p1-original",
        "noul-qpair-p1-negated",
        "noul-qpair-p2-original",
        "noul-qpair-p2-negated",
    ]
    original, negated = items[0], items[1]
    assert original.state == negated.state == "p1 の本文。"
    assert original.question == {"type": "noul", "instructions": "p1 は成り立つか。"}
    assert negated.question == {
        "type": "noul",
        "instructions": "p1 は成り立たないか。",
    }
    assert original.label is True
    assert negated.label is False
    assert items[2].label is False
    assert items[3].label is True
    assert original.meta == {"domain": "d1", "pair_id": "p1", "side": SIDE_ORIGINAL}
    assert negated.meta == {"domain": "d1", "pair_id": "p1", "side": SIDE_NEGATED}


def test_build_question_pair_items_rejects_duplicate_pair_ids() -> None:
    """組の識別子が重複する場合に ValueError で拒否することの確認。"""
    with pytest.raises(ValueError, match="重複"):
        build_question_pair_items([make_pair("p1"), make_pair("p1")])


def test_build_question_pair_items_handles_empty() -> None:
    """空の入力から空の項目が返ることの確認。"""
    assert build_question_pair_items([]) == []


def test_summarize_perfect_model() -> None:
    """質問を読めているモデルで、同時正解率が 1、非対称誤差が 0 になることの確認。"""
    records = [
        *make_pair_records("a", 0.9, 0.1, label=True),
        *make_pair_records("b", 0.2, 0.8, label=False),
    ]
    summary = summarize_question_pairs(records)["all"]
    assert summary.count_pairs == 2
    assert summary.failed_pairs == 0
    assert summary.pair_accuracy == pytest.approx(1.0)
    assert summary.accuracy == pytest.approx(1.0)
    assert summary.mean_asymmetry == pytest.approx(0.0)
    assert summary.max_asymmetry == pytest.approx(0.0)
    assert summary.same_side_rate == pytest.approx(0.0)
    assert summary.positive_rate == pytest.approx(0.5)


def test_summarize_ignores_question_when_probability_is_constant() -> None:
    """質問を無視して State の極性だけを返すモデルで、同時正解率が 0、同じ側の率が 1 になることの確認。

    同じ確率 0.8 を両側に返すと、真が正解の組だけ肯定側が当たり、偽が正解の組は否定側が当たる。
    どの組も片側しか当たらないため、同時正解率は 0 になる。
    """
    records = [
        *make_pair_records("a", 0.8, 0.8, label=True),
        *make_pair_records("b", 0.8, 0.8, label=False),
    ]
    summary = summarize_question_pairs(records)["all"]
    assert summary.pair_accuracy == pytest.approx(0.0)
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.same_side_rate == pytest.approx(1.0)
    assert summary.mean_asymmetry == pytest.approx(0.6)
    assert summary.max_asymmetry == pytest.approx(0.6)


def test_summarize_crossing_with_both_wrong_is_not_counted_as_correct() -> None:
    """両側とも誤答のまま 0.5 をまたぐ逆向きの反転を、同時正解に数えないことの確認。"""
    records = make_pair_records("a", 0.45, 0.55, label=True)
    summary = summarize_question_pairs(records)["all"]
    assert summary.pair_accuracy == pytest.approx(0.0)
    assert summary.accuracy == pytest.approx(0.0)
    assert summary.same_side_rate == pytest.approx(0.0)
    assert summary.mean_asymmetry == pytest.approx(0.0)


def test_summarize_asymmetry_values() -> None:
    """非対称誤差が `|p + p' - 1|` の平均と最大で出ることの確認。"""
    records = [
        *make_pair_records("a", 0.9, 0.2, label=True),
        *make_pair_records("b", 0.7, 0.7, label=True),
        *make_pair_records("c", 0.1, 0.1, label=True),
    ]
    summary = summarize_question_pairs(records)["all"]
    assert summary.mean_asymmetry == pytest.approx((0.1 + 0.4 + 0.8) / 3)
    assert summary.max_asymmetry == pytest.approx(0.8)


def test_summarize_threshold_boundary_counts_half_as_true() -> None:
    """確率ちょうど 0.5 を真と判定することの確認 (`metrics.py` の Noul と同じ扱い)。"""
    records = make_pair_records("a", 0.5, 0.5, label=True)
    summary = summarize_question_pairs(records)["all"]
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.pair_accuracy == pytest.approx(0.0)
    assert summary.same_side_rate == pytest.approx(1.0)


def test_summarize_groups_by_domain() -> None:
    """全体とドメインごとに集計が分かれることの確認。"""
    records = [
        *make_pair_records("a", 0.9, 0.1, label=True, domain="x"),
        *make_pair_records("b", 0.8, 0.8, label=True, domain="y"),
    ]
    summary = summarize_question_pairs(records)
    assert set(summary) == {"all", "domain=x", "domain=y"}
    assert summary["all"].count_pairs == 2
    assert summary["all"].pair_accuracy == pytest.approx(0.5)
    assert summary["domain=x"].pair_accuracy == pytest.approx(1.0)
    assert summary["domain=y"].pair_accuracy == pytest.approx(0.0)


def test_summarize_counts_failed_and_missing_sides_as_failed_pairs() -> None:
    """片側の失敗と、片側の欠落を、失敗した組として数えることの確認。"""
    records = [
        *make_pair_records("ok", 0.9, 0.1),
        make_record("err", SIDE_ORIGINAL, 0.0, True, status="error"),
        make_record("err", SIDE_NEGATED, 0.1, False),
        make_record("alone", SIDE_ORIGINAL, 0.9, True),
    ]
    summary = summarize_question_pairs(records)["all"]
    assert summary.count_pairs == 1
    assert summary.failed_pairs == 2


def test_summarize_counts_blocked_and_missing_original_as_failed_pairs() -> None:
    """遮断された記録と、肯定側が欠けた組を、失敗した組として数えることの確認。"""
    records = [
        *make_pair_records("ok", 0.9, 0.1),
        make_record("blocked", SIDE_ORIGINAL, 0.0, True, status="blocked"),
        make_record("blocked", SIDE_NEGATED, 0.1, False),
        make_record("alone", SIDE_NEGATED, 0.1, False),
    ]
    summary = summarize_question_pairs(records)["all"]
    assert summary.count_pairs == 1
    assert summary.failed_pairs == 2


def test_summarize_counts_failures_per_domain() -> None:
    """成功した組と失敗した組が混在するドメインで、失敗が数えられることの確認。"""
    records = [
        *make_pair_records("a", 0.9, 0.1, domain="x"),
        make_record("b", SIDE_ORIGINAL, 0.0, True, domain="x", status="error"),
        make_record("b", SIDE_NEGATED, 0.1, False, domain="x"),
        *make_pair_records("c", 0.9, 0.1, domain="y"),
    ]
    summary = summarize_question_pairs(records)
    assert summary["domain=x"].count_pairs == 1
    assert summary["domain=x"].failed_pairs == 1
    assert summary["domain=y"].failed_pairs == 0
    assert summary["all"].failed_pairs == 1


def test_summarize_omits_group_without_successful_pairs() -> None:
    """成功した組が無い集計名は、結果に含めないことの確認。"""
    records = [
        *make_pair_records("ok", 0.9, 0.1, domain="x"),
        make_record("err", SIDE_ORIGINAL, 0.0, True, domain="y", status="error"),
        make_record("err", SIDE_NEGATED, 0.1, False, domain="y"),
    ]
    summary = summarize_question_pairs(records)
    assert set(summary) == {"all", "domain=x"}
    assert summary["all"].failed_pairs == 1


def test_summarize_returns_empty_when_nothing_succeeds() -> None:
    """成功した組が 1 つも無い場合と、記録が空の場合に、空の結果が返ることの確認。"""
    assert summarize_question_pairs([]) == {}
    failed = [make_record("a", SIDE_ORIGINAL, 0.0, True, status="error")]
    assert summarize_question_pairs(failed) == {}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r[0]["meta"].pop("pair_id"), "meta"),
        (lambda r: r[0]["meta"].pop("side"), "meta"),
        (lambda r: r[0]["meta"].pop("domain"), "meta"),
        (lambda r: r[0]["meta"].update(side="other"), "向き"),
        (lambda r: r[0].update(probability=1.2), "probability"),
        (lambda r: r[0].update(probability=-0.1), "probability"),
        (lambda r: r[0].pop("probability"), "probability"),
        (lambda r: r[1].update(label=True), "反対"),
        (lambda r: r[0]["meta"].update(domain="other"), "ドメイン"),
    ],
    ids=[
        "no_pair_id",
        "no_side",
        "no_domain",
        "unknown_side",
        "probability_over_one",
        "probability_negative",
        "probability_missing",
        "same_labels",
        "domain_mismatch",
    ],
)
def test_summarize_rejects_invalid_records(mutate: Any, message: str) -> None:
    """不正な記録を ValueError で拒否することの確認。"""
    records = make_pair_records("a", 0.9, 0.1)
    mutate(records)
    with pytest.raises(ValueError, match=message):
        summarize_question_pairs(records)


@pytest.mark.parametrize("probability", [0.0, 1.0], ids=["zero", "one"])
def test_summarize_accepts_probability_bounds(probability: float) -> None:
    """確率が 0 と 1 の端の値を受け付けることの確認。"""
    records = make_pair_records("a", probability, 1.0 - probability)
    assert summarize_question_pairs(records)["all"].count_pairs == 1


@pytest.mark.parametrize(
    "probability",
    [float("nan"), float("inf"), True, "0.5"],
    ids=["nan", "inf", "bool", "str"],
)
def test_summarize_rejects_non_finite_or_non_numeric_probability(
    probability: Any,
) -> None:
    """NaN、無限大、真偽値、文字列の確率を ValueError で拒否することの確認。"""
    records = make_pair_records("a", 0.9, 0.1)
    records[0]["probability"] = probability
    with pytest.raises(ValueError, match="probability"):
        summarize_question_pairs(records)


def test_summarize_rejects_duplicate_side() -> None:
    """同じ組に同じ向きの記録が複数ある場合に拒否することの確認。"""
    records = make_pair_records("a", 0.9, 0.1)
    with pytest.raises(ValueError, match="複数"):
        summarize_question_pairs([*records, records[0]])


def test_summarize_rejects_non_bool_label() -> None:
    """成功した記録の正解が真偽値でない場合に TypeError で拒否することの確認。"""
    records = make_pair_records("a", 0.9, 0.1)
    records[0]["label"] = 1
    with pytest.raises(TypeError, match="真偽値"):
        summarize_question_pairs(records)


def make_server(mode: str) -> Any:
    """疑似サーバーを作る。

    `reader` は質問の文面が否定かどうかを読んで、State の極性に従って答える。
    `ignorer` は質問を読まず、常に State の極性 (肯定側の正解) に寄せて答える。
    評価は 1 問ずつ別のリクエストで推論するため、リクエストには質問が 1 つだけ載る。
    """
    pairs = {pair.state: pair for pair in load_question_pairs()}

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        pair = pairs[payload["state"]]
        answers: dict[str, Any] = {}
        for question_id, question in payload["questions"].items():
            assert question["type"] == "noul"
            assert question["instructions"] in (pair.question, pair.negated_question)
            negated = question["instructions"] == pair.negated_question
            truth = pair.label != negated if mode == "reader" else pair.label
            probability = 0.95 if truth else 0.05
            answers[question_id] = {
                "type": "noul",
                "noul": probability,
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_question_pair_diagnostic_reader_scores_perfect() -> None:
    """質問を読む疑似サーバーで、全組が同時正解になることの確認。"""
    pairs = load_question_pairs()
    items, records, summary = run_question_pair_diagnostic(make_server("reader"), pairs)
    assert len(items) == len(records) == 2 * len(pairs)
    assert summary["all"].count_pairs == len(pairs)
    assert summary["all"].pair_accuracy == pytest.approx(1.0)
    assert summary["all"].mean_asymmetry == pytest.approx(0.0)


def test_run_question_pair_diagnostic_ignorer_scores_zero_pair_accuracy() -> None:
    """質問を読まない疑似サーバーで、同時正解率が 0、同じ側の率が 1 になることの確認。"""
    pairs = load_question_pairs()
    _, _, summary = run_question_pair_diagnostic(make_server("ignorer"), pairs)
    assert summary["all"].pair_accuracy == pytest.approx(0.0)
    assert summary["all"].accuracy == pytest.approx(0.5)
    assert summary["all"].same_side_rate == pytest.approx(1.0)


def test_format_question_pair_summary_lists_each_group() -> None:
    """表示用の表に、集計名ごとの行と指標が入ることの確認。"""
    records = [
        *make_pair_records("a", 0.9, 0.1, domain="x"),
        *make_pair_records("b", 0.8, 0.8, domain="y"),
    ]
    text = format_question_pair_summary(summarize_question_pairs(records))
    lines = text.splitlines()
    assert lines[0].startswith("集計名")
    assert [line.split("\t")[0] for line in lines[1:]] == [
        "all",
        "domain=x",
        "domain=y",
    ]
    assert lines[1].split("\t")[1] == "2"


def test_main_saves_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`main` が項目、記録、集計を保存することの確認。"""
    monkeypatch.setattr(
        noul_diagnostic, "http_query_fn", lambda *_: make_server("reader")
    )
    output_dir = tmp_path / "out"
    noul_diagnostic.main(["--output-dir", str(output_dir)])
    pairs = load_question_pairs()
    lines = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * len(pairs)
    assert len(
        (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    ) == len(lines)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all"]["count_pairs"] == len(pairs)
    assert summary["all"]["pair_accuracy"] == pytest.approx(1.0)


def test_main_rejects_existing_output_dir(tmp_path: Path) -> None:
    """保存先が既に存在する場合に SystemExit で止まることの確認。"""
    with pytest.raises(SystemExit):
        noul_diagnostic.main(["--output-dir", str(tmp_path)])


def make_state_pair(
    pair_id: str = "p1", domain: str = "d1", label: bool = True
) -> StatePair:
    """検証用の State の対を作る。"""
    return StatePair(
        pair_id=pair_id,
        domain=domain,
        question=f"{pair_id} は成り立つか。",
        state=f"{pair_id} の元の本文。",
        changed_state=f"{pair_id} の変えた本文。",
        label=label,
    )


def make_state_raw(**overrides: Any) -> dict[str, Any]:
    """検証用の State の対の生データを作る。"""
    raw: dict[str, Any] = {
        "id": "p1",
        "domain": "d1",
        "question": "成り立つか。",
        "state": "元の本文。",
        "changed_state": "変えた本文。",
        "label": True,
    }
    raw.update(overrides)
    return raw


def make_state_record(
    pair_id: str,
    side: str,
    probability: float,
    label: bool,
    domain: str = "d1",
    status: str = "ok",
) -> dict[str, Any]:
    """State の対照の記録を作る。"""
    record = make_record(pair_id, side, probability, label, domain, status)
    record["id"] = f"noul-spair-{pair_id}-{side}"
    return record


def make_state_records(
    pair_id: str,
    original: float,
    changed: float,
    label: bool = True,
    domain: str = "d1",
) -> list[dict[str, Any]]:
    """元の State 側と変えた State 側の記録を作る。変えた側の正解は元の反対。"""
    return [
        make_state_record(pair_id, SIDE_ORIGINAL, original, label, domain),
        make_state_record(pair_id, SIDE_CHANGED, changed, not label, domain),
    ]


def test_parse_state_pairs_reads_fields() -> None:
    """生データから、全項目が読み込まれることの確認。"""
    pairs = parse_state_pairs(
        {
            "pairs": [
                make_state_raw(),
                make_state_raw(id="p2", state="b", changed_state="c", label=False),
            ]
        }
    )
    assert pairs[0] == StatePair(
        pair_id="p1",
        domain="d1",
        question="成り立つか。",
        state="元の本文。",
        changed_state="変えた本文。",
        label=True,
    )
    assert pairs[1].label is False


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "pairs"),
        ({"pairs": []}, "pairs"),
        ({"pairs": [make_state_raw(id="")]}, "id"),
        ({"pairs": [make_state_raw(domain=" ")]}, "domain"),
        ({"pairs": [make_state_raw(question=1)]}, "question"),
        ({"pairs": [make_state_raw(state="")]}, "state"),
        ({"pairs": [make_state_raw(changed_state=None)]}, "changed_state"),
        ({"pairs": [make_state_raw(label="true")]}, "label"),
        ({"pairs": [make_state_raw(label=1)]}, "label"),
        ({"pairs": [make_state_raw(), make_state_raw()]}, "重複"),
        ({"pairs": [make_state_raw(changed_state="元の本文。")]}, "同じ"),
        ({"pairs": [make_state_raw(changed_state=" 元の本文。\n")]}, "同じ"),
        ({"pairs": [make_state_raw(changed_state="  ")]}, "changed_state"),
        (
            {
                "pairs": [
                    make_state_raw(),
                    make_state_raw(id="p2", state="変えた本文。", changed_state="別。"),
                ]
            },
            "State が組をまたいで重複",
        ),
        (
            {
                "pairs": [
                    make_state_raw(),
                    make_state_raw(
                        id="p2", state=" 変えた本文。\n", changed_state="別。"
                    ),
                ]
            },
            "State が組をまたいで重複",
        ),
    ],
    ids=[
        "no_key",
        "empty",
        "empty_id",
        "blank_domain",
        "question_not_str",
        "empty_state",
        "none_changed",
        "label_str",
        "label_int",
        "duplicate_id",
        "same_state",
        "same_state_ignoring_whitespace",
        "blank_changed_state",
        "state_shared_between_pairs",
        "state_shared_between_pairs_ignoring_whitespace",
    ],
)
def test_parse_state_pairs_rejects_invalid(raw: dict[str, Any], message: str) -> None:
    """不正な生データを ValueError で拒否することの確認。"""
    with pytest.raises(ValueError, match=message):
        parse_state_pairs(raw)


def test_bundled_state_pairs_are_valid_and_balanced() -> None:
    """同梱の評価セットが読み込め、30 組以上で、各ドメインの正解が同数であることの確認。"""
    pairs = load_state_pairs()
    assert len(pairs) >= 30
    assert sum(pair.label for pair in pairs) * 2 == len(pairs)
    domains: dict[str, list[bool]] = {}
    for pair in pairs:
        domains.setdefault(pair.domain, []).append(pair.label)
    assert len(domains) >= 5
    for labels in domains.values():
        assert sum(labels) * 2 == len(labels)


def test_bundled_state_pairs_match_question_pairs_by_id() -> None:
    """同じ識別子の組で、質問とドメインが質問の対照と一致することの確認。"""
    question_pairs = {pair.pair_id: pair for pair in load_question_pairs()}
    for pair in load_state_pairs():
        assert pair.pair_id in question_pairs, pair.pair_id
        assert pair.question == question_pairs[pair.pair_id].question, pair.pair_id
        assert pair.domain == question_pairs[pair.pair_id].domain, pair.pair_id


def test_bundled_state_pairs_do_not_depend_on_run_date() -> None:
    """State が、実行日に答えが変わる日付を含まないことの確認。

    サーバーは State の末尾に現在時刻を付ける。2025 年から 2039 年の日付があると、実行日によって正解が変わる。
    """
    for pair in load_state_pairs():
        for text in (pair.state, pair.changed_state):
            years = [int(year) for year in re.findall(r"(\d{4})\s*[年/-]", text)]
            assert all(year < 2025 or year > 2039 for year in years), pair.pair_id


def test_build_state_pair_items_makes_two_items_per_pair() -> None:
    """1 組から、元と変えた State の 2 項目が、同じ質問で作られることの確認。"""
    items = build_state_pair_items(
        [make_state_pair(), make_state_pair("p2", label=False)]
    )
    assert [item.item_id for item in items] == [
        "noul-spair-p1-original",
        "noul-spair-p1-changed",
        "noul-spair-p2-original",
        "noul-spair-p2-changed",
    ]
    original, changed = items[0], items[1]
    assert (
        original.question
        == changed.question
        == {
            "type": "noul",
            "instructions": "p1 は成り立つか。",
        }
    )
    assert original.state == "p1 の元の本文。"
    assert changed.state == "p1 の変えた本文。"
    assert [item.label for item in items] == [True, False, False, True]
    assert original.meta == {"domain": "d1", "pair_id": "p1", "side": SIDE_ORIGINAL}
    assert changed.meta == {"domain": "d1", "pair_id": "p1", "side": SIDE_CHANGED}


def test_build_state_pair_items_rejects_duplicate_pair_ids() -> None:
    """組の識別子が重複する場合に ValueError で拒否することの確認。"""
    with pytest.raises(ValueError, match="重複"):
        build_state_pair_items([make_state_pair("p1"), make_state_pair("p1")])


def test_build_state_pair_items_handles_empty() -> None:
    """空の入力から空の項目が返ることの確認。"""
    assert build_state_pair_items([]) == []


def test_summarize_state_pairs_perfect_model() -> None:
    """State を読む完璧なモデルで、マージンが大きく、同時正解率が 1 になることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.1, label=True),
        *make_state_records("b", 0.2, 0.8, label=False),
    ]
    result = summarize_state_pairs(records)["all"]
    assert result.count_pairs == 2
    assert result.pair_accuracy == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(1.0)
    assert result.mean_margin == pytest.approx(0.7)
    assert result.min_margin == pytest.approx(0.6)
    assert result.same_side_rate == pytest.approx(0.0)
    assert result.positive_rate == pytest.approx(0.5)


def test_summarize_state_pairs_ignoring_state_has_zero_margin() -> None:
    """State を読まず、常に同じ確率を返すモデルで、マージンが 0 になることの確認。"""
    records = [
        *make_state_records("a", 0.7, 0.7, label=True),
        *make_state_records("b", 0.7, 0.7, label=False),
    ]
    result = summarize_state_pairs(records)["all"]
    assert result.mean_margin == pytest.approx(0.0)
    assert result.pair_accuracy == pytest.approx(0.0)
    assert result.accuracy == pytest.approx(0.5)
    assert result.same_side_rate == pytest.approx(1.0)


def test_summarize_state_pairs_reversed_model_has_negative_margin() -> None:
    """State の極性を逆に読むモデルで、マージンが負になることの確認。"""
    result = summarize_state_pairs(make_state_records("a", 0.1, 0.9, label=True))["all"]
    assert result.mean_margin == pytest.approx(-0.8)
    assert result.min_margin == pytest.approx(-0.8)
    assert result.pair_accuracy == pytest.approx(0.0)


def test_summarize_state_pairs_margin_min_and_mean() -> None:
    """マージンの平均と最小が、組ごとの差から求まることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.5, label=True),
        *make_state_records("b", 0.4, 0.9, label=False),
    ]
    result = summarize_state_pairs(records)["all"]
    assert result.mean_margin == pytest.approx(0.45)
    assert result.min_margin == pytest.approx(0.4)


def test_summarize_state_pairs_threshold_boundary_counts_half_as_true() -> None:
    """確率ちょうど 0.5 を真と判定することの確認。"""
    result = summarize_state_pairs(make_state_records("a", 0.5, 0.49, label=True))[
        "all"
    ]
    assert result.pair_accuracy == pytest.approx(1.0)


def test_summarize_state_pairs_threshold_boundary_on_changed_side() -> None:
    """元の正解が偽のとき、変えた State 側の確率ちょうど 0.5 が真と判定されることの確認。"""
    result = summarize_state_pairs(make_state_records("a", 0.4, 0.5, label=False))[
        "all"
    ]
    assert result.pair_accuracy == pytest.approx(1.0)
    assert result.mean_margin == pytest.approx(0.1)


def test_summarize_state_pairs_negative_margin_when_label_is_false() -> None:
    """元の正解が偽のとき、極性を逆に読むと負のマージンになることの確認。"""
    result = summarize_state_pairs(make_state_records("a", 0.9, 0.1, label=False))[
        "all"
    ]
    assert result.mean_margin == pytest.approx(-0.8)
    assert result.pair_accuracy == pytest.approx(0.0)


def test_summarize_state_pairs_both_sides_at_threshold_are_same_side() -> None:
    """両側がちょうど 0.5 のとき、同じ側に入り、マージンが 0 になることの確認。"""
    result = summarize_state_pairs(make_state_records("a", 0.5, 0.5))["all"]
    assert result.same_side_rate == pytest.approx(1.0)
    assert result.mean_margin == pytest.approx(0.0)


def test_summarize_state_pairs_groups_by_domain() -> None:
    """全体とドメインごとに集計されることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.1, domain="x"),
        *make_state_records("b", 0.8, 0.8, domain="y"),
    ]
    summary = summarize_state_pairs(records)
    assert set(summary) == {"all", "domain=x", "domain=y"}
    assert summary["domain=x"].pair_accuracy == pytest.approx(1.0)
    assert summary["domain=y"].pair_accuracy == pytest.approx(0.0)


def test_summarize_state_pairs_counts_failed_and_missing_sides() -> None:
    """片側の失敗と欠落を、失敗した組として数えることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.1),
        make_state_record("b", SIDE_ORIGINAL, 0.0, True, status="error"),
        make_state_record("b", SIDE_CHANGED, 0.1, False),
        make_state_record("c", SIDE_CHANGED, 0.1, False),
    ]
    result = summarize_state_pairs(records)["all"]
    assert result.count_pairs == 1
    assert result.failed_pairs == 2


def test_summarize_state_pairs_counts_blocked_and_missing_original_as_failed() -> None:
    """ブロックされた側と、元の State 側の欠落を、失敗した組として数えることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.1),
        make_state_record("b", SIDE_ORIGINAL, 0.9, True),
        make_state_record("b", SIDE_CHANGED, 0.0, False, status="blocked"),
        make_state_record("c", SIDE_CHANGED, 0.1, False),
    ]
    result = summarize_state_pairs(records)["all"]
    assert (result.count_pairs, result.failed_pairs) == (1, 2)


def test_summarize_state_pairs_extreme_probabilities() -> None:
    """確率が 0 と 1 の端の値で、マージンが 1 になることの確認。"""
    result = summarize_state_pairs(make_state_records("a", 1.0, 0.0))["all"]
    assert result.mean_margin == pytest.approx(1.0)


def test_summarize_state_pairs_returns_empty_when_nothing_succeeds() -> None:
    """成功した組が無ければ、空の集計が返ることの確認。"""
    assert summarize_state_pairs([]) == {}
    failed = [make_state_record("a", SIDE_ORIGINAL, 0.0, True, status="error")]
    assert summarize_state_pairs(failed) == {}


@pytest.mark.parametrize(
    ("mutate", "message", "error"),
    [
        (lambda r: r[0]["meta"].pop("pair_id"), "meta", ValueError),
        (lambda r: r[0]["meta"].update(side="negated"), "向き", ValueError),
        (lambda r: r[0].update(probability=1.2), "probability", ValueError),
        (lambda r: r[1].update(label=True), "反対", ValueError),
        (lambda r: r[0]["meta"].update(domain="other"), "ドメイン", ValueError),
        (lambda r: r[0].update(label=1), "真偽値", TypeError),
    ],
    ids=[
        "no_pair_id",
        "negated_side_is_unknown",
        "probability_over_one",
        "same_labels",
        "domain_mismatch",
        "non_bool_label",
    ],
)
def test_summarize_state_pairs_rejects_invalid_records(
    mutate: Any, message: str, error: type[Exception]
) -> None:
    """不正な記録を拒否することの確認。"""
    records = make_state_records("a", 0.9, 0.1)
    mutate(records)
    with pytest.raises(error, match=message):
        summarize_state_pairs(records)


def test_summarize_state_pairs_rejects_duplicate_side() -> None:
    """同じ組に同じ向きの記録が複数ある場合に拒否することの確認。"""
    records = make_state_records("a", 0.9, 0.1)
    with pytest.raises(ValueError, match="複数"):
        summarize_state_pairs([*records, records[0]])


def make_state_server(mode: str) -> Any:
    """State の対照用の疑似サーバーを作る。

    `reader` は State の極性に従って答える。
    `ignorer` は State の極性を読まず、同じ組の両側に、元の State の正解に寄せた同じ確率を返す。
    State から組を引くのは疑似サーバーの都合であり、答えには組の内容だけを使う。
    """
    by_state: dict[str, tuple[StatePair, bool]] = {}
    for pair in load_state_pairs():
        by_state[pair.state] = (pair, False)
        by_state[pair.changed_state] = (pair, True)

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        pair, changed = by_state[payload["state"]]
        answers: dict[str, Any] = {}
        for question_id, question in payload["questions"].items():
            assert question["type"] == "noul"
            assert question["instructions"] == pair.question
            truth = pair.label != changed if mode == "reader" else pair.label
            answers[question_id] = {
                "type": "noul",
                "noul": 0.95 if truth else 0.05,
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_state_pair_diagnostic_reader_scores_perfect() -> None:
    """State を読む疑似サーバーで、全組が同時正解になることの確認。"""
    pairs = load_state_pairs()
    items, records, summary = run_state_pair_diagnostic(
        make_state_server("reader"), pairs
    )
    assert len(items) == len(records) == 2 * len(pairs)
    assert summary["all"].count_pairs == len(pairs)
    assert summary["all"].pair_accuracy == pytest.approx(1.0)
    assert summary["all"].mean_margin == pytest.approx(0.9)


def test_run_state_pair_diagnostic_ignorer_scores_zero_margin() -> None:
    """State を読まない疑似サーバーで、マージンが 0、同じ側の率が 1 になることの確認。"""
    pairs = load_state_pairs()
    _, _, summary = run_state_pair_diagnostic(make_state_server("ignorer"), pairs)
    assert summary["all"].mean_margin == pytest.approx(0.0)
    assert summary["all"].pair_accuracy == pytest.approx(0.0)
    assert summary["all"].same_side_rate == pytest.approx(1.0)


def test_format_state_pair_summary_lists_each_group() -> None:
    """表示用の表に、集計名ごとの行と指標が入ることの確認。"""
    records = [
        *make_state_records("a", 0.9, 0.1, domain="x"),
        *make_state_records("b", 0.8, 0.8, domain="y"),
    ]
    lines = format_state_pair_summary(summarize_state_pairs(records)).splitlines()
    assert lines[0].startswith("集計名")
    assert [line.split("\t")[0] for line in lines[1:]] == [
        "all",
        "domain=x",
        "domain=y",
    ]
    assert lines[1].split("\t")[1] == "2"


def test_format_state_pair_summary_handles_empty() -> None:
    """集計が空のとき、見出しの行だけが返ることの確認。"""
    assert len(format_state_pair_summary({}).splitlines()) == 1


def test_main_state_target_reads_custom_state_pairs_and_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--state-pairs` の別ファイルを読み、`--output-dir` なしで標準出力に表を出すことの確認。"""
    custom = tmp_path / "custom.json"
    custom.write_text(
        json.dumps(
            {"pairs": [make_state_raw(id="support-refund")]}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    pair = load_state_pairs(custom)[0]

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        probability = 0.9 if payload["state"] == pair.state else 0.1
        answers = {
            question_id: {
                "type": "noul",
                "noul": probability,
                "gating": {"route": "fallback", "is_ood": False},
            }
            for question_id in payload["questions"]
        }
        return 200, {"answers": answers}

    monkeypatch.setattr(noul_diagnostic, "http_query_fn", lambda *_: query)
    noul_diagnostic.main(["--target", "state", "--state-pairs", str(custom)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split("\t")[:2] == ["all", "1"]


def test_main_state_target_saves_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--target state` で、State の対照の項目、記録、集計が保存されることの確認。"""
    monkeypatch.setattr(
        noul_diagnostic, "http_query_fn", lambda *_: make_state_server("reader")
    )
    output_dir = tmp_path / "out"
    noul_diagnostic.main(["--target", "state", "--output-dir", str(output_dir)])
    pairs = load_state_pairs()
    lines = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * len(pairs)
    assert json.loads(lines[0])["id"].startswith("noul-spair-")
    items = [
        json.loads(line)
        for line in (output_dir / "items.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(items) == len(lines)
    assert items[0]["state"] == pairs[0].state
    assert items[1]["state"] == pairs[0].changed_state
    assert items[0]["question"] == items[1]["question"]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all"]["count_pairs"] == len(pairs)
    assert summary["all"]["mean_margin"] == pytest.approx(0.9)
