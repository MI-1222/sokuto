"""診断用評価で共通の処理のユニットテスト。"""

import json
from pathlib import Path
from typing import Any

import pytest

from eval.harness.collect_model_outputs import EvalItem
from eval.harness.diagnostic_common import (
    check_noul_success_record,
    collect_with_progress,
    make_ood_item,
    require_text,
    save_outputs,
)

DESCRIPTIONS = {"alpha": "説明 A", "beta": "説明 B", "gamma": "説明 C"}


def noul_item(index: int, state: str = "同じ State") -> EvalItem:
    """Noul の評価項目を作る。"""
    return EvalItem(
        item_id=f"item-{index}",
        state=state,
        question={"type": "noul", "instructions": f"質問 {index}"},
        label=True,
    )


class FakeQuery:
    """受け取ったリクエストを残し、全質問に同じ Noul の回答を返す疑似の推論呼び出し。"""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> tuple[int, Any]:
        self.bodies.append(body)
        answers = {
            question_id: {"type": "noul", "noul": 0.5}
            for question_id in body["questions"]
        }
        return 200, {"answers": answers}


def test_collect_with_progress_sends_one_question_per_request_in_order() -> None:
    """同じ State が続いても 1 問ずつ送り、入力の順に記録を返すことの確認。"""
    query = FakeQuery()
    records = collect_with_progress(query, [noul_item(i) for i in range(3)])
    assert [r["id"] for r in records] == ["item-0", "item-1", "item-2"]
    assert [len(body["questions"]) for body in query.bodies] == [1, 1, 1]


def test_collect_with_progress_keeps_failed_records() -> None:
    """推論に失敗した質問の記録も返すことの確認。"""
    records = collect_with_progress(lambda body: (500, {}), [noul_item(0)])
    assert [r["status"] for r in records] == ["error"]


@pytest.mark.parametrize(
    ("count", "interval", "expected"),
    [
        (5, 2, "2/5\n4/5\n"),
        (4, 2, "2/4\n4/4\n"),
        (3, 4, ""),
        (2, 1, "1/2\n2/2\n"),
        (0, 1, ""),
    ],
    ids=["remainder", "exact_multiple", "interval_over_count", "every_item", "empty"],
)
def test_collect_with_progress_prints_progress_to_stderr(
    capsys: pytest.CaptureFixture[str], count: int, interval: int, expected: str
) -> None:
    """指定の間隔ごとに、件数を標準エラーにだけ出すことの確認。"""
    records = collect_with_progress(
        FakeQuery(), [noul_item(i) for i in range(count)], interval
    )
    captured = capsys.readouterr()
    assert len(records) == count
    assert captured.err == expected
    assert captured.out == ""


def test_collect_with_progress_default_interval_is_500(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """間隔を省くと、500 件ごとに進捗を出すことの確認。"""
    collect_with_progress(FakeQuery(), [noul_item(i) for i in range(501)])
    assert capsys.readouterr().err == "500/501\n"


@pytest.mark.parametrize("interval", [0, -1], ids=["zero", "negative"])
def test_collect_with_progress_rejects_non_positive_interval(interval: int) -> None:
    """1 未満の間隔は、推論を送る前に拒否することの確認。"""
    query = FakeQuery()
    with pytest.raises(ValueError, match="1 以上"):
        collect_with_progress(query, [noul_item(0)], interval)
    assert query.bodies == []


def test_save_outputs_writes_items_records_and_summary(tmp_path: Path) -> None:
    """3 つのファイルを、親ディレクトリごと作って書くことの確認。"""
    output_dir = tmp_path / "parent" / "out"
    item = EvalItem(
        item_id="item-0",
        state="状態",
        question={"type": "noul", "instructions": "質問"},
        label=False,
        meta={"domain": "銀行"},
    )
    save_outputs(output_dir, [item], [{"id": "item-0"}], {"件数": 1})
    items_text = (output_dir / "items.jsonl").read_text(encoding="utf-8")
    assert "状態" in items_text
    row = json.loads(items_text)
    assert list(row) == ["id", "state", "question", "label", "meta"]
    assert row == {
        "id": "item-0",
        "state": "状態",
        "question": {"type": "noul", "instructions": "質問"},
        "label": False,
        "meta": {"domain": "銀行"},
    }
    records_text = (output_dir / "records.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line) for line in records_text.splitlines()] == [
        {"id": "item-0"}
    ]
    summary_text = (output_dir / "summary.json").read_text(encoding="utf-8")
    assert summary_text == '{\n  "件数": 1\n}'


def test_save_outputs_accepts_empty_inputs(tmp_path: Path) -> None:
    """項目と記録が無くても、空のファイルを書くことの確認。"""
    save_outputs(tmp_path / "out", [], [], {})
    assert (tmp_path / "out" / "items.jsonl").read_text(encoding="utf-8") == ""
    assert (tmp_path / "out" / "records.jsonl").read_text(encoding="utf-8") == ""
    assert (tmp_path / "out" / "summary.json").read_text(encoding="utf-8") == "{}"


def test_save_outputs_rejects_existing_directory(tmp_path: Path) -> None:
    """既存の保存先は上書きせず、例外にすることの確認。"""
    (tmp_path / "summary.json").write_text("前回の結果", encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_outputs(tmp_path, [], [], {})
    assert (tmp_path / "summary.json").read_text(encoding="utf-8") == "前回の結果"
    assert not (tmp_path / "items.jsonl").exists()


def build_item(**overrides: Any) -> EvalItem:
    """`make_ood_item` を、既定の引数に上書きを加えて呼ぶ。"""
    arguments: dict[str, Any] = {
        "scenario": "split",
        "seed": 1,
        "item_id": "split-1-0-id",
        "sample": {"sample_id": "s0", "state": "発話", "target": "beta"},
        "candidate_domain": "banking77",
        "candidates": ["gamma", "beta"],
        "descriptions": DESCRIPTIONS,
        "instructions": "分類してください。",
        "is_ood": False,
        "with_descriptions": True,
    }
    arguments.update(overrides)
    return make_ood_item(**arguments)


def test_make_ood_item_builds_in_distribution_question() -> None:
    """ID の項目が、候補の順の説明文と、発話の意図の正解を持つことの確認。"""
    item = build_item()
    assert item.item_id == "split-1-0-id"
    assert item.state == "発話"
    assert item.label == "beta"
    assert item.question == {
        "type": "choice",
        "instructions": "分類してください。",
        "criteria": {"gamma": "説明 C", "beta": "説明 B"},
    }
    assert list(item.question["criteria"]) == ["gamma", "beta"]
    assert list(item.meta.items()) == [
        ("scenario", "split"),
        ("seed", 1),
        ("sample_id", "s0"),
        ("domain", "banking77"),
        ("num_candidates", 2),
        ("is_ood", False),
        ("target", "beta"),
        ("with_descriptions", True),
    ]


def test_make_ood_item_has_no_label_for_out_of_distribution() -> None:
    """OOD の項目は正解を持たず、本来の意図を `meta` に残すことの確認。"""
    item = build_item(candidates=["alpha", "gamma"], is_ood=True)
    assert item.label is None
    assert item.meta["is_ood"] is True
    assert item.meta["target"] == "beta"


def test_make_ood_item_places_utterance_domain_after_domain() -> None:
    """発話の出所を渡すと、`meta` の `domain` の次に入ることの確認。"""
    item = build_item(utterance_domain="massive")
    keys = list(item.meta)
    assert keys[keys.index("domain") + 1] == "utterance_domain"
    assert item.meta["utterance_domain"] == "massive"


def test_make_ood_item_without_descriptions_does_not_look_them_up() -> None:
    """説明文を付けない場合は、すべて `None` にし、対応表を引かないことの確認。"""
    item = build_item(with_descriptions=False, descriptions={})
    assert item.question["criteria"] == {"gamma": None, "beta": None}
    assert item.meta["with_descriptions"] is False


def test_make_ood_item_rejects_candidate_without_description() -> None:
    """説明文を付けるときに、対応表に無い候補があると例外になることの確認。"""
    with pytest.raises(KeyError, match="unknown"):
        build_item(candidates=["unknown", "beta"])


@pytest.mark.parametrize(
    "value", ["本文", " 前後に空白 "], ids=["plain", "surrounding_spaces"]
)
def test_require_text_returns_value_unchanged(value: str) -> None:
    """空でない文字列は、そのまま返すことの確認。"""
    assert require_text(value, "state") == value


@pytest.mark.parametrize(
    "value",
    ["", "  \n", "　", None, 1, ["本文"]],
    ids=["empty", "ascii_blank", "wide_blank", "none", "number", "list"],
)
def test_require_text_rejects_blank_or_non_string(value: Any) -> None:
    """空白のみの文字列と、文字列以外の値を拒否することの確認。"""
    with pytest.raises(ValueError, match="case-1: state"):
        require_text(value, "case-1: state")


@pytest.mark.parametrize(
    ("probability", "label"),
    [(0.0, False), (1.0, True), (0.5, False), (1, True)],
    ids=["lower_bound", "upper_bound", "middle", "integer"],
)
def test_check_noul_success_record_accepts_valid_record(
    probability: float, label: bool
) -> None:
    """[0, 1] の確率と真偽値の正解を持つ記録は、例外にしないことの確認。"""
    check_noul_success_record({"id": "a", "probability": probability, "label": label})


@pytest.mark.parametrize(
    "probability",
    [-0.001, 1.001, float("nan"), float("inf"), True, "0.5", None],
    ids=["below", "above", "nan", "inf", "bool", "string", "none"],
)
def test_check_noul_success_record_rejects_invalid_probability(
    probability: Any,
) -> None:
    """[0, 1] の数値でない確率を拒否することの確認。"""
    with pytest.raises(ValueError, match="a: probability"):
        check_noul_success_record(
            {"id": "a", "probability": probability, "label": True}
        )


@pytest.mark.parametrize(
    "label", [None, 1, 0, "true"], ids=["none", "one", "zero", "string"]
)
def test_check_noul_success_record_rejects_non_boolean_label(label: Any) -> None:
    """真偽値でない正解を拒否することの確認。"""
    with pytest.raises(TypeError, match="a: Noul の正解"):
        check_noul_success_record({"id": "a", "probability": 0.5, "label": label})
