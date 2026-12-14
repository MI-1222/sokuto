"""モデル出力の収集モジュールのユニットテスト。

サーバーを起動せず、推論呼び出しを決定的な疑似関数へ差し替えて、
入力の検証、バッチへのまとめ方、リクエストと応答の変換を検証する。
"""

import json
from pathlib import Path
from typing import Any

import pytest

from eval.harness.collect_model_outputs import (
    EvalItem,
    build_request,
    collect_outputs,
    group_items,
    load_items,
    main,
    write_jsonl,
)

CHOICE = {
    "type": "choice",
    "instructions": "分類せよ。",
    "criteria": {"a": "候補 A", "b": "候補 B"},
}
SCORE = {"type": "score", "instructions": "評価せよ。", "criteria": ["低", "中", "高"]}
NOUL = {"type": "noul", "instructions": "真偽を判定せよ。"}


def make_item(
    item_id: str, state: str = "入力", question: dict[str, Any] | None = None
) -> EvalItem:
    """テスト用の評価項目を作る。"""
    return EvalItem(item_id=item_id, state=state, question=question or NOUL)


def fake_answer(question: dict[str, Any]) -> dict[str, Any]:
    """質問の型に応じた、サーバーの応答形式の回答を返す。"""
    gating = {
        "route": "auto_execute",
        "confidence": 0.9,
        "is_ood": False,
        "energy": -1.0,
        "escalation": {"prompt_template": "長いプロンプト。"},
    }
    if question["type"] == "choice":
        return {
            "type": "choice",
            "choice": "b",
            "probabilities": {"a": 0.2, "b": 0.8},
            "confidence": 0.7,
            "gating": gating,
            "logits": [0.1, 1.5],
        }
    if question["type"] == "score":
        return {
            "type": "score",
            "score": 1.6,
            "legend": {"0": "低", "1": "中", "2": "高"},
            "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
            "confidence": 0.6,
            "gating": gating,
            "logits": [-1.0, 0.0, 1.2],
        }
    return {"type": "noul", "noul": 0.9, "gating": gating, "logits": [-2.0, 2.0]}


class FakeServer:
    """リクエストを記録し、質問ごとの疑似回答を返す推論呼び出し関数。"""

    def __init__(self, status_code: int = 200, body: Any = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status_code = status_code
        self.body = body

    def __call__(self, payload: dict[str, Any]) -> tuple[int, Any]:
        self.requests.append(payload)
        if self.status_code != 200:
            return self.status_code, self.body
        answers = {key: fake_answer(q) for key, q in payload["questions"].items()}
        return 200, {"answers": answers}


def write_cases(path: Path, rows: list[dict[str, Any]]) -> None:
    """評価項目の JSONL を書き出す。"""
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_group_items_merges_consecutive_same_state_up_to_limit() -> None:
    """state の変化と件数の上限で、組が分かれることを確認する。"""
    items = [
        make_item("1", "A"),
        make_item("2", "A"),
        make_item("3", "A"),
        make_item("4", "B"),
    ]
    groups = group_items(items, batch_size=2)
    assert [[i.item_id for i in g] for g in groups] == [["1", "2"], ["3"], ["4"]]

    singles = group_items(items, batch_size=1)
    assert [len(g) for g in singles] == [1, 1, 1, 1]


def test_group_items_does_not_merge_separated_same_state() -> None:
    """記載順を保つため、間に別の state が挟まる場合は組を分けることを確認する。"""
    items = [make_item("1", "A"), make_item("2", "B"), make_item("3", "A")]
    assert [len(g) for g in group_items(items, batch_size=8)] == [1, 1, 1]


def test_group_items_rejects_batch_size_below_one() -> None:
    """不正な batch_size が ValueError になることを確認する。"""
    with pytest.raises(ValueError, match="batch_size"):
        group_items([make_item("1")], batch_size=0)


def test_build_request_requests_logits_and_disables_hierarchical() -> None:
    """リクエストの固定項目と、質問識別子の付け替えを確認する。"""
    group = [make_item("case/日本語", question=CHOICE), make_item("x", question=NOUL)]
    body = build_request(group, gating=True)
    assert body["include_logits"] is True
    assert body["auto_hierarchical"] is False
    assert body["gating"] == {}
    assert list(body["questions"]) == ["q0", "q1"]
    assert body["questions"]["q0"] == CHOICE

    assert "gating" not in build_request(group, gating=False)


def test_collect_outputs_returns_records_per_type_in_input_order() -> None:
    """Choice / Score / Noul の記録の内容と、組の情報を確認する。"""
    items = [
        EvalItem("c", "S", CHOICE, label="b", meta={"domain": "ec"}),
        EvalItem("s", "S", SCORE),
        EvalItem("n", "S", NOUL),
    ]
    server = FakeServer()
    records = list(collect_outputs(server, items, batch_size=8))

    assert len(server.requests) == 1
    assert [r["id"] for r in records] == ["c", "s", "n"]
    choice, score, noul = records
    assert choice["selected"] == "b"
    assert choice["candidates"] == ["a", "b"]
    assert choice["probabilities"] == [0.2, 0.8]
    assert choice["logits"] == [0.1, 1.5]
    assert choice["label"] == "b"
    assert choice["meta"] == {"domain": "ec"}
    assert choice["batch_size"] == 3
    assert choice["group_index"] == 0
    assert choice["route"] == "auto_execute"
    assert "escalation" not in choice["gating"]
    assert choice["is_ood"] is False
    assert score["candidates"] == ["低", "中", "高"]
    assert score["probabilities"] == [0.1, 0.2, 0.7]
    assert score["score"] == 1.6
    assert noul["probability"] == 0.9
    assert noul["logits"] == [-2.0, 2.0]
    assert "candidates" not in noul


def test_collect_outputs_sends_one_request_per_question_by_default() -> None:
    """既定の batch_size=1 では、質問の数だけリクエストが送られることを確認する。"""
    items = [make_item("1", "S"), make_item("2", "S")]
    server = FakeServer()
    records = list(collect_outputs(server, items))
    assert len(server.requests) == 2
    assert [r["group_index"] for r in records] == [0, 1]
    assert {r["batch_size"] for r in records} == {1}


def test_collect_outputs_without_gating_has_null_route() -> None:
    """応答に gating が無い場合、route と is_ood が None になることを確認する。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, {
            "answers": {"q0": {"type": "noul", "noul": 0.4, "logits": [0.0, -0.4]}}
        }

    [record] = collect_outputs(query, [make_item("1")], gating=False)
    assert record["gating"] is None
    assert record["route"] is None
    assert record["is_ood"] is None


def test_collect_outputs_records_blocked_and_error_as_failures() -> None:
    """ガードレールの遮断と、その他の失敗が区別されて記録されることを確認する。"""
    blocked = FakeServer(
        400, {"error": {"code": "guardrail_violation", "message": "禁止語。"}}
    )
    [record] = collect_outputs(blocked, [make_item("1", question=CHOICE)])
    assert record["status"] == "blocked"
    assert "guardrail_violation" in record["detail"]
    assert record["type"] == "choice"

    failed = FakeServer(500, {"error": {"code": "internal", "message": "内部障害。"}})
    records = list(
        collect_outputs(
            failed, [make_item("1", "S"), make_item("2", "S")], batch_size=2
        )
    )
    assert [r["status"] for r in records] == ["error", "error"]


def test_collect_outputs_fails_only_questions_missing_from_response() -> None:
    """応答の形状が不正な質問だけが error になり、他の質問は記録されることを確認する。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, {"answers": {"q0": fake_answer(NOUL)}}

    records = list(
        collect_outputs(query, [make_item("1", "S"), make_item("2", "S")], batch_size=2)
    )
    assert [r["status"] for r in records] == ["ok", "error"]


def test_load_items_rejects_invalid_input_with_line_number(tmp_path: Path) -> None:
    """必須項目の欠落、JSON の不正、id の重複が ValueError になることを確認する。"""
    missing = tmp_path / "missing.jsonl"
    write_cases(missing, [{"id": "1", "state": "S"}])
    with pytest.raises(ValueError, match="1 行目"):
        load_items(missing)

    broken = tmp_path / "broken.jsonl"
    broken.write_text("{壊れた JSON\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 行目"):
        load_items(broken)

    duplicated = tmp_path / "duplicated.jsonl"
    row = {"id": "1", "state": "S", "question": NOUL}
    write_cases(duplicated, [row, row])
    with pytest.raises(ValueError, match="2 行目"):
        load_items(duplicated)


def test_load_items_skips_blank_lines(tmp_path: Path) -> None:
    """空行を含む JSONL を読み込めることを確認する。"""
    path = tmp_path / "cases.jsonl"
    row = {"id": "1", "state": "S", "question": NOUL, "label": True}
    path.write_text(
        json.dumps(row) + "\n\n" + json.dumps({**row, "id": "2"}) + "\n",
        encoding="utf-8",
    )
    items = load_items(path)
    assert [i.item_id for i in items] == ["1", "2"]
    assert items[0].label is True


def test_write_jsonl_writes_japanese_without_escaping(tmp_path: Path) -> None:
    """親ディレクトリを作成し、日本語をエスケープせずに 1 行 1 件で書くことを確認する。"""
    path = tmp_path / "nested" / "out.jsonl"
    assert write_jsonl(path, [{"id": "あ"}, {"id": "い"}]) == 2
    assert path.read_text(encoding="utf-8").splitlines() == [
        '{"id": "あ"}',
        '{"id": "い"}',
    ]


def test_main_aborts_without_overwriting_existing_output(tmp_path: Path) -> None:
    """--overwrite が無い場合、既存ファイルが残り、SystemExit になることを確認する。"""
    cases = tmp_path / "cases.jsonl"
    write_cases(cases, [{"id": "1", "state": "S", "question": NOUL}])
    output = tmp_path / "out.jsonl"
    output.write_text("既存。", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        main(["--input", str(cases), "--output", str(output)])
    assert raised.value.code == 2
    assert output.read_text(encoding="utf-8") == "既存。"


def test_main_exits_with_usage_error_when_input_is_missing(tmp_path: Path) -> None:
    """入力の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""

    with pytest.raises(SystemExit, match="評価項目の JSONL が見つかりません") as raised:
        main(
            [
                "--input",
                str(tmp_path / "missing.jsonl"),
                "--output",
                str(tmp_path / "out.jsonl"),
            ]
        )

    assert raised.value.code == 2
