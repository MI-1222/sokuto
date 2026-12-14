"""仮想「該当なし」候補の評価モジュールのユニットテスト。

サーバーを起動せず、候補の追加、確率の計算、記録の変換と、疑似の推論を通した実行を検証する。
"""

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from data.negative_sampler import NEGATIVE_OPTION_POOL
from eval.choice.choice_diagnostic import format_summaries, summarize_condition
from eval.harness.collect_model_outputs import EvalItem, load_items
from eval.ood import virtual_none
from eval.ood.virtual_none import (
    SINGLE_PASS_MAX_OPTIONS,
    VIRTUAL_NONE_KEY,
    AugmentedQuestion,
    add_virtual_option,
    build_virtual_none_items,
    derive_record,
    main,
    negative_description,
    parse_args,
    resolve_choice_temperature,
    run_virtual_none,
    score_virtual_none,
    unique_virtual_key,
)

NONE_DESCRIPTION = "上記のいずれにも該当しない (None of the above)"
CALIBRATION: dict[str, Any] = {
    "default_temperature": 2.5,
    "temperature_map": {
        "choice": {"2": 2.0, "3-5": 1.2, "6-10": 1.3, "11+": 1.4},
    },
}
# softmax([2, 1, 0]) の値。
SOFTMAX_210 = (0.6652409558, 0.2447284711, 0.0900305732)


def choice_question(num_candidates: int = 2) -> dict[str, Any]:
    """指定した候補数の Choice の質問を作る。"""
    return {
        "type": "choice",
        "instructions": "分類してください。",
        "criteria": {f"intent_{i}": f"説明文 {i}。" for i in range(num_candidates)},
    }


def eval_item(item_id: str = "case-1", num_candidates: int = 2) -> EvalItem:
    """指定した候補数の評価項目を作る。"""
    return EvalItem(
        item_id=item_id,
        state="発話。",
        question=choice_question(num_candidates),
        label="intent_0",
        meta={"scenario": "split", "is_ood": False},
    )


def sent_record(augmented: AugmentedQuestion, logits: list[float]) -> dict[str, Any]:
    """候補を足した質問に対する、成功した記録を作る。"""
    candidates = list(augmented.question["criteria"])
    return {
        "id": "case-1",
        "status": "ok",
        "type": "choice",
        "batch_size": 1,
        "group_index": 0,
        "latency_ms": 12.5,
        "logits": logits,
        "confidence": 0.4,
        "gating": {"route": "fallback", "energy": 1.5, "is_ood": True},
        "route": "fallback",
        "is_ood": True,
        "label": "intent_0",
        "meta": {"scenario": "split", "is_ood": False},
        "candidates": candidates,
        "probabilities": [1.0 / len(candidates)] * len(candidates),
        "selected": candidates[0],
    }


class FakeServer:
    """送られた候補の順に、指定したロジットを返す疑似サーバー。"""

    def __init__(self, logit_of: dict[str, float], virtual_logit: float) -> None:
        self.logit_of = logit_of
        self.virtual_logit = virtual_logit
        self.requests: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> tuple[int, Any]:
        self.requests.append(payload)
        keys = list(payload["questions"]["q0"]["criteria"])
        logits = [self.logit_of.get(key, self.virtual_logit) for key in keys]
        total = sum(math.exp(value) for value in logits)
        probabilities = {
            key: math.exp(value) / total
            for key, value in zip(keys, logits, strict=True)
        }
        answer = {
            "type": "choice",
            "choice": max(probabilities, key=lambda key: probabilities[key]),
            "probabilities": probabilities,
            "logits": logits,
            "confidence": 0.5,
            "gating": {"route": "fallback", "energy": 1.5, "is_ood": True},
        }
        return 200, {"answers": {"q0": answer}}


@pytest.mark.parametrize(
    ("wording", "description"),
    NEGATIVE_OPTION_POOL,
    ids=[key for key, _ in NEGATIVE_OPTION_POOL],
)
def test_negative_description_reads_pool(wording: str, description: str) -> None:
    """学習の合成負例の一覧と同じ説明文を返すことの確認。"""
    assert negative_description(wording) == description


def test_negative_description_default_is_none_of_the_above() -> None:
    """既定の文言が、`none` の説明文であることの確認。"""
    assert negative_description(virtual_none.DEFAULT_WORDING) == NONE_DESCRIPTION


@pytest.mark.parametrize("wording", ["", "None", "missing"])
def test_negative_description_rejects_unknown_wording(wording: str) -> None:
    """一覧に無い識別子が ValueError になることの確認。"""
    with pytest.raises(ValueError, match="wording"):
        negative_description(wording)


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ([], VIRTUAL_NONE_KEY),
        (["none", "other"], VIRTUAL_NONE_KEY),
        ([VIRTUAL_NONE_KEY], f"{VIRTUAL_NONE_KEY}_2"),
        ([f" {VIRTUAL_NONE_KEY} "], f"{VIRTUAL_NONE_KEY}_2"),
        ([VIRTUAL_NONE_KEY, f"{VIRTUAL_NONE_KEY}_2"], f"{VIRTUAL_NONE_KEY}_3"),
        # U+001C は Python の `strip()` だけが空白とみなし、Rust の `trim` は残す。
        ([f"\x1c{VIRTUAL_NONE_KEY}"], VIRTUAL_NONE_KEY),
        ([f"　{VIRTUAL_NONE_KEY}　"], f"{VIRTUAL_NONE_KEY}_2"),
    ],
    ids=[
        "empty",
        "no_collision",
        "collision",
        "collision_after_trim",
        "two_collisions",
        "not_rust_whitespace",
        "ideographic_space",
    ],
)
def test_unique_virtual_key_avoids_existing_keys(
    existing: list[str], expected: str
) -> None:
    """元の候補の識別子と重ならない識別子になることの確認。"""
    assert unique_virtual_key(existing) == expected


def test_add_virtual_option_appends_to_end_by_default() -> None:
    """既定で末尾に足し、ほかの内容を変えないことの確認。"""
    augmented = add_virtual_option(choice_question(3))
    criteria = augmented.question["criteria"]
    assert list(criteria) == ["intent_0", "intent_1", "intent_2", VIRTUAL_NONE_KEY]
    assert criteria[VIRTUAL_NONE_KEY] == NONE_DESCRIPTION
    assert criteria["intent_1"] == "説明文 1。"
    assert augmented.question["type"] == "choice"
    assert augmented.question["instructions"] == "分類してください。"
    assert augmented.virtual_key == VIRTUAL_NONE_KEY
    assert augmented.virtual_index == 3
    assert augmented.num_original == 3


def test_add_virtual_option_prepends_to_start() -> None:
    """`start` で先頭に足し、元の候補の順を保つことの確認。"""
    augmented = add_virtual_option(choice_question(3), position="start")
    assert list(augmented.question["criteria"]) == [
        VIRTUAL_NONE_KEY,
        "intent_0",
        "intent_1",
        "intent_2",
    ]
    assert augmented.virtual_index == 0
    assert augmented.num_original == 3


def test_add_virtual_option_uses_selected_wording() -> None:
    """指定した文言の説明文を使うことの確認。"""
    augmented = add_virtual_option(choice_question(), wording="unknown")
    assert (
        augmented.question["criteria"][augmented.virtual_key]
        == dict(NEGATIVE_OPTION_POOL)["unknown"]
    )


def test_add_virtual_option_keeps_input_and_blank_descriptions() -> None:
    """元の質問を書き換えず、説明文が `None` の候補をそのまま残すことの確認。"""
    question = {
        "type": "choice",
        "instructions": "分類。",
        "criteria": {"a": None, "b": ""},
    }
    original = copy.deepcopy(question)
    augmented = add_virtual_option(question)
    assert question == original
    assert augmented.question["criteria"]["a"] is None
    assert augmented.question["criteria"]["b"] == ""


def test_add_virtual_option_does_not_overwrite_colliding_key() -> None:
    """元の候補が同じ識別子を持つ場合に、上書きせず別の識別子で足すことの確認。"""
    question = {
        "type": "choice",
        "instructions": "分類。",
        "criteria": {VIRTUAL_NONE_KEY: "利用者の候補。", "b": "B。"},
    }
    augmented = add_virtual_option(question)
    assert len(augmented.question["criteria"]) == 3
    assert augmented.question["criteria"][VIRTUAL_NONE_KEY] == "利用者の候補。"
    assert augmented.virtual_key == f"{VIRTUAL_NONE_KEY}_2"


def test_add_virtual_option_prepends_without_overwriting_colliding_key() -> None:
    """先頭に足す場合も、同じ識別子の元の候補を残すことの確認。"""
    question = {
        "type": "choice",
        "instructions": "分類。",
        "criteria": {"a": "A。", VIRTUAL_NONE_KEY: "利用者の候補。"},
    }
    augmented = add_virtual_option(question, position="start")
    assert list(augmented.question["criteria"].items()) == [
        (f"{VIRTUAL_NONE_KEY}_2", NONE_DESCRIPTION),
        ("a", "A。"),
        (VIRTUAL_NONE_KEY, "利用者の候補。"),
    ]
    assert augmented.virtual_index == 0


def test_add_virtual_option_accepts_single_candidate() -> None:
    """契約の下限 (候補 1 件) の質問を受け付けることの確認。"""
    augmented = add_virtual_option(choice_question(1))
    assert list(augmented.question["criteria"]) == ["intent_0", VIRTUAL_NONE_KEY]
    assert augmented.num_original == 1


def test_score_virtual_none_accepts_single_original_logit() -> None:
    """元の候補が 1 件の場合に、その確率が 1 になることの確認。"""
    scores = score_virtual_none([1.0, 0.0], 1, 1.0)
    assert scores.probabilities == [1.0]
    # softmax([1, 0]) の 0 の値。
    assert scores.p_none == pytest.approx(0.2689414214, abs=1e-9)


def test_add_virtual_option_accepts_one_below_model_limit() -> None:
    """足した後がモデルの上限 (255) ちょうどになる質問を受け付けることの確認。"""
    augmented = add_virtual_option(choice_question(254))
    assert len(augmented.question["criteria"]) == 255


@pytest.mark.parametrize(
    ("question", "kwargs", "message"),
    [
        (choice_question(255), {}, "上限"),
        (choice_question(0), {}, "候補"),
        ({"type": "score", "criteria": ["低", "高"]}, {}, "Choice"),
        (choice_question(), {"position": "middle"}, "position"),
        (choice_question(), {"wording": "missing"}, "wording"),
    ],
    ids=[
        "over_model_limit",
        "no_candidate",
        "score",
        "unknown_position",
        "unknown_wording",
    ],
)
def test_add_virtual_option_rejects_invalid_input(
    question: dict[str, Any], kwargs: dict[str, str], message: str
) -> None:
    """足せない質問と、未知の指定が ValueError になることの確認。"""
    with pytest.raises(ValueError, match=message):
        add_virtual_option(question, **kwargs)


@pytest.mark.parametrize(
    "question",
    [
        {"type": "choice", "criteria": ["a", "b"]},
        {"type": "choice", "criteria": None},
        {"type": "choice"},
    ],
    ids=["list", "null", "missing"],
)
def test_add_virtual_option_rejects_non_mapping_criteria(
    question: dict[str, Any],
) -> None:
    """`criteria` が対応でない場合に TypeError になることの確認。"""
    with pytest.raises(TypeError, match="criteria"):
        add_virtual_option(question)


@pytest.mark.parametrize(
    ("num_candidates", "expected"),
    [(2, 2.0), (3, 1.2), (5, 1.2), (6, 1.3), (10, 1.3), (11, 1.4), (255, 1.4)],
)
def test_resolve_choice_temperature_matches_bucket(
    num_candidates: int, expected: float
) -> None:
    """候補数の区間の温度を返すことの確認。"""
    assert resolve_choice_temperature(CALIBRATION, num_candidates) == expected


@pytest.mark.parametrize(
    ("calibration", "expected"),
    [
        ({"default_temperature": 2.5, "temperature_map": {"choice": {}}}, 2.5),
        ({"temperature_map": {}}, 1.0),
        ({"temperature_map": {"choice": {"2-10": 1.5, "8": 2.0}}}, 1.5),
        ({"temperature_map": {"choice": {"8": 2.0, "2-10": 1.5}}}, 2.0),
    ],
    ids=["unmatched_default", "omitted_default", "first_range", "first_exact"],
)
def test_resolve_choice_temperature_fallback_and_order(
    calibration: dict[str, Any], expected: float
) -> None:
    """一致が無い場合の既定値と、記載順で最初に一致した区間を使うことの確認。"""
    assert resolve_choice_temperature(calibration, 8) == expected


@pytest.mark.parametrize(
    "calibration",
    [
        {"temperature_map": {"choice": {"6-10": 0.0}}},
        {"temperature_map": {"choice": {"6-10": -1.0}}},
        {"temperature_map": {"choice": {"6-10": float("nan")}}},
        {"temperature_map": {"choice": {"6-10": float("inf")}}},
        {"temperature_map": {"choice": {"6-10": "1.0"}}},
        {"temperature_map": {"choice": {"6-10": True}}},
        {"default_temperature": 0.0, "temperature_map": {"choice": {}}},
    ],
    ids=[
        "zero",
        "negative",
        "nan",
        "inf",
        "string",
        "bool",
        "zero_default",
    ],
)
def test_resolve_choice_temperature_rejects_invalid_calibration(
    calibration: dict[str, Any],
) -> None:
    """温度が正の有限の数値でない場合が ValueError になることの確認。"""
    with pytest.raises(ValueError, match="temperature"):
        resolve_choice_temperature(calibration, 8)


@pytest.mark.parametrize(
    "calibration",
    [
        {},
        {"default_temperature": 1.0},
        {"temperature_map": []},
        {"temperature_map": {"choice": None}},
        {"temperature_map": {"choice": [1.0]}},
    ],
    ids=["empty", "no_map", "list_map", "null_table", "list_table"],
)
def test_resolve_choice_temperature_rejects_missing_map(
    calibration: dict[str, Any],
) -> None:
    """温度の表が無いか対応でない場合が TypeError になることの確認。"""
    with pytest.raises(TypeError, match="temperature_map"):
        resolve_choice_temperature(calibration, 8)


@pytest.mark.parametrize(
    ("logits", "virtual_index"),
    [([2.0, 0.0, 1.0], 2), ([1.0, 2.0, 0.0], 0), ([2.0, 1.0, 0.0], 1)],
    ids=["end", "start", "middle"],
)
def test_score_virtual_none_separates_virtual_logit(
    logits: list[float], virtual_index: int
) -> None:
    """足した候補の位置によらず、同じ値になることの確認。"""
    scores = score_virtual_none(logits, virtual_index, 2.0)
    assert scores.logits == [2.0, 0.0]
    assert scores.virtual_logit == 1.0
    assert scores.p_none == pytest.approx(SOFTMAX_210[1], abs=1e-9)
    # softmax([1, 0.5, 0]) の 0.5 の値。
    assert scores.p_none_calibrated == pytest.approx(0.3071958857, abs=1e-9)
    # softmax([1, 0]) の値。
    assert scores.probabilities == pytest.approx([0.7310585786, 0.2689414214], abs=1e-9)
    assert scores.is_top is False


@pytest.mark.parametrize(
    ("logits", "expected"),
    [([0.0, 1.0, 2.0], True), ([2.0, 0.0, 2.0], False), ([3.0, 0.0, 2.0], False)],
    ids=["largest", "tie", "smaller"],
)
def test_score_virtual_none_reports_top_only_when_strictly_largest(
    logits: list[float], expected: bool
) -> None:
    """足した候補のロジットが単独で最大の場合だけ、最上位とすることの確認。"""
    assert score_virtual_none(logits, 2, 1.0).is_top is expected


def test_score_virtual_none_handles_large_logits() -> None:
    """大きいロジットでも桁あふれしないことの確認。"""
    scores = score_virtual_none([1002.0, 1000.0, 1001.0], 2, 1.0)
    assert scores.p_none == pytest.approx(SOFTMAX_210[1], abs=1e-9)
    assert sum(scores.probabilities) == pytest.approx(1.0, abs=1e-12)


def test_score_virtual_none_clamps_tiny_temperature() -> None:
    """温度を下限 (1e-4) に丸めることの確認。"""
    scores = score_virtual_none([1e-4, 0.0, 0.0], 2, 1e-9)
    # softmax([1, 0]) の値。丸めなければ、ほぼ 1 と 0 になる。
    assert scores.probabilities == pytest.approx([0.7310585786, 0.2689414214], abs=1e-9)


@pytest.mark.parametrize(
    ("logits", "virtual_index", "temperature", "message"),
    [
        ([], 0, 1.0, "ロジット"),
        ([1.0], 0, 1.0, "ロジット"),
        ([1.0, float("nan"), 0.0], 2, 1.0, "ロジット"),
        ([1.0, 0.0, float("inf")], 2, 1.0, "ロジット"),
        ([1.0, 2.0, 0.0], 3, 1.0, "virtual_index"),
        ([1.0, 2.0, 0.0], -1, 1.0, "virtual_index"),
        ([1.0, 2.0, 0.0], 2, 0.0, "温度"),
        ([1.0, 2.0, 0.0], 2, -1.0, "温度"),
        ([1.0, 2.0, 0.0], 2, float("nan"), "温度"),
        ([1.0, 2.0, 0.0], 2, float("inf"), "温度"),
    ],
    ids=[
        "empty",
        "no_original",
        "nan_logit",
        "inf_logit",
        "index_too_large",
        "negative_index",
        "zero_temperature",
        "negative_temperature",
        "nan_temperature",
        "inf_temperature",
    ],
)
def test_score_virtual_none_rejects_invalid_input(
    logits: list[float], virtual_index: int, temperature: float, message: str
) -> None:
    """不正なロジット、添字、温度が ValueError になることの確認。"""
    with pytest.raises(ValueError, match=message):
        score_virtual_none(logits, virtual_index, temperature)


def test_build_virtual_none_items_keeps_identity_of_items() -> None:
    """識別子、State、正解、`meta` を保ち、質問だけに候補を足すことの確認。"""
    item = eval_item("case-9", 8)
    pairs, excluded = build_virtual_none_items([item], position="start")
    assert excluded == []
    [(sent, augmented)] = pairs
    assert (sent.item_id, sent.state, sent.label, sent.meta) == (
        item.item_id,
        item.state,
        item.label,
        item.meta,
    )
    assert sent.question == augmented.question
    assert augmented.virtual_index == 0
    assert len(item.question["criteria"]) == 8


def test_build_virtual_none_items_excludes_non_single_pass_items() -> None:
    """足すと絞り込みが働く項目を除き、残りを入力の順に返すことの確認。"""
    assert SINGLE_PASS_MAX_OPTIONS == 30
    items = [
        eval_item("k29", 29),
        eval_item("k30", 30),
        eval_item("k2", 2),
        eval_item("k255", 255),
    ]
    pairs, excluded = build_virtual_none_items(items)
    assert [sent.item_id for sent, _ in pairs] == ["k29", "k2"]
    assert excluded == ["k30", "k255"]


def test_build_virtual_none_items_accepts_empty_input() -> None:
    """項目が無い場合に、空の結果を返すことの確認。"""
    assert build_virtual_none_items([]) == ([], [])


@pytest.mark.parametrize(
    "items", [[], [eval_item("big", 30)]], ids=["empty", "all_excluded"]
)
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"wording": "missing"}, "wording"), ({"position": "middle"}, "position")],
    ids=["wording", "position"],
)
def test_build_virtual_none_items_rejects_unknown_option_without_sendable_item(
    items: list[EvalItem], kwargs: dict[str, str], message: str
) -> None:
    """送る項目が無くても、未知の指定が ValueError になることの確認。"""
    with pytest.raises(ValueError, match=message):
        build_virtual_none_items(items, **kwargs)


def test_build_virtual_none_items_rejects_non_choice_item() -> None:
    """Choice でない項目が混ざる場合に ValueError になることの確認。"""
    noul = EvalItem(item_id="n", state="s。", question={"type": "noul"})
    with pytest.raises(ValueError, match="Choice"):
        build_virtual_none_items([eval_item(), noul])


@pytest.mark.parametrize("position", ["end", "start"])
def test_derive_record_restores_original_candidates(position: str) -> None:
    """記録の候補の値が元の K 個になり、足した候補の値が分かれることの確認。"""
    augmented = add_virtual_option(choice_question(2), position=position)
    logits = [2.0, 0.0, 1.0] if position == "end" else [1.0, 2.0, 0.0]
    record = sent_record(augmented, logits)
    original = copy.deepcopy(record)

    derived = derive_record(record, augmented, 2.0)

    assert record == original
    assert derived["status"] == "ok"
    assert derived["candidates"] == ["intent_0", "intent_1"]
    assert derived["logits"] == [2.0, 0.0]
    assert derived["probabilities"] == pytest.approx(
        [0.7310585786, 0.2689414214], abs=1e-9
    )
    assert derived["selected"] == "intent_0"
    assert derived["label"] == "intent_0"
    assert derived["meta"] == record["meta"]
    assert derived["latency_ms"] == 12.5
    for key in ("confidence", "gating", "route", "is_ood"):
        assert derived[key] is None
    detail = derived["virtual_none"]
    assert detail["key"] == VIRTUAL_NONE_KEY
    assert detail["index"] == augmented.virtual_index
    assert detail["logit"] == 1.0
    assert detail["temperature"] == 2.0
    assert detail["p_none"] == pytest.approx(SOFTMAX_210[1], abs=1e-9)
    assert detail["p_none_calibrated"] == pytest.approx(0.3071958857, abs=1e-9)
    assert detail["is_top"] is False
    assert detail["server"] == {
        "selected": record["selected"],
        "probabilities": record["probabilities"],
        "confidence": 0.4,
        "gating": record["gating"],
        "route": "fallback",
        "is_ood": True,
    }


def test_derive_record_selects_best_original_candidate_when_none_is_top() -> None:
    """足した候補が最大でも、`selected` は元の候補の中の最大になることの確認。"""
    augmented = add_virtual_option(choice_question(2))
    derived = derive_record(sent_record(augmented, [0.0, 1.0, 5.0]), augmented, 1.0)
    assert derived["selected"] == "intent_1"
    assert derived["virtual_none"]["is_top"] is True


def test_derive_record_selects_first_candidate_on_tie() -> None:
    """元の候補の確率が同値の場合に、Rust と同じく先頭の候補を選ぶことの確認。"""
    augmented = add_virtual_option(choice_question(3), position="start")
    record = sent_record(augmented, [0.0, 1.0, 2.0, 2.0])
    assert derive_record(record, augmented, 1.0)["selected"] == "intent_1"


def test_derive_record_accepts_single_original_candidate() -> None:
    """元の候補が 1 件の場合に、その候補だけの記録になることの確認。"""
    augmented = add_virtual_option(choice_question(1))
    derived = derive_record(sent_record(augmented, [0.0, 1.0]), augmented, 1.0)
    assert derived["candidates"] == ["intent_0"]
    assert derived["probabilities"] == [1.0]
    assert derived["selected"] == "intent_0"
    assert derived["virtual_none"]["is_top"] is True


@pytest.mark.parametrize("status", ["error", "blocked"])
def test_derive_record_keeps_failed_record(status: str) -> None:
    """推論に失敗した記録を変えずに返すことの確認。"""
    augmented = add_virtual_option(choice_question(2))
    record = {"id": "case-1", "status": status, "detail": "500 x: y", "meta": {}}
    assert derive_record(record, augmented, 1.0) == record


@pytest.mark.parametrize(
    "override",
    [
        {"logits": None},
        {"logits": [1.0, 0.0]},
        {"logits": [1.0, 0.0, 0.0, 0.0]},
        {"logits": [1.0, float("nan"), 0.0]},
        {"logits": [{}, 0.0, 1.0]},
        {"candidates": [VIRTUAL_NONE_KEY, "intent_0", "intent_1"]},
        {"candidates": ["intent_0", "intent_1"]},
    ],
    ids=[
        "no_logits",
        "too_few",
        "too_many",
        "nan_logit",
        "non_numeric_logit",
        "reordered",
        "missing_candidate",
    ],
)
def test_derive_record_marks_unusable_response_as_error(
    override: dict[str, Any],
) -> None:
    """ロジットや候補の並びが使えない記録を、失敗にすることの確認。"""
    augmented = add_virtual_option(choice_question(2))
    record = {**sent_record(augmented, [2.0, 0.0, 1.0]), **override}
    derived = derive_record(record, augmented, 1.0)
    assert derived["status"] == "error"
    assert derived["detail"]
    assert (derived["id"], derived["label"], derived["meta"]) == (
        "case-1",
        "intent_0",
        record["meta"],
    )
    assert "probabilities" not in derived
    assert "virtual_none" not in derived


def test_run_virtual_none_sends_augmented_questions() -> None:
    """候補を足して生ロジットを要求し、元の K の区間の温度で変換することの確認。"""
    server = FakeServer({"intent_0": 2.0, "intent_1": 0.0}, virtual_logit=1.0)

    run = run_virtual_none(
        server, [eval_item("a", 2), eval_item("big", 30)], CALIBRATION
    )

    assert run.excluded_ids == ["big"]
    assert [item.item_id for item in run.items] == ["a"]
    [request] = server.requests
    assert request["include_logits"] is True
    assert request["auto_hierarchical"] is False
    assert list(request["questions"]["q0"]["criteria"])[-1] == VIRTUAL_NONE_KEY
    [record] = run.records
    # K=2 の温度 (2.0) を使う。K+1=3 の区間の温度 (1.2) ではない。
    assert record["virtual_none"]["temperature"] == 2.0
    assert record["virtual_none"]["p_none_calibrated"] == pytest.approx(
        0.3071958857, abs=1e-9
    )
    assert record["logits"] == [2.0, 0.0]
    assert request["gating"] == {}
    assert record["gating"] is None
    assert record["virtual_none"]["server"]["gating"]["energy"] == 1.5
    assert record["virtual_none"]["server"]["is_ood"] is True


def test_run_virtual_none_records_are_accepted_by_choice_summary() -> None:
    """変換した記録を、足さない場合と同じ Choice の集計に渡せることの確認。"""
    server = FakeServer({"intent_0": 2.0, "intent_1": 0.0}, virtual_logit=5.0)
    run = run_virtual_none(server, [eval_item()], CALIBRATION)

    summary = summarize_condition("full", run.records)

    assert (summary.count, summary.failed, summary.accuracy) == (1, 0, 1.0)
    assert "full" in format_summaries({"full": summary})


def test_run_virtual_none_checks_calibration_before_inference() -> None:
    """温度の表が不正な場合に、推論せずに止まることの確認。"""
    server = FakeServer({}, virtual_logit=0.0)
    with pytest.raises(TypeError, match="temperature_map"):
        run_virtual_none(server, [eval_item()], {})
    assert server.requests == []


def test_run_virtual_none_records_failed_requests() -> None:
    """推論に失敗した質問を、失敗の記録として残すことの確認。"""

    def failing(payload: dict[str, Any]) -> tuple[int, Any]:
        return 500, {"error": {"code": "inference_engine_error", "message": "x"}}

    run = run_virtual_none(failing, [eval_item()], CALIBRATION)
    assert [record["status"] for record in run.records] == ["error"]


def write_inputs(tmp_path: Path, items: list[EvalItem]) -> tuple[Path, Path]:
    """評価項目の JSONL と、`calibration.json` を置いたモデルのディレクトリを作る。"""
    input_path = tmp_path / "items.jsonl"
    input_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": item.item_id,
                    "state": item.state,
                    "question": item.question,
                    "label": item.label,
                    "meta": item.meta,
                },
                ensure_ascii=False,
            )
            + "\n"
            for item in items
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "calibration.json").write_text(
        json.dumps(CALIBRATION), encoding="utf-8"
    )
    return input_path, model_dir


def test_main_saves_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """指定した文言と位置で送り、項目、記録、条件を保存することの確認。"""
    input_path, model_dir = write_inputs(
        tmp_path, [eval_item("a", 2), eval_item("big", 30)]
    )
    server = FakeServer({"intent_0": 2.0, "intent_1": 0.0}, virtual_logit=1.0)
    monkeypatch.setattr(virtual_none, "http_query_fn", lambda *_: server)
    output_dir = tmp_path / "out"

    assert (
        main(
            [
                "--input",
                str(input_path),
                "--model-dir",
                str(model_dir),
                "--output-dir",
                str(output_dir),
                "--wording",
                "unknown",
                "--position",
                "start",
            ]
        )
        == 0
    )

    [sent] = load_items(output_dir / "items.jsonl")
    assert next(iter(sent.question["criteria"].items())) == (
        VIRTUAL_NONE_KEY,
        dict(NEGATIVE_OPTION_POOL)["unknown"],
    )
    [record] = [
        json.loads(line)
        for line in (output_dir / "records.jsonl").read_text("utf-8").splitlines()
    ]
    assert record["virtual_none"]["index"] == 0
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert summary == {
        "input": str(input_path),
        "calibration": str(model_dir / "calibration.json"),
        "wording": "unknown",
        "position": "start",
        "description": dict(NEGATIVE_OPTION_POOL)["unknown"],
        "count_input": 2,
        "count_sent": 1,
        "count_ok": 1,
        "count_failed": 0,
        "excluded_ids": ["big"],
    }
    assert "失敗 0 件" in capsys.readouterr().out


def test_main_rejects_existing_output_dir_before_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """出力先が既にある場合に、推論せずに止まることの確認。"""
    input_path, model_dir = write_inputs(tmp_path, [eval_item()])
    server = FakeServer({}, virtual_logit=0.0)
    monkeypatch.setattr(virtual_none, "http_query_fn", lambda *_: server)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(SystemExit, match="保存先") as raised:
        main(
            [
                "--input",
                str(input_path),
                "--model-dir",
                str(model_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
    assert raised.value.code == 2
    assert server.requests == []


def test_main_rejects_input_without_single_pass_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """送れる項目が無い場合に、出力先を作らずに止まることの確認。"""
    input_path, model_dir = write_inputs(tmp_path, [eval_item("big", 30)])
    server = FakeServer({}, virtual_logit=0.0)
    monkeypatch.setattr(virtual_none, "http_query_fn", lambda *_: server)
    output_dir = tmp_path / "out"

    with pytest.raises(SystemExit, match="送れる項目") as raised:
        main(
            [
                "--input",
                str(input_path),
                "--model-dir",
                str(model_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
    assert raised.value.code == 2
    assert not output_dir.exists()


def test_parse_args_defaults() -> None:
    """文言と位置の既定が、`none` と末尾であることの確認。"""
    args = parse_args(["--input", "i.jsonl", "--model-dir", "m", "--output-dir", "o"])
    assert (args.wording, args.position) == ("none", "end")


@pytest.mark.parametrize("missing", ["--input", "--model-dir", "--output-dir"])
def test_parse_args_requires_paths(
    missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """入力、モデル、出力先の指定が必須であることの確認。"""
    argv = ["--input", "i.jsonl", "--model-dir", "m", "--output-dir", "o"]
    index = argv.index(missing)
    del argv[index : index + 2]
    with pytest.raises(SystemExit) as raised:
        parse_args(argv)
    assert raised.value.code == 2
    assert missing in capsys.readouterr().err


def test_main_exits_with_usage_error_without_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """モデルのディレクトリに較正の設定が無い場合は、推論せずに終了コード 2 で止まる。"""
    input_path, model_dir = write_inputs(tmp_path, [eval_item()])
    (model_dir / "calibration.json").unlink()
    server = FakeServer({}, virtual_logit=0.0)
    monkeypatch.setattr(virtual_none, "http_query_fn", lambda *_: server)

    with pytest.raises(SystemExit, match="較正の設定がありません") as raised:
        main(
            [
                "--input",
                str(input_path),
                "--model-dir",
                str(model_dir),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )

    assert raised.value.code == 2
    assert server.requests == []


def test_main_exits_with_usage_error_when_input_is_missing(tmp_path: Path) -> None:
    """入力の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""

    with pytest.raises(SystemExit, match="評価項目の JSONL が見つかりません") as raised:
        main(
            [
                "--input",
                str(tmp_path / "missing.jsonl"),
                "--model-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )

    assert raised.value.code == 2
