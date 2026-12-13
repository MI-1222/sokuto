"""フィクスチャとサーバーの値を照合するゲートのテスト。"""

import contextlib
import copy
import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import onnx
import pytest

from eval.robustness.batch_drift import DEFAULT_BATCH_SIZES
from export import fixture_gate
from export.fixture_gate import (
    DEFAULT_LOGIT_MAX_ABS_ERROR,
    DEFAULT_VALUE_MAX_ABS_ERROR,
    DRIFT_REFERENCE_TIME,
    FixtureComparisonReport,
    ModelGateReport,
    build_case_request,
    check_model_dir,
    compare_fixture_responses,
    format_report,
    is_dynamic_int8_model,
    main,
    verify_server,
)

LIMIT = 2.0**-16
"""境界のテストに使う上限。2 進数で正確に表せる値にする。"""

VALID_CALIBRATION = '{"version": "1.0", "temperature_map": {}}'
"""サーバーが読める、最小の `calibration.json`。"""


def make_fixtures() -> dict[str, Any]:
    """3 つの型の回答を持つ、2 ケースのフィクスチャを作る。"""
    return {
        "cases": [
            {
                "id": "mixed",
                "state": "本文。",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "分類せよ。",
                        "criteria": {"a": "A", "b": "B"},
                    },
                    "s": {
                        "type": "score",
                        "instructions": "評価せよ。",
                        "criteria": ["低", "中", "高"],
                    },
                },
                "gating_config": None,
                "expected": {
                    "answers": {
                        "c": {
                            "choice": "a",
                            "score": None,
                            "noul": None,
                            "probabilities": {"a": 0.75, "b": 0.25},
                            "logits": [1.0, 0.5],
                            "gating": {"route": "auto_execute"},
                        },
                        "s": {
                            "choice": None,
                            "score": 1.25,
                            "noul": None,
                            "probabilities": {"低": 0.125, "中": 0.5, "高": 0.375},
                            "logits": [0.25, 2.0, 1.5],
                            "gating": {"route": "auto_execute"},
                        },
                    }
                },
            },
            {
                "id": "noul",
                "state": "本文。",
                "questions": {"n": {"type": "noul", "instructions": "判定せよ。"}},
                "gating_config": {"high_threshold": 0.5},
                "expected": {
                    "answers": {
                        "n": {
                            "choice": None,
                            "score": None,
                            "noul": 0.5,
                            "probabilities": None,
                            "logits": [0.5, 0.5],
                            "gating": {"route": "fallback"},
                        }
                    }
                },
            },
        ]
    }


def make_responses() -> dict[str, tuple[int, Any]]:
    """`make_fixtures` の期待値と一致する、サーバーの応答を作る。"""
    return {
        "mixed": (
            200,
            {
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "a",
                        "probabilities": {"a": 0.75, "b": 0.25},
                        "logits": [1.0, 0.5],
                        "gating": {"route": "auto_execute"},
                    },
                    "s": {
                        "type": "score",
                        "score": 1.25,
                        "legend": {"0": "低", "1": "中", "2": "高"},
                        "probabilities": {"0": 0.125, "1": 0.5, "2": 0.375},
                        "logits": [0.25, 2.0, 1.5],
                        "gating": {"route": "auto_execute"},
                    },
                }
            },
        ),
        "noul": (
            200,
            {
                "answers": {
                    "n": {
                        "type": "noul",
                        "noul": 0.5,
                        "logits": [0.5, 0.5],
                        "gating": {"route": "fallback"},
                    }
                }
            },
        ),
    }


def answer_of(
    responses: dict[str, tuple[int, Any]], case_id: str, question_id: str
) -> dict[str, Any]:
    """応答の中の 1 問の回答を返す。"""
    return responses[case_id][1]["answers"][question_id]


# --- 期待値との比較 ---


def test_comparison_passes_for_matching_responses() -> None:
    """期待値と同じ応答は合格し、比べた件数を数える。"""
    report = compare_fixture_responses(make_fixtures(), make_responses())

    assert report.passed
    assert report.failures == ()
    assert (report.num_cases, report.num_answers) == (2, 3)
    assert report.max_logit_diff == 0.0
    assert report.max_value_diff == 0.0


def test_comparison_ignores_route_and_confidence() -> None:
    """ルーティング判定と確信度の違いは、合否に使わない。"""
    responses = make_responses()
    answer = answer_of(responses, "mixed", "c")
    answer["gating"] = {"route": "fallback"}
    answer["confidence"] = 0.001

    assert compare_fixture_responses(make_fixtures(), responses).passed


def _shift_logit(answer: dict[str, Any], delta: float) -> None:
    answer["logits"][1] += delta


def _shift_choice_probability(answer: dict[str, Any], delta: float) -> None:
    answer["probabilities"]["b"] += delta


def _shift_score_probability(answer: dict[str, Any], delta: float) -> None:
    answer["probabilities"]["2"] -= delta


def _shift_score(answer: dict[str, Any], delta: float) -> None:
    answer["score"] -= delta


def _shift_noul(answer: dict[str, Any], delta: float) -> None:
    answer["noul"] += delta


@pytest.mark.parametrize(
    ("case_id", "question_id", "shift", "field"),
    [
        ("mixed", "c", _shift_logit, "max_logit_diff"),
        ("noul", "n", _shift_logit, "max_logit_diff"),
        ("mixed", "c", _shift_choice_probability, "max_value_diff"),
        ("mixed", "s", _shift_score_probability, "max_value_diff"),
        ("mixed", "s", _shift_score, "max_value_diff"),
        ("noul", "n", _shift_noul, "max_value_diff"),
    ],
    ids=[
        "choice-logit",
        "noul-logit",
        "choice-probability",
        "score-probability",
        "score-value",
        "noul-value",
    ],
)
def test_comparison_judges_each_value_at_the_limit(
    case_id: str, question_id: str, shift: Any, field: str
) -> None:
    """差が上限と同じ値は合格し、超えると、その質問を示して不合格になる。"""
    for delta, passed in ((LIMIT, True), (LIMIT * 2, False)):
        responses = make_responses()
        shift(answer_of(responses, case_id, question_id), delta)

        report = compare_fixture_responses(
            make_fixtures(),
            responses,
            max_logit_error=LIMIT,
            max_value_error=LIMIT,
        )

        assert report.passed is passed
        assert getattr(report, field) == delta
        if not passed:
            assert any(f"{case_id}/{question_id}" in f for f in report.failures)


def test_comparison_default_limits_are_logit_1e_4_and_value_1e_5() -> None:
    """既定の上限は、生ロジットが 1e-4、確率などの値が 1e-5 である。"""
    assert DEFAULT_LOGIT_MAX_ABS_ERROR == 1.0e-4
    assert DEFAULT_VALUE_MAX_ABS_ERROR == 1.0e-5

    report = compare_fixture_responses(make_fixtures(), make_responses())

    assert report.max_logit_error == 1.0e-4
    assert report.max_value_error == 1.0e-5


def test_comparison_default_logit_limit_accepts_cross_runtime_difference() -> None:
    """既定の上限は、x86 で測った生ロジットの差 (最大 3.6e-5) を許し、1e-4 を超える差を許さない。"""
    for delta, passed in ((3.6e-5, True), (9.0e-5, True), (1.1e-4, False)):
        responses = make_responses()
        answer_of(responses, "mixed", "c")["logits"][0] += delta

        assert compare_fixture_responses(make_fixtures(), responses).passed is passed


@pytest.mark.parametrize(
    ("case_id", "question_id", "shift"),
    [
        ("mixed", "c", _shift_choice_probability),
        ("mixed", "s", _shift_score_probability),
        ("mixed", "s", _shift_score),
        ("noul", "n", _shift_noul),
    ],
    ids=["choice-probability", "score-probability", "score-value", "noul-value"],
)
def test_comparison_default_value_limit_is_one_hundred_thousandth(
    case_id: str, question_id: str, shift: Any
) -> None:
    """確率などの値の既定の上限は 1e-5 で、生ロジットの上限 (1e-4) より厳しい。"""
    for delta, passed in ((9.0e-6, True), (1.1e-5, False), (5.0e-5, False)):
        responses = make_responses()
        shift(answer_of(responses, case_id, question_id), delta)

        assert compare_fixture_responses(make_fixtures(), responses).passed is passed


def test_comparison_applies_logit_and_value_limits_independently() -> None:
    """生ロジットの上限は生ロジットだけに、値の上限は確率などの値だけに使う。"""
    loose_logit = {"max_logit_error": 2.0**-8, "max_value_error": 2.0**-16}
    loose_value = {"max_logit_error": 2.0**-16, "max_value_error": 2.0**-8}
    delta = 2.0**-10
    logit_shifted = make_responses()
    _shift_logit(answer_of(logit_shifted, "mixed", "c"), delta)
    value_shifted = make_responses()
    _shift_choice_probability(answer_of(value_shifted, "mixed", "c"), delta)

    assert compare_fixture_responses(
        make_fixtures(), logit_shifted, **loose_logit
    ).passed
    assert not compare_fixture_responses(
        make_fixtures(), logit_shifted, **loose_value
    ).passed
    assert compare_fixture_responses(
        make_fixtures(), value_shifted, **loose_value
    ).passed
    assert not compare_fixture_responses(
        make_fixtures(), value_shifted, **loose_logit
    ).passed


def test_comparison_failure_names_the_limit_that_was_exceeded() -> None:
    """不合格の理由には、超えた差の種類に対応する上限を示す。"""
    responses = make_responses()
    _shift_logit(answer_of(responses, "mixed", "c"), 2.0**-8)
    _shift_noul(answer_of(responses, "noul", "n"), 2.0**-8)

    report = compare_fixture_responses(
        make_fixtures(), responses, max_logit_error=2.0**-10, max_value_error=2.0**-12
    )

    (logit_failure,) = [f for f in report.failures if "ロジット" in f]
    (value_failure,) = [f for f in report.failures if "値の差" in f]
    assert "mixed/c" in logit_failure
    assert f"上限 {2.0**-10:.1e}" in logit_failure
    assert "noul/n" in value_failure
    assert f"上限 {2.0**-12:.1e}" in value_failure


@pytest.mark.parametrize(
    "labels",
    [["低", "低", "高"], ["低", "", "高"], ["2", "1", "0"]],
    ids=["duplicate", "blank", "numeric"],
)
def test_comparison_matches_score_probabilities_by_stage_index(
    labels: list[str],
) -> None:
    """段階の説明文が重複、空、数字の場合も、Score の確率は段階の添字で対応させる。"""
    fixtures = make_fixtures()
    responses = make_responses()
    case = fixtures["cases"][0]
    case["questions"]["s"]["criteria"] = labels
    unique = len(set(labels)) == len(labels) and all(labels)
    keys = labels if unique else ["0", "1", "2"]
    case["expected"]["answers"]["s"]["probabilities"] = dict(
        zip(keys, [0.125, 0.5, 0.375], strict=True)
    )
    answer_of(responses, "mixed", "s")["legend"] = {
        str(i): label for i, label in enumerate(labels)
    }

    assert compare_fixture_responses(fixtures, responses).passed

    probabilities = answer_of(responses, "mixed", "s")["probabilities"]
    probabilities["0"], probabilities["2"] = probabilities["2"], probabilities["0"]
    assert not compare_fixture_responses(fixtures, responses).passed


@pytest.mark.parametrize(
    "value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "negative-inf"]
)
@pytest.mark.parametrize("target", ["logit", "probability"])
def test_comparison_rejects_non_finite_values(value: float, target: str) -> None:
    """非有限値は、差を `inf` として不合格にする。"""
    responses = make_responses()
    answer = answer_of(responses, "mixed", "c")
    if target == "logit":
        answer["logits"][0] = value
    else:
        answer["probabilities"]["a"] = value

    report = compare_fixture_responses(make_fixtures(), responses)

    assert not report.passed
    field = "max_logit_diff" if target == "logit" else "max_value_diff"
    assert getattr(report, field) == math.inf


def _drop_response(responses: dict[str, Any]) -> None:
    del responses["noul"]


def _fail_status(responses: dict[str, Any]) -> None:
    responses["noul"] = (500, {"error": {"code": "internal", "message": "失敗"}})


def _error_status_with_answers(responses: dict[str, Any]) -> None:
    responses["noul"] = (500, responses["noul"][1])


def _non_object_body(responses: dict[str, Any]) -> None:
    responses["noul"] = (200, None)


def _drop_answer(responses: dict[str, Any]) -> None:
    del responses["mixed"][1]["answers"]["s"]


def _change_type(responses: dict[str, Any]) -> None:
    answer_of(responses, "noul", "n")["type"] = "choice"


def _drop_logits(responses: dict[str, Any]) -> None:
    del answer_of(responses, "mixed", "c")["logits"]


def _shorten_logits(responses: dict[str, Any]) -> None:
    answer_of(responses, "mixed", "s")["logits"].pop()


def _lengthen_logits(responses: dict[str, Any]) -> None:
    answer_of(responses, "mixed", "c")["logits"].append(0.0)


def _drop_probability(responses: dict[str, Any]) -> None:
    del answer_of(responses, "mixed", "c")["probabilities"]["b"]


def _add_probability(responses: dict[str, Any]) -> None:
    answer_of(responses, "mixed", "s")["probabilities"]["3"] = 0.0


def _drop_probabilities(responses: dict[str, Any]) -> None:
    del answer_of(responses, "mixed", "c")["probabilities"]


def _drop_score(responses: dict[str, Any]) -> None:
    del answer_of(responses, "mixed", "s")["score"]


def _text_noul(responses: dict[str, Any]) -> None:
    answer_of(responses, "noul", "n")["noul"] = "0.5"


@pytest.mark.parametrize(
    ("damage", "location"),
    [
        (_drop_response, "noul"),
        (_fail_status, "noul"),
        (_error_status_with_answers, "noul"),
        (_non_object_body, "noul"),
        (_drop_answer, "mixed/s"),
        (_change_type, "noul/n"),
        (_drop_logits, "mixed/c"),
        (_shorten_logits, "mixed/s"),
        (_lengthen_logits, "mixed/c"),
        (_drop_probability, "mixed/c"),
        (_add_probability, "mixed/s"),
        (_drop_probabilities, "mixed/c"),
        (_drop_score, "mixed/s"),
        (_text_noul, "noul/n"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_comparison_rejects_incomplete_responses(damage: Any, location: str) -> None:
    """応答の欠けや形の違いは、場所を示して不合格にする。"""
    responses = make_responses()
    damage(responses)

    report = compare_fixture_responses(make_fixtures(), responses)

    assert not report.passed
    assert any(location in failure for failure in report.failures)


def test_comparison_rejects_empty_fixtures() -> None:
    """比べる回答が無い場合は不合格にする。"""
    report = compare_fixture_responses({"cases": []}, {})

    assert not report.passed
    assert report.num_answers == 0


@pytest.mark.parametrize("name", ["max_logit_error", "max_value_error"])
@pytest.mark.parametrize(
    "limit", [-1.0, math.nan, math.inf], ids=["negative", "nan", "inf"]
)
def test_comparison_rejects_invalid_limit(name: str, limit: float) -> None:
    """負や非有限の上限は、生ロジットと値のどちらも受け付けない。"""
    with pytest.raises(ValueError, match="上限"):
        compare_fixture_responses(make_fixtures(), make_responses(), **{name: limit})


# --- リクエスト ---


def test_case_request_asks_for_logits() -> None:
    """生ロジットを要求し、質問の順を保つ。gating は指定があるケースだけに付ける。"""
    mixed, noul = make_fixtures()["cases"]

    body = build_case_request(mixed)
    assert body == {
        "state": "本文。",
        "questions": mixed["questions"],
        "include_logits": True,
        "auto_hierarchical": False,
    }
    assert list(body["questions"]) == ["c", "s"]
    assert build_case_request(noul)["gating"] == {"high_threshold": 0.5}


# --- モデルのディレクトリ ---


def write_onnx_graph(path: Path, op_types: tuple[str, ...]) -> Path:
    """指定した種類の演算だけを並べた ONNX のグラフを保存する。演算の入出力はつながない。"""
    nodes = [
        onnx.helper.make_node(op_type, [], [f"out{index}"])
        for index, op_type in enumerate(op_types)
    ]
    graph = onnx.helper.make_graph(nodes, "graph", [], [])
    onnx.save(onnx.helper.make_model(graph), str(path))
    return path


FP32_OP_TYPES: tuple[str, ...] = ("MatMul", "Gemm")
"""FP32 のモデルのグラフの演算の例。"""

DYNAMIC_INT8_OP_TYPES: tuple[str, ...] = (
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "Gemm",
)
"""動的 INT8 に量子化したモデルのグラフの演算の例。"""


def make_model_dir(root: Path, calibration: str | None = VALID_CALIBRATION) -> Path:
    """空のモデルとトークナイザー、指定した較正設定を置いたディレクトリを作る。

    `calibration` が None の場合は、`calibration.json` を置かない。
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.onnx").touch()
    (root / "tokenizer.json").touch()
    if calibration is not None:
        (root / "calibration.json").write_text(calibration, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "calibration",
    [
        VALID_CALIBRATION,
        '{"version": "1.0", "temperature_map": {"noul": 1.0}}',
        '{"version": "1.0", "temperature_map": {"noul_bias": 0.0}}',
        '{"version": "1.0", "temperature_map": {"noul_bias": 0}}',
    ],
    ids=["empty-map", "no-bias", "zero-float", "zero-int"],
)
def test_model_dir_is_accepted(tmp_path: Path, calibration: str) -> None:
    """Noul のバイアスが無いか 0 のモデルは対象になる。"""
    assert check_model_dir(make_model_dir(tmp_path / "m", calibration)) == []


@pytest.mark.parametrize(
    ("calibration", "message"),
    [
        ('{"temperature_map": {"noul_bias": 0.5}}', "noul_bias"),
        ('{"temperature_map": {"noul_bias": -1e-9}}', "noul_bias"),
        ('{"temperature_map": {"noul_bias": "0"}}', "noul_bias"),
        ('{"temperature_map": {"noul_bias": false}}', "noul_bias"),
        ('{"temperature_map": []}', "calibration.json"),
        ("[]", "calibration.json"),
        ("{", "calibration.json"),
    ],
    ids=["positive", "tiny", "text", "bool", "map-not-object", "not-object", "broken"],
)
def test_model_dir_rejects_calibration(
    tmp_path: Path, calibration: str, message: str
) -> None:
    """Noul のバイアスが 0 でないか、読めない較正設定は対象外にする。"""
    failures = check_model_dir(make_model_dir(tmp_path / "m", calibration))

    assert any(message in failure for failure in failures)


@pytest.mark.parametrize("name", ["model.onnx", "tokenizer.json", "calibration.json"])
def test_model_dir_requires_files(tmp_path: Path, name: str) -> None:
    """モデル、トークナイザー、較正設定のどれかが無いディレクトリは対象外にする。

    較正設定が無い場合の既定の温度は、期待値の生成とサーバーで違う。
    """
    model_dir = make_model_dir(tmp_path / "m")
    (model_dir / name).unlink()

    assert any(name in failure for failure in check_model_dir(model_dir))


@pytest.mark.parametrize(
    ("names", "accepted"),
    [
        (["state_encoder.onnx"], True),
        (["query_evaluator.onnx"], True),
        (["state_encoder.onnx", "query_evaluator.onnx"], False),
    ],
    ids=["state-only", "query-only", "both"],
)
def test_model_dir_rejects_dual_models(
    tmp_path: Path, names: list[str], accepted: bool
) -> None:
    """サーバーが分離構成の経路を通る (2 つのファイルがある) ディレクトリは対象外にする。"""
    model_dir = make_model_dir(tmp_path / "m")
    for name in names:
        (model_dir / name).touch()

    assert (check_model_dir(model_dir) == []) is accepted


# --- サーバーとの照合とずれの測定 ---


class FakeServer:
    """フィクスチャのケースと、ずれの測定の質問に応答する代用のサーバー。

    `drift_per_question` を指定すると、同じリクエストの質問数に応じて確率がずれる。
    """

    def __init__(self, drift_per_question: float = 0.0) -> None:
        self.drift_per_question = drift_per_question
        self.requests: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> tuple[int, Any]:
        self.requests.append(body)
        responses = make_responses()
        for case in make_fixtures()["cases"]:
            if body == build_case_request(case):
                return copy.deepcopy(responses[case["id"]])
        shift = self.drift_per_question * (len(body["questions"]) - 1)
        answers: dict[str, Any] = {}
        for question_id, question in body["questions"].items():
            if question["type"] == "noul":
                answers[question_id] = {"type": "noul", "noul": 0.75 + shift}
                continue
            if question["type"] == "choice":
                keys = list(question["criteria"])
                answer = {"type": "choice", "choice": keys[0]}
            else:
                keys = [str(i) for i in range(len(question["criteria"]))]
                legend = dict(zip(keys, question["criteria"], strict=True))
                answer = {"type": "score", "score": 0.0, "legend": legend}
            probabilities = dict.fromkeys(keys, 0.0)
            probabilities[keys[0]] = 1.0 - shift
            probabilities[keys[1]] = shift
            answers[question_id] = {**answer, "probabilities": probabilities}
        return 200, {"answers": answers}


def test_verify_server_compares_fixtures_and_measures_drift() -> None:
    """全ケースを照合し、同じサーバーでバッチサイズごとのずれを測る。"""
    server = FakeServer()

    report, responses = verify_server(Path("m"), make_fixtures(), server)

    assert report.passed
    assert report.comparison is not None
    assert report.comparison.num_answers == 3
    assert [r.batch_size for r in report.drift] == list(DEFAULT_BATCH_SIZES)
    assert all(r.count > 0 and r.mixed_groups > 0 for r in report.drift)
    assert list(responses) == ["mixed", "noul"]


def test_verify_server_fails_when_values_drift() -> None:
    """期待値が一致しても、バッチの組み方でずれる場合は不合格にする。"""
    report, _ = verify_server(
        Path("m"), make_fixtures(), FakeServer(drift_per_question=0.02)
    )

    assert report.comparison is not None
    assert report.comparison.passed
    assert not report.passed


def test_verify_server_passes_limits_to_comparison() -> None:
    """指定した生ロジットの上限と値の上限を、期待値の比較にそれぞれ使う。"""
    logit_fixtures = make_fixtures()
    logit_fixtures["cases"][0]["expected"]["answers"]["c"]["logits"][0] += 0.125
    value_fixtures = make_fixtures()
    value_fixtures["cases"][1]["expected"]["answers"]["n"]["noul"] += 0.125

    for fixtures, limit_name, other_name in (
        (logit_fixtures, "max_logit_error", "max_value_error"),
        (value_fixtures, "max_value_error", "max_logit_error"),
    ):
        strict, _ = verify_server(Path("m"), fixtures, FakeServer())
        loose, _ = verify_server(
            Path("m"), fixtures, FakeServer(), **{limit_name: 0.25}
        )
        other, _ = verify_server(
            Path("m"), fixtures, FakeServer(), **{other_name: 0.25}
        )

        assert not strict.passed
        assert loose.passed
        assert not other.passed


# --- 結果の整形 ---


def passing_report() -> ModelGateReport:
    """比較とずれの判定がどちらも合格の結果を作る。"""
    report, _ = verify_server(Path("good-model"), make_fixtures(), FakeServer())
    return report


def test_model_report_requires_both_checks() -> None:
    """比較かずれの判定を実行していない結果と、理由がある結果は不合格にする。"""
    good = passing_report()
    comparison = good.comparison
    failed = FixtureComparisonReport(
        1, 1, 1.0, 1.0, 1e-4, 1e-5, False, ("差があります。",)
    )

    assert good.passed
    assert not ModelGateReport(Path("m")).passed
    assert not ModelGateReport(Path("m"), comparison=comparison).passed
    assert not ModelGateReport(Path("m"), drift=good.drift).passed
    assert not ModelGateReport(Path("m"), failed, good.drift).passed
    assert not ModelGateReport(Path("m"), comparison, good.drift, ("失敗",)).passed
    one_failed = (replace(good.drift[0], passed=False), *good.drift[1:])
    assert not ModelGateReport(Path("m"), comparison, one_failed).passed


def test_format_report_shows_each_model_and_overall_verdict() -> None:
    """モデルごとの結果と理由を並べ、すべて合格の場合だけ総合判定を合格にする。"""
    good = passing_report()
    bad = ModelGateReport(Path("bad-model"), errors=("起動に失敗しました。",))

    text = format_report([good, bad])
    assert "good-model" in text
    assert "bad-model" in text
    assert "起動に失敗しました。" in text
    assert text.splitlines()[-1] == "総合判定: 不合格"
    assert format_report([good]).splitlines()[-1] == "総合判定: 合格"
    assert format_report([]).splitlines()[-1] == "総合判定: 不合格"


def test_format_report_shows_comparison_failures() -> None:
    """期待値との差の理由を表示する。"""
    failed = FixtureComparisonReport(
        1, 1, 0.5, 0.0, 1e-4, 1e-5, False, ("mixed/c: ロジットの差があります。",)
    )

    text = format_report([ModelGateReport(Path("m"), failed)])

    assert "mixed/c: ロジットの差があります。" in text


@pytest.mark.parametrize(
    ("logit_limit", "value_limit", "shown"),
    [
        (
            1.0e-4,
            1.0e-5,
            (
                "ロジットの最大差 0.000e+00 (上限 1.0e-04)、"
                "値の最大差 0.000e+00 (上限 1.0e-05)"
            ),
        ),
        (
            1.0,
            0.5,
            (
                "ロジットの最大差 0.000e+00 (上限 1.0e+00)、"
                "値の最大差 0.000e+00 (上限 5.0e-01)"
            ),
        ),
    ],
    ids=["default", "loose"],
)
def test_format_report_records_limits(
    logit_limit: float, value_limit: float, shown: str
) -> None:
    """緩めた上限で合格した結果を見分けられるように、使った 2 つの上限を残す。"""
    report, _ = verify_server(
        Path("m"),
        make_fixtures(),
        FakeServer(),
        max_logit_error=logit_limit,
        max_value_error=value_limit,
    )

    assert report.comparison is not None
    assert report.comparison.max_logit_error == logit_limit
    assert report.comparison.max_value_error == value_limit
    assert shown in format_report([report])


# --- CLI ---


class CliHarness:
    """CLI のテスト用に、期待値の生成、サーバーの起動、推論を差し替える。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.server_bin = tmp_path / "bin" / "sokuto"
        self.server_bin.parent.mkdir()
        self.server_bin.touch()
        self.output_dir = tmp_path / "out"
        self.generated: list[Path] = []
        self.started: list[dict[str, Any]] = []
        self.failing_start: set[str] = set()
        self.failing_query: set[str] = set()
        self.current = ""
        self.active_url: str | None = None
        monkeypatch.setattr(fixture_gate, "generate_all_fixtures", self.generate)
        monkeypatch.setattr(fixture_gate, "managed_server", self.server)
        monkeypatch.setattr(fixture_gate, "http_query_fn", self.query_factory)

    def generate(self, model_dir: Path) -> dict[str, Any]:
        self.generated.append(model_dir)
        return make_fixtures()

    @contextlib.contextmanager
    def server(
        self,
        sokuto_bin: Path,
        model_dir: Path,
        port: int,
        log_path: Path,
        settings: Any = None,
    ) -> Iterator[str]:
        self.started.append(
            {
                "bin": sokuto_bin,
                "model_dir": model_dir,
                "port": port,
                "log": log_path,
                "settings": settings,
            }
        )
        if model_dir.name in self.failing_start:
            raise RuntimeError("サーバーが起動前に終了しました。")
        self.current = model_dir.name
        self.active_url = f"http://127.0.0.1:{port}"
        try:
            yield self.active_url
        finally:
            self.active_url = None

    def query_factory(self, base_url: str, timeout_sec: float) -> Any:
        server = FakeServer()

        def query(body: dict[str, Any]) -> tuple[int, Any]:
            assert self.active_url == base_url, "起動中のサーバーへの問い合わせでない。"
            if self.current in self.failing_query:
                raise httpx.ConnectError("接続できません。")
            return server(body)

        return query

    def run(self, *model_dirs: Path, extra: tuple[str, ...] = ()) -> int:
        """CLI を実行し、終了コードを返す。"""
        argv = [str(path) for path in model_dirs]
        argv += ["--server-bin", str(self.server_bin)]
        argv += ["--output-dir", str(self.output_dir), *extra]
        try:
            main(argv)
        except SystemExit as error:
            assert isinstance(error.code, int)
            return error.code
        return 0


def test_main_verifies_each_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """モデルごとにサーバーを起動して照合し、結果と記録を保存する。"""
    harness = CliHarness(monkeypatch, tmp_path)
    models = [
        make_model_dir(tmp_path / "a" / "m"),
        make_model_dir(tmp_path / "b" / "m"),
    ]

    code = harness.run(*models, extra=("--port", "19001"))

    assert code == 0
    assert harness.generated == [path.resolve() for path in models]
    assert [s["model_dir"] for s in harness.started] == harness.generated
    for started in harness.started:
        assert started["bin"] == harness.server_bin.resolve()
        assert started["port"] == 19001
        assert started["settings"].attach_reference_time is False
        assert started["settings"].reference_time == DRIFT_REFERENCE_TIME
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert report.splitlines()[-1] == "総合判定: 合格"
    # 同じ名前のディレクトリでも、記録は別の場所に残る。
    saved = sorted(harness.output_dir.glob("*/fixtures.json"))
    assert len(saved) == 2
    assert json.loads(saved[0].read_text(encoding="utf-8")) == make_fixtures()
    assert len(list(harness.output_dir.glob("*/responses.json"))) == 2


@pytest.mark.parametrize(
    ("failure", "reason"),
    [("start", "起動前に終了"), ("query", "接続できません")],
    ids=["start", "query"],
)
def test_main_records_server_failure_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, reason: str
) -> None:
    """サーバーの起動や通信の失敗は理由を残し、次のモデルを照合して終了コード 1 にする。"""
    harness = CliHarness(monkeypatch, tmp_path)
    broken = make_model_dir(tmp_path / "broken")
    good = make_model_dir(tmp_path / "good")
    getattr(harness, f"failing_{failure}").add("broken")

    code = harness.run(broken, good)

    assert code == 1
    assert len(harness.started) == 2
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert reason in report
    assert report.splitlines()[-1] == "総合判定: 不合格"
    assert (harness.output_dir / "02-good" / "responses.json").is_file()


@pytest.mark.parametrize(
    "error",
    [ValueError("未知の質問タイプです。"), OSError("モデルを読めません。")],
    ids=["value-error", "os-error"],
)
def test_main_records_generation_failure_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    """期待値の生成の失敗は理由を残し、次のモデルを照合する。"""
    harness = CliHarness(monkeypatch, tmp_path)
    broken = make_model_dir(tmp_path / "broken")
    good = make_model_dir(tmp_path / "good")

    def generate(model_dir: Path) -> dict[str, Any]:
        if model_dir.name == "broken":
            raise error
        return make_fixtures()

    monkeypatch.setattr(fixture_gate, "generate_all_fixtures", generate)

    code = harness.run(broken, good)

    assert code == 1
    assert [s["model_dir"].name for s in harness.started] == ["good"]
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert str(error) in report
    assert (harness.output_dir / "02-good" / "responses.json").is_file()


def test_main_skips_unsupported_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """対象外のモデルは、期待値の生成もサーバーの起動もせずに不合格にする。"""
    harness = CliHarness(monkeypatch, tmp_path)
    biased = make_model_dir(
        tmp_path / "biased", '{"temperature_map": {"noul_bias": 1.0}}'
    )

    code = harness.run(biased)

    assert code == 1
    assert harness.generated == []
    assert harness.started == []
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert "noul_bias" in report


@pytest.mark.parametrize("crashing", ["first", "second"])
def test_main_keeps_report_when_generation_crashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crashing: str
) -> None:
    """想定外の例外で止まっても結果のファイルは残り、総合判定は不合格になる。"""
    harness = CliHarness(monkeypatch, tmp_path)
    first = make_model_dir(tmp_path / "first")
    second = make_model_dir(tmp_path / "second")

    def generate(model_dir: Path) -> dict[str, Any]:
        if model_dir.name == crashing:
            raise KeyError("想定外")
        return make_fixtures()

    monkeypatch.setattr(fixture_gate, "generate_all_fixtures", generate)

    with pytest.raises(KeyError):
        harness.run(first, second)

    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert "first" in report
    assert "second" in report
    assert ("フィクスチャの照合: 合格" in report) is (crashing == "second")
    assert report.splitlines()[-1] == "総合判定: 不合格"


def _shifted_fixtures(target: str, delta: float) -> dict[str, Any]:
    """生ロジット (`logit`) か Noul の確率 (`value`) の期待値をずらしたフィクスチャを作る。"""
    fixtures = make_fixtures()
    if target == "logit":
        fixtures["cases"][0]["expected"]["answers"]["c"]["logits"][0] += delta
    else:
        fixtures["cases"][1]["expected"]["answers"]["n"]["noul"] += delta
    return fixtures


@pytest.mark.parametrize(
    ("target", "option", "other_option"),
    [
        ("logit", "--max-logit-error", "--max-value-error"),
        ("value", "--max-value-error", "--max-logit-error"),
    ],
)
def test_main_applies_limit_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target: str,
    option: str,
    other_option: str,
) -> None:
    """`--max-logit-error` は生ロジット、`--max-value-error` は値の判定にだけ使う。"""
    harness = CliHarness(monkeypatch, tmp_path)
    fixtures = _shifted_fixtures(target, 0.125)
    monkeypatch.setattr(
        fixture_gate, "generate_all_fixtures", lambda model_dir: fixtures
    )
    # `FakeServer` は期待値と一致するリクエストを `make_fixtures` から探すため、本文は変えない。
    model = make_model_dir(tmp_path / "m")

    assert harness.run(model, extra=(option, "0.25")) == 0
    harness.output_dir = tmp_path / "out-other"
    assert harness.run(model, extra=(other_option, "0.25")) == 1


@pytest.mark.parametrize(
    ("op_types", "expected"),
    [
        (FP32_OP_TYPES, False),
        (DYNAMIC_INT8_OP_TYPES, True),
        (("DynamicQuantizeMatMul",), True),
        ((), False),
    ],
    ids=["fp32", "matmul-integer", "dynamic-quantize-matmul", "empty"],
)
def test_is_dynamic_int8_model_detects_quantization_ops(
    tmp_path: Path, op_types: tuple[str, ...], expected: bool
) -> None:
    """量子化の演算を 1 つでも含むグラフを、動的 INT8 のモデルとみなす。"""
    path = write_onnx_graph(tmp_path / "model.onnx", op_types)

    assert is_dynamic_int8_model(path) is expected


@pytest.mark.parametrize(
    ("op_types", "delta", "code", "shown_limit"),
    [
        (DYNAMIC_INT8_OP_TYPES, 5.0e-4, 0, "1.0e-03"),
        (DYNAMIC_INT8_OP_TYPES, 2.0e-3, 1, "1.0e-03"),
        (FP32_OP_TYPES, 5.0e-4, 1, "1.0e-04"),
    ],
    ids=["int8-within", "int8-over", "fp32-over"],
)
def test_main_uses_int8_logit_limit_for_quantized_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    op_types: tuple[str, ...],
    delta: float,
    code: int,
    shown_limit: str,
) -> None:
    """動的 INT8 のモデルの生ロジットは、既定で 1e-3 を上限にする。FP32 のモデルは 1e-4 のままとする。"""
    harness = CliHarness(monkeypatch, tmp_path)
    fixtures = _shifted_fixtures("logit", delta)
    monkeypatch.setattr(
        fixture_gate, "generate_all_fixtures", lambda model_dir: fixtures
    )
    model = make_model_dir(tmp_path / "m")
    write_onnx_graph(model / "model.onnx", op_types)

    assert harness.run(model) == code
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert f"(上限 {shown_limit})" in report


@pytest.mark.parametrize(
    ("op_types", "code"),
    [(DYNAMIC_INT8_OP_TYPES, 0), (FP32_OP_TYPES, 1)],
    ids=["int8", "fp32"],
)
def test_main_applies_int8_logit_limit_option_only_to_quantized_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    op_types: tuple[str, ...],
    code: int,
) -> None:
    """`--max-int8-logit-error` は、動的 INT8 のモデルの生ロジットの判定にだけ使う。"""
    harness = CliHarness(monkeypatch, tmp_path)
    fixtures = _shifted_fixtures("logit", 0.125)
    monkeypatch.setattr(
        fixture_gate, "generate_all_fixtures", lambda model_dir: fixtures
    )
    model = make_model_dir(tmp_path / "m")
    write_onnx_graph(model / "model.onnx", op_types)

    assert harness.run(model, extra=("--max-int8-logit-error", "0.25")) == code


def test_main_records_undecodable_model_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ONNX として読めないモデルは、照合できなかった理由を残して不合格にし、残りのモデルを照合する。"""
    harness = CliHarness(monkeypatch, tmp_path)
    broken = make_model_dir(tmp_path / "broken")
    (broken / "model.onnx").write_bytes(b"\xff\xff\xff")
    model = make_model_dir(tmp_path / "m")

    assert harness.run(broken, model) == 1
    report = (harness.output_dir / "report.txt").read_text(encoding="utf-8")
    assert "DecodeError" in report
    assert harness.generated == [model.resolve()]


@pytest.mark.parametrize(
    ("target", "delta", "code"),
    [
        ("logit", 5.0e-5, 0),
        ("logit", 2.0e-4, 1),
        ("value", 5.0e-6, 0),
        ("value", 2.0e-5, 1),
    ],
    ids=["logit-within", "logit-over", "value-within", "value-over"],
)
def test_main_uses_default_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target: str,
    delta: float,
    code: int,
) -> None:
    """上限を指定しない場合は、生ロジット 1e-4、値 1e-5 で判定する。"""
    harness = CliHarness(monkeypatch, tmp_path)
    fixtures = _shifted_fixtures(target, delta)
    monkeypatch.setattr(
        fixture_gate, "generate_all_fixtures", lambda model_dir: fixtures
    )
    model = make_model_dir(tmp_path / "m")

    assert harness.run(model) == code


def test_main_resolves_relative_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """相対パスの指定は絶対パスにする。区切りの無い実行ファイル名を `PATH` から探させない。"""
    harness = CliHarness(monkeypatch, tmp_path)
    model = make_model_dir(tmp_path / "m")
    monkeypatch.chdir(model)
    harness.server_bin = Path("sokuto")
    (model / "sokuto").touch()

    code = harness.run(Path("."))

    assert code == 0
    assert harness.started[0]["bin"] == model.resolve() / "sokuto"
    assert harness.started[0]["model_dir"] == model.resolve()
    assert (harness.output_dir / "01-m" / "fixtures.json").is_file()


@pytest.mark.parametrize(
    "problem",
    [
        "output-not-empty",
        "output-is-file",
        "missing-bin",
        "bad-logit-limit",
        "bad-value-limit",
    ],
)
def test_main_rejects_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, problem: str
) -> None:
    """使えない出力先、無い実行ファイル、負の上限は、照合を始める前に止める。"""
    harness = CliHarness(monkeypatch, tmp_path)
    model = make_model_dir(tmp_path / "m")
    extra: tuple[str, ...] = ()
    if problem == "output-not-empty":
        harness.output_dir.mkdir()
        (harness.output_dir / "old.txt").write_text("前回の結果", encoding="utf-8")
    elif problem == "output-is-file":
        harness.output_dir.touch()
    elif problem == "missing-bin":
        harness.server_bin.unlink()
    elif problem == "bad-logit-limit":
        extra = ("--max-logit-error", "-1")
    else:
        extra = ("--max-value-error", "nan")

    with pytest.raises(SystemExit) as error:
        main(
            [
                str(model),
                "--server-bin",
                str(harness.server_bin),
                "--output-dir",
                str(harness.output_dir),
                *extra,
            ]
        )

    assert error.value.code not in (0, None)
    assert harness.generated == []
    assert not (harness.output_dir / "report.txt").exists()
