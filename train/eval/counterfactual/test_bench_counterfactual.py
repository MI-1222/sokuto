"""対照セットの規模と誤適用率の片側上限に関するテスト。"""

from pathlib import Path
from typing import Any

import pytest

from eval.counterfactual.bench_counterfactual import (
    CounterfactualEvaluator,
    is_minimum_line_only_for,
    misapplication_upper_bound,
    required_pairs_for_target,
)

CONTRAST_DIR = Path(__file__).resolve().parent / "contrast_sets"


def test_upper_bound_with_zero_errors_matches_closed_form() -> None:
    """誤り 0 件の上限が 1-(1-信頼水準)^(1/N) と一致することの確認。"""
    assert misapplication_upper_bound(0, 60) == pytest.approx(
        1 - 0.05 ** (1 / 60), abs=1e-9
    )
    assert misapplication_upper_bound(0, 60) > 0.02


def test_upper_bound_handles_edges() -> None:
    """組数 0 と全件誤りで 1.0 を返し、範囲外の誤り数を拒否することの確認。"""
    assert misapplication_upper_bound(0, 0) == 1.0
    assert misapplication_upper_bound(5, 5) == 1.0
    with pytest.raises(ValueError):
        misapplication_upper_bound(6, 5)
    with pytest.raises(ValueError):
        misapplication_upper_bound(-1, 5)


def test_required_pairs_for_target_is_minimal() -> None:
    """誤り 0 件で上限が 2% 未満になる最小の組数が 149 であることの確認。"""
    needed = required_pairs_for_target()
    assert needed == 149
    assert misapplication_upper_bound(0, needed) < 0.02
    assert misapplication_upper_bound(0, needed - 1) >= 0.02


def test_required_pairs_with_one_allowed_error_is_minimal() -> None:
    """誤り 1 件を許容するときの最小の組数が 236 であることの確認。"""
    needed = required_pairs_for_target(max_errors=1)
    assert needed == 236
    assert misapplication_upper_bound(1, needed) < 0.02
    assert misapplication_upper_bound(1, needed - 1) >= 0.02


def test_bundled_contrast_sets_reach_required_pairs() -> None:
    """同梱の対照セットが、誤り 0 件で上限が 2% を下回る組数を備えることの確認。"""
    result = CounterfactualEvaluator().evaluate_directory(CONTRAST_DIR, simulated=True)
    assert result.required_pairs_for_target == 149
    assert result.overall_total_pairs >= result.required_pairs_for_target
    assert set(result.domain_results) == {
        "banking_fee",
        "ec_return",
        "security_triage",
    }
    errors = result.overall_total_pairs - round(
        result.overall_dag_pair_consistency * result.overall_total_pairs
    )
    assert result.dag_misapplication_upper_95 == pytest.approx(
        misapplication_upper_bound(errors, result.overall_total_pairs)
    )
    assert result.is_minimum_line_only is (result.dag_misapplication_upper_95 >= 0.02)
    as_dict = result.to_dict()
    assert as_dict["required_pairs_for_target"] == 149
    assert as_dict["is_minimum_line_only"] is result.is_minimum_line_only


def test_upper_bound_with_errors_matches_beta_quantile() -> None:
    """誤りがある場合の上限が、手計算できる値と一致することの確認。"""
    # 1/60 の片側 95% 上限は約 7.66%、誤りが増えるほど上限も上がる。
    assert misapplication_upper_bound(1, 60) == pytest.approx(0.0766, abs=5e-4)
    assert misapplication_upper_bound(2, 60) > misapplication_upper_bound(1, 60)
    assert misapplication_upper_bound(1, 60, confidence=0.99) > (
        misapplication_upper_bound(1, 60, confidence=0.95)
    )


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.1])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    """信頼水準が開区間 (0, 1) の外にあると拒否することの確認。"""
    with pytest.raises(ValueError):
        misapplication_upper_bound(0, 60, confidence=confidence)
    with pytest.raises(ValueError):
        required_pairs_for_target(confidence=confidence)


@pytest.mark.parametrize("target", [0.0, 1.0, -0.5])
def test_invalid_target_is_rejected(target: float) -> None:
    """目標が開区間 (0, 1) の外にあると拒否することの確認。"""
    with pytest.raises(ValueError):
        required_pairs_for_target(target=target)


def test_negative_max_errors_is_rejected() -> None:
    """許容する誤りが負だと拒否することの確認。"""
    with pytest.raises(ValueError):
        required_pairs_for_target(max_errors=-1)


@pytest.mark.parametrize(
    ("errors", "total", "expected"),
    [
        (0, 148, True),
        (0, 149, False),
        (0, 150, False),
        (1, 235, True),
        (1, 236, False),
        (1, 150, True),
        (0, 60, True),
    ],
)
def test_minimum_line_flag_follows_upper_bound(
    errors: int, total: int, expected: bool
) -> None:
    """最低ラインのみの扱いが、誤りの件数と組数に応じて切り替わることの確認。"""
    assert is_minimum_line_only_for(errors, total) is expected


def test_evaluate_directory_flag_matches_helper(tmp_path: Path) -> None:
    """`evaluate_directory` のフラグが、誤り件数と組数から求めた値と一致することの確認。"""
    import json

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    pairs = source["pairs"]
    source["pairs"] = [
        {**pairs[i % len(pairs)], "id": f"copy_{i:03d}"} for i in range(150)
    ]
    (tmp_path / "large.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    result = CounterfactualEvaluator().evaluate_directory(tmp_path, simulated=True)
    errors = 150 - round(result.overall_dag_pair_consistency * 150)
    assert result.overall_total_pairs == 150
    assert result.dag_misapplication_upper_95 == pytest.approx(
        misapplication_upper_bound(errors, 150)
    )
    assert result.is_minimum_line_only is is_minimum_line_only_for(errors, 150)


@pytest.mark.parametrize(
    ("errors", "expected_met"),
    [(0, True), (1, False)],
    ids=["no_errors", "one_error"],
)
def test_exit_criteria_follows_upper_bound(
    tmp_path: Path, errors: int, expected_met: bool
) -> None:
    """合否が点推定ではなく、片側上限が 2% 未満かで決まることの確認。

    実測の判定を模すため、DAG 実行器を差し替えて、誤りの件数を指定する。
    """
    import json

    class FixedExecutor:
        """先頭から `errors` 組だけ CF 側を誤答する DAG 実行器。"""

        def __init__(self, errors: int) -> None:
            self.errors = errors
            self.expected: dict[str, str] = {}

        def evaluate_monolithic(self, state: str, expected: str, suite) -> bool:
            return True

        def execute_dag(self, dag: dict, state: str):
            class Result:
                steps_count = 1
                decision = self.expected.get(state, "")

            return Result()

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    base_pairs = source["pairs"][:50]
    executor = FixedExecutor(errors)
    for domain in ("a", "b", "c"):
        # State をドメインごとに一意にして、誤りを先頭ドメインの 1 組だけに限る。
        pairs = [
            {
                **pair,
                "base_state": f"{domain}:{pair['base_state']}",
                "cf_state": f"{domain}:{pair['cf_state']}",
            }
            for pair in base_pairs
        ]
        (tmp_path / f"{domain}.json").write_text(
            json.dumps(
                {**source, "domain": domain, "pairs": pairs}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        for i, pair in enumerate(pairs):
            executor.expected[pair["base_state"]] = pair["expected_base"]
            is_wrong = domain == "a" and i < errors
            executor.expected[pair["cf_state"]] = (
                "wrong" if is_wrong else pair["expected_cf"]
            )
    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=executor
    )
    assert result.overall_total_pairs == 150
    assert result.overall_dag_avg_latency_ms <= 40.0
    assert result.exit_criteria_met is expected_met
    assert result.is_minimum_line_only is (not expected_met)


def test_exit_criteria_fails_when_latency_exceeds_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """誤り 0 件でも、平均遅延が 40ms を超えると不合格になることの確認。"""
    import json
    import types

    from eval.counterfactual import bench_counterfactual

    clock = {"now": 0.0}

    def slow_counter() -> float:
        clock["now"] += 0.1
        return clock["now"]

    monkeypatch.setattr(
        bench_counterfactual,
        "time",
        types.SimpleNamespace(perf_counter=slow_counter),
    )

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    pairs = source["pairs"][:50]
    expected: dict[str, str] = {}
    for domain in ("a", "b", "c"):
        renamed = [
            {
                **pair,
                "base_state": f"{domain}:{pair['base_state']}",
                "cf_state": f"{domain}:{pair['cf_state']}",
            }
            for pair in pairs
        ]
        for pair in renamed:
            expected[pair["base_state"]] = pair["expected_base"]
            expected[pair["cf_state"]] = pair["expected_cf"]
        (tmp_path / f"{domain}.json").write_text(
            json.dumps(
                {**source, "domain": domain, "pairs": renamed}, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    class Executor:
        """常に正解を返す DAG 実行器。"""

        def evaluate_monolithic(self, state: str, expected_label: str, suite) -> bool:
            return True

        def execute_dag(self, dag: dict, state: str):
            return types.SimpleNamespace(steps_count=1, decision=expected[state])

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=Executor()
    )
    assert result.dag_misapplication_upper_95 < 0.02
    assert result.overall_dag_avg_latency_ms > 40.0
    assert result.exit_criteria_met is False


def _dag_response(
    choice: str | None,
    *,
    status: str = "completed",
    steps: int = 2,
    duration_ms: float = 7.5,
    final_node: str | None = None,
) -> dict:
    """サーバーの DAG 応答 (`DagResponse`) を模した辞書を返す。"""
    body: dict = {
        "dag_id": "test_dag",
        "status": status,
        "execution_path": [],
        "steps": {},
        "usage": {
            "total_duration_ms": duration_ms,
            "steps_executed": steps,
            "completion_tokens": 0,
        },
    }
    if choice is not None:
        body["final_node"] = final_node or f"decision_{choice}"
        body["final_decision"] = {
            "type": "choice",
            "choice": choice,
            "probabilities": {choice: 1.0},
            "confidence": 1.0,
        }
    return body


class _FakeClient:
    """`execute_dag` の応答を固定で返すクライアント。"""

    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[tuple[dict, str]] = []

    def execute_dag(self, dag_definition: dict, state: str) -> dict:
        self.calls.append((dag_definition, state))
        return self.response


def test_adapter_extracts_label_steps_and_duration() -> None:
    """応答から、判定ラベル、ステップ数、サーバー側の所要時間の取り出しに成功。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    client = _FakeClient(_dag_response("overseas_fee", steps=3, duration_ms=9.25))
    result = SokutoDagExecutor(client).execute_dag({"dag_id": "x"}, "入力")
    assert result.decision == "overseas_fee"
    assert result.steps_count == 3
    assert result.duration_ms == pytest.approx(9.25)
    assert result.escalated is False
    assert client.calls == [({"dag_id": "x"}, "入力")]


def test_adapter_treats_escalation_as_no_decision() -> None:
    """エスカレーションで終了した応答が、判定なしとして扱われることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    client = _FakeClient(_dag_response(None, status="escalated", steps=1))
    result = SokutoDagExecutor(client).execute_dag({}, "入力")
    assert result.decision is None
    assert result.escalated is True


def test_adapter_rejects_non_choice_final_decision() -> None:
    """終端が Choice 以外の応答を、黙って誤答にせず拒否することの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response("free")
    response["final_decision"] = {"type": "noul", "noul": 0.9}
    with pytest.raises(ValueError):
        SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")


class _PredictClient:
    """`predict` が選んだラベルを固定で返すクライアント。"""

    def __init__(self, label: str) -> None:
        self.label = label
        self.calls: list[tuple[Any, str]] = []

    def predict(self, model_cls: Any, state: str):
        self.calls.append((model_cls, state))
        return model_cls(decision=self.label)


def _load_suite(name: str = "banking_fee"):
    from eval.counterfactual.prompt_recipe import ContrastSetSuite

    return ContrastSetSuite.load_json(CONTRAST_DIR / f"{name}.json")


def test_monolithic_builds_single_choice_from_terminal_nodes() -> None:
    """終端ノードのラベルと説明が、1 つの Choice 質問の候補になることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    client = _PredictClient("free")
    SokutoDagExecutor(client).evaluate_monolithic("入力文", "free", suite)
    model_cls, _ = client.calls[0]
    field = model_cls.model_fields["decision"]
    assert field.json_schema_extra["descriptions"] == {
        "free": "送金手数料無料",
        "normal_fee": "通常送金手数料220円",
        "overseas_fee": "海外送金手数料1100円",
        "campaign_overseas_fee": "キャンペーン海外送金手数料550円",
    }


def test_monolithic_state_contains_policy_and_input() -> None:
    """State に規約文と入力文の両方が含まれることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    client = _PredictClient("free")
    SokutoDagExecutor(client).evaluate_monolithic("入力文XYZ", "free", suite)
    _, state = client.calls[0]
    assert suite.policy_description in state
    assert "入力文XYZ" in state


def test_monolithic_compares_selected_label_with_expected() -> None:
    """選ばれたラベルと期待ラベルの一致で真偽を返すことの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    executor = SokutoDagExecutor(_PredictClient("free"))
    assert executor.evaluate_monolithic("入力", "free", suite) is True
    assert executor.evaluate_monolithic("入力", "normal_fee", suite) is False


def test_measured_latency_and_steps_cover_base_and_cf(tmp_path: Path) -> None:
    """実測の遅延とステップ数が、基準側と CF 側の 1 回あたりの平均になることの確認。"""
    import json
    import types

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    source["pairs"] = source["pairs"][:2]
    (tmp_path / "d.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    expected: dict[str, str] = {}
    for pair in source["pairs"]:
        expected[pair["base_state"]] = pair["expected_base"]
        expected[pair["cf_state"]] = pair["expected_cf"]
    cf_states = {pair["cf_state"] for pair in source["pairs"]}

    class Executor:
        """基準側は 10ms と 1 ステップ、CF 側は 20ms と 3 ステップを返す。"""

        def evaluate_monolithic(self, state: str, expected_label: str, suite) -> bool:
            return True

        def execute_dag(self, dag: dict, state: str):
            is_cf = state in cf_states
            return types.SimpleNamespace(
                decision=expected[state],
                steps_count=3 if is_cf else 1,
                duration_ms=20.0 if is_cf else 10.0,
            )

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=Executor()
    )
    domain = result.domain_results["banking_fee"]
    assert domain.dag_avg_latency_ms == pytest.approx(15.0)
    assert domain.dag_avg_steps == pytest.approx(2.0)


def test_monolithic_excludes_parallel_children_from_labels() -> None:
    """並列ノードの中間タスクが、単一パスの候補に含まれないことの確認。"""
    from eval.counterfactual.bench_counterfactual import _terminal_label_descriptions

    def choice(label: str) -> dict:
        return {
            "node_type": "inference",
            "question": {"type": "choice", "criteria": {label: f"{label}の説明"}},
            "conditions": [],
        }

    dag = {
        "nodes": {
            "fan": {"node_type": "parallel", "parallel_nodes": ["task_a"]},
            "task_a": choice("task_label"),
            "decision_x": choice("x"),
        }
    }
    assert _terminal_label_descriptions(dag) == {"x": "xの説明"}


def test_monolithic_rejects_dag_without_terminal_choice() -> None:
    """終端の Choice ノードが無い DAG を、空の候補で進めず拒否することの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    suite.dag_definition = {"nodes": {}}
    with pytest.raises(ValueError):
        SokutoDagExecutor(_PredictClient("free")).evaluate_monolithic(
            "入力", "free", suite
        )


def test_monolithic_reuses_model_class_for_same_labels() -> None:
    """同じ候補の呼び出しで、同一のモデルクラスが再利用されることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    client = _PredictClient("free")
    executor = SokutoDagExecutor(client)
    executor.evaluate_monolithic("入力1", "free", suite)
    executor.evaluate_monolithic("入力2", "free", suite)
    assert client.calls[0][0] is client.calls[1][0]


def test_monolithic_model_compiles_to_single_choice_question() -> None:
    """動的モデルが `compile_schema` で単一の Choice 質問に変換されることの確認。"""
    import json

    from sokuto.schema.compiler import compile_schema

    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    suite = _load_suite()
    client = _PredictClient("free")
    SokutoDagExecutor(client).evaluate_monolithic("入力", "free", suite)
    request = json.loads(compile_schema(client.calls[0][0]).build_request_bytes("x"))
    (question,) = request["questions"].values()
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {
        "free",
        "normal_fee",
        "overseas_fee",
        "campaign_overseas_fee",
    }


def test_adapter_ignores_final_decision_when_escalated() -> None:
    """エスカレーション時に、直前の非 Choice の `final_decision` が残っていても判定なしになることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response(None, status="escalated")
    response["final_decision"] = {"type": "noul", "noul": 0.4}
    result = SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")
    assert result.decision is None
    assert result.escalated is True


def test_adapter_returns_no_decision_when_completed_without_final_decision() -> None:
    """完了したが `final_decision` が無い応答が、判定なしになることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response(None, status="completed")
    result = SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")
    assert result.decision is None
    assert result.escalated is False


def test_adapter_runs_through_evaluator(tmp_path: Path) -> None:
    """アダプタを評価器に渡して、DAG と単一パスの両方を通しで実測できることの確認。"""
    import json

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    source["pairs"] = source["pairs"][:3]
    (tmp_path / "d.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    expected: dict[str, str] = {}
    for pair in source["pairs"]:
        expected[pair["base_state"]] = pair["expected_base"]
        expected[pair["cf_state"]] = pair["expected_cf"]

    class Client:
        """状態から期待ラベルを引いて、サーバー応答の形で返すクライアント。"""

        def execute_dag(self, dag_definition: dict, state: str) -> dict:
            return _dag_response(expected[state], steps=2, duration_ms=10.0)

        def predict(self, model_cls: Any, state: str):
            label = next(label for text, label in expected.items() if text in state)
            return model_cls(decision=label)

    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=SokutoDagExecutor(Client())
    )
    assert result.overall_total_pairs == 3
    assert result.overall_dag_misapplication_rate == 0.0
    assert result.overall_monolithic_misapplication_rate == 0.0
    assert result.overall_dag_avg_latency_ms == pytest.approx(10.0)


def test_adapter_uses_choice_not_final_node_name() -> None:
    """ラベルを `final_node` の名前ではなく `choice` から得ることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response(
        "overseas_fee", final_node="decision_standard_overseas_fee"
    )
    result = SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")
    assert result.decision == "overseas_fee"


def test_terminal_labels_of_bundled_sets_match_expected_labels() -> None:
    """同梱の全ドメインで、終端ノードのラベルが期待ラベルの集合と一致することの確認。"""
    from eval.counterfactual.bench_counterfactual import _terminal_label_descriptions

    for name in ("banking_fee", "ecommerce_return", "security_triage"):
        suite = _load_suite(name)
        expected = {p.expected_base for p in suite.pairs} | {
            p.expected_cf for p in suite.pairs
        }
        assert set(_terminal_label_descriptions(suite.dag_definition)) == expected


def test_terminal_labels_fall_back_to_label_for_null_description() -> None:
    """説明が null の候補が、識別子を説明とすることの確認。"""
    from eval.counterfactual.bench_counterfactual import _terminal_label_descriptions

    dag = {
        "nodes": {
            "d": {
                "node_type": "inference",
                "question": {"type": "choice", "criteria": {"a": None, "b": "説明"}},
                "conditions": [],
            }
        }
    }
    assert _terminal_label_descriptions(dag) == {"a": "a", "b": "説明"}


def test_terminal_labels_normalize_like_server() -> None:
    """空白のみの説明は識別子に、オブジェクトと配列は整列した JSON 文字列になることの確認。"""
    from eval.counterfactual.bench_counterfactual import _terminal_label_descriptions

    dag = {
        "nodes": {
            "d": {
                "node_type": "inference",
                "question": {
                    "type": "choice",
                    "criteria": {
                        "blank": "  ",
                        "obj": {"b": 1, "a": 2},
                        "arr": [1, 2],
                    },
                },
                "conditions": [],
            }
        }
    }
    assert _terminal_label_descriptions(dag) == {
        "blank": "blank",
        "obj": '{"a":2,"b":1}',
        "arr": "[1,2]",
    }


def test_terminal_labels_reject_definition_without_nodes() -> None:
    """`nodes` を持たない DAG 定義が `KeyError` ではなく `ValueError` になることの確認。"""
    from eval.counterfactual.bench_counterfactual import _terminal_label_descriptions

    with pytest.raises(ValueError):
        _terminal_label_descriptions({})


def test_monolithic_models_do_not_mix_between_domains() -> None:
    """候補が異なるドメインを続けて実行しても、モデルが混ざらないことの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    client = _PredictClient("free")
    executor = SokutoDagExecutor(client)
    executor.evaluate_monolithic("入力", "free", _load_suite("banking_fee"))
    client.label = "eligible"
    executor.evaluate_monolithic("入力", "eligible", _load_suite("ecommerce_return"))
    first, second = client.calls[0][0], client.calls[1][0]
    assert first is not second
    assert set(second.model_fields["decision"].json_schema_extra["descriptions"]) == {
        "eligible",
        "ineligible",
    }


def test_adapter_through_evaluator_counts_errors_and_averages(tmp_path: Path) -> None:
    """誤答とエスカレーションが誤適用として数えられ、基準側と CF 側の値が平均されることの確認。"""
    import json

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    source["pairs"] = source["pairs"][:2]
    (tmp_path / "d.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    first, second = source["pairs"]
    expected: dict[str, str] = {}
    for pair in source["pairs"]:
        expected[pair["base_state"]] = pair["expected_base"]
        expected[pair["cf_state"]] = pair["expected_cf"]
    cf_states = {pair["cf_state"] for pair in source["pairs"]}

    class Client:
        """1 組目の CF は誤答し、2 組目の CF はエスカレーションで終了する。"""

        def execute_dag(self, dag_definition: dict, state: str) -> dict:
            is_cf = state in cf_states
            steps, duration = (3, 20.0) if is_cf else (1, 10.0)
            if state == second["cf_state"]:
                return _dag_response(
                    None, status="escalated", steps=steps, duration_ms=duration
                )
            label = "wrong" if state == first["cf_state"] else expected[state]
            return _dag_response(label, steps=steps, duration_ms=duration)

        def predict(self, model_cls: Any, state: str):
            return model_cls(decision="free")

    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=SokutoDagExecutor(Client())
    )
    domain = result.domain_results["banking_fee"]
    assert domain.dag_confusion == {
        "both_correct": 0,
        "exception_miss": 2,
        "inverted_error": 0,
        "both_wrong": 0,
    }
    assert domain.dag_misapplication_rate == 1.0
    assert domain.dag_avg_latency_ms == pytest.approx(15.0)
    assert domain.dag_avg_steps == pytest.approx(2.0)


def test_adapter_counts_monolithic_errors(tmp_path: Path) -> None:
    """単一パス側の誤答が、誤適用率に反映されることの確認。"""
    import json

    source = json.loads((CONTRAST_DIR / "banking_fee.json").read_text(encoding="utf-8"))
    source["pairs"] = source["pairs"][:4]
    (tmp_path / "d.json").write_text(
        json.dumps(source, ensure_ascii=False), encoding="utf-8"
    )
    expected: dict[str, str] = {}
    for pair in source["pairs"]:
        expected[pair["base_state"]] = pair["expected_base"]
        expected[pair["cf_state"]] = pair["expected_cf"]

    class Client:
        """DAG は常に正解、単一パスは常に `normal_fee` を返すクライアント。"""

        def execute_dag(self, dag_definition: dict, state: str) -> dict:
            return _dag_response(expected[state])

        def predict(self, model_cls: Any, state: str):
            return model_cls(decision="normal_fee")

    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    result = CounterfactualEvaluator().evaluate_directory(
        tmp_path, simulated=False, dag_executor=SokutoDagExecutor(Client())
    )
    both_correct = sum(
        p["expected_base"] == "normal_fee" and p["expected_cf"] == "normal_fee"
        for p in source["pairs"]
    )
    domain = result.domain_results["banking_fee"]
    assert domain.monolithic_confusion is not None
    assert domain.monolithic_confusion["both_correct"] == both_correct
    assert domain.monolithic_misapplication_rate == pytest.approx(1 - both_correct / 4)
    assert domain.monolithic_misapplication_rate > 0.0
    assert result.overall_dag_misapplication_rate == 0.0


def test_real_measurement_requires_executor() -> None:
    """`simulated=False` で実行器が無いとき、乱数の値に戻らず拒否することの確認。"""
    with pytest.raises(ValueError):
        CounterfactualEvaluator().evaluate_suite(
            _load_suite(), simulated=False, dag_executor=None
        )


# ノードごとの正解率 (到達可能性での判定) のテスト。


def _two_level_dag() -> dict:
    """2 段の分岐を持つ DAG 定義 (a -> b または deny、b -> free または fee)。"""

    def choice(labels: list[str]) -> dict:
        return {
            "type": "choice",
            "instructions": "判定",
            "criteria": {x: x for x in labels},
        }

    def noul(target_true: str, target_false: str) -> dict:
        return {
            "node_type": "inference",
            "question": {"type": "noul", "instructions": "質問"},
            "conditions": [
                {
                    "field": "answer",
                    "op": "eq",
                    "value": True,
                    "target_node": target_true,
                },
                {
                    "field": "answer",
                    "op": "eq",
                    "value": False,
                    "target_node": target_false,
                },
            ],
        }

    return {
        "dag_id": "t",
        "entry_node": "a",
        "nodes": {
            "a": noul("b", "deny"),
            "b": noul("free", "fee"),
            "free": {"node_type": "inference", "question": choice(["free"])},
            "fee": {"node_type": "inference", "question": choice(["fee"])},
            "deny": {"node_type": "inference", "question": choice(["denied"])},
        },
    }


def test_reachable_labels_collects_terminal_labels_per_node() -> None:
    """各ノードから到達できる終端ラベルの集合を求められることの確認。"""
    from eval.counterfactual.bench_counterfactual import reachable_labels

    labels = reachable_labels(_two_level_dag())
    assert labels["a"] == {"free", "fee", "denied"}
    assert labels["b"] == {"free", "fee"}
    assert labels["free"] == {"free"}


def test_score_node_choices_marks_all_correct_on_expected_path() -> None:
    """期待ラベルへ至る経路では、全ノードが正解になることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    scores = score_node_choices(_two_level_dag(), ["a", "b", "fee"], "fee")
    assert scores == {"a": True, "b": True}


def test_score_node_choices_blames_first_node_leaving_expected_labels() -> None:
    """期待ラベルへ到達できない分岐を選んだノードだけが誤りになり、終端ノードは採点されないことの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    scores = score_node_choices(_two_level_dag(), ["a", "deny"], "fee")
    assert scores == {"a": False}


def test_score_node_choices_blames_second_node_when_first_is_fine() -> None:
    """途中までは正しく、2 つ目の分岐で外れた場合に、そのノードだけが誤りになることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    scores = score_node_choices(_two_level_dag(), ["a", "b", "free"], "fee")
    assert scores == {"a": True, "b": False}


def test_score_node_choices_treats_escalation_as_error_at_last_node() -> None:
    """遷移先を持つノードで止まった場合 (エスカレーションなど) は、最後のノードが誤りになることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    scores = score_node_choices(_two_level_dag(), ["a", "b"], "fee")
    assert scores == {"a": True, "b": False}


def test_score_node_choices_returns_empty_for_empty_path() -> None:
    """経路が空 (経路を返さない実行器) なら、採点対象が無いことの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    assert score_node_choices(_two_level_dag(), [], "fee") == {}


def test_adapter_extracts_execution_path() -> None:
    """応答の経路 (`execution_path`) が、実行結果に引き継がれることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response("fee")
    response["execution_path"] = ["a", "b", "fee"]
    result = SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")
    assert result.execution_path == ("a", "b", "fee")


def test_evaluate_suite_reports_node_accuracy_from_real_paths() -> None:
    """実測では、ノードごとの到達数と正解数が集計されることの確認。"""
    from eval.counterfactual.bench_counterfactual import (
        CounterfactualEvaluator,
        DagExecution,
    )
    from eval.counterfactual.prompt_recipe import ContrastPair, ContrastSetSuite

    dag = _two_level_dag()
    pairs = [
        ContrastPair(
            id=f"p{i}",
            domain="d",
            base_state=f"b{i}",
            expected_base="free",
            cf_state=f"c{i}",
            expected_cf="fee",
            flipped_factor=f"f{i}",
        )
        for i in range(2)
    ]
    suite = ContrastSetSuite(
        domain="d", policy_description="規約", dag_definition=dag, pairs=pairs
    )

    class Executor:
        def evaluate_monolithic(self, state, expected, suite):
            return True

        def execute_dag(self, dag_definition, state):
            if state == "c1":  # 2 組目の CF 側だけ、deny へ外れる。
                return DagExecution("denied", 2, 1.0, False, ("a", "deny"))
            decision = "free" if state.startswith("b") else "fee"
            return DagExecution(decision, 3, 1.0, False, ("a", "b", decision))

    result = CounterfactualEvaluator().evaluate_suite(
        suite, simulated=False, dag_executor=Executor()
    )
    assert result.dag_node_accuracy is not None
    assert result.dag_node_accuracy["a"] == {
        "reached": 4,
        "correct": 3,
        "accuracy": 0.75,
    }
    assert result.dag_node_accuracy["b"] == {
        "reached": 3,
        "correct": 3,
        "accuracy": 1.0,
    }
    assert "deny" not in result.dag_node_accuracy
    assert "fee" not in result.dag_node_accuracy


def test_evaluate_suite_omits_node_accuracy_when_simulated() -> None:
    """シミュレーションでは、ノードごとの正解率を出さないことの確認。"""
    from eval.counterfactual.bench_counterfactual import CounterfactualEvaluator

    suite = _load_suite("banking_fee")
    assert CounterfactualEvaluator().evaluate_suite(suite).dag_node_accuracy is None


def test_reachable_labels_terminates_on_cycle() -> None:
    """循環を含む DAG でも、到達可能なラベルの集合を求めて停止することの確認。"""
    from eval.counterfactual.bench_counterfactual import reachable_labels

    dag = _two_level_dag()
    # b の偽側を a へ戻す循環にする。
    dag["nodes"]["b"]["conditions"][1]["target_node"] = "a"
    labels = reachable_labels(dag)
    assert labels["a"] == {"free", "denied"}
    assert labels["b"] == {"free", "denied"}


def test_reachable_labels_follows_parallel_join_node() -> None:
    """並列ノードは、合流先 (`join_node`) の先へ到達できるものとして扱うことの確認。"""
    from eval.counterfactual.bench_counterfactual import reachable_labels

    dag = _two_level_dag()
    dag["nodes"]["p"] = {
        "node_type": "parallel",
        "parallel_nodes": ["a"],
        "join_node": "fee",
    }
    assert reachable_labels(dag)["p"] == {"fee"}


def test_score_node_choices_accepts_branch_reaching_expected_via_both_sides() -> None:
    """どちらの分岐からも期待ラベルへ到達できるノードは、どちらを選んでも正解になることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    dag = _two_level_dag()
    dag["nodes"]["deny"] = dag["nodes"]["fee"]  # a の偽側も fee へ到達する。
    assert score_node_choices(dag, ["a", "deny"], "fee")["a"] is True
    assert score_node_choices(dag, ["a", "b", "fee"], "fee")["a"] is True


def test_score_node_choices_keeps_last_score_for_revisited_node() -> None:
    """同じノードを複数回通った場合は、最後の採点が残ることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    dag = _two_level_dag()
    dag["nodes"]["b"]["conditions"][1]["target_node"] = "a"
    # a -> b -> a (戻る) -> deny で終わる。a の最後の遷移先 deny は期待ラベル fee へ到達できない。
    scores = score_node_choices(dag, ["a", "b", "a", "deny"], "fee")
    assert scores["a"] is False


def test_score_node_choices_does_not_score_multi_label_terminal() -> None:
    """複数ラベルを持つ終端ノードも、採点の対象外であることの確認。"""
    from eval.counterfactual.bench_counterfactual import score_node_choices

    dag = _two_level_dag()
    dag["nodes"]["fee"]["question"]["criteria"] = {"fee": "手数料", "free": "無料"}
    scores = score_node_choices(dag, ["a", "b", "fee"], "fee")
    assert scores == {"a": True, "b": True}


def test_adapter_extracts_execution_path_on_escalation() -> None:
    """エスカレーション応答でも、経路が実行結果に引き継がれることの確認。"""
    from eval.counterfactual.bench_counterfactual import SokutoDagExecutor

    response = _dag_response(None, status="escalated", steps=2)
    response["execution_path"] = ["a", "b"]
    result = SokutoDagExecutor(_FakeClient(response)).execute_dag({}, "入力")
    assert result.execution_path == ("a", "b")
    assert result.decision is None


def test_evaluate_suite_omits_node_accuracy_when_executor_returns_no_path() -> None:
    """実測でも、経路を返さない実行器ではノードごとの正解率が出ないことの確認。"""
    from eval.counterfactual.bench_counterfactual import (
        CounterfactualEvaluator,
        DagExecution,
    )

    suite = _load_suite("banking_fee")

    class NoPathExecutor:
        def evaluate_monolithic(self, state, expected, suite):
            return True

        def execute_dag(self, dag_definition, state):
            expected = {p.base_state: p.expected_base for p in suite.pairs}
            expected.update({p.cf_state: p.expected_cf for p in suite.pairs})
            return DagExecution(expected[state], 1, 1.0, False)

    result = CounterfactualEvaluator().evaluate_suite(
        suite, simulated=False, dag_executor=NoPathExecutor()
    )
    assert result.dag_node_accuracy is None


@pytest.mark.parametrize("name", ["banking_fee", "ecommerce_return", "security_triage"])
def test_bundled_dags_reach_every_expected_label_from_entry(name: str) -> None:
    """同梱の対照セットで、入口ノードから、すべての期待ラベルへ到達できることの確認。"""
    from eval.counterfactual.bench_counterfactual import reachable_labels

    suite = _load_suite(name)
    labels = reachable_labels(suite.dag_definition)[suite.dag_definition["entry_node"]]
    expected = {p.expected_base for p in suite.pairs} | {
        p.expected_cf for p in suite.pairs
    }
    assert expected <= labels


def test_counterfactual_evaluator_simulated() -> None:
    """反事実評価エンジンが単一パスと DAG の誤適用率差を正確に捉えることを検証する。"""
    evaluator = CounterfactualEvaluator()
    res = evaluator.evaluate_directory(CONTRAST_DIR, simulated=True)

    assert res.overall_total_pairs >= 150
    # 単一パスでの誤適用率は 15% 以上。
    assert res.overall_monolithic_misapplication_rate > 0.15
    # シミュレーションの DAG の誤適用率は 3.0% 未満。
    assert res.overall_dag_misapplication_rate < 0.030
    assert res.overall_dag_pair_consistency > 0.970
    # 合否は点推定ではなく、片側 95% 上限が 2.0% 未満かで決まる。
    assert res.exit_criteria_met is (res.dag_misapplication_upper_95 < 0.020)
