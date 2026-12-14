"""Exit Criteria 評価スクリプトの、判定対象外の扱いに関するテスト。"""

import json
from pathlib import Path

import pytest

from eval.counterfactual.bench_counterfactual import SokutoDagExecutor
from eval.system.verify_system_criteria import (
    CriterionResult,
    SubsystemEvaluationReport,
    build_dag_executor,
    criterion_status_label,
    evaluate_dag_control,
    generate_reports,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


def _criterion(passed: bool, not_applicable: bool = False) -> CriterionResult:
    return CriterionResult(
        name="基準",
        target_metric="指標",
        threshold_display="< 1",
        measured_display="0",
        passed=passed,
        details={},
        not_applicable=not_applicable,
    )


def test_status_label_distinguishes_three_states() -> None:
    """合格、不合格、判定対象外が、別のラベルになることの確認。"""
    assert criterion_status_label(_criterion(True)) == "✅ PASS"
    assert criterion_status_label(_criterion(False)) == "❌ FAIL"
    assert criterion_status_label(_criterion(True, True)) == "➖ 判定対象外"


def test_rule_misapplication_is_not_applicable_when_simulated() -> None:
    """シミュレーションのとき、誤適用率の基準が判定対象外になり、失敗にならないことの確認。"""
    report = evaluate_dag_control(
        banking77_path=WORKSPACE_ROOT / "train/data/benchmarks/banking77_ja_test.jsonl",
        contrast_dir=WORKSPACE_ROOT / "train/eval/counterfactual/contrast_sets",
        simulated=True,
        skip_rust=True,
    )
    rule = next(c for c in report.criteria if "動的ルール誤適用率" in c.name)
    assert rule.not_applicable is True
    assert rule.passed is True
    assert "判定対象外" in rule.measured_display
    assert report.passed is True


def test_reports_exclude_not_applicable_from_counts(tmp_path: Path) -> None:
    """判定対象外の基準が、基準達成率の分母にも分子にも入らないことの確認。"""
    reports = [
        SubsystemEvaluationReport(
            subsystem="テスト",
            passed=True,
            criteria=[
                _criterion(True),
                _criterion(False),
                _criterion(True, not_applicable=True),
            ],
        )
    ]
    md_path, json_path = generate_reports(reports, tmp_path)
    summary = json.loads(json_path.read_text(encoding="utf-8"))["summary"]
    assert summary["total_criteria"] == 2
    assert summary["passed_criteria"] == 1
    assert summary["failed_criteria"] == 1
    assert summary["not_applicable_criteria"] == 1
    assert "➖ 判定対象外" in md_path.read_text(encoding="utf-8")


def test_reports_handle_all_not_applicable(tmp_path: Path) -> None:
    """全基準が判定対象外でも、レポートが例外なく生成され、未判定と明記されることの確認。"""
    reports = [
        SubsystemEvaluationReport(
            subsystem="テスト",
            passed=True,
            criteria=[_criterion(True, not_applicable=True)],
        )
    ]
    md_path, json_path = generate_reports(reports, tmp_path)
    summary = json.loads(json_path.read_text(encoding="utf-8"))["summary"]
    assert summary["total_criteria"] == 0
    assert summary["pass_rate"] == 0.0
    overall_status = json.loads(json_path.read_text(encoding="utf-8"))["overall_status"]
    assert overall_status == "NOT_EVALUATED"
    markdown = md_path.read_text(encoding="utf-8")
    assert "NOT_EVALUATED" in markdown
    assert "APPROVED" not in markdown
    assert "判定対象外 1 件を除く" in markdown
    assert "未判定" in markdown


def test_build_dag_executor_is_none_when_simulated() -> None:
    """シミュレーションのとき、サーバーを指定しても DAG 実行器を作らないことの確認。"""
    assert build_dag_executor(simulated=True, server_url=None) is None
    assert (
        build_dag_executor(simulated=True, server_url="http://localhost:8080") is None
    )


def test_build_dag_executor_requires_server_url_for_real_measurement() -> None:
    """実測でサーバーの URL が無いとき、拒否することの確認。"""
    with pytest.raises(ValueError):
        build_dag_executor(simulated=False, server_url=None)


def test_build_dag_executor_wraps_client_for_real_measurement() -> None:
    """実測のとき、指定した URL のクライアントを包んだ実行器を返すことの確認。"""
    executor = build_dag_executor(simulated=False, server_url="http://localhost:9999/")
    assert isinstance(executor, SokutoDagExecutor)
    assert executor.client.base_url == "http://localhost:9999"
    executor.client.close()


def test_rule_misapplication_stays_not_applicable_when_simulated_with_executor() -> (
    None
):
    """シミュレーションでは、実行器を渡しても誤適用率が判定対象外のままであることの確認。"""

    class Unused:
        def execute_dag(self, dag: dict, state: str):
            raise AssertionError("シミュレーションでは呼ばれない。")

        def evaluate_monolithic(self, state: str, expected: str, suite) -> bool:
            raise AssertionError("シミュレーションでは呼ばれない。")

    report = evaluate_dag_control(
        banking77_path=WORKSPACE_ROOT / "train/data/benchmarks/banking77_ja_test.jsonl",
        contrast_dir=WORKSPACE_ROOT / "train/eval/counterfactual/contrast_sets",
        simulated=True,
        skip_rust=True,
        dag_executor=Unused(),
    )
    rule = next(c for c in report.criteria if "動的ルール誤適用率" in c.name)
    assert rule.not_applicable is True


def test_rule_misapplication_is_judged_with_real_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """実行器を渡した実測で、誤適用率が判定され、DAG 実行器が使われることの確認。"""
    import types

    from eval.counterfactual.prompt_recipe import ContrastSetSuite
    from eval.system.bench_multiclass import MulticlassEvaluator

    monkeypatch.setattr(
        MulticlassEvaluator,
        "evaluate_all",
        lambda self, dataset_path, simulated: {
            "hierarchical_soft_beam": types.SimpleNamespace(
                top1_accuracy=0.9, p50_latency_ms=10.0, ece=0.01
            )
        },
    )
    contrast_dir = WORKSPACE_ROOT / "train/eval/counterfactual/contrast_sets"
    expected: dict[str, str] = {}
    for path in contrast_dir.glob("*.json"):
        for pair in ContrastSetSuite.load_json(path).pairs:
            expected[pair.base_state] = pair.expected_base
            expected[pair.cf_state] = pair.expected_cf

    class Executor:
        """常に正解を返す DAG 実行器。呼ばれた回数を数える。"""

        def __init__(self) -> None:
            self.calls = 0

        def execute_dag(self, dag: dict, state: str):
            self.calls += 1
            return types.SimpleNamespace(
                decision=expected[state], steps_count=1, duration_ms=5.0
            )

        def evaluate_monolithic(self, state: str, expected_label: str, suite) -> bool:
            return True

    executor = Executor()
    report = evaluate_dag_control(
        banking77_path=WORKSPACE_ROOT / "train/data/benchmarks/banking77_ja_test.jsonl",
        contrast_dir=contrast_dir,
        simulated=False,
        skip_rust=True,
        dag_executor=executor,
    )
    rule = next(c for c in report.criteria if "動的ルール誤適用率" in c.name)
    assert rule.not_applicable is False
    assert rule.passed is True
    assert executor.calls == 300


@pytest.mark.parametrize(
    "server_url", ["", "   ", "localhost:8080", "http://", "https://", "ftp://host"]
)
def test_build_dag_executor_rejects_invalid_server_url(server_url: str) -> None:
    """空、空白のみ、スキームなしの URL を、実測の前に拒否することの確認。"""
    with pytest.raises(ValueError):
        build_dag_executor(simulated=False, server_url=server_url)


def test_evaluate_dag_control_rejects_real_measurement_without_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """実測で実行器が無いとき、他の評価を始める前に拒否することの確認。"""
    from eval.system.bench_multiclass import MulticlassEvaluator

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("拒否の前に多クラス分類の評価が始まった。")

    monkeypatch.setattr(MulticlassEvaluator, "evaluate_all", fail_if_called)
    with pytest.raises(ValueError):
        evaluate_dag_control(
            banking77_path=WORKSPACE_ROOT
            / "train/data/benchmarks/banking77_ja_test.jsonl",
            contrast_dir=WORKSPACE_ROOT / "train/eval/counterfactual/contrast_sets",
            simulated=False,
            skip_rust=True,
        )


def test_main_exits_when_real_measurement_has_no_server_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--no-simulated` で `--server-url` が無いとき、CLI が終了することの確認。"""
    from eval.system import verify_system_criteria

    monkeypatch.setattr(
        "sys.argv",
        [
            "verify_system_criteria.py",
            "--subsystem",
            "dag",
            "--no-simulated",
            "--skip-rust",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        verify_system_criteria.main()
    assert exc_info.value.code == 2
    assert "--server-url" in str(exc_info.value)


def test_rule_misapplication_fails_with_one_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """実測で誤りが 1 件あると、誤適用率の基準が不合格になることの確認。"""
    import types

    from eval.counterfactual.prompt_recipe import ContrastSetSuite
    from eval.system.bench_multiclass import MulticlassEvaluator

    monkeypatch.setattr(
        MulticlassEvaluator,
        "evaluate_all",
        lambda self, dataset_path, simulated: {
            "hierarchical_soft_beam": types.SimpleNamespace(
                top1_accuracy=0.9, p50_latency_ms=10.0, ece=0.01
            )
        },
    )
    contrast_dir = WORKSPACE_ROOT / "train/eval/counterfactual/contrast_sets"
    expected: dict[str, str] = {}
    wrong_state = ""
    for path in sorted(contrast_dir.glob("*.json")):
        for pair in ContrastSetSuite.load_json(path).pairs:
            expected[pair.base_state] = pair.expected_base
            expected[pair.cf_state] = pair.expected_cf
            wrong_state = pair.cf_state

    class Executor:
        """1 組の CF 側だけ誤答する DAG 実行器。"""

        def execute_dag(self, dag: dict, state: str):
            decision = "wrong" if state == wrong_state else expected[state]
            return types.SimpleNamespace(
                decision=decision, steps_count=1, duration_ms=5.0
            )

        def evaluate_monolithic(self, state: str, expected_label: str, suite) -> bool:
            return True

    report = evaluate_dag_control(
        banking77_path=WORKSPACE_ROOT / "train/data/benchmarks/banking77_ja_test.jsonl",
        contrast_dir=contrast_dir,
        simulated=False,
        skip_rust=True,
        dag_executor=Executor(),
    )
    rule = next(c for c in report.criteria if "動的ルール誤適用率" in c.name)
    assert rule.not_applicable is False
    assert rule.passed is False
    assert report.passed is False


@pytest.mark.parametrize("fails", [False, True], ids=["success", "error"])
def test_main_passes_executor_and_closes_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fails: bool
) -> None:
    """`main` が実行器を評価へ渡し、成功時も例外時もクライアントを閉じることの確認。"""
    from eval.system import verify_system_criteria

    class FakeClient:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeExecutor:
        def __init__(self) -> None:
            self.client = FakeClient()

    executor = FakeExecutor()
    received: dict[str, object] = {}

    def fake_build(simulated: bool, server_url: str | None) -> FakeExecutor:
        received["server_url"] = server_url
        return executor

    def fake_evaluate(**kwargs: object) -> SubsystemEvaluationReport:
        received["dag_executor"] = kwargs["dag_executor"]
        if fails:
            raise RuntimeError("評価に失敗。")
        return SubsystemEvaluationReport(
            subsystem="dag", passed=True, criteria=[_criterion(True)]
        )

    monkeypatch.setattr(verify_system_criteria, "build_dag_executor", fake_build)
    monkeypatch.setattr(verify_system_criteria, "evaluate_dag_control", fake_evaluate)
    monkeypatch.setattr(
        "sys.argv",
        [
            "verify_system_criteria.py",
            "--subsystem",
            "dag",
            "--no-simulated",
            "--skip-rust",
            "--server-url",
            "http://localhost:8080",
            "--output-dir",
            str(tmp_path),
        ],
    )
    if fails:
        with pytest.raises(RuntimeError):
            verify_system_criteria.main()
    else:
        assert verify_system_criteria.main() == 0
    assert received["server_url"] == "http://localhost:8080"
    assert received["dag_executor"] is executor
    assert executor.client.closed is True


def test_evaluate_schema_overhead_restores_all_fields() -> None:
    """スキーマの評価で、SDK が Score の下限値を足して戻した値が、期待する値と一致する。

    遅延は実行する機械に依存するため、型整合性率だけを確かめる。
    """
    from eval.system import verify_system_criteria

    report = verify_system_criteria.evaluate_schema_overhead()
    integrity = next(c for c in report.criteria if c.target_metric == "整合性率")

    assert integrity.details["integrity_rate"] == 100.0


def test_default_contrast_dir_points_to_bundled_sets() -> None:
    """`--contrast-dir` の既定値と `CONTRAST_SETS_DIR` は、どちらも同梱の対照セットを指す。"""
    from eval.counterfactual.prompt_recipe import CONTRAST_SETS_DIR
    from eval.system import verify_system_criteria

    contrast_dir = WORKSPACE_ROOT / verify_system_criteria.parse_args([]).contrast_dir
    assert contrast_dir.resolve() == CONTRAST_SETS_DIR
    assert sorted(path.name for path in CONTRAST_SETS_DIR.glob("*.json")) == [
        "banking_fee.json",
        "ecommerce_return.json",
        "security_triage.json",
    ]


@pytest.mark.parametrize(("passed", "expected"), [(True, 0), (False, 1)])
def test_main_returns_verdict_as_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passed: bool, expected: int
) -> None:
    """判定したサブシステムがすべて合格なら 0、不合格があれば 1 を返す。"""
    from eval.system import verify_system_criteria

    class FakeClient:
        def close(self) -> None:
            return None

    class FakeExecutor:
        client = FakeClient()

    monkeypatch.setattr(
        verify_system_criteria, "build_dag_executor", lambda *_args: FakeExecutor()
    )
    monkeypatch.setattr(
        verify_system_criteria,
        "evaluate_dag_control",
        lambda **_kwargs: SubsystemEvaluationReport(
            subsystem="dag", passed=passed, criteria=[_criterion(passed)]
        ),
    )

    code = verify_system_criteria.main(
        ["--subsystem", "dag", "--skip-rust", "--output-dir", str(tmp_path)]
    )

    assert code == expected


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("--banking77-path", "Banking77-ja の JSONL が見つかりません"),
        ("--contrast-dir", "対照セットのディレクトリが見つかりません"),
    ],
)
def test_main_exits_with_usage_error_when_dag_input_is_missing(
    option: str, message: str
) -> None:
    """DAG の評価が読む入力が無い場合は、評価を始めずに終了コード 2 で止まる。"""
    from eval.system.verify_system_criteria import main

    with pytest.raises(SystemExit, match=message) as raised:
        main(["--subsystem", "dag", option, "no/such/path", "--simulated"])

    assert raised.value.code == 2


def test_main_ignores_dag_inputs_when_only_other_subsystem_is_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DAG を測らない場合は、DAG の入力が無くても、入力の誤りにしない。"""
    from eval.system import verify_system_criteria

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("測定を始めてはいけません。")

    monkeypatch.setattr(verify_system_criteria, "evaluate_guardrails", refuse)

    with pytest.raises(AssertionError, match="測定を始めてはいけません"):
        verify_system_criteria.main(
            [
                "--subsystem",
                "guardrail",
                "--banking77-path",
                "no/such/path",
                "--contrast-dir",
                "no/such/dir",
                "--output-dir",
                str(tmp_path),
            ]
        )
