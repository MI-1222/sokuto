"""Exit Criteria 評価スクリプトの、判定対象外の扱いに関するテスト。"""

import json
from pathlib import Path

from eval.eval_exit_criteria import (
    CriterionResult,
    SubsystemEvaluationReport,
    criterion_status_label,
    evaluate_dag_control,
    generate_reports,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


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
        contrast_dir=WORKSPACE_ROOT / "train/eval/contrast_sets",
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
