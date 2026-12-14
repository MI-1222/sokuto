"""Exit Criteria 自動検証スイートの単体・統合テストモジュール。

レイテンシ平坦化、数値整合性パリティ、長文 NIAH 判定精度、
および L3 キャッシュ保護メモリフットプリントの判定ロジックを検証する。
"""

import json
import tempfile
from pathlib import Path
from typing import cast

import pytest
import torch

import eval.system.verify_long_context_criteria as verify_module
from contract import TOKEN_OPTION_MARKER
from data.schema import QuestionType, UnifiedSample
from eval.system.verify_long_context_criteria import (
    CriterionResult,
    build_evaluation_dual_models,
    generate_long_context_report,
    run_all_long_context_criteria,
    run_niah_model_inference,
    verify_latency_reduction,
    verify_memory_and_cache,
    verify_niah_accuracy,
    verify_numerical_parity,
)


def test_verify_latency_reduction() -> None:
    """長文 `State` 複数質問時の遅延削減率が 50% 以上を達成することを検証する。"""
    result, details = verify_latency_reduction(
        state_seq_len=8192,
        num_questions=5,
        simulated=True,
        threshold=0.50,
    )
    assert result.passed is True
    assert details["reduction_rate"] >= 0.50
    # 追加 1 質問あたりの増分遅延が 10ms 未満に収まっていること。
    assert details["incremental_per_question_ms"] <= 10.0


def test_verify_numerical_parity() -> None:
    """`State` 特徴量再利用時の出力ロジットが `Atol <= 1e-4` のパリティを満たすことを検証する。"""
    result, details = verify_numerical_parity(
        hidden_size=768,
        state_seq_len=128,
        atol_threshold=1e-4,
        simulated=True,
    )
    assert result.passed is True
    assert details["max_absolute_error"] <= 1e-4
    assert details["top1_parity_matched"] is True
    assert details["nan_or_inf_detected"] is False


def test_verify_niah_accuracy() -> None:
    """8,192 トークン相当長文背景での NIAH 精度が全深度および OOD で 90% 以上を満たすことを検証する。"""
    result, details = verify_niah_accuracy(
        target_char_length=8500,
        accuracy_threshold=0.90,
        simulated=True,
    )
    assert result.passed is True
    assert details["overall_accuracy"] >= 0.90
    assert details["ood_accuracy"] >= 0.90
    assert details["lost_in_the_middle_gap"] <= 0.15
    assert details["passed_exit_criteria"] is True


def test_verify_latency_reduction_real() -> None:
    """実 PyTorch モデル推論による遅延削減率検証 (`simulated=False`) をテストする。"""
    # 短い系列長 (256) では 40% から 50% 程度の削減率、長系列 (1024 以上) では 50% 超を達成する。
    result, details = verify_latency_reduction(
        state_seq_len=1024,
        num_questions=5,
        iterations=3,
        warmup=1,
        simulated=False,
        threshold=0.50,
    )
    assert result.passed is True
    assert details["reduction_rate"] >= 0.50
    assert details["is_simulated"] is False


def test_verify_numerical_parity_real() -> None:
    """実 PyTorch モデル推論による数値整合性パリティ検証 (`simulated=False`) をテストする。"""
    result, details = verify_numerical_parity(
        hidden_size=64,
        state_seq_len=64,
        atol_threshold=1e-4,
        simulated=False,
    )
    assert result.passed is True
    assert details["max_absolute_error"] <= 1e-4
    assert details["top1_parity_matched"] is True
    assert details["nan_or_inf_detected"] is False
    assert details["is_simulated"] is False


def test_verify_niah_accuracy_real() -> None:
    """未学習の重みでは、NIAH が判定対象外になり、合格にも不合格にも数えないことの確認。"""
    result, details = verify_niah_accuracy(
        target_char_length=1500,
        depth_steps=[0.0, 0.5, 1.0],
        accuracy_threshold=0.90,
        simulated=False,
    )
    assert result.not_applicable is True
    assert "判定対象外" in result.measured_display
    assert details["is_simulated"] is False

    with tempfile.TemporaryDirectory() as tmp_dir:
        _, json_path = generate_long_context_report([result], Path(tmp_dir))
        summary = json.loads(json_path.read_text(encoding="utf-8"))["summary"]
    assert summary["total_criteria"] == 0
    assert summary["passed_criteria"] == 0
    assert summary["failed_criteria"] == 0
    assert summary["not_applicable_criteria"] == 1
    assert details["has_real_checkpoint"] is False
    assert details["total_samples"] > 0


def test_verify_niah_accuracy_checkpoint_asserts_on_failure() -> None:
    """本番チェックポイント指定時に精度未達であれば正当に AssertionError が発生することを検証する。"""
    import pytest

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_ckpt = Path(tmp_dir)
        dummy_model_file = tmp_ckpt / "model.pt"
        torch.save({"state_dict": {}}, dummy_model_file)

        # 未学習重みのチェックポイントでは 90% 未達となり正当に AssertionError が送出されること。
        with pytest.raises(AssertionError, match="長文 NIAH.*基準未達"):
            verify_niah_accuracy(
                target_char_length=1500,
                depth_steps=[0.0, 0.5, 1.0],
                accuracy_threshold=0.90,
                simulated=False,
                checkpoint_dir=tmp_ckpt,
            )


def test_niah_inference_passes_each_sample_question_type() -> None:
    """NIAH の推論が、サンプルごとの質問の型を質問評価エンジンに渡すことを検証する。"""
    state_encoder, query_evaluator, _, tokenizer = build_evaluation_dual_models()
    op_token_id = cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER))
    question_types = [QuestionType.NOUL, QuestionType.CHOICE]
    samples = [
        UnifiedSample(
            dataset_name="type_check",
            sample_id=question_type.value,
            question_type=question_type,
            state="社内規程の本文。",
            instructions="規定に該当するか判定すること。",
            criteria={"true": "該当する", "false": "該当しない"},
            target="true",
        )
        for question_type in question_types
    ]
    received: list[object] = []

    def record_question_type(
        module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> None:
        received.append(kwargs["question_type"])

    handle = query_evaluator.register_forward_pre_hook(
        record_question_type, with_kwargs=True
    )
    try:
        run_niah_model_inference(
            samples=samples,
            state_encoder=state_encoder,
            query_evaluator=query_evaluator,
            tokenizer=tokenizer,
            op_token_id=op_token_id,
        )
    finally:
        handle.remove()

    assert received == question_types


def test_verify_memory_and_cache() -> None:
    """8,192 トークンの `State` 特徴量 INT8 保持サイズが論理 6.5MB 以下を満たすことを検証する。"""
    result, details = verify_memory_and_cache(
        hidden_size=768,
        state_seq_len=8192,
        max_mb_threshold=6.5,
    )
    assert result.passed is True
    # 8,192 * 768 * 1B + 8,192 * 4B = 6,324,224 bytes ~= 6.32 MB <= 6.5 MB
    assert details["int8_total_mb"] <= 6.5
    assert "physical_alignment_note" in details


def test_run_all_long_context_criteria_integration() -> None:
    """全基準の一括実行およびレポート生成が完全通過することを検証する。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        all_passed, report = run_all_long_context_criteria(
            output_dir=tmp_path,
            fast=True,
            simulated=True,
            skip_rust=True,
        )
        assert all_passed is True
        assert report.passed is True
        assert len(report.criteria) >= 4

        # レポートファイルの永続化確認。
        json_file = tmp_path / "long_context_exit_criteria_report.json"
        md_file = tmp_path / "long_context_exit_criteria_report.md"
        assert json_file.exists()
        assert md_file.exists()


def _criterion(passed: bool, not_applicable: bool = False) -> CriterionResult:
    """レポートの集計のテスト用に、基準の結果を作る。"""
    return CriterionResult(
        name="テスト基準",
        target_metric="テスト指標",
        threshold_display="しきい値",
        measured_display="実測値",
        passed=passed,
        not_applicable=not_applicable,
    )


def test_verify_niah_accuracy_simulated_is_evaluated() -> None:
    """シミュレーションの NIAH は、従来どおり判定対象であることの確認。"""
    result, _ = verify_niah_accuracy(
        target_char_length=8500,
        accuracy_threshold=0.90,
        simulated=True,
    )
    assert result.not_applicable is False
    assert result.passed is True


def test_report_excludes_not_applicable_from_counts() -> None:
    """判定対象外の基準が、基準達成率の分母にも分子にも入らないことの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _, json_path = generate_long_context_report(
            [
                _criterion(True),
                _criterion(True),
                _criterion(True, not_applicable=True),
            ],
            Path(tmp_dir),
        )
        report = json.loads(json_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["total_criteria"] == 2
    assert summary["passed_criteria"] == 2
    assert summary["failed_criteria"] == 0
    assert summary["not_applicable_criteria"] == 1
    assert summary["pass_rate"] == 1.0


def test_report_with_not_applicable_does_not_claim_full_achievement() -> None:
    """判定対象外を含むとき、完全達成と書かず、判定した件数と未判定の件数を書くことの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        md_path, json_path = generate_long_context_report(
            [
                _criterion(True),
                _criterion(True),
                _criterion(True, not_applicable=True),
            ],
            Path(tmp_dir),
        )
        markdown = md_path.read_text(encoding="utf-8")
        status = json.loads(json_path.read_text(encoding="utf-8"))["overall_status"]
    assert status == "PARTIAL"
    assert "APPROVED" not in markdown
    assert "完全達成" not in markdown
    conclusion = markdown.split("## 結論と所見")[1]
    assert "判定した基準 2 件" in conclusion
    assert "判定対象外 1 件" in conclusion
    assert "判定対象外" in markdown.split("## 結論と所見")[0]


def test_report_keeps_full_conclusion_when_all_evaluated() -> None:
    """全基準を判定して合格したときは、従来どおり合格と完全達成の結論になることの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        md_path, json_path = generate_long_context_report(
            [_criterion(True), _criterion(True)], Path(tmp_dir)
        )
        markdown = md_path.read_text(encoding="utf-8")
        status = json.loads(json_path.read_text(encoding="utf-8"))["overall_status"]
    assert status == "APPROVED"
    assert "完全達成" in markdown


def test_report_rejected_takes_priority_over_not_applicable() -> None:
    """不合格の基準があるとき、判定対象外が混ざっても不合格になることの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        md_path, json_path = generate_long_context_report(
            [_criterion(True), _criterion(False), _criterion(True, True)],
            Path(tmp_dir),
        )
        markdown = md_path.read_text(encoding="utf-8")
        report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "REJECTED"
    assert report["summary"]["failed_criteria"] == 1
    assert "完全達成" not in markdown


def test_report_all_not_applicable_is_not_evaluated() -> None:
    """全基準が判定対象外のとき、例外なく生成され、未判定と書くことの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        md_path, json_path = generate_long_context_report(
            [_criterion(True, not_applicable=True)], Path(tmp_dir)
        )
        markdown = md_path.read_text(encoding="utf-8")
        report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "NOT_EVALUATED"
    assert report["summary"]["total_criteria"] == 0
    assert report["summary"]["pass_rate"] == 0.0
    assert "未判定" in markdown
    assert "完全達成" not in markdown


def test_report_not_applicable_failed_flag_is_not_counted_as_failure() -> None:
    """判定対象外の基準は、`passed` が偽でも不合格に数えず、不合格の判定にもならないことの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _, json_path = generate_long_context_report(
            [_criterion(True), _criterion(False, not_applicable=True)],
            Path(tmp_dir),
        )
        report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "PARTIAL"
    assert report["summary"]["failed_criteria"] == 0
    assert report["summary"]["not_applicable_criteria"] == 1


def test_report_empty_criteria_is_not_evaluated() -> None:
    """基準が 1 件も無くても、例外なく生成され、未判定になることの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _, json_path = generate_long_context_report([], Path(tmp_dir))
        report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "NOT_EVALUATED"
    assert report["summary"]["pass_rate"] == 0.0


def _stub_verifier(criterion: CriterionResult):
    """`verify_*` の代わりに、固定の基準の結果を返す関数を作る。"""

    def _verify(*_args: object, **_kwargs: object) -> tuple[CriterionResult, dict]:
        return criterion, {}

    return _verify


def test_run_all_long_context_criteria_all_not_applicable_is_not_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """全基準が判定対象外のとき、総合の合否が合格にならず、レポートの判定と一致することの確認。"""
    not_applicable = _criterion(True, not_applicable=True)
    for name in (
        "verify_latency_reduction",
        "verify_numerical_parity",
        "verify_niah_accuracy",
        "verify_memory_and_cache",
    ):
        monkeypatch.setattr(verify_module, name, _stub_verifier(not_applicable))
    with tempfile.TemporaryDirectory() as tmp_dir:
        all_passed, report = run_all_long_context_criteria(
            output_dir=tmp_dir, fast=True, simulated=True, skip_rust=True
        )
        status = json.loads(
            (Path(tmp_dir) / "long_context_exit_criteria_report.json").read_text(
                encoding="utf-8"
            )
        )["overall_status"]
    assert status == "NOT_EVALUATED"
    assert all_passed is False
    assert report.passed is False


def test_run_all_long_context_criteria_not_applicable_failed_flag_does_not_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """判定対象外の基準の `passed` が偽でも、残りが合格なら総合が不合格にならないことの確認。"""
    passed = _criterion(True)
    monkeypatch.setattr(
        verify_module, "verify_latency_reduction", _stub_verifier(passed)
    )
    monkeypatch.setattr(
        verify_module, "verify_numerical_parity", _stub_verifier(passed)
    )
    monkeypatch.setattr(
        verify_module, "verify_memory_and_cache", _stub_verifier(passed)
    )
    monkeypatch.setattr(
        verify_module,
        "verify_niah_accuracy",
        _stub_verifier(_criterion(False, not_applicable=True)),
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        all_passed, report = run_all_long_context_criteria(
            output_dir=tmp_dir, fast=True, simulated=True, skip_rust=True
        )
    assert all_passed is True
    assert report.passed is True


def test_run_all_long_context_criteria_untrained_weights_is_partial() -> None:
    """未学習の重みの一括実行が、NIAH を判定対象外にして `PARTIAL` のレポートを出すことの確認。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        all_passed, report = run_all_long_context_criteria(
            output_dir=tmp_dir, fast=True, simulated=False, skip_rust=True
        )
        json_report = json.loads(
            (Path(tmp_dir) / "long_context_exit_criteria_report.json").read_text(
                encoding="utf-8"
            )
        )
    assert json_report["overall_status"] == "PARTIAL"
    assert json_report["summary"]["not_applicable_criteria"] == 1
    assert [c.not_applicable for c in report.criteria].count(True) == 1
    assert all_passed is True


def test_main_exits_with_usage_error_when_checkpoint_dir_is_missing(
    tmp_path: Path,
) -> None:
    """指定したチェックポイントのディレクトリが無い場合は、評価を始めずに終了コード 2 で止まる。"""
    with pytest.raises(
        SystemExit, match="チェックポイントのディレクトリが見つかりません"
    ) as raised:
        verify_module.main(["--checkpoint-dir", str(tmp_path / "missing")])

    assert raised.value.code == 2
