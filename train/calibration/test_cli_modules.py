"""較正のコマンドのモジュールの、ログの設定と引数の受け取りのテスト。"""

from pathlib import Path

import pytest

from testing.cli import (
    assert_import_leaves_root_logger_unconfigured,
    assert_main_configures_logging_and_reads_argv,
    assert_main_reads_argv,
)

LOGGING_CLI_MODULES: tuple[str, ...] = ("calibration.run_eval",)
"""ログの設定も確かめるコマンドのモジュール。"""

CLI_MODULES: tuple[str, ...] = (
    *LOGGING_CLI_MODULES,
    "calibration.verify_model_criteria",
)
"""引数の受け取りを確かめるコマンドのモジュール。"""

LOG_FORMAT = "[%(asctime)s] %(levelname)s - %(name)s: %(message)s"
"""較正の評価のコマンドが使うログの形式。"""


@pytest.mark.parametrize("module", LOGGING_CLI_MODULES)
def test_cli_module_import_leaves_root_logger_unconfigured(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """読み込んだだけでは、ルートのロガーの設定を変えない。"""
    assert_import_leaves_root_logger_unconfigured(module, monkeypatch)


@pytest.mark.parametrize("module", LOGGING_CLI_MODULES)
def test_cli_main_configures_logging_and_reads_argv(
    module: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`main` は、引数を解析する前に、ログの出力を設定する。"""
    assert_main_configures_logging_and_reads_argv(
        module, LOG_FORMAT, None, monkeypatch, capsys
    )


@pytest.mark.parametrize("module", CLI_MODULES)
def test_cli_main_reads_argv(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main` は、渡した引数の列を解析し、省略すると `sys.argv[1:]` を解析する。"""
    assert_main_reads_argv(module, monkeypatch)


def test_run_eval_returns_usage_error_for_missing_metrics(tmp_path: Path) -> None:
    """メトリクスのファイルが無い場合は、終了コード 2 を返す。"""
    from calibration import run_eval

    assert run_eval.main(["--metrics", str(tmp_path / "missing.json")]) == 2
    assert run_eval.main([]) == 2


@pytest.mark.parametrize(("post_ece", "expected"), [(0.05, 0), (0.11, 1)])
def test_run_eval_returns_verdict_as_exit_code(
    tmp_path: Path, post_ece: float, expected: int
) -> None:
    """保存済みの指標が合格なら 0、事後 ECE が目標を超えて不合格なら 1 を返す。"""
    import json

    from calibration import run_eval

    summary = {
        "total_samples": 500,
        "pre_calibration": {"ece": 0.14, "brier_score": 0.30, "accuracy": 0.88},
        "post_calibration": {
            "ece": post_ece,
            "brier_score": 0.24,
            "accuracy": 0.88,
            "accuracy_at_08": {"count": 50, "accuracy": 0.80},
        },
        "buckets": {},
    }
    metrics_path = tmp_path / "calibration_metrics.json"
    metrics_path.write_text(json.dumps(summary), encoding="utf-8")

    code = run_eval.main(
        ["--metrics", str(metrics_path), "--output-dir", str(tmp_path / "report")]
    )

    assert code == expected


def test_verify_model_criteria_exits_with_usage_error_without_weights(
    tmp_path: Path,
) -> None:
    """チェックポイントに `model.pt` が無い場合は、モデルを作らずに終了コード 2 で止まる。"""
    from calibration.verify_model_criteria import main
    from training.sft.config import SFTConfig

    SFTConfig(output_dir="unused").save_json(tmp_path / "config.json")

    with pytest.raises(
        SystemExit, match="チェックポイントの重みが見つかりません"
    ) as raised:
        main(["--checkpoint-dir", str(tmp_path)])

    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("passed", "expected"),
    [(True, "Rust ガードレールテスト通過"), (False, "Rust ガードレールテスト失敗")],
)
def test_rust_result_text_follows_cargo_test_result(
    passed: bool, expected: str
) -> None:
    """判定の表の値の欄は、`cargo test` の結果に合わせて「通過」と「失敗」を切り替える。"""
    from calibration.verify_model_criteria import rust_result_text

    assert rust_result_text(passed) == expected


def test_verify_model_criteria_requires_checkpoint_dir() -> None:
    """評価対象のチェックポイントを省いた場合は、引数の誤りとして、終了コード 2 で止まる。"""
    from calibration.verify_model_criteria import parse_args

    with pytest.raises(SystemExit) as raised:
        parse_args([])

    assert raised.value.code == 2
