"""ONNX の検証の結果の型を定義するモジュール。

検証 (`export.validator`) が作り、成果物のバンドル (`export.bundle`) が要約を書き出す。
検証はゲート (`export.behavior_gate`) を経てバンドルの生成を読み込むため、
結果の型をここに分け、バンドルの生成が検証のモジュールを読み込まずに済むようにしている。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TestCaseResult:
    """単一テストケースの検証結果。

    Attributes:
        name (str): テストケース識別名。
        batch_size (int): 入力バッチサイズ。
        seq_len (int): 入力トークン系列長。
        num_options (int): 評価候補数。
        max_abs_error (float): PyTorch 出力と ORT 出力の最大絶対誤差。
        max_rel_error (float): PyTorch 出力と ORT 出力の最大相対誤差。
        mse (float): PyTorch 出力と ORT 出力の平均二乗誤差。
        has_nan_or_inf (bool): 出力テンソルに非有限値が存在するか。
        duration_ms (float): 推論実行所要時間 (ミリ秒)。
        passed (bool): 合格フラグ。
        error_message (str | None): 不合格時の詳細エラー理由。
    """

    name: str
    batch_size: int
    seq_len: int
    num_options: int
    max_abs_error: float
    max_rel_error: float
    mse: float
    has_nan_or_inf: bool
    duration_ms: float
    passed: bool
    error_message: str | None = None


@dataclass(frozen=True)
class GateCheckResult:
    """検証ゲート 1 つの結果。

    Attributes:
        name (str): ゲートの識別名。`graph_audit`、`torch_onnx_parity`、`permutation`、`padding` のいずれか。
        passed (bool): 合格フラグ。
        max_abs_error (float | None): 比較で検出した最大絶対誤差。数値を比べないゲートは None。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    name: str
    passed: bool
    max_abs_error: float | None = None
    failures: tuple[str, ...] = ()


@dataclass
class ValidationResult:
    """ONNX の検証全体の集約結果。

    Attributes:
        passed (bool): 全てのテストケースと、実行した全てのゲートに合格したか。
        max_abs_error (float): 形状の検証の全テストケースを通じて検出された最大絶対誤差。
        test_case_results (list[TestCaseResult]): 形状の検証の個別結果リスト。
        onnx_path (str): 検証対象となった ONNX ファイルパス。
        gates (list[GateCheckResult]): 検証ゲートの結果。ゲートを実行しない場合は空。
    """

    passed: bool
    max_abs_error: float
    test_case_results: list[TestCaseResult] = field(default_factory=list)
    onnx_path: str = ""
    gates: list[GateCheckResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """サマリー辞書を生成する。

        Returns:
            dict[str, Any]: 集約メトリクス情報。
        """
        return {
            "passed": self.passed,
            "max_abs_error": self.max_abs_error,
            "num_test_cases": len(self.test_case_results),
            "passed_test_cases": sum(1 for r in self.test_case_results if r.passed),
            "test_cases": [
                {
                    "name": r.name,
                    "shape": [r.batch_size, r.seq_len, r.num_options],
                    "max_abs_error": r.max_abs_error,
                    "max_rel_error": r.max_rel_error,
                    "mse": r.mse,
                    "has_nan_or_inf": r.has_nan_or_inf,
                    "duration_ms": round(r.duration_ms, 2),
                    "passed": r.passed,
                }
                for r in self.test_case_results
            ],
            "gates": [
                {
                    "name": gate.name,
                    "passed": gate.passed,
                    "max_abs_error": gate.max_abs_error,
                    "failures": list(gate.failures),
                }
                for gate in self.gates
            ],
        }
