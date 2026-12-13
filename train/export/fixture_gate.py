"""配布するモデルのフィクスチャを作り、Rust のサーバーの値と照合するモジュール。

エクスポートの検証ゲートのうち、Python と Rust の推論結果の一致を扱う。モデルごとに次を実行する。

    - `export.generate_parity_fixtures` で期待値を作り、同じモデルのサーバーの応答と、
      生ロジット、確率、Noul の確率、Score の期待値を比べる。差が上限以下であることを求める。
      上限は、生ロジットが FP32 で 1e-4、動的 INT8 で 1e-3、確率などの値が 1e-5 である。
      動的 INT8 かどうかは、`model.onnx` のグラフが量子化の演算を含むかで決める。
    - 同じサーバーで `eval.robustness.batch_drift` を実行し、バッチの組み方で値がずれないことを確かめる。
      その基準には、バッチの組み方による `route` と OOD 判定の反転も含む。

期待値の生成とサーバーの推論は、同じ機械で実行する。INT8 の計算は CPU の命令セットでカーネルが変わるため、
別の機械で作った期待値との照合は扱わない。期待値との照合では、ルーティング判定と確信度を比べない。

x86 では、同じ機械でも Python と Rust の ONNX Runtime の計算がずれる。
生ロジット (大きさ約 20) の最大差は、Docker のエミュレーションで FP32 が 1.7e-5、動的 INT8 が 3.6e-5 だった。
GitHub Actions の実機では、小さなモデルで FP32 が 5e-6〜4.7e-5、動的 INT8 が 1.0e-5〜5.2e-4 の範囲に変わった。
確率などの値の差は、いずれも 1e-5 以内だった。
生ロジットの上限は、この実測に余裕を持たせた値である。動的 INT8 だけ、上限を広げている。

次のモデルは、生成スクリプトがサーバーの計算を再現しないため対象外とする。

    - `calibration.json` の Noul のバイアス (`temperature_map.noul_bias`) が 0 でないモデル。
    - 分離構成のモデル (`state_encoder.onnx` と `query_evaluator.onnx`) を持つディレクトリ。

使い方 (`train/` で実行する) は次のとおり。出力先は、空か存在しないディレクトリを指定する。
    ```bash
    ORT_DISABLE_TELEMETRY=1 uv run python -m export.fixture_gate <モデル>... \
        --server-bin ../target/release/sokuto --output-dir <出力先>
    ```

契約 v1 のモデルは、サーバーが既定で拒否する。照合する場合は、環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` を指定する。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import onnx
from google.protobuf.message import DecodeError

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from common.verdict import format_verdict
from eval.harness.collect_model_outputs import DEFAULT_TIMEOUT_SEC
from eval.harness.query import QueryFn, http_query_fn
from eval.robustness.batch_drift import BatchDriftReport, format_reports, run_drift_test
from eval.robustness.batch_drift_cases import build_drift_items
from eval.suite.diagnostic_suite import ReferenceTimeSettings, managed_server
from export.generate_parity_fixtures import generate_all_fixtures
from export.graph_audit import QUANTIZATION_OP_TYPES

DEFAULT_LOGIT_MAX_ABS_ERROR: float = 1.0e-4
"""FP32 のモデルで、期待値とサーバーの生ロジットの絶対誤差の上限 (この値以下を合格とする)。

生ロジットは大きさが 20 前後になり、計算の順序の差が値に出やすい。
x86 の実機での最大の実測 (4.7e-5) に、約 2 倍の余裕を持たせた値である。
"""

DEFAULT_INT8_LOGIT_MAX_ABS_ERROR: float = 1.0e-3
"""動的 INT8 のモデルで、期待値とサーバーの生ロジットの絶対誤差の上限 (この値以下を合格とする)。

実機の x86 (AMX と VNNI を持つ CPU) で、動的 INT8 の生ロジットが最大 5.2e-4 ずれたため、FP32 より広くする。
原因は確かめていない。期待値 (Python) とサーバー (`ort`) の ONNX Runtime の版をそろえても、2.5e-5 の差が残った。
確率などの値は、FP32 と同じ `DEFAULT_VALUE_MAX_ABS_ERROR` で照合する。
"""

DEFAULT_VALUE_MAX_ABS_ERROR: float = 1.0e-5
"""期待値とサーバーの確率、Noul の確率、Score の期待値の絶対誤差の上限 (この値以下を合格とする)。"""

DEFAULT_SERVER_PORT: int = 18970
"""照合に使うサーバーのポートの既定値。"""

DRIFT_REFERENCE_TIME: str = "2026-01-01T00:00:00Z"
"""サーバーの基準時刻。相対日時の注記が、実行した日によって変わらないように固定する。"""

REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "model.onnx",
    "tokenizer.json",
    "calibration.json",
)
"""照合するモデルのディレクトリに必須のファイル。

`calibration.json` が無い場合の既定の温度は、期待値の生成とサーバーで違うため、必須にする。
"""

DUAL_MODEL_FILES: tuple[str, ...] = ("state_encoder.onnx", "query_evaluator.onnx")
"""サーバーが分離構成の経路を通るときのファイル。両方がある場合は分離構成とみなす。"""


@dataclass(frozen=True)
class FixtureComparisonReport:
    """期待値とサーバーの応答の比較結果。

    Attributes:
        num_cases (int): 比べたケースの数。
        num_answers (int): 値を比べた回答の数。
        max_logit_diff (float): 生ロジットの最大絶対差。非有限値がある場合は `inf`。
        max_value_diff (float): 確率、Noul の確率、Score の期待値の最大絶対差。非有限値がある場合は `inf`。
        max_logit_error (float): 生ロジットの判定に使った絶対誤差の上限。
        max_value_error (float): 確率、Noul の確率、Score の期待値の判定に使った絶対誤差の上限。
        passed (bool): 基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    num_cases: int
    num_answers: int
    max_logit_diff: float
    max_value_diff: float
    max_logit_error: float
    max_value_error: float
    passed: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelGateReport:
    """1 つのモデルの照合結果。

    Attributes:
        model_dir (Path): モデルのディレクトリ。
        comparison (FixtureComparisonReport | None): 期待値との比較結果。比較まで進まなかった場合は None。
        drift (tuple[BatchDriftReport, ...]): バッチサイズごとのずれの判定。実行していない場合は空。
        errors (tuple[str, ...]): 照合できなかった理由。
    """

    model_dir: Path
    comparison: FixtureComparisonReport | None = None
    drift: tuple[BatchDriftReport, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """比較とずれの判定をどちらも実行して、すべて満たしたか。"""
        return (
            not self.errors
            and self.comparison is not None
            and self.comparison.passed
            and bool(self.drift)
            and all(report.passed for report in self.drift)
        )


def is_dynamic_int8_model(model_path: Path) -> bool:
    """ONNX のグラフが、量子化の演算 (`DynamicQuantizeLinear`、`MatMulInteger` など) を含むかを返す。

    判定に使う演算の一覧は、グラフの監査と同じ `QUANTIZATION_OP_TYPES` である。
    この一覧は `QuantizeLinear` と `DequantizeLinear` も含むため、静的量子化 (QDQ) のモデルも True になる。
    このプロジェクトの量子化は動的 INT8 だけのため、量子化したモデルを動的 INT8 として扱う。
    調べるのは最上位のグラフのノードだけで、`If` や `Loop` のサブグラフは調べない。
    外部データの重みは読み込まない。

    Args:
        model_path (Path): `model.onnx` のパス。

    Returns:
        bool: 量子化の演算を 1 つでも含む場合は True。

    Raises:
        OSError: ファイルを読めない場合。
        DecodeError: ONNX として解析できない場合。
    """
    model = onnx.load(str(model_path), load_external_data=False)
    return any(node.op_type in QUANTIZATION_OP_TYPES for node in model.graph.node)


def check_model_dir(model_dir: Path) -> list[str]:
    """モデルのディレクトリが、照合の対象かを調べる。

    Args:
        model_dir (Path): モデルのディレクトリ。

    Returns:
        list[str]: 対象にできない理由。対象の場合は空。
    """
    failures = [
        f"{name} がありません: {model_dir}。"
        for name in REQUIRED_MODEL_FILES
        if not (model_dir / name).is_file()
    ]
    if all((model_dir / name).is_file() for name in DUAL_MODEL_FILES):
        failures.append(
            f"分離構成のモデルは対象外です ({'、'.join(DUAL_MODEL_FILES)} があります)。"
        )

    calibration_path = model_dir / "calibration.json"
    if not calibration_path.is_file():
        return failures
    # `CalibrationConfig` は `noul_bias` を読み落とすため、JSON の辞書を直接調べる。
    try:
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [*failures, f"calibration.json を読めません: {error}。"]
    temperature_map = (
        calibration.get("temperature_map", {})
        if isinstance(calibration, dict)
        else None
    )
    if not isinstance(temperature_map, dict):
        return [*failures, "calibration.json の形が想定と違います。"]
    noul_bias = temperature_map.get("noul_bias", 0.0)
    if not _is_number(noul_bias) or noul_bias != 0:
        failures.append(
            f"calibration.json の noul_bias が 0 ではないため対象外です: {noul_bias!r}。"
        )
    return failures


def build_case_request(case: Mapping[str, Any]) -> dict[str, Any]:
    """フィクスチャの 1 ケースから、`POST /v1/systemone` のリクエストボディを作る。

    Args:
        case (Mapping[str, Any]): フィクスチャのケース (`state`、`questions`、`gating_config`)。

    Returns:
        dict[str, Any]: 生ロジットを要求し、階層ルーティングを無効にしたリクエストボディ。
    """
    body: dict[str, Any] = {
        "state": case["state"],
        "questions": case["questions"],
        "include_logits": True,
        "auto_hierarchical": False,
    }
    if case["gating_config"] is not None:
        body["gating"] = case["gating_config"]
    return body


def _is_number(value: Any) -> bool:
    """真偽値を除く数値かを返す。"""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _pair(actual: Any, expected: float, name: str) -> tuple[float, float]:
    """応答の値と期待値を組にする。応答の値が数値でなければ `TypeError` にする。"""
    if not _is_number(actual):
        raise TypeError(f"{name}が数値ではありません: {actual!r}。")
    return float(actual), float(expected)


def _pair_answer(
    question: Mapping[str, Any], expected: Mapping[str, Any], answer: Any
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """1 問の応答と期待値を、生ロジットの組と、確率や型の値の組にする。

    応答の欠けは `TypeError`、形の違いは `ValueError` か `TypeError` にする。
    """
    if not isinstance(answer, dict):
        raise TypeError("回答がありません。")
    question_type = question["type"]
    if answer.get("type") != question_type:
        raise ValueError(f"回答の型が違います: {answer.get('type')!r}。")

    logits = answer.get("logits")
    if not isinstance(logits, list) or len(logits) != len(expected["logits"]):
        raise ValueError(f"生ロジットが無いか、件数が違います: {logits!r}。")
    logit_pairs = [
        _pair(actual, value, "生ロジット")
        for actual, value in zip(logits, expected["logits"], strict=True)
    ]

    if question_type == "noul":
        return logit_pairs, [_pair(answer.get("noul"), expected["noul"], "noul ")]

    if question_type == "score":
        # フィクスチャは、段階の説明文が重複や空でなければ説明文を、それ以外は添字をキーにする。
        labels = question["criteria"]
        indices = [str(index) for index in range(len(labels))]
        unique = len(set(labels)) == len(labels) and all(labels)
        expected_keys = labels if unique else indices
        actual_keys = indices
    else:
        expected_keys = actual_keys = list(expected["probabilities"])

    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(actual_keys):
        raise ValueError(f"確率のキーが違います: {probabilities!r}。")
    value_pairs = [
        _pair(probabilities[actual], expected["probabilities"][key], "確率")
        for actual, key in zip(actual_keys, expected_keys, strict=True)
    ]
    if question_type == "score":
        value_pairs.append(_pair(answer.get("score"), expected["score"], "score "))
    return logit_pairs, value_pairs


def _max_abs_diff(pairs: Sequence[tuple[float, float]]) -> float:
    """組の絶対差の最大値を返す。非有限値がある場合は `inf` とする。"""
    if not all(math.isfinite(value) for pair in pairs for value in pair):
        return math.inf
    return max((abs(actual - expected) for actual, expected in pairs), default=0.0)


def _is_valid_limit(limit: float) -> bool:
    """誤差の上限が 0 以上の有限値かを返す。"""
    return math.isfinite(limit) and limit >= 0.0


def compare_fixture_responses(
    fixtures: Mapping[str, Any],
    responses: Mapping[str, tuple[int, Any]],
    max_logit_error: float = DEFAULT_LOGIT_MAX_ABS_ERROR,
    max_value_error: float = DEFAULT_VALUE_MAX_ABS_ERROR,
) -> FixtureComparisonReport:
    """フィクスチャの期待値と、サーバーの応答を比べる。

    比べるのは、生ロジット、Choice と Score の確率、Noul の確率、Score の期待値である。
    Score の確率は、段階の添字で対応させる。

    Args:
        fixtures (Mapping[str, Any]): `generate_all_fixtures` の戻り値の形のフィクスチャ。
        responses (Mapping[str, tuple[int, Any]]): ケースの ID と、HTTP ステータスと応答ボディ。
        max_logit_error (float): 生ロジットの絶対誤差の上限。この値以下を合格とする。
        max_value_error (float): 確率、Noul の確率、Score の期待値の絶対誤差の上限。この値以下を合格とする。

    Returns:
        FixtureComparisonReport: 比較結果と合否。比べた回答が無い場合、応答の欠けや形の違いがある場合、
            非有限値がある場合は不合格とする。

    Raises:
        ValueError: `max_logit_error` か `max_value_error` が負か非有限値の場合。
    """
    for limit in (max_logit_error, max_value_error):
        if not _is_valid_limit(limit):
            raise ValueError(
                f"上限は 0 以上の有限値を指定する必要があります: {limit}。"
            )
    limits = {"ロジット": max_logit_error, "値": max_value_error}

    failures: list[str] = []
    num_answers = 0
    max_diffs = {"ロジット": 0.0, "値": 0.0}
    for case in fixtures["cases"]:
        case_id = case["id"]
        if case_id not in responses:
            failures.append(f"{case_id}: 応答がありません。")
            continue
        status, body = responses[case_id]
        answers = (
            body.get("answers") if status == 200 and isinstance(body, dict) else None
        )
        if not isinstance(answers, dict):
            failures.append(
                f"{case_id}: 回答を取得できません (HTTP {status}): {body!r}。"
            )
            continue
        for question_id, expected in case["expected"]["answers"].items():
            location = f"{case_id}/{question_id}"
            try:
                logit_pairs, value_pairs = _pair_answer(
                    case["questions"][question_id], expected, answers.get(question_id)
                )
            except (TypeError, ValueError) as error:
                failures.append(f"{location}: {error}")
                continue
            num_answers += 1
            for name, pairs in (("ロジット", logit_pairs), ("値", value_pairs)):
                diff = _max_abs_diff(pairs)
                max_diffs[name] = max(max_diffs[name], diff)
                if diff > limits[name]:
                    failures.append(
                        f"{location}: {name}の差が {diff:.3e} で、"
                        f"上限 {limits[name]:.1e} を超えます。"
                    )

    if num_answers == 0:
        failures.append("比べる回答がありません。")
    return FixtureComparisonReport(
        num_cases=len(fixtures["cases"]),
        num_answers=num_answers,
        max_logit_diff=max_diffs["ロジット"],
        max_value_diff=max_diffs["値"],
        max_logit_error=max_logit_error,
        max_value_error=max_value_error,
        passed=not failures,
        failures=tuple(failures),
    )


def verify_server(
    model_dir: Path,
    fixtures: Mapping[str, Any],
    query: QueryFn,
    max_logit_error: float = DEFAULT_LOGIT_MAX_ABS_ERROR,
    max_value_error: float = DEFAULT_VALUE_MAX_ABS_ERROR,
) -> tuple[ModelGateReport, dict[str, tuple[int, Any]]]:
    """起動済みのサーバーに期待値の照合とずれの測定を実行する。

    Args:
        model_dir (Path): サーバーが読んでいるモデルのディレクトリ。結果に記すだけで、読み込まない。
        fixtures (Mapping[str, Any]): このモデルから作ったフィクスチャ。
        query (QueryFn): `POST /v1/systemone` を呼ぶ関数。
        max_logit_error (float): 期待値との生ロジットの絶対誤差の上限。
        max_value_error (float): 期待値との確率、Noul の確率、Score の期待値の絶対誤差の上限。

    Returns:
        tuple[ModelGateReport, dict[str, tuple[int, Any]]]: 照合結果と、ケースごとの応答。
    """
    responses = {
        case["id"]: query(build_case_request(case)) for case in fixtures["cases"]
    }
    comparison = compare_fixture_responses(
        fixtures, responses, max_logit_error, max_value_error
    )
    _, _, drift = run_drift_test(query, build_drift_items())
    return ModelGateReport(model_dir, comparison, tuple(drift)), responses


def format_report(reports: Sequence[ModelGateReport]) -> str:
    """モデルごとの照合結果を、表示と保存に使う文章に整形する。

    Args:
        reports (Sequence[ModelGateReport]): モデルごとの照合結果。

    Returns:
        str: 末尾に総合判定を置いた文章。結果が無い場合の総合判定は不合格とする。
    """
    lines: list[str] = []
    for report in reports:
        lines.append(f"## {report.model_dir}")
        lines.extend(f"- {error}" for error in report.errors)
        comparison = report.comparison
        if comparison is not None:
            lines.append(
                f"フィクスチャの照合: {format_verdict(comparison.passed)} "
                f"(ケース {comparison.num_cases}、回答 {comparison.num_answers}、"
                f"ロジットの最大差 {comparison.max_logit_diff:.3e} "
                f"(上限 {comparison.max_logit_error:.1e})、"
                f"値の最大差 {comparison.max_value_diff:.3e} "
                f"(上限 {comparison.max_value_error:.1e}))"
            )
            lines.extend(f"  - {failure}" for failure in comparison.failures)
        if report.drift:
            lines.append("バッチ間のずれ:")
            lines.append(format_reports(report.drift))
        lines.append(f"判定: {format_verdict(report.passed)}")
        lines.append("")
    passed = bool(reports) and all(report.passed for report in reports)
    lines.append(f"総合判定: {format_verdict(passed)}")
    return "\n".join(lines)


def _verify_model(
    model_dir: Path,
    server_bin: Path,
    record_dir: Path,
    port: int,
    max_logit_error: float,
    max_int8_logit_error: float,
    max_value_error: float,
) -> ModelGateReport:
    """1 つのモデルの期待値を作り、サーバーを起動して照合する。記録は `record_dir` に保存する。

    生ロジットの上限は、動的 INT8 のモデルでは `max_int8_logit_error`、それ以外では `max_logit_error` を使う。
    """
    errors = check_model_dir(model_dir)
    if errors:
        return ModelGateReport(model_dir, errors=tuple(errors))
    record_dir.mkdir()
    settings = ReferenceTimeSettings(
        reference_time=DRIFT_REFERENCE_TIME, attach_reference_time=False
    )
    try:
        logit_limit = (
            max_int8_logit_error
            if is_dynamic_int8_model(model_dir / "model.onnx")
            else max_logit_error
        )
        fixtures = generate_all_fixtures(model_dir)
        _write_json(record_dir / "fixtures.json", fixtures)
        with managed_server(
            server_bin, model_dir, port, record_dir / "server.log", settings=settings
        ) as base_url:
            query = http_query_fn(base_url, DEFAULT_TIMEOUT_SEC)
            report, responses = verify_server(
                model_dir, fixtures, query, logit_limit, max_value_error
            )
    except (OSError, RuntimeError, ValueError, DecodeError, httpx.HTTPError) as error:
        return ModelGateReport(
            model_dir,
            errors=(f"照合が {type(error).__name__} で失敗しました: {error}",),
        )
    _write_json(record_dir / "responses.json", responses)
    return report


def _write_json(path: Path, value: Any) -> None:
    """値を、日本語をそのまま残した JSON で保存する。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="モデルのフィクスチャを作り、Rust のサーバーの値と照合する。"
    )
    parser.add_argument(
        "model_dirs",
        type=Path,
        nargs="+",
        metavar="model_dir",
        help="照合するモデルのバンドルのディレクトリ。",
    )
    parser.add_argument(
        "--server-bin", type=Path, required=True, help="`sokuto` の実行ファイル。"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="記録と結果の出力先。空でないディレクトリは指定できない。",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument(
        "--max-logit-error",
        type=float,
        default=DEFAULT_LOGIT_MAX_ABS_ERROR,
        help="FP32 のモデルで、期待値との生ロジットの絶対誤差の上限。",
    )
    parser.add_argument(
        "--max-int8-logit-error",
        type=float,
        default=DEFAULT_INT8_LOGIT_MAX_ABS_ERROR,
        help="動的 INT8 のモデルで、期待値との生ロジットの絶対誤差の上限。",
    )
    parser.add_argument(
        "--max-value-error",
        type=float,
        default=DEFAULT_VALUE_MAX_ABS_ERROR,
        help="期待値との確率、Noul の確率、Score の期待値の絶対誤差の上限。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """モデルごとに期待値の生成、サーバーとの照合、ずれの測定を実行する。不合格があれば終了コード 1 で終わる。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = _parse_args(argv)
    for limit in (
        args.max_logit_error,
        args.max_int8_logit_error,
        args.max_value_error,
    ):
        if not _is_valid_limit(limit):
            exit_usage_error(
                f"上限は 0 以上の有限値を指定する必要があります: {limit}。"
            )
    output_dir: Path = args.output_dir
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        exit_usage_error(f"出力先が空ではありません: {output_dir}。")
    # `./sokuto` の指定は文字列にすると `sokuto` になり、`PATH` から探されるため、絶対パスにする。
    server_bin: Path = args.server_bin.resolve()
    if not server_bin.is_file():
        exit_usage_error(f"サーバーの実行ファイルがありません: {server_bin}。")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = [path.resolve() for path in args.model_dirs]
    # 途中で止まっても合格と読めないよう、残りのモデルは未照合の結果として書き出す。
    reports = [
        ModelGateReport(model_dir, errors=("照合していません。",))
        for model_dir in model_dirs
    ]
    report_path = output_dir / "report.txt"
    report_path.write_text(format_report(reports) + "\n", encoding="utf-8")
    for index, model_dir in enumerate(model_dirs):
        record_dir = output_dir / f"{index + 1:02d}-{model_dir.name}"
        reports[index] = _verify_model(
            model_dir,
            server_bin,
            record_dir,
            args.port,
            args.max_logit_error,
            args.max_int8_logit_error,
            args.max_value_error,
        )
        report_path.write_text(format_report(reports) + "\n", encoding="utf-8")

    print(format_report(reports))
    if not all(report.passed for report in reports):
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
