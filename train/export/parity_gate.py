"""型が混ざったバッチで、PyTorch、FP32 ONNX、量子化後のモデルの一致を判定するモジュール。

エクスポートの検証ゲートのうち、数値の一致を扱う。判定は 2 段に分かれる。

    - PyTorch と FP32 ONNX: 型と長さと候補数が混ざったバッチを両方に通し、
      有効な候補のロジットの最大絶対誤差が上限 (既定 1e-4) 未満であることを求める。
    - FP32 と量子化後のモデル: 同じ評価一式 (`eval.suite.diagnostic_suite`) を、両方のモデルのサーバーで実行する。
      その記録を突き合わせ、型ごとに確率の差、判定の一致、正解率、ECE、Score の期待値の差を基準と比べる。
      サーバーは系列長を 4 の倍数にそろえて推論するため、記録はサーバーの実行条件の値になる。

判定の一致は、量子化の誤差で反転しうる僅差の入力を除いて求める。
FP32 側の確率の上位 2 候補の差 (Noul は `|2p - 1|`) が `decision_margin` 以上の入力だけを数える。
型は Choice、Noul、Score の段階数ごと (`score_m5` など) に分ける。

両側の評価一式は、同じ入力と同じ基準時刻で実行する。基準時刻を固定しないと、同じモデルでも
State に付く日時がずれ、確率が変わる。使い方 (`train/` で実行する) は次のとおり。
    ```bash
    uv run python -m eval.suite.diagnostic_suite run --model-dir <FP32 のモデル> \
        --reference-time 2026-01-01T00:00:00Z ... --output-dir <FP32 の一式の出力先>
    uv run python -m eval.suite.diagnostic_suite run --model-dir <量子化後のモデル> \
        --reference-time 2026-01-01T00:00:00Z ... --output-dir <量子化後の一式の出力先>
    uv run python -m export.parity_gate <FP32 の一式の出力先> <量子化後の一式の出力先> [--steps ...]
    ```
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_failure, exit_usage_error
from common.verdict import format_verdict
from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from eval.harness.metrics import (
    NOUL_TRUE_THRESHOLD,
    compute_choice_metrics,
    compute_noul_metrics,
    compute_score_metrics,
    load_records,
)
from eval.suite.diagnostic_suite import (
    DRIFT_STEPS_EXCLUDED,
    MANIFEST_FILE,
    SuiteInputs,
    build_steps,
)
from export.sequence_padding import PADDING_TOKEN_ID, padded_sequence_length
from models.decision_head import NUM_QUESTION_TYPES, JevDecisionModel

DEFAULT_TORCH_ONNX_MAX_ABS_ERROR: float = 1.0e-4
"""PyTorch と FP32 ONNX のロジットの最大絶対誤差の上限 (この値未満を合格とする)。"""

RECORD_TYPES: tuple[str, ...] = ("choice", "score", "noul")
"""突き合わせる記録の型。"""

LABEL_EXCLUDED_STEPS: tuple[str, ...] = ("noul_partial",)
"""正解率と ECE に使わない評価。確率の差と判定の一致には使う。

部分入力のプローブは、State と質問の片方だけを与えるため、正解が決まらない
(正解率は 50% に近いのが望ましい)。評価一式の派生指標も、同じ理由で Noul の較正から除く。
"""

ACCURACY_DIFF_TOLERANCE: float = 1.0e-9
"""正解率の差を上限と比べるときの許容幅。

正解率は件数の比のため、差が上限とちょうど同じになりうる。200 件中 3 件の差は
`1.0 - 197 / 200 = 0.015000000000000013` となり、許容幅が無いと上限の 0.015 を超えたとみなす。
"""


@dataclass(frozen=True)
class MixedBatchRow:
    """型が混ざったバッチの 1 行の形。

    Attributes:
        question_type_id (int): 型の番号 (`QUESTION_TYPE_IDS` の値)。
        seq_len (int): 有効なトークン数。残りの位置はパディング (attention mask 0) になる。
        num_options (int): 有効な候補数。バッチの最大候補数に満たない分は `op_indices` が -1 になる。
    """

    question_type_id: int
    seq_len: int
    num_options: int


DEFAULT_MIXED_BATCHES: tuple[tuple[MixedBatchRow, ...], ...] = (
    (MixedBatchRow(0, 63, 2),),
    (MixedBatchRow(1, 62, 5),),
    (MixedBatchRow(2, 61, 2),),
    (
        MixedBatchRow(0, 37, 5),
        MixedBatchRow(1, 61, 6),
        MixedBatchRow(2, 21, 2),
    ),
    (
        MixedBatchRow(2, 130, 2),
        MixedBatchRow(0, 255, 16),
        MixedBatchRow(1, 90, 10),
        MixedBatchRow(0, 18, 3),
        MixedBatchRow(1, 253, 3),
    ),
    (
        MixedBatchRow(1, 509, 7),
        MixedBatchRow(0, 512, 32),
        MixedBatchRow(2, 300, 2),
    ),
)
"""PyTorch と FP32 ONNX を比べる既定のバッチ。1 行のバッチを型ごとに含み、残りは型と長さと候補数が混ざる。

1 行のバッチと、最後を除く混合バッチは、最長の行を 4 の倍数でない長さにし、
系列長を 4 の倍数にそろえるパディングが最長の行にも付くようにする。最後のバッチは上限の 512 を含む。
"""


@dataclass(frozen=True)
class TorchOnnxParityReport:
    """PyTorch と FP32 ONNX のロジットの比較結果。

    Attributes:
        num_batches (int): 比べたバッチの数。
        num_rows (int): 比べた行の数。
        num_valid_logits (int): 比べた有効な候補 (`op_indices` が -1 でない位置) のロジットの数。
        max_abs_error (float): 有効な候補のロジットの最大絶対誤差。非有限値がある場合は `inf`。
        max_abs_error_by_type (dict[int, float]): 型の番号ごとの最大絶対誤差。
        passed (bool): 基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    num_batches: int
    num_rows: int
    num_valid_logits: int
    max_abs_error: float
    max_abs_error_by_type: dict[int, float] = field(default_factory=dict)
    passed: bool = False
    failures: tuple[str, ...] = ()


def build_mixed_type_batch(
    rows: Sequence[MixedBatchRow], vocab_size: int, seed: int = 42
) -> dict[str, np.ndarray]:
    """型と長さと候補数が混ざったバッチの入力を、ランタイムが渡す形で作る。

    系列長は最長の行を `padded_sequence_length` で切り上げた値とする。
    各行は先頭から `seq_len` 個が有効なトークンで、残りはパディング (ID `PADDING_TOKEN_ID`、attention mask 0) である。
    候補の位置は有効なトークンの範囲に等間隔に置き、最大候補数に満たない分は -1 とする。

    Args:
        rows (Sequence[MixedBatchRow]): 行の形。
        vocab_size (int): 語彙数。トークン ID は `PADDING_TOKEN_ID` を除く範囲から選ぶ。
        seed (int): トークン ID の乱数のシード。

    Returns:
        dict[str, np.ndarray]: 契約の入力名 (`input_ids`、`attention_mask`、`op_indices`、`question_type`) と
            int64 の配列。形は順に `[batch_size, seq_len]`、`[batch_size, seq_len]`、
            `[batch_size, num_options]`、`[batch_size]` である。

    Raises:
        ValueError: `rows` が空の場合、型の番号が範囲外の場合、`num_options` が 1 未満の場合、
            `seq_len` が `num_options` 以下の場合、`vocab_size` が `PADDING_TOKEN_ID` 以下の場合。
    """
    if not rows:
        raise ValueError("混合バッチの行がありません。")
    if vocab_size <= PADDING_TOKEN_ID:
        raise ValueError(
            f"語彙数はパディングの ID ({PADDING_TOKEN_ID}) より大きい必要があります: {vocab_size}。"
        )
    for index, row in enumerate(rows):
        if not 0 <= row.question_type_id < NUM_QUESTION_TYPES:
            raise ValueError(
                f"{index} 行目の型の番号が範囲外です: {row.question_type_id}。"
            )
        if row.num_options < 1:
            raise ValueError(f"{index} 行目の候補数が 1 未満です: {row.num_options}。")
        if row.seq_len <= row.num_options:
            raise ValueError(
                f"{index} 行目の系列長 ({row.seq_len}) が候補数 ({row.num_options}) 以下です。"
            )

    longest = max(row.seq_len for row in rows)
    seq_len = padded_sequence_length(longest)
    num_options = max(row.num_options for row in rows)
    generator = np.random.default_rng(seed)

    input_ids = np.full((len(rows), seq_len), PADDING_TOKEN_ID, dtype=np.int64)
    attention_mask = np.zeros((len(rows), seq_len), dtype=np.int64)
    op_indices = np.full((len(rows), num_options), -1, dtype=np.int64)
    for index, row in enumerate(rows):
        # パディングの ID を除いた範囲から選ぶため、ID 以上の値を 1 つずらす。
        tokens = generator.integers(0, vocab_size - 1, size=row.seq_len, dtype=np.int64)
        tokens[tokens >= PADDING_TOKEN_ID] += 1
        input_ids[index, : row.seq_len] = tokens
        attention_mask[index, : row.seq_len] = 1
        step = row.seq_len // (row.num_options + 1)
        op_indices[index, : row.num_options] = step * np.arange(
            1, row.num_options + 1, dtype=np.int64
        )

    return {
        TENSOR_INPUT_IDS: input_ids,
        TENSOR_ATTENTION_MASK: attention_mask,
        TENSOR_OP_INDICES: op_indices,
        TENSOR_QUESTION_TYPE: np.array(
            [row.question_type_id for row in rows], dtype=np.int64
        ),
    }


def judge_torch_onnx_logits(
    batches: Sequence[dict[str, np.ndarray]],
    torch_logits: Sequence[np.ndarray],
    onnx_logits: Sequence[np.ndarray],
    max_abs_error: float = DEFAULT_TORCH_ONNX_MAX_ABS_ERROR,
) -> TorchOnnxParityReport:
    """バッチごとの PyTorch と FP32 ONNX のロジットを、有効な候補の位置で比べて判定する。

    `op_indices` が -1 の位置は、ランタイムが読まないため比べない。

    Args:
        batches (Sequence[dict[str, np.ndarray]]): `build_mixed_type_batch` の入力。
        torch_logits (Sequence[np.ndarray]): バッチごとの PyTorch のロジット `[batch_size, num_options]`。
        onnx_logits (Sequence[np.ndarray]): バッチごとの FP32 ONNX のロジット `[batch_size, num_options]`。
        max_abs_error (float): 最大絶対誤差の上限。この値未満を合格とする。

    Returns:
        TorchOnnxParityReport: 比較結果と合否。有効なロジットが無い場合と、非有限値がある場合は不合格とする。

    Raises:
        ValueError: 3 つの列の長さが違う場合、バッチが空の場合、ロジットの形が `op_indices` と違う場合、
            `question_type` の数が行数と違う場合。
    """
    if not (len(batches) == len(torch_logits) == len(onnx_logits)):
        raise ValueError(
            "バッチとロジットの数が一致しません: "
            f"{len(batches)}、{len(torch_logits)}、{len(onnx_logits)}。"
        )
    if not batches:
        raise ValueError("比べるバッチがありません。")

    max_error = 0.0
    error_by_type: dict[int, float] = {}
    num_rows = 0
    num_valid = 0
    for index, (batch, expected, actual) in enumerate(
        zip(batches, torch_logits, onnx_logits, strict=True)
    ):
        op_indices = np.asarray(batch[TENSOR_OP_INDICES])
        expected_array = np.asarray(expected, dtype=np.float64)
        actual_array = np.asarray(actual, dtype=np.float64)
        if (
            expected_array.shape != op_indices.shape
            or actual_array.shape != op_indices.shape
        ):
            raise ValueError(
                f"{index} 番目のバッチのロジットの形が op_indices {op_indices.shape} と違います: "
                f"{expected_array.shape}、{actual_array.shape}。"
            )
        type_ids = np.asarray(batch[TENSOR_QUESTION_TYPE]).tolist()
        if len(type_ids) != op_indices.shape[0]:
            raise ValueError(
                f"{index} 番目のバッチの question_type の数 {len(type_ids)} が、"
                f"行数 {op_indices.shape[0]} と違います。"
            )
        valid = op_indices != -1
        num_rows += op_indices.shape[0]
        num_valid += int(valid.sum())
        for row_index, type_id in enumerate(type_ids):
            row_valid = valid[row_index]
            pair = (
                expected_array[row_index, row_valid],
                actual_array[row_index, row_valid],
            )
            if not (np.isfinite(pair[0]).all() and np.isfinite(pair[1]).all()):
                row_error = math.inf
            else:
                row_error = float(np.abs(pair[0] - pair[1]).max(initial=0.0))
            max_error = max(max_error, row_error)
            error_by_type[type_id] = max(error_by_type.get(type_id, 0.0), row_error)

    failures: list[str] = []
    if num_valid == 0:
        failures.append("有効な候補が無く、ロジットを比べていません。")
    if math.isinf(max_error):
        failures.append("有効な候補のロジットに非有限値があります。")
    elif max_error >= max_abs_error:
        failures.append(
            f"ロジットの最大絶対誤差が {max_error:.3e} で、上限 {max_abs_error:.1e} 以上です。"
        )
    return TorchOnnxParityReport(
        num_batches=len(batches),
        num_rows=num_rows,
        num_valid_logits=num_valid,
        max_abs_error=max_error,
        max_abs_error_by_type=dict(sorted(error_by_type.items())),
        passed=not failures,
        failures=tuple(failures),
    )


def run_torch_onnx_parity(
    model: JevDecisionModel,
    onnx_path: Path | str,
    batches: Sequence[Sequence[MixedBatchRow]] = DEFAULT_MIXED_BATCHES,
    max_abs_error: float = DEFAULT_TORCH_ONNX_MAX_ABS_ERROR,
    seed: int = 42,
) -> TorchOnnxParityReport:
    """PyTorch のモデルと FP32 ONNX に同じ混合バッチを通し、`judge_torch_onnx_logits` で判定する。

    ONNX Runtime は CPU で、最適化のレベルを変えずに実行する。モデルは評価モードにして勾配を計算しない。
    入力は CPU のテンソルで渡し、モデルのデバイスは移さない。MPS などで学習したモデルは、
    CPU に移してから渡す。

    Args:
        model (JevDecisionModel): 基準の PyTorch の決定モデル (CPU 上)。`backbone.config.vocab_size` から語彙数を読む。
        onnx_path (Path | str): FP32 ONNX のパス。
        batches (Sequence[Sequence[MixedBatchRow]]): バッチごとの行の形。
        max_abs_error (float): 最大絶対誤差の上限。
        seed (int): 入力の乱数のシード。バッチごとに 1 ずつずらす。

    Returns:
        TorchOnnxParityReport: 比較結果と合否。

    Raises:
        FileNotFoundError: `onnx_path` が無い場合。
    """
    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX ファイルが見つかりません: {onnx_file}。")
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    vocab_size = int(model.backbone.config.vocab_size)

    model.eval()
    inputs: list[dict[str, np.ndarray]] = []
    torch_outputs: list[np.ndarray] = []
    onnx_outputs: list[np.ndarray] = []
    for index, rows in enumerate(batches):
        batch = build_mixed_type_batch(rows, vocab_size=vocab_size, seed=seed + index)
        with torch.no_grad():
            logits = model(
                torch.from_numpy(batch[TENSOR_INPUT_IDS]),
                torch.from_numpy(batch[TENSOR_ATTENTION_MASK]),
                torch.from_numpy(batch[TENSOR_OP_INDICES]),
                torch.from_numpy(batch[TENSOR_QUESTION_TYPE]),
            )
        inputs.append(batch)
        torch_outputs.append(logits.detach().cpu().float().numpy())
        onnx_outputs.append(np.asarray(session.run([TENSOR_LOGITS], batch)[0]))
    return judge_torch_onnx_logits(
        inputs, torch_outputs, onnx_outputs, max_abs_error=max_abs_error
    )


@dataclass(frozen=True)
class QuantizationGateCriteria:
    """FP32 と量子化後のモデルの差の基準。いずれも型ごと (Score は段階数ごと) に判定する。

    既定値は、Tier 2 の配布モデル (動的 INT8、系列長を 4 の倍数にそろえる推論) の型ごとの実測に余裕を持たせた値である。
    実測は確率の差の平均が最大 0.016 (Score の 2 段階)、判定の一致率が最低 0.990 (Score の 3 段階) だった。

    Attributes:
        max_mean_probability_diff (float): 確率の絶対差の平均の上限。記録ごとに要素の平均を取り、その平均とする。
        max_probability_diff (float): 確率の絶対差の最大値の上限。
        decision_margin (float): 判定の一致を数える入力の、FP32 側の上位 2 候補の確率の差の下限。
        min_confident_agreement (float): `decision_margin` 以上の入力での判定の一致率の下限。
        max_accuracy_diff (float): 正解率の差 (絶対値) の上限。
        max_ece_diff (float): ECE の差 (絶対値) の上限。Choice と Noul は Adaptive ECE、Score は段階別 ECE の平均。
        max_mean_expectation_diff (float): Score の期待値の差を (段階数 - 1) で割った値の、平均の上限。
    """

    max_mean_probability_diff: float = 0.02
    max_probability_diff: float = 0.5
    decision_margin: float = 0.1
    min_confident_agreement: float = 0.985
    max_accuracy_diff: float = 0.015
    max_ece_diff: float = 0.01
    max_mean_expectation_diff: float = 0.02


@dataclass(frozen=True)
class QuantizationGroupReport:
    """1 つの型 (Score は段階数ごと) についての、FP32 と量子化後のモデルの比較結果。

    Attributes:
        group (str): `choice`、`noul`、`score_m{段階数}` のいずれか。
        count (int): 比べた記録の数。
        mean_probability_diff (float): 確率の絶対差の平均。
        max_probability_diff (float): 確率の絶対差の最大値。
        decision_agreement (float): 全記録での判定の一致率 (参考値)。
        confident_count (int): FP32 側の上位 2 候補の差が `decision_margin` 以上の記録の数。
        confident_agreement (float | None): その記録での判定の一致率。記録が無い場合は None。
        labeled_count (int): 正解のある記録の数。
        accuracy_reference (float | None): FP32 の正解率。正解のある記録が無い場合は None (以下同じ)。
        accuracy_quantized (float | None): 量子化後のモデルの正解率。
        ece_reference (float | None): FP32 の ECE。
        ece_quantized (float | None): 量子化後のモデルの ECE。
        mean_expectation_diff (float | None): Score の期待値の差を (段階数 - 1) で割った値の平均。Score 以外は None。
        route_flips (int): ゲーティングの `route` が変わった件数 (参考値)。
        ood_flips (int): OOD の判定 (`is_ood`) が変わった件数 (参考値)。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    group: str
    count: int
    mean_probability_diff: float
    max_probability_diff: float
    decision_agreement: float
    confident_count: int
    confident_agreement: float | None
    labeled_count: int
    accuracy_reference: float | None
    accuracy_quantized: float | None
    ece_reference: float | None
    ece_quantized: float | None
    mean_expectation_diff: float | None
    route_flips: int
    ood_flips: int
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuantizationGateReport:
    """FP32 と量子化後のモデルの比較結果の全体。

    Attributes:
        groups (tuple[QuantizationGroupReport, ...]): 型ごとの結果。`choice`、`noul`、`score_m*` (段階数の昇順) の順。
        unmatched (int): どちらかで失敗した、または片方にしか無い記録の数。
        passed (bool): 全ての基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。型ごとの説明には型の名前を前に付ける。
    """

    groups: tuple[QuantizationGroupReport, ...]
    unmatched: int
    passed: bool
    failures: tuple[str, ...] = ()


def _status_ok(record: dict[str, Any]) -> bool:
    """記録が推論に成功しているかを返す。`status` が無い記録は成功とみなす。"""
    return record.get("status", "ok") == "ok"


def _check_ids(records: Sequence[dict[str, Any]], side: str) -> None:
    """記録の識別子が全てあり、重複していないことを確かめる。

    Raises:
        ValueError: 識別子の無い記録か、識別子の重複がある場合。
    """
    seen: set[object] = set()
    for record in records:
        record_id = record.get("id")
        if record_id is None:
            raise ValueError(f"{side}に識別子の無い記録があります。")
        if record_id in seen:
            raise ValueError(f"{side}で識別子 {record_id} が重複しています。")
        seen.add(record_id)


def _distribution(record: dict[str, Any]) -> np.ndarray:
    """記録の確率の分布を返す。Noul は `[1 - p, p]` とする。

    Raises:
        ValueError: 型が未知の場合、確率に非有限値がある場合、Score の段階数が 2 未満の場合。
    """
    record_type = record.get("type")
    if record_type not in RECORD_TYPES:
        raise ValueError(f"{record.get('id')}: 未知の型です: {record_type}。")
    if record_type == "noul":
        probability = float(record["probability"])
        distribution = np.array([1.0 - probability, probability], dtype=np.float64)
    else:
        distribution = np.asarray(record["probabilities"], dtype=np.float64).ravel()
    if not np.isfinite(distribution).all():
        raise ValueError(f"{record.get('id')}: 確率に非有限値があります。")
    if record_type == "score" and distribution.size < 2:
        raise ValueError(f"{record.get('id')}: Score の段階数が 2 未満です。")
    return distribution


def _decision(record: dict[str, Any], distribution: np.ndarray) -> int:
    """記録の判定を返す。Noul は真を 1、偽を 0 とし、Choice と Score は最大確率の添字とする。"""
    if record["type"] == "noul":
        return int(float(record["probability"]) >= NOUL_TRUE_THRESHOLD)
    return int(np.argmax(distribution))


def _top_two_margin(distribution: np.ndarray) -> float:
    """確率の上位 2 候補の差を返す。候補が 1 つの場合は、その確率とする。"""
    ordered = np.sort(distribution)[::-1]
    second = float(ordered[1]) if ordered.size > 1 else 0.0
    return float(ordered[0]) - second


def _group_name(record: dict[str, Any], distribution: np.ndarray) -> str:
    """記録の型の名前を返す。Score は段階数を付ける。"""
    if record["type"] == "score":
        return f"score_m{distribution.size}"
    return str(record["type"])


def _group_order(name: str) -> tuple[int, int]:
    """型の名前の並び順を返す。Choice、Noul、Score (段階数の昇順) の順とする。"""
    if name == "choice":
        return (0, 0)
    if name == "noul":
        return (1, 0)
    return (2, int(name.removeprefix("score_m")))


@dataclass(frozen=True)
class _RecordPair:
    """突き合わせた 1 組の記録と、その確率の分布。"""

    reference: dict[str, Any]
    quantized: dict[str, Any]
    reference_distribution: np.ndarray
    quantized_distribution: np.ndarray


def _label_metrics(
    group: str, records: Sequence[dict[str, Any]]
) -> tuple[float, float]:
    """正解のある記録から、型ごとの正解率と ECE を求める。"""
    if group == "choice":
        choice = compute_choice_metrics(records)
        return choice.accuracy, choice.adaptive_ece
    if group == "noul":
        noul = compute_noul_metrics(records)
        return noul.accuracy, noul.adaptive_ece
    score = compute_score_metrics(records)
    correct = [
        int(np.argmax(record["probabilities"])) == int(record["label"])
        for record in records
    ]
    return float(np.mean(correct)), score.mean_stage_ece


def _compare_group(
    group: str, pairs: Sequence[_RecordPair], criteria: QuantizationGateCriteria
) -> QuantizationGroupReport:
    """1 つの型の記録の組を比べ、基準と照らす。"""
    mean_diffs: list[float] = []
    max_diff = 0.0
    agreements: list[bool] = []
    confident: list[bool] = []
    expectation_diffs: list[float] = []
    route_flips = 0
    ood_flips = 0
    for pair in pairs:
        delta = np.abs(pair.reference_distribution - pair.quantized_distribution)
        mean_diffs.append(float(delta.mean()))
        max_diff = max(max_diff, float(delta.max()))
        agreed = _decision(pair.reference, pair.reference_distribution) == _decision(
            pair.quantized, pair.quantized_distribution
        )
        agreements.append(agreed)
        if _top_two_margin(pair.reference_distribution) >= criteria.decision_margin:
            confident.append(agreed)
        if pair.reference["type"] == "score":
            stages = np.arange(pair.reference_distribution.size, dtype=np.float64)
            gap = abs(
                float(pair.reference_distribution @ stages)
                - float(pair.quantized_distribution @ stages)
            )
            expectation_diffs.append(gap / (stages.size - 1))
        route_flips += int(pair.reference.get("route") != pair.quantized.get("route"))
        ood_flips += int(pair.reference.get("is_ood") != pair.quantized.get("is_ood"))

    labeled = [pair for pair in pairs if pair.reference.get("label") is not None]
    accuracy_reference = accuracy_quantized = None
    ece_reference = ece_quantized = None
    if labeled:
        accuracy_reference, ece_reference = _label_metrics(
            group, [pair.reference for pair in labeled]
        )
        accuracy_quantized, ece_quantized = _label_metrics(
            group, [pair.quantized for pair in labeled]
        )

    mean_probability_diff = float(np.mean(mean_diffs))
    confident_agreement = float(np.mean(confident)) if confident else None
    mean_expectation_diff = (
        float(np.mean(expectation_diffs)) if expectation_diffs else None
    )

    failures: list[str] = []
    if mean_probability_diff > criteria.max_mean_probability_diff:
        failures.append(
            f"{group}: 確率の差の平均が {mean_probability_diff:.6f} で、"
            f"上限 {criteria.max_mean_probability_diff} を超えます。"
        )
    if max_diff > criteria.max_probability_diff:
        failures.append(
            f"{group}: 確率の差の最大が {max_diff:.6f} で、上限 {criteria.max_probability_diff} を超えます。"
        )
    if confident_agreement is None:
        failures.append(
            f"{group}: 上位 2 候補の差が {criteria.decision_margin} 以上で、"
            "判定の一致を数える記録がありません。"
        )
    elif confident_agreement < criteria.min_confident_agreement:
        failures.append(
            f"{group}: 上位 2 候補の差が {criteria.decision_margin} 以上の記録の判定の一致率が "
            f"{confident_agreement:.4f} で、下限 {criteria.min_confident_agreement} を下回ります。"
        )
    if (
        accuracy_reference is None
        or accuracy_quantized is None
        or ece_reference is None
        or ece_quantized is None
    ):
        failures.append(
            f"{group}: 正解のある記録が無く、正解率と ECE を比べられません。"
        )
    else:
        accuracy_diff = abs(accuracy_reference - accuracy_quantized)
        if accuracy_diff > criteria.max_accuracy_diff + ACCURACY_DIFF_TOLERANCE:
            failures.append(
                f"{group}: 正解率の差が {accuracy_diff:.4f} で、上限 {criteria.max_accuracy_diff} を超えます。"
            )
        ece_diff = abs(ece_reference - ece_quantized)
        if ece_diff > criteria.max_ece_diff:
            failures.append(
                f"{group}: ECE の差が {ece_diff:.4f} で、上限 {criteria.max_ece_diff} を超えます。"
            )
    if (
        mean_expectation_diff is not None
        and mean_expectation_diff > criteria.max_mean_expectation_diff
    ):
        failures.append(
            f"{group}: 期待値の差 (段階数 - 1 で正規化) の平均が {mean_expectation_diff:.6f} で、"
            f"上限 {criteria.max_mean_expectation_diff} を超えます。"
        )

    return QuantizationGroupReport(
        group=group,
        count=len(pairs),
        mean_probability_diff=mean_probability_diff,
        max_probability_diff=max_diff,
        decision_agreement=float(np.mean(agreements)),
        confident_count=len(confident),
        confident_agreement=confident_agreement,
        labeled_count=len(labeled),
        accuracy_reference=accuracy_reference,
        accuracy_quantized=accuracy_quantized,
        ece_reference=ece_reference,
        ece_quantized=ece_quantized,
        mean_expectation_diff=mean_expectation_diff,
        route_flips=route_flips,
        ood_flips=ood_flips,
        failures=tuple(failures),
    )


def compare_quantized_records(
    reference: Sequence[dict[str, Any]],
    quantized: Sequence[dict[str, Any]],
    criteria: QuantizationGateCriteria | None = None,
    required_types: Collection[str] = (),
) -> QuantizationGateReport:
    """FP32 (基準) と量子化後のモデルの記録を `id` で突き合わせ、型ごとに基準と比べる。

    記録は `eval.harness.collect_model_outputs` の形とする。`status` が無い記録は成功とみなす。
    判定は Choice と Score が最大確率の添字、Noul が `probability >= 0.5` である。
    確率の分布は Choice と Score が `probabilities`、Noul が `[1 - p, p]` である。
    正解率と ECE は、正解 (`label`) のある記録だけで求める。

    次の場合は不合格とする。比べられない記録 (片方か両方で失敗、片方にしか無い) がある場合、
    `required_types` の型の記録が無い場合、型ごとに、判定の一致を数える記録が無い場合と、
    正解のある記録が無い場合。

    Args:
        reference (Sequence[dict[str, Any]]): FP32 のモデルの記録。
        quantized (Sequence[dict[str, Any]]): 量子化後のモデルの記録。
        criteria (QuantizationGateCriteria | None): 基準。省略時は既定値。
        required_types (Collection[str]): 記録が無ければ不合格にする型 (`RECORD_TYPES` の値)。
            Score は段階数によらず 1 つの型として数える。省略時は求めない。

    Returns:
        QuantizationGateReport: 比較結果と合否。

    Raises:
        ValueError: 記録が無い場合、識別子が欠けているか重複している場合、
            対応する記録の型、候補の並び、確率の数、正解のいずれかが違う場合、型が未知の場合、
            確率に非有限値がある場合、正解が候補に無い場合。
    """
    criteria = criteria or QuantizationGateCriteria()
    if not reference and not quantized:
        raise ValueError("比べる記録がありません。")
    _check_ids(reference, "FP32 の記録")
    _check_ids(quantized, "量子化後の記録")

    quantized_by_id = {record["id"]: record for record in quantized}
    reference_ids = {record["id"] for record in reference}
    unmatched = sum(
        1 for record_id in quantized_by_id if record_id not in reference_ids
    )
    pairs_by_group: dict[str, list[_RecordPair]] = {}
    for record in reference:
        other = quantized_by_id.get(record["id"])
        if other is None or not _status_ok(record) or not _status_ok(other):
            unmatched += 1
            continue
        if record.get("type") != other.get("type"):
            raise ValueError(
                f"{record['id']}: 型が違います: {record.get('type')} と {other.get('type')}。"
            )
        if record.get("candidates") != other.get("candidates"):
            raise ValueError(f"{record['id']}: 候補の並びが違います。")
        if record.get("label") != other.get("label"):
            raise ValueError(
                f"{record['id']}: 正解が違います: {record.get('label')} と {other.get('label')}。"
            )
        reference_distribution = _distribution(record)
        quantized_distribution = _distribution(other)
        if reference_distribution.shape != quantized_distribution.shape:
            raise ValueError(
                f"{record['id']}: 確率の数が違います: "
                f"{reference_distribution.size} と {quantized_distribution.size}。"
            )
        pairs_by_group.setdefault(
            _group_name(record, reference_distribution), []
        ).append(
            _RecordPair(record, other, reference_distribution, quantized_distribution)
        )

    groups = tuple(
        _compare_group(name, pairs_by_group[name], criteria)
        for name in sorted(pairs_by_group, key=_group_order)
    )
    failures: list[str] = []
    if unmatched:
        failures.append(
            f"比べられない記録 (片方か両方で失敗、または片方にしか無い) が {unmatched} 件あります。"
        )
    present_types = {
        "score" if name.startswith("score_m") else name for name in pairs_by_group
    }
    failures.extend(
        f"{record_type} の記録がありません。"
        for record_type in required_types
        if record_type not in present_types
    )
    for group in groups:
        failures.extend(group.failures)
    return QuantizationGateReport(
        groups=groups,
        unmatched=unmatched,
        passed=not failures,
        failures=tuple(failures),
    )


def load_suite_records(
    output_dir: Path,
    names: Sequence[str],
    label_excluded_steps: Collection[str] = LABEL_EXCLUDED_STEPS,
) -> list[dict[str, Any]]:
    """評価一式の出力先から評価ごとの `records.jsonl` を読み、識別子に評価の名前を付けて連ねる。

    評価が違えば同じ識別子が現れうるため、識別子を `{評価の名前}/{id}` に書き換える。
    `label_excluded_steps` の評価の記録は、正解 (`label`) を None にして、正解率と ECE から外す。

    Args:
        output_dir (Path): `eval.suite.diagnostic_suite run` の出力先。
        names (Sequence[str]): 読む評価の名前。
        label_excluded_steps (Collection[str]): 正解を外す評価の名前。

    Returns:
        list[dict[str, Any]]: 全評価の記録。

    Raises:
        FileNotFoundError: いずれかの評価の `records.jsonl` が無い場合。
    """
    records: list[dict[str, Any]] = []
    for name in names:
        path = output_dir / name / "records.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"評価の記録が見つかりません: {path}。")
        for record in _read_jsonl(path):
            if "id" in record:
                record = {**record, "id": f"{name}/{record['id']}"}
            if name in label_excluded_steps:
                record = {**record, "label": None}
            records.append(record)
    return records


def check_suite_outputs(
    reference_dir: Path, quantized_dir: Path, names: Sequence[str]
) -> list[str]:
    """2 つの評価一式の出力先を突き合わせてよいかを確かめ、問題を返す。

    次を問題とする。
        - 同じ出力先である。
        - いずれかの評価の `records.jsonl` が無い。
        - 評価の入力 (`items.jsonl`) が片方に無いか、両側で違う。
        - 評価の入力と記録の識別子が合わない (記録が途中までしか無いなど)。
        - `suite.json` が片方にしか無い。
        - 両側に `suite.json` があり、モデルのハッシュが同じであるか、基準時刻の設定が違うか、
          基準時刻が固定されていない。
        - `--resume` で再開した一式で、前回の実行 (`previous_runs`) のモデルのハッシュか
          基準時刻の設定が、最後の実行と違う。飛ばした評価には前回の記録が残るためである。

    両側に `suite.json` が無い場合、モデルと基準時刻の検査は行わない (`main` は省いたことを表示する)。

    Args:
        reference_dir (Path): FP32 のモデルの一式の出力先。
        quantized_dir (Path): 量子化後のモデルの一式の出力先。
        names (Sequence[str]): 突き合わせる評価の名前。

    Returns:
        list[str]: 問題の説明。空なら突き合わせてよい。
    """
    if reference_dir.resolve() == quantized_dir.resolve():
        return [f"同じ出力先が 2 つ指定されています: {reference_dir}。"]
    problems: list[str] = []
    missing = [
        str(directory / name)
        for directory in (reference_dir, quantized_dir)
        for name in names
        if not (directory / name / "records.jsonl").is_file()
    ]
    if missing:
        problems.append(f"記録の無い評価があります: {', '.join(missing)}。")
    different_items = [
        name
        for name in names
        if not _same_file(
            reference_dir / name / "items.jsonl", quantized_dir / name / "items.jsonl"
        )
    ]
    if different_items:
        problems.append(
            "評価の入力 (items.jsonl) が無いか、両側で違います: "
            f"{', '.join(different_items)}。"
        )
    unrecorded = [
        name
        for name in names
        if name not in different_items
        and not all(
            _ids_match(directory / name)
            for directory in (reference_dir, quantized_dir)
            if (directory / name / "records.jsonl").is_file()
        )
    ]
    if unrecorded:
        problems.append(
            f"評価の入力と記録の識別子が合いません: {', '.join(unrecorded)}。"
        )
    reference_manifest = _load_manifest(reference_dir)
    quantized_manifest = _load_manifest(quantized_dir)
    if (reference_manifest is None) != (quantized_manifest is None):
        present = reference_dir if reference_manifest is not None else quantized_dir
        problems.append(f"suite.json が片方 ({present}) にしかありません。")
    for side, manifest in (
        ("FP32 の一式", reference_manifest),
        ("量子化後の一式", quantized_manifest),
    ):
        if manifest is not None and not _previous_runs_match(manifest):
            problems.append(
                f"{side}の前回の実行 (--resume より前) が、最後の実行とモデルか基準時刻の設定が違います。"
                "飛ばした評価に前回の記録が残っている可能性があります。"
            )
    if reference_manifest is not None and quantized_manifest is not None:
        reference_hash = reference_manifest.get("model_sha256")
        if reference_hash is not None and reference_hash == quantized_manifest.get(
            "model_sha256"
        ):
            problems.append(
                f"両側が同じモデルの実行です (model_sha256 {reference_hash})。"
            )
        reference_time = reference_manifest.get("reference_time_settings")
        if reference_time != quantized_manifest.get("reference_time_settings"):
            problems.append(
                "両側で基準時刻の設定が違います (suite.json の reference_time_settings)。"
            )
        if any(
            (manifest.get("reference_time_settings") or {}).get("reference_time")
            is None
            for manifest in (reference_manifest, quantized_manifest)
        ):
            problems.append(
                "基準時刻が固定されていません (--reference-time を指定して実行します)。"
            )
    return problems


def _ids_match(step_dir: Path) -> bool:
    """評価の入力 (`items.jsonl`) と記録 (`records.jsonl`) の識別子が、重複も含めて同じかを返す。"""
    item_ids = sorted(
        str(item.get("id")) for item in _read_jsonl(step_dir / "items.jsonl")
    )
    record_ids = sorted(
        str(record.get("id")) for record in _read_jsonl(step_dir / "records.jsonl")
    )
    return item_ids == record_ids


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL を読む。解析できない場合は、ファイルの場所を付けた ValueError にする。"""
    try:
        return load_records(path)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path} を読めません: {error}") from error


def _previous_runs_match(manifest: dict[str, Any]) -> bool:
    """`--resume` より前の実行が、最後の実行とモデルのハッシュと基準時刻の設定で一致するかを返す。"""
    return all(
        previous.get("model_sha256") == manifest.get("model_sha256")
        and previous.get("reference_time_settings")
        == manifest.get("reference_time_settings")
        for previous in manifest.get("previous_runs") or []
    )


def _same_file(first: Path, second: Path) -> bool:
    """2 つのファイルがどちらもあり、中身が同じかを返す。"""
    return (
        first.is_file()
        and second.is_file()
        and first.read_bytes() == second.read_bytes()
    )


def _load_manifest(directory: Path) -> dict[str, Any] | None:
    """評価一式の実行の記録 (`suite.json`) を読む。無い場合は None を返す。"""
    path = directory / MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} を読めません: {error}。") from error
    if not isinstance(manifest, dict):
        raise TypeError(f"{path} を読めません: オブジェクトではありません。")
    return manifest


def format_quantization_report(report: QuantizationGateReport) -> str:
    """FP32 と量子化後のモデルの比較結果を表にする。

    Args:
        report (QuantizationGateReport): `compare_quantized_records` の結果。

    Returns:
        str: 型ごとの指標と合否、満たさなかった基準を並べた文字列。
    """
    lines = [
        (
            "型\t件数\t確率差の平均\t確率差の最大\t判定一致\t差の大きい件数\t差の大きい判定一致"
            "\t正解率 FP32/量子化\tECE FP32/量子化\t期待値の差\troute反転\tOOD反転\t合否"
        )
    ]
    for group in report.groups:
        lines.append(
            "\t".join(
                [
                    group.group,
                    str(group.count),
                    f"{group.mean_probability_diff:.6f}",
                    f"{group.max_probability_diff:.6f}",
                    f"{group.decision_agreement:.4f}",
                    str(group.confident_count),
                    _format_optional(group.confident_agreement, 4),
                    (
                        f"{_format_optional(group.accuracy_reference, 4)}/"
                        f"{_format_optional(group.accuracy_quantized, 4)}"
                    ),
                    (
                        f"{_format_optional(group.ece_reference, 4)}/"
                        f"{_format_optional(group.ece_quantized, 4)}"
                    ),
                    _format_optional(group.mean_expectation_diff, 6),
                    str(group.route_flips),
                    str(group.ood_flips),
                    format_verdict(not group.failures),
                ]
            )
        )
    lines.append(f"比べられない記録: {report.unmatched} 件")
    lines.append(f"結果: {format_verdict(report.passed)}")
    lines.extend(f"- {failure}" for failure in report.failures)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。"""
    parser = argparse.ArgumentParser(
        description="FP32 と量子化後のモデルの評価一式の出力を突き合わせ、型ごとの基準で判定する。"
    )
    parser.add_argument(
        "reference_dir", type=Path, help="FP32 のモデルの一式の出力先。"
    )
    parser.add_argument(
        "quantized_dir", type=Path, help="量子化後のモデルの一式の出力先。"
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="突き合わせる評価の名前。省略時は対照セットを除く一式の全評価。",
    )
    parser.add_argument("--output", type=Path, default=None, help="結果の保存先。")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """2 つの評価一式の出力先を突き合わせ、結果を表示する。

    突き合わせられない場合 (`check_suite_outputs` の問題、記録の不整合) は、理由を示して止まる。
    不合格なら、結果を表示 (と保存) してから終了コード 1 で終わる。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    names = args.steps or [
        step.name
        for step in build_steps(SuiteInputs())
        if step.name not in DRIFT_STEPS_EXCLUDED
    ]
    try:
        problems = check_suite_outputs(args.reference_dir, args.quantized_dir, names)
    except (ValueError, TypeError) as error:
        exit_failure(f"一式の出力を読めません: {error}")
    if problems:
        exit_usage_error("\n".join(problems))
    notes: list[str] = []
    if not any(
        (directory / MANIFEST_FILE).is_file()
        for directory in (args.reference_dir, args.quantized_dir)
    ):
        notes.append(
            f"注意: 両側に {MANIFEST_FILE} が無いため、モデルと基準時刻の検査を省きました。"
        )
    try:
        report = compare_quantized_records(
            load_suite_records(args.reference_dir, names),
            load_suite_records(args.quantized_dir, names),
            # 一式の全評価を読む場合は、3 つの型の記録がそろうことを求める。
            required_types=RECORD_TYPES if args.steps is None else (),
        )
    except (ValueError, KeyError, TypeError) as error:
        exit_failure(f"記録を突き合わせられません: {error}")
    text = "\n".join([format_quantization_report(report), *notes])
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    if not report.passed:
        return EXIT_FAILURE
    return EXIT_SUCCESS


def _format_optional(value: float | None, digits: int) -> str:
    """小数を指定の桁で表示する。None は `-` とする。"""
    return "-" if value is None else f"{value:.{digits}f}"


if __name__ == "__main__":
    sys.exit(main())
