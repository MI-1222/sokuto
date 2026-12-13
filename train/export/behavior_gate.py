"""エクスポートしたモデルの、データに依存しない振る舞いを確かめるモジュール。

エクスポートの検証ゲートのうち、学習データの質によらず成り立つべき次の 3 つを扱う。

    - 置換同変性: 同じ入力で Choice の候補の読み取り順 (`op_indices`) を入れ替えると、
      ロジットが同じ順に入れ替わる。
    - パディングの不変性: 系列長と候補数のパディングを変えても、有効な候補のロジットが変わらない。
    - 型の切り替え: 型で正解の規則が変わる人工タスク (`export.type_switch_task`) を過学習させたモデルで、
      PyTorch、FP32 ONNX、Rust のサーバーの出力が一致し、型に応じて判定が変わる。
      量子化後のモデルは、ONNX と Rust のサーバーで、値の一致を求めずに、全問の正解と型による切り替えを確かめる。
      推論では、型の番号が行の位置と一致しないように、State ごとの型の並びを入れ替える。

置換同変性は、バックボーンへの入力を変えずに確かめる。候補の文を入れ替えると位置の情報が変わり、
ロジットは厳密には一致しないためである。文の入れ替えへの強さは、実データで学習したモデルの評価で扱う。

CLI は、小さなモデルを過学習させて書き出し、FP32 と量子化後のグラフを監査 (`export.graph_audit`) してから、
上の 3 つを確かめる。モデルのファイルと Hugging Face Hub への接続を要しないため、CI でも実行する。

使い方 (`train/` で実行する) は次のとおり。
    ```bash
    cargo build --release -p sokuto-cli
    ORT_DISABLE_TELEMETRY=1 uv run python -m export.behavior_gate --output-dir <新しい出力先> \
        --server-bin ../target/release/sokuto
    ```

動的 INT8 のパディングの不変性は、系列長を 4 の倍数にそろえる条件で、Apple Silicon の CPU で成り立つ。
x86 の CPU では、エミュレーション (AVX2) でも GitHub Actions の実機でも成り立たなかった。
このゲートの小さなモデルでの最大差は、エミュレーションで約 8.7e-2、実機で約 1.5e-2〜4.8e-1 だった。
そのため、`--report-only-int8-padding` で、量子化後のモデルのパディングの確認だけを合否から外せる。
差と理由は結果に残る。

macOS の onnxruntime は、テレメトリの処理がプロセスの終了時に異常終了し、合格でも終了コードが 134 になることがある。
環境変数 `ORT_DISABLE_TELEMETRY=1` を指定して実行する。
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import PreTrainedTokenizerFast

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from common.verdict import format_verdict
from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
    TOKEN_OPTION_MARKER,
)
from data.dataset import jev_collate_fn
from data.formatter import tokenize_sample
from data.schema import QuestionType, UnifiedSample
from eval.harness.collect_model_outputs import EvalItem, collect_outputs
from eval.harness.query import QueryFn, http_query_fn
from eval.suite.diagnostic_suite import ReferenceTimeSettings, managed_server
from export.bundle import create_artifact_bundle
from export.exporter import export_onnx_model
from export.graph_audit import audit_exported_graph, audit_quantized_graph
from export.parity_gate import DEFAULT_MIXED_BATCHES, build_mixed_type_batch
from export.quantize import QuantizedModel, quantize_onnx_model
from export.sequence_padding import (
    PADDING_TOKEN_ID,
    SEQUENCE_LENGTH_MULTIPLE,
    padded_sequence_length,
)
from export.type_switch_task import (
    OverfitSettings,
    build_tiny_decision_model,
    build_type_switch_samples,
    build_type_switch_tokenizer,
    overfit_type_switch,
    permute_question_type_order,
)
from models.decision_head import QUESTION_TYPE_IDS, JevDecisionModel

DEFAULT_BEHAVIOR_MAX_ABS_ERROR: float = 1.0e-4
"""ロジットの差の上限 (この値未満を合格とする)。PyTorch と FP32 ONNX の一致の上限と同じ値である。"""

DEFAULT_NUM_PERMUTATIONS: int = 4
"""置換同変性の確認で、バッチごとに試す並べ替えの数。"""

DEFAULT_PADDING_EXTRA_SEQ_LENGTHS: tuple[int, ...] = (4, 64, 512)
"""系列長に足すパディングの長さ。ランタイムの条件に合わせ、4 の倍数にする。"""

DEFAULT_PADDING_EXTRA_OPTIONS: tuple[int, ...] = (1, 7, 64)
"""候補数に足すパディング (-1) の数。"""

REFERENCE_ENGINE: str = "pytorch"
"""型の切り替えの判定で、ほかの実行系と比べる基準の名前。"""

QUANTIZED_ENGINES: tuple[str, str] = ("onnx_int8", "rust_int8")
"""量子化後のモデルを実行する、ONNX Runtime と Rust のサーバーの名前。ロジットの差は合否に使わない。"""

FP32_BUNDLE_DIR_NAME: str = "bundle"
"""出力先の下の、FP32 のモデルのバンドルのディレクトリ名。"""

INT8_BUNDLE_DIR_NAME: str = "int8"
"""出力先の下の、量子化後のモデルのバンドルのディレクトリ名。"""

DEFAULT_SERVER_PORT: int = 18095
"""型の切り替えの確認で起動するサーバーのポートの既定値。"""

DEFAULT_TIMEOUT_SEC: float = 60.0
"""サーバーへのリクエストのタイムアウト秒数。"""

LogitsRunner = Callable[[Mapping[str, np.ndarray]], np.ndarray]
"""契約の入力名と int64 の配列を受け取り、ロジット `[batch_size, num_options]` を返す関数。"""


@dataclass(frozen=True)
class BehaviorCheckReport:
    """置換同変性かパディングの不変性の確認の結果。

    Attributes:
        num_comparisons (int): 比べた行の延べ数。
        max_abs_error (float): 期待値との差の最大値。非有限値がある場合は `inf`。
        passed (bool): 基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    num_comparisons: int
    max_abs_error: float
    passed: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class TypeSwitchEngineReport:
    """型の切り替えの確認の、実行系ごとの結果。

    Attributes:
        engine (str): 実行系の名前。
        accuracy (float): 正解率。
        max_abs_error (float): 基準の実行系とのロジットの差の最大値。非有限値がある場合は `inf`。
        type_dependent_states (int): 型によって判定が変わった State の数。
    """

    engine: str
    accuracy: float
    max_abs_error: float
    type_dependent_states: int


@dataclass(frozen=True)
class TypeSwitchReport:
    """型の切り替えの確認の結果。

    Attributes:
        engines (tuple[TypeSwitchEngineReport, ...]): 渡した順の実行系ごとの結果。
        passed (bool): 全ての基準を満たしたか。
        failures (tuple[str, ...]): 満たさなかった基準の説明。
    """

    engines: tuple[TypeSwitchEngineReport, ...]
    passed: bool
    failures: tuple[str, ...] = ()


def _check_limit(max_abs_error: float) -> None:
    """差の上限が正の値かを確かめる。`NaN` も拒否する。"""
    if not max_abs_error > 0:
        raise ValueError(f"差の上限は正の値である必要があります: {max_abs_error}。")


def _evaluate_logits(run: LogitsRunner, batch: Mapping[str, np.ndarray]) -> np.ndarray:
    """ロジットを FP64 で計算し、形が `op_indices` と同じかを確かめる。"""
    logits = np.asarray(run(batch), dtype=np.float64)
    expected = np.shape(batch[TENSOR_OP_INDICES])
    if logits.shape != expected:
        raise ValueError(
            f"ロジットの形 {logits.shape} が op_indices の形 {expected} と違います。"
        )
    return logits


def _max_abs_diff(expected: np.ndarray, actual: np.ndarray) -> float:
    """2 つの配列の差の最大絶対値を返す。非有限値がある場合は `inf` とする。"""
    if not (np.isfinite(expected).all() and np.isfinite(actual).all()):
        return math.inf
    return float(np.abs(expected - actual).max(initial=0.0))


def _error_failures(max_error: float, max_abs_error: float) -> list[str]:
    """差の最大値が基準を満たさない場合の説明を返す。"""
    if math.isinf(max_error):
        return ["有効な候補のロジットに非有限値があります。"]
    if max_error >= max_abs_error:
        return [
            f"ロジットの差の最大が {max_error:.3e} で、上限 {max_abs_error:.1e} 以上です。"
        ]
    return []


def _permutation_targets(batch: Mapping[str, np.ndarray]) -> list[int]:
    """並べ替える行 (有効な候補が 2 つ以上の Choice) の添字を返す。"""
    num_valid = (np.asarray(batch[TENSOR_OP_INDICES]) != -1).sum(axis=1)
    choice = QUESTION_TYPE_IDS[QuestionType.CHOICE]
    return [
        row
        for row, type_id in enumerate(np.asarray(batch[TENSOR_QUESTION_TYPE]).tolist())
        if type_id == choice and num_valid[row] >= 2
    ]


def _choose_order(
    size: int, permutation: int, generator: np.random.Generator
) -> np.ndarray:
    """並べ替えの順を選ぶ。0 番目は逆順、それ以外は恒等でない乱数の順とする。"""
    identity = np.arange(size)
    if permutation == 0:
        return identity[::-1]
    order = generator.permutation(size)
    while np.array_equal(order, identity):
        order = generator.permutation(size)
    return order


def _pad_batch(
    batch: Mapping[str, np.ndarray], extra_seq: int = 0, extra_options: int = 0
) -> dict[str, np.ndarray]:
    """系列と候補の末尾に、ランタイムと同じ形のパディングを足したバッチを返す。"""
    input_ids = np.asarray(batch[TENSOR_INPUT_IDS])
    attention_mask = np.asarray(batch[TENSOR_ATTENTION_MASK])
    op_indices = np.asarray(batch[TENSOR_OP_INDICES])
    seq_padding = ((0, 0), (0, extra_seq))
    return {
        TENSOR_INPUT_IDS: np.pad(
            input_ids, seq_padding, constant_values=PADDING_TOKEN_ID
        ),
        TENSOR_ATTENTION_MASK: np.pad(attention_mask, seq_padding),
        TENSOR_OP_INDICES: np.pad(
            op_indices, ((0, 0), (0, extra_options)), constant_values=-1
        ),
        TENSOR_QUESTION_TYPE: np.asarray(batch[TENSOR_QUESTION_TYPE]),
    }


def _single_row(batch: Mapping[str, np.ndarray], row: int) -> dict[str, np.ndarray]:
    """1 行を取り出し、その行の長さ (4 の倍数に切り上げ) と候補数まで詰めたバッチを返す。"""
    length = int(np.flatnonzero(batch[TENSOR_ATTENTION_MASK][row])[-1]) + 1
    seq_len = padded_sequence_length(length)
    num_options = int(np.flatnonzero(batch[TENSOR_OP_INDICES][row] != -1)[-1]) + 1
    selected = slice(row, row + 1)
    return {
        TENSOR_INPUT_IDS: batch[TENSOR_INPUT_IDS][selected, :seq_len],
        TENSOR_ATTENTION_MASK: batch[TENSOR_ATTENTION_MASK][selected, :seq_len],
        TENSOR_OP_INDICES: batch[TENSOR_OP_INDICES][selected, :num_options],
        TENSOR_QUESTION_TYPE: batch[TENSOR_QUESTION_TYPE][selected],
    }


def _option_keys(sample: UnifiedSample) -> list[str]:
    """ロジットの並びに対応する候補の識別子を返す。"""
    if sample.question_type == QuestionType.NOUL:
        return ["true", "false"]
    return list(sample.criteria)


def _build_question(sample: UnifiedSample) -> dict[str, Any]:
    """サンプルから API の質問定義を作る。"""
    question: dict[str, Any] = {
        "type": sample.question_type.value,
        "instructions": sample.instructions,
    }
    if sample.question_type == QuestionType.CHOICE:
        question["criteria"] = dict(sample.criteria)
    elif sample.question_type == QuestionType.SCORE:
        question["criteria"] = list(sample.criteria.values())
    return question


def torch_logits_runner(model: JevDecisionModel) -> LogitsRunner:
    """PyTorch のモデルでロジットを計算する関数を作る。

    モデルは評価モードにし、勾配を計算しない。モデルは CPU 上にある前提とする。

    Args:
        model (JevDecisionModel): 決定モデル。

    Returns:
        LogitsRunner: 入力の配列を CPU のテンソルにして `forward` を呼ぶ関数。
    """

    def run(batch: Mapping[str, np.ndarray]) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            logits = model(
                torch.from_numpy(np.asarray(batch[TENSOR_INPUT_IDS])),
                torch.from_numpy(np.asarray(batch[TENSOR_ATTENTION_MASK])),
                torch.from_numpy(np.asarray(batch[TENSOR_OP_INDICES])),
                torch.from_numpy(np.asarray(batch[TENSOR_QUESTION_TYPE])),
            )
        return cast(torch.Tensor, logits).float().numpy()

    return run


def onnx_logits_runner(onnx_path: Path | str) -> LogitsRunner:
    """ONNX Runtime (CPU、最適化のレベルは既定) でロジットを計算する関数を作る。

    Args:
        onnx_path (Path | str): FP32 か量子化後の ONNX のパス。

    Returns:
        LogitsRunner: 出力 `logits` を返す関数。

    Raises:
        FileNotFoundError: `onnx_path` が無い場合。
    """
    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX ファイルが見つかりません: {onnx_file}。")
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])

    def run(batch: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.asarray(session.run([TENSOR_LOGITS], dict(batch))[0])

    return run


def check_permutation_equivariance(
    run: LogitsRunner,
    batches: Sequence[Mapping[str, np.ndarray]],
    num_permutations: int = DEFAULT_NUM_PERMUTATIONS,
    max_abs_error: float = DEFAULT_BEHAVIOR_MAX_ABS_ERROR,
    seed: int = 42,
) -> BehaviorCheckReport:
    """Choice の候補の読み取り順を入れ替えると、ロジットも同じ順に入れ替わることを確かめる。

    有効な候補が 2 つ以上ある Choice の行の `op_indices` を、有効な位置の中で並べ替える。
    1 通り目は逆順、残りは乱数で選ぶ恒等でない並べ替えである。ほかの行は入力を変えず、
    ロジットが変わらないことも確かめる。

    どの並べ替えでも期待値が上限以上に変わらない行は、順序を無視する実装を見分けられないため、不合格とする。

    Args:
        run (LogitsRunner): ロジットを計算する関数。
        batches (Sequence[Mapping[str, np.ndarray]]): 契約の入力名を持つバッチ。
        num_permutations (int): バッチごとに試す並べ替えの数。
        max_abs_error (float): 差の上限。この値未満を合格とする。
        seed (int): 並べ替えを選ぶ乱数のシード。

    Returns:
        BehaviorCheckReport: 比較結果と合否。

    Raises:
        ValueError: バッチが空の場合、並べ替えの数が 1 未満の場合、上限が正でない場合、
            並べ替える対象の行がどのバッチにも無い場合、ロジットの形が `op_indices` と違う場合。
    """
    if not batches:
        raise ValueError("確かめるバッチがありません。")
    if num_permutations < 1:
        raise ValueError(
            f"並べ替えの数は 1 以上である必要があります: {num_permutations}。"
        )
    _check_limit(max_abs_error)
    targets = [_permutation_targets(batch) for batch in batches]
    if not any(targets):
        raise ValueError("有効な候補が 2 つ以上ある Choice の行がありません。")

    generator = np.random.default_rng(seed)
    max_error = 0.0
    comparisons = 0
    # 並べ替えで期待値が変わるかを、行ごとに調べる。
    detectable: dict[tuple[int, int], bool] = {}
    for batch_index, (batch, rows) in enumerate(zip(batches, targets, strict=True)):
        op_indices = np.asarray(batch[TENSOR_OP_INDICES])
        base = _evaluate_logits(run, batch)
        for permutation in range(num_permutations):
            permuted = op_indices.copy()
            orders: dict[int, np.ndarray] = {}
            for row in rows:
                positions = np.flatnonzero(op_indices[row] != -1)
                order = _choose_order(positions.size, permutation, generator)
                permuted[row, positions] = op_indices[row, positions[order]]
                orders[row] = order
            actual = _evaluate_logits(run, {**batch, TENSOR_OP_INDICES: permuted})
            for row in range(op_indices.shape[0]):
                positions = np.flatnonzero(op_indices[row] != -1)
                original = base[row, positions]
                expected = original[orders[row]] if row in orders else original
                error = _max_abs_diff(expected, actual[row, positions])
                max_error = max(max_error, error)
                comparisons += 1
                if row in orders and np.isfinite(original).all():
                    key = (batch_index, row)
                    differs = _max_abs_diff(expected, original) >= max_abs_error
                    detectable[key] = detectable.get(key, False) or differs

    failures = _error_failures(max_error, max_abs_error)
    failures += [
        f"{batch_index} 番目のバッチの {row} 行目は、並べ替える前後のロジットに上限以上の差が無く、"
        "順序を無視する実装を見分けられません。"
        for (batch_index, row), differs in detectable.items()
        if not differs
    ]
    return BehaviorCheckReport(
        num_comparisons=comparisons,
        max_abs_error=max_error,
        passed=not failures,
        failures=tuple(failures),
    )


def check_padding_invariance(
    run: LogitsRunner,
    batches: Sequence[Mapping[str, np.ndarray]],
    extra_seq_lengths: Sequence[int] = DEFAULT_PADDING_EXTRA_SEQ_LENGTHS,
    extra_options: Sequence[int] = DEFAULT_PADDING_EXTRA_OPTIONS,
    max_abs_error: float = DEFAULT_BEHAVIOR_MAX_ABS_ERROR,
) -> BehaviorCheckReport:
    """系列長と候補数のパディングを変えても、有効な候補のロジットが変わらないことを確かめる。

    バッチごとに、次の入力のロジットを、元のバッチの有効な候補の位置と比べる。

    - 系列の末尾に、`extra_seq_lengths` の長さのパディング (attention mask 0) を足した入力。
    - 候補の末尾に、`extra_options` の数の -1 を足した入力。
    - 2 行以上のバッチは、各行を単独にし、その行の長さ (4 の倍数に切り上げ) と候補数まで詰めた入力。

    マスクの欠陥を見分けられることは、次の対照で行ごとに確かめる。
    どの追加量でも対照のロジットが上限以上に変わらない行は、不合格とする。

    - 足した系列の attention mask を 1 にした入力 (系列のマスクの欠陥を模す)。
    - 足した候補の枠を、位置 0 を指す有効な候補にした入力 (候補のマスクの欠陥を模す)。

    Args:
        run (LogitsRunner): ロジットを計算する関数。
        batches (Sequence[Mapping[str, np.ndarray]]): 契約の入力名を持つバッチ。
            各行は右詰めのパディングで、系列長は 4 の倍数とする。
        extra_seq_lengths (Sequence[int]): 足す系列長。4 の倍数の正の値。
        extra_options (Sequence[int]): 足す候補数。正の値。
        max_abs_error (float): 差の上限。この値未満を合格とする。

    Returns:
        BehaviorCheckReport: 比較結果と合否。`num_comparisons` に対照は数えない。

    Raises:
        ValueError: バッチが空の場合、足す長さや数が空か正でない場合、足す系列長が 4 の倍数でない場合、
            バッチの系列長が 4 の倍数でない場合、有効な候補の無い行がある場合、上限が正でない場合、
            ロジットの形が `op_indices` と違う場合。
    """
    if not batches:
        raise ValueError("確かめるバッチがありません。")
    if not extra_seq_lengths or any(
        extra <= 0 or extra % SEQUENCE_LENGTH_MULTIPLE != 0
        for extra in extra_seq_lengths
    ):
        raise ValueError(
            f"足す系列長は {SEQUENCE_LENGTH_MULTIPLE} の倍数の正の値を 1 つ以上指定する必要があります: "
            f"{tuple(extra_seq_lengths)}。"
        )
    if not extra_options or any(extra <= 0 for extra in extra_options):
        raise ValueError(
            f"足す候補数は正の値を 1 つ以上指定する必要があります: {tuple(extra_options)}。"
        )
    _check_limit(max_abs_error)
    for index, batch in enumerate(batches):
        seq_len = np.asarray(batch[TENSOR_INPUT_IDS]).shape[1]
        if seq_len % SEQUENCE_LENGTH_MULTIPLE != 0:
            raise ValueError(
                f"{index} 番目のバッチの系列長 {seq_len} が "
                f"{SEQUENCE_LENGTH_MULTIPLE} の倍数ではありません。"
            )
        if (np.asarray(batch[TENSOR_OP_INDICES]) == -1).all(axis=1).any():
            raise ValueError(f"{index} 番目のバッチに、有効な候補の無い行があります。")

    max_error = 0.0
    comparisons = 0
    undetectable: list[str] = []
    for batch_index, batch in enumerate(batches):
        op_indices = np.asarray(batch[TENSOR_OP_INDICES])
        num_rows, num_options = op_indices.shape
        seq_len = np.asarray(batch[TENSOR_INPUT_IDS]).shape[1]
        positions = [np.flatnonzero(row != -1) for row in op_indices]
        base = _evaluate_logits(run, batch)

        # 系列と候補のそれぞれについて、追加量ごとのパディングと、その欠陥を模す対照を作る。
        sequence_cases: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
        for extra in extra_seq_lengths:
            padded = _pad_batch(batch, extra_seq=extra)
            unmasked = padded[TENSOR_ATTENTION_MASK].copy()
            unmasked[:, seq_len:] = 1
            control = {**padded, TENSOR_ATTENTION_MASK: unmasked}
            sequence_cases.append((padded, control))
        option_cases: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
        for extra in extra_options:
            padded = _pad_batch(batch, extra_options=extra)
            exposed = padded[TENSOR_OP_INDICES].copy()
            exposed[:, num_options:] = 0
            control = {**padded, TENSOR_OP_INDICES: exposed}
            option_cases.append((padded, control))

        for cases, defect in (
            (sequence_cases, "足した系列の attention mask を 1 にしても"),
            (option_cases, "足した候補の枠を有効にしても"),
        ):
            effects = [0.0] * num_rows
            for padded, control in cases:
                actual = _evaluate_logits(run, padded)
                exposed_logits = _evaluate_logits(run, control)
                for row in range(num_rows):
                    expected = base[row, positions[row]]
                    error = _max_abs_diff(expected, actual[row, positions[row]])
                    max_error = max(max_error, error)
                    comparisons += 1
                    effect = _max_abs_diff(
                        expected, exposed_logits[row, positions[row]]
                    )
                    effects[row] = max(effects[row], effect)
            undetectable += [
                f"{batch_index} 番目のバッチの {row} 行目は、{defect}上限以上の差が無く、"
                "マスクの欠陥を見分けられません。"
                for row, effect in enumerate(effects)
                if effect < max_abs_error
            ]

        if num_rows < 2:
            continue
        for row in range(num_rows):
            actual = _evaluate_logits(run, _single_row(batch, row))
            error = _max_abs_diff(base[row, positions[row]], actual[0, positions[row]])
            max_error = max(max_error, error)
            comparisons += 1

    failures = _error_failures(max_error, max_abs_error) + undetectable
    return BehaviorCheckReport(
        num_comparisons=comparisons,
        max_abs_error=max_error,
        passed=not failures,
        failures=tuple(failures),
    )


def collect_type_switch_logits(
    run: LogitsRunner,
    tokenizer: PreTrainedTokenizerFast,
    samples: Sequence[UnifiedSample],
) -> list[np.ndarray]:
    """State ごとの型が混ざったバッチで、サンプルの順に有効な候補のロジットを集める。

    系列長は、ランタイムと同じく 4 の倍数にそろえる。

    Args:
        run (LogitsRunner): ロジットを計算する関数。
        tokenizer (PreTrainedTokenizerFast): サンプルを整形するトークナイザー。
        samples (Sequence[UnifiedSample]): 同じ State が連続するサンプル。

    Returns:
        list[np.ndarray]: サンプルの順の、有効な候補のロジット。

    Raises:
        ValueError: サンプルが空の場合、同じ State の中でトークン列が違う場合。
    """
    if not samples:
        raise ValueError("推論するサンプルがありません。")
    op_token_id = cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER))

    results: list[np.ndarray] = []
    for state, members in itertools.groupby(samples, key=lambda sample: sample.state):
        group = list(members)
        encoded = [tokenize_sample(sample, tokenizer, op_token_id) for sample in group]
        first = encoded[0]["input_ids"]
        if any(not torch.equal(item["input_ids"], first) for item in encoded):
            raise ValueError(f"同じ State の中でトークン列が違います: {state}")
        collated = jev_collate_fn(encoded, PADDING_TOKEN_ID)
        batch = {
            TENSOR_INPUT_IDS: collated[TENSOR_INPUT_IDS].numpy(),
            TENSOR_ATTENTION_MASK: collated[TENSOR_ATTENTION_MASK].numpy(),
            TENSOR_OP_INDICES: collated[TENSOR_OP_INDICES].numpy(),
            TENSOR_QUESTION_TYPE: np.array(
                [QUESTION_TYPE_IDS[sample.question_type] for sample in group],
                dtype=np.int64,
            ),
        }
        length = first.numel()
        aligned = _pad_batch(batch, extra_seq=padded_sequence_length(length) - length)
        logits = _evaluate_logits(run, aligned)
        results += [
            logits[row, : item["op_indices"].numel()].copy()
            for row, item in enumerate(encoded)
        ]
    return results


def collect_server_logits(
    query: QueryFn, samples: Sequence[UnifiedSample]
) -> list[np.ndarray]:
    """起動中のサーバーに State ごとの 1 リクエストを送り、サンプルの順に生ロジットを集める。

    Args:
        query (QueryFn): `POST /v1/systemone` を呼ぶ関数。
        samples (Sequence[UnifiedSample]): 同じ State が連続するサンプル。

    Returns:
        list[np.ndarray]: サンプルの順の生ロジット。

    Raises:
        ValueError: サンプルが空の場合。
        RuntimeError: 推論に失敗した質問か、生ロジットの無い回答がある場合。
    """
    if not samples:
        raise ValueError("推論するサンプルがありません。")
    items = [
        EvalItem(
            item_id=sample.sample_id,
            state=sample.state,
            question=_build_question(sample),
        )
        for sample in samples
    ]
    results: list[np.ndarray] = []
    for record in collect_outputs(
        query, items, batch_size=len(QUESTION_TYPE_IDS), gating=False
    ):
        if record["status"] != "ok":
            raise RuntimeError(
                f"{record['id']}: サーバーでの推論に失敗しました: {record['detail']}"
            )
        if record["logits"] is None:
            raise RuntimeError(f"{record['id']}: 回答に生ロジットがありません。")
        results.append(np.asarray(record["logits"], dtype=np.float64))
    return results


def judge_type_switch(
    samples: Sequence[UnifiedSample],
    logits_by_engine: Mapping[str, Sequence[np.ndarray]],
    max_abs_error: float = DEFAULT_BEHAVIOR_MAX_ABS_ERROR,
    decision_only_engines: Collection[str] = (),
) -> TypeSwitchReport:
    """実行系ごとのロジットが一致し、型に応じて正しい判定になることを確かめる。

    次の全てを満たす場合を合格とする。

    - `decision_only_engines` に無い実行系は、基準の実行系 (`REFERENCE_ENGINE`) とのロジットの差が上限未満。
    - どの実行系も、全サンプルに正解する。判定は最大のロジットの候補とする。
    - どの実行系も、型によって判定が変わる State がある。

    量子化後のモデルは、ロジットの値が基準と変わるため、`decision_only_engines` に指定して判定だけを確かめる。

    Args:
        samples (Sequence[UnifiedSample]): 人工タスクのサンプル。State ごとに 3 つの型を 1 件ずつ持つ。
        logits_by_engine (Mapping[str, Sequence[np.ndarray]]): 実行系の名前と、サンプルの順のロジット。
            基準の実行系と、比べる実行系を 1 つ以上含める。
        max_abs_error (float): 差の上限。この値未満を合格とする。
        decision_only_engines (Collection[str]): ロジットの差を合否に使わない実行系の名前。
            差は結果の `max_abs_error` に記録する。

    Returns:
        TypeSwitchReport: 実行系ごとの結果と合否。

    Raises:
        ValueError: サンプルが空の場合、State ごとの型が揃わない場合、型によって正解が変わる State が無い場合、
            基準か比べる実行系が無い場合、ロジットの数か形がサンプルと合わない場合、上限が正でない場合、
            `decision_only_engines` に基準の実行系か、`logits_by_engine` に無い名前がある場合。
    """
    _check_limit(max_abs_error)
    if not samples:
        raise ValueError("判定するサンプルがありません。")
    if REFERENCE_ENGINE not in logits_by_engine or len(logits_by_engine) < 2:
        raise ValueError(
            f"基準の実行系 ({REFERENCE_ENGINE}) と、比べる実行系を 1 つ以上指定する必要があります: "
            f"{list(logits_by_engine)}。"
        )
    if REFERENCE_ENGINE in decision_only_engines:
        raise ValueError(
            f"基準の実行系は、判定だけを確かめる実行系に指定できません: {REFERENCE_ENGINE}。"
        )
    unknown = sorted(set(decision_only_engines) - set(logits_by_engine))
    if unknown:
        raise ValueError(f"ロジットの無い実行系が指定されています: {unknown}。")
    labels = [_option_keys(sample).index(sample.target) for sample in samples]
    states: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        states.setdefault(sample.state, []).append(index)
    for state, indices in states.items():
        types = sorted(QUESTION_TYPE_IDS[samples[i].question_type] for i in indices)
        if types != sorted(QUESTION_TYPE_IDS.values()):
            raise ValueError(f"State に 3 つの型が 1 件ずつ揃っていません: {state}")
    if all(len({labels[i] for i in indices}) == 1 for indices in states.values()):
        raise ValueError("型によって正解が変わる State がありません。")
    for engine, logits in logits_by_engine.items():
        if len(logits) != len(samples):
            raise ValueError(
                f"{engine} のロジットの数 {len(logits)} が、サンプル数 {len(samples)} と違います。"
            )
        for sample, row in zip(samples, logits, strict=True):
            if np.shape(row) != (len(_option_keys(sample)),):
                raise ValueError(
                    f"{engine} の {sample.sample_id} のロジットの形が候補数と違います: {np.shape(row)}。"
                )

    reference = logits_by_engine[REFERENCE_ENGINE]
    reports: list[TypeSwitchEngineReport] = []
    failures: list[str] = []
    for engine, logits in logits_by_engine.items():
        max_error = max(
            _max_abs_diff(expected, actual)
            for expected, actual in zip(reference, logits, strict=True)
        )
        # 非有限値を含むロジットは、判定できないため不正解とする。
        decisions = [
            int(np.argmax(row)) if np.isfinite(row).all() else -1 for row in logits
        ]
        accuracy = sum(
            decision == label for decision, label in zip(decisions, labels, strict=True)
        ) / len(samples)
        dependent = sum(
            len({decisions[i] for i in indices}) > 1 for indices in states.values()
        )
        reports.append(
            TypeSwitchEngineReport(
                engine=engine,
                accuracy=accuracy,
                max_abs_error=max_error,
                type_dependent_states=dependent,
            )
        )
        if engine not in decision_only_engines:
            failures += [
                f"{engine}: {failure}"
                for failure in _error_failures(max_error, max_abs_error)
            ]
        if accuracy < 1.0:
            failures.append(f"{engine}: 正解率が {accuracy:.4f} で、1 に達しません。")
        if dependent == 0:
            failures.append(f"{engine}: 型によって判定が変わる State がありません。")
    return TypeSwitchReport(
        engines=tuple(reports), passed=not failures, failures=tuple(failures)
    )


def audit_graphs(
    model: JevDecisionModel, fp32_path: Path | str, quantized: QuantizedModel
) -> tuple[bool, list[str]]:
    """FP32 と量子化後のグラフを監査し、合否と結果の行を返す。

    量子化後のグラフは、型の入力、版、ヘッドの重みに加えて、
    量子化の対象と除外が記録どおりに反映されていることを調べる。

    Args:
        model (JevDecisionModel): エクスポート元のモデル。
        fp32_path (Path | str): 量子化前の ONNX のパス。
        quantized (QuantizedModel): `fp32_path` を量子化した結果。

    Returns:
        tuple[bool, list[str]]: 全て違反が無ければ True と、`audit/fp32` と `audit/int8` の結果の行。

    Raises:
        ValueError: グラフの接続をたどれない場合。
    """
    fp32_proto = onnx.load_model(str(fp32_path))
    int8_proto = onnx.load_model(str(quantized.output_path))
    head = model.decision_head
    audits = {
        "fp32": audit_exported_graph(fp32_proto, head),
        "int8": audit_exported_graph(int8_proto, head)
        + audit_quantized_graph(
            fp32_proto,
            int8_proto,
            head,
            quantized.excluded_nodes,
            quantized.quantized_nodes,
        ),
    }
    lines: list[str] = []
    for name, violations in audits.items():
        lines.append(f"audit/{name}: {format_verdict(not violations)}")
        lines += [f"  - {violation}" for violation in violations]
    return not any(audits.values()), lines


def _run_gate(
    output_dir: Path,
    server_bin: Path | None,
    port: int,
    seed: int,
    report_only_int8_padding: bool,
) -> tuple[bool, list[str]]:
    """学習、エクスポート、3 つの確認を順に実行し、合否と結果の行を返す。"""
    onnx_int8, rust_int8 = QUANTIZED_ENGINES
    samples = build_type_switch_samples()
    tokenizer = build_type_switch_tokenizer(samples)
    model = build_tiny_decision_model(vocab_size=len(tokenizer), seed=seed)
    overfit = overfit_type_switch(model, tokenizer, samples, OverfitSettings(seed=seed))
    summary = (
        f"overfit: {format_verdict(overfit.converged)} (ステップ {overfit.steps}、"
        f"正解率 {overfit.accuracy:.4f}、正解の確率の最小 {overfit.min_correct_probability:.4f})"
    )
    lines = [summary]
    if not overfit.converged:
        return False, lines

    bundle_dir = output_dir / FP32_BUNDLE_DIR_NAME
    fp32 = export_onnx_model(model, bundle_dir / "model.onnx")
    create_artifact_bundle(bundle_dir, fp32, tokenizer, model.backbone)
    quantized = quantize_onnx_model(
        fp32, output_dir / INT8_BUNDLE_DIR_NAME / "model.onnx"
    )
    int8 = quantized.output_path
    int8_dir = int8.parent
    create_artifact_bundle(int8_dir, int8, tokenizer, model.backbone)
    # INT8 化が 0 件のモデルは FP32 と同じ計算になり、量子化後の振る舞いを確かめたことにならない。
    passed = bool(quantized.quantized_nodes)
    lines.append(
        f"quantize: {format_verdict(passed)} (INT8 化したノード {len(quantized.quantized_nodes)})"
    )
    audit_passed, audit_lines = audit_graphs(model, fp32, quantized)
    passed = passed and audit_passed
    lines += audit_lines

    runners = {
        "pytorch": torch_logits_runner(model),
        "fp32": onnx_logits_runner(fp32),
        "int8": onnx_logits_runner(int8),
    }
    batches = [
        build_mixed_type_batch(rows, vocab_size=len(tokenizer), seed=seed + index)
        for index, rows in enumerate(DEFAULT_MIXED_BATCHES)
    ]
    checks = (
        ("permutation", check_permutation_equivariance),
        ("padding", check_padding_invariance),
    )
    for check_name, check in checks:
        for engine, run in runners.items():
            report = check(run, batches)
            report_only = report_only_int8_padding and (check_name, engine) == (
                "padding",
                "int8",
            )
            passed = passed and (report.passed or report_only)
            note = " (合否に使わない)" if report_only else ""
            lines.append(
                f"{check_name}/{engine}: {format_verdict(report.passed)} "
                f"(比較 {report.num_comparisons} 行、最大差 {report.max_abs_error:.3e}){note}"
            )
            lines += [f"  - {failure}" for failure in report.failures]

    # 学習に使う並びは型の番号が行の位置と一致するため、推論の並びは入れ替える。
    switch_samples = permute_question_type_order(samples)
    engines = (
        (REFERENCE_ENGINE, "pytorch"),
        ("onnx", "fp32"),
        (onnx_int8, "int8"),
    )
    logits = {
        engine: collect_type_switch_logits(runners[name], tokenizer, switch_samples)
        for engine, name in engines
    }
    if server_bin is not None:
        # 時刻の行が State に付くと、PyTorch と ONNX の入力と違うため、付加を止める。
        settings = ReferenceTimeSettings(
            reference_time=None, attach_reference_time=False
        )
        # FP32 と量子化後のバンドルを、1 つずつ同じポートで読ませる。
        servers = (
            ("rust", bundle_dir, "server.log"),
            (rust_int8, int8_dir, "server_int8.log"),
        )
        for engine, model_dir, log_name in servers:
            with managed_server(
                server_bin,
                model_dir,
                port,
                output_dir / log_name,
                settings=settings,
            ) as base_url:
                query = http_query_fn(base_url, DEFAULT_TIMEOUT_SEC)
                logits[engine] = collect_server_logits(query, switch_samples)
    decision_only = [name for name in QUANTIZED_ENGINES if name in logits]
    type_switch = judge_type_switch(
        switch_samples, logits, decision_only_engines=decision_only
    )
    passed = passed and type_switch.passed
    for engine_report in type_switch.engines:
        note = " (合否に使わない)" if engine_report.engine in decision_only else ""
        lines.append(
            f"type_switch/{engine_report.engine}: 正解率 {engine_report.accuracy:.4f}、"
            f"基準との最大差 {engine_report.max_abs_error:.3e}{note}、"
            f"型で判定が変わる State {engine_report.type_dependent_states}"
        )
    lines.append(f"type_switch: {format_verdict(type_switch.passed)}")
    lines += [f"  - {failure}" for failure in type_switch.failures]
    if server_bin is None:
        lines.append("注意: Rust のサーバーは未確認 (--skip-server)。")
    return passed, lines


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="小さなモデルを書き出し、グラフの監査と、データに依存しない振る舞い (置換同変性、パディングの不変性、型の切り替え) を確かめる。"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="モデルと結果の出力先。空でないディレクトリは指定できない。",
    )
    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument("--server-bin", type=Path, help="`sokuto` の実行ファイル。")
    server.add_argument(
        "--skip-server",
        action="store_true",
        help="Rust のサーバーとの比較を省く。",
    )
    parser.add_argument(
        "--report-only-int8-padding",
        action="store_true",
        help="量子化後のモデルのパディングの確認を合否に使わず、結果にだけ残す。"
        "動的 INT8 のパディングの不変性が成り立たない CPU (x86) で使う。",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument(
        "--seed", type=int, default=42, help="学習と入力の乱数のシード。"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """人工タスクを過学習させて書き出し、監査と 3 つの確認を実行する。不合格なら終了コード 1 で終わる。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = _parse_args(argv)
    output_dir: Path = args.output_dir
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        exit_usage_error(f"出力先が空ではありません: {output_dir}。")
    # `./sokuto` の指定は文字列にすると `sokuto` になり、`PATH` から探されるため、絶対パスにする。
    server_bin: Path | None = (
        None if args.server_bin is None else args.server_bin.resolve()
    )
    if server_bin is not None and not server_bin.is_file():
        exit_usage_error(f"サーバーの実行ファイルがありません: {server_bin}。")
    output_dir.mkdir(parents=True, exist_ok=True)

    passed, lines = _run_gate(
        output_dir, server_bin, args.port, args.seed, args.report_only_int8_padding
    )
    lines.append(f"総合判定: {format_verdict(passed)}")
    report = "\n".join(lines) + "\n"
    (output_dir / "report.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    if not passed:
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
