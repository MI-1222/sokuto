"""学習ループの検証値を、書き出したモデル (FP32 と INT8 の ONNX) で同じ手順で再現して比べる道具。

比較は 3 段階で行う。

    1. 学習時の設定から検証データを作り直し、チェックポイントを読み直して `SFTTrainer.evaluate` を
       実行する。結果が、チェックポイントに記録された検証値 (`metrics.json`) と一致することを確かめる。
       さらに、以降の段階で使う集計 (`collect_stage_metrics`) が、`evaluate` の値と一致することも確かめる。
       どちらかが一致しない場合は、書き出しと量子化の差を論じられないため、ONNX の段階へ進まない。
    2. PyTorch のロジットを、`collect_stage_metrics` で集計する。
    3. 同じバッチを、学習時と同じトークン列のまま ONNX へ直接入れ、同じ集計を行う。
       `op_indices` の無効な枠は -1 にし、系列長はサーバーと同じ 4 の倍数にそろえる。

指標の定義は、検証の分布指標 (`training.sft.validation_metrics`) と同じである。
件数の少ない型では、ECE の区間の数を件数に合わせて決める。
サーバーの HTTP 経路は通らない (State への基準時刻の付加など、入力の組み立ての差を含めないため)。
"""

import argparse
import json
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from export.behavior_gate import onnx_logits_runner
from export.run_export import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    load_model_from_checkpoint,
)
from export.sequence_padding import PADDING_TOKEN_ID, padded_sequence_length
from models.decision_head import build_question_type_ids
from training.sft.config import SFTConfig
from training.sft.metrics import MetricsTracker
from training.sft.trainer import SFTTrainer
from training.sft.validation_metrics import ValidationSampleCollector

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE: float = 1.0e-4
"""学習時の検証値との一致で許す、指標の絶対誤差。

`metrics.json` の正解率などは小数点以下 4 桁に丸められているため、丸めの幅 (5e-5) を超える値にする。
"""

IGNORED_METRIC_PREFIXES: tuple[str, ...] = ("position_bias",)
"""学習時の検証値との比較から除く指標の接頭辞。選択肢の並べ替えを伴う評価で、ロジットから集計できない。"""

TORCH_STAGE_NAME: str = "torch"
"""PyTorch で読み直したモデルの段階の名前。"""


_REQUIRED_BATCH_KEYS: tuple[str, ...] = (
    TENSOR_INPUT_IDS,
    TENSOR_ATTENTION_MASK,
    TENSOR_OP_INDICES,
    "op_mask",
    "question_types",
)
"""`build_onnx_inputs` が必要とするバッチのキー。"""

_REPORT_KEY_ORDER: tuple[str, ...] = (
    "accuracy",
    "composite_metric",
    "choice_accuracy",
    "choice_total",
    "choice_ece",
    "score_accuracy",
    "score_total",
    "score_mae",
    "score_mae_normalized",
    "score_normalized_rps",
    "score_qwk",
    "score_ece",
    "noul_accuracy",
    "noul_total",
    "noul_auc",
    "noul_ece",
)
"""表に出す指標の順。ここに無い指標は、名前の昇順で後ろに続ける。"""


def _is_number(value: Any) -> bool:
    """真偽値を除く数値なら真。"""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _numeric_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """数値の指標だけを、浮動小数点にして取り出す。"""
    return {key: float(value) for key, value in metrics.items() if _is_number(value)}


def _is_count_key(key: str) -> bool:
    """件数を表す指標 (`*_total`、`total_samples`) なら真。表では整数で出し、差は出さない。"""
    return key.endswith("_total") or key == "total_samples"


def _json_safe(value: Any) -> Any:
    """JSON に書き出せる形にする。有限でない浮動小数点 (NaN、無限大) は None にする。"""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _as_numpy(value: Any) -> np.ndarray:
    """テンソルまたは配列を、CPU 上の NumPy 配列にする。"""
    return torch.as_tensor(value).detach().cpu().numpy()


def _valid_probabilities(logits: np.ndarray, op_mask: np.ndarray) -> np.ndarray:
    """有効候補だけの softmax を float64 で求める。無効候補の確率は 0。"""
    masked = np.where(op_mask, logits.astype(np.float64), -np.inf)
    shifted = masked - masked.max(axis=1, keepdims=True)
    weights = np.where(op_mask, np.exp(shifted), 0.0)
    return weights / weights.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class MetricCheck:
    """2 つの指標の組が一致するかの検査結果。

    Attributes:
        compared_keys (tuple[str, ...]): 比較した指標の名前 (昇順)。
        mismatches (tuple[str, ...]): 許容誤差を超えた指標の説明。共通の指標が無い場合は、その旨の説明。
    """

    compared_keys: tuple[str, ...]
    mismatches: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """不一致が 1 件も無ければ真。"""
        return not self.mismatches


@dataclass(frozen=True)
class TrainLoopParityReport:
    """学習ループの検証値と、書き出したモデルの評価値の比較結果。

    Attributes:
        recorded_check (MetricCheck): チェックポイントの記録と、読み直した `evaluate` の比較。
        collection_check (MetricCheck): 読み直した `evaluate` と、共通の集計 (PyTorch) の比較。
        reloaded (dict[str, float]): 読み直した `evaluate` の指標。
        stages (dict[str, dict[str, float]]): 段階ごとの指標。`torch` と、ONNX の段階の名前。
            ONNX の段階は、再現できなかった場合は含まない。
        differences (dict[str, dict[str, float]]): 段階どうしの指標の差 (比べる側 − 基準)。
            キーは `<段階>_vs_<基準の段階>`。
        probability_differences (dict[str, dict[str, float]]): 段階どうしの確率の差。
            キーは `differences` と同じで、値は `mean_row_max` と `max`。
    """

    recorded_check: MetricCheck
    collection_check: MetricCheck
    reloaded: dict[str, float]
    stages: dict[str, dict[str, float]]
    differences: dict[str, dict[str, float]]
    probability_differences: dict[str, dict[str, float]]

    @property
    def reproduced(self) -> bool:
        """学習ループの検証値を再現できていれば真 (ONNX の比較が意味を持つ条件)。"""
        return self.recorded_check.passed and self.collection_check.passed

    def to_dict(self) -> dict[str, Any]:
        """JSON に書き出せる辞書にする。"""

        def check_dict(check: MetricCheck) -> dict[str, Any]:
            return {
                "passed": check.passed,
                "compared_keys": list(check.compared_keys),
                "mismatches": list(check.mismatches),
            }

        return _json_safe(
            {
                "reproduced": self.reproduced,
                "recorded_check": check_dict(self.recorded_check),
                "collection_check": check_dict(self.collection_check),
                "reloaded": self.reloaded,
                "stages": self.stages,
                "differences": self.differences,
                "probability_differences": self.probability_differences,
            }
        )


def build_onnx_inputs(batch: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """検証のバッチを、ランタイムと同じ形の ONNX の入力にする。

    系列長は 4 の倍数に切り上げ、足す位置は ID 3、attention mask 0 とする。
    `op_indices` は、`op_mask` が偽の枠を -1 にする。型の番号は、バッチの行ごとの質問種別から決める。
    入力のテンソルは変更しない。

    Args:
        batch (Mapping[str, Any]): `input_ids`、`attention_mask` `[batch_size, seq_len]`、
            `op_indices`、`op_mask` `[batch_size, num_options]`、`question_types` (行ごとの文字列) を持つバッチ。

    Returns:
        dict[str, np.ndarray]: `input_ids`、`attention_mask`、`op_indices`、`question_type` (すべて int64)。

    Raises:
        ValueError: 必要なキーが無い場合、形が合わない場合、質問種別の件数が行数と違う場合、
            または質問種別が `choice`、`score`、`noul` のいずれでもない場合。
    """
    missing = [key for key in _REQUIRED_BATCH_KEYS if key not in batch]
    if missing:
        raise ValueError(f"バッチに必要なキーがありません: {', '.join(missing)}。")
    input_ids = _as_numpy(batch[TENSOR_INPUT_IDS]).astype(np.int64)
    attention_mask = _as_numpy(batch[TENSOR_ATTENTION_MASK]).astype(np.int64)
    op_indices = _as_numpy(batch[TENSOR_OP_INDICES]).astype(np.int64)
    op_mask = _as_numpy(batch["op_mask"]).astype(bool)
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError(
            "input_ids と attention_mask は同じ形の 2 次元である必要があります: "
            f"{input_ids.shape} と {attention_mask.shape}。"
        )
    if op_indices.ndim != 2 or op_mask.shape != op_indices.shape:
        raise ValueError(
            "op_indices と op_mask は同じ形の 2 次元である必要があります: "
            f"{op_indices.shape} と {op_mask.shape}。"
        )
    batch_size, seq_len = input_ids.shape
    if op_indices.shape[0] != batch_size:
        raise ValueError(
            f"input_ids と op_indices の行数が違います: {batch_size} と {op_indices.shape[0]}。"
        )
    extra = padded_sequence_length(seq_len) - seq_len
    padding = ((0, 0), (0, extra))
    question_type = build_question_type_ids(
        list(batch["question_types"]), batch_size, torch.device("cpu")
    )
    return {
        TENSOR_INPUT_IDS: np.pad(input_ids, padding, constant_values=PADDING_TOKEN_ID),
        TENSOR_ATTENTION_MASK: np.pad(attention_mask, padding),
        TENSOR_OP_INDICES: np.where(op_mask, op_indices, -1).astype(np.int64),
        TENSOR_QUESTION_TYPE: question_type.numpy().astype(np.int64),
    }


def collect_stage_metrics(
    logits: Sequence[np.ndarray], batches: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    """バッチごとのロジットから、検証の指標を集計する。

    `MetricsTracker` の指標 (損失を除く) と、`ValidationSampleCollector` の分布指標を、
    学習ループの検証 (`SFTTrainer.evaluate`) と同じ手順で求める。

    Args:
        logits (Sequence[np.ndarray]): バッチごとのロジット `[batch_size, num_options]`。
        batches (Sequence[Mapping[str, Any]]): `labels`、`op_mask`、`question_types`、`is_negatives` を持つバッチ。

    Returns:
        dict[str, float]: 指標の名前と値。損失 (`loss`) は含まない。

    Raises:
        ValueError: バッチが空の場合、ロジットとバッチの数が違う場合、
            またはロジットの形が `op_mask` と合わない場合。
    """
    if not batches:
        raise ValueError("バッチが空です。")
    if len(logits) != len(batches):
        raise ValueError(
            f"ロジットの数とバッチの数が違います: {len(logits)} と {len(batches)}。"
        )
    tracker = MetricsTracker()
    collector = ValidationSampleCollector()
    for index, (array, batch) in enumerate(zip(logits, batches, strict=True)):
        tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))
        op_mask = batch["op_mask"]
        if tensor.shape != op_mask.shape:
            raise ValueError(
                f"{index} 番目のバッチのロジットの形が op_mask と違います: "
                f"{tuple(tensor.shape)} と {tuple(op_mask.shape)}。"
            )
        tracker.update(
            loss=0.0,
            logits=tensor,
            labels=batch["labels"],
            op_mask=op_mask,
            question_types=batch["question_types"],
            is_negatives=batch["is_negatives"],
        )
        collector.add(
            logits=tensor,
            labels=batch["labels"],
            op_mask=op_mask,
            question_types=batch["question_types"],
        )
    metrics = _numeric_metrics(tracker.compute())
    metrics.pop("loss", None)
    metrics.update(_numeric_metrics(collector.compute()))
    return metrics


def compare_metrics(
    reference: Mapping[str, float], other: Mapping[str, float]
) -> dict[str, float]:
    """2 つの指標の組の差 (`other` − `reference`) を、共通の指標について求める。

    片方にしか無い指標は含めない。

    Args:
        reference (Mapping[str, float]): 基準の指標。
        other (Mapping[str, float]): 比べる指標。

    Returns:
        dict[str, float]: 共通の指標の名前と、差。
    """
    return {
        key: float(other[key]) - float(value)
        for key, value in reference.items()
        if key in other
    }


def find_metric_mismatches(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    tolerance: float = DEFAULT_TOLERANCE,
) -> MetricCheck:
    """2 つの指標の組が、許容誤差の範囲で一致するかを調べる。

    共通の数値の指標だけを比べる。`IGNORED_METRIC_PREFIXES` で始まる指標と、真偽値と数値でない値は除く。
    差が許容誤差ちょうどの場合は一致とする。両方が NaN の指標は一致、片方だけが NaN の指標は不一致とする。
    比べられる指標が 1 つも無い場合は、一致と見なさない。

    Args:
        expected (Mapping[str, Any]): 基準の指標。
        actual (Mapping[str, Any]): 比べる指標。
        tolerance (float): 許容する絶対誤差。

    Returns:
        MetricCheck: 比較した指標の名前と、不一致の説明。

    Raises:
        ValueError: 許容誤差が負の場合。
    """
    if tolerance < 0:
        raise ValueError(f"許容誤差は 0 以上である必要があります: {tolerance}。")
    keys = sorted(
        key
        for key, value in expected.items()
        if key in actual
        and not key.startswith(IGNORED_METRIC_PREFIXES)
        and _is_number(value)
        and _is_number(actual[key])
    )
    if not keys:
        return MetricCheck((), ("比較できる共通の指標がありません。",))
    mismatches: list[str] = []
    for key in keys:
        left = float(expected[key])
        right = float(actual[key])
        if left == right or (math.isnan(left) and math.isnan(right)):
            continue
        difference = abs(left - right)
        if math.isnan(difference) or difference > tolerance:
            mismatches.append(
                f"{key}: 基準 {left:.6g}、比較 {right:.6g} (差 {difference:.3g}、許容 {tolerance:.3g})。"
            )
    return MetricCheck(tuple(keys), tuple(mismatches))


def probability_differences(
    reference: Sequence[np.ndarray],
    other: Sequence[np.ndarray],
    batches: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """2 組のロジットから、行ごとの確率の差の最大値を求め、平均と最大をまとめる。

    確率は、有効候補だけの softmax である。無効候補の値は影響しない。

    Args:
        reference (Sequence[np.ndarray]): 基準のロジット `[batch_size, num_options]` (バッチごと)。
        other (Sequence[np.ndarray]): 比べるロジット。
        batches (Sequence[Mapping[str, Any]]): `op_mask` を持つバッチ。

    Returns:
        dict[str, float]: `mean_row_max` (行ごとの最大差の平均) と `max` (全体の最大差)。

    Raises:
        ValueError: バッチが空の場合、組の数が違う場合、またはロジットの形が `op_mask` と合わない場合。
    """
    if not batches:
        raise ValueError("バッチが空です。")
    if not (len(reference) == len(other) == len(batches)):
        raise ValueError(
            "ロジットの組の数とバッチの数が違います: "
            f"{len(reference)}、{len(other)}、{len(batches)}。"
        )
    row_maxima: list[np.ndarray] = []
    for index, (left, right, batch) in enumerate(
        zip(reference, other, batches, strict=True)
    ):
        op_mask = _as_numpy(batch["op_mask"]).astype(bool)
        if left.shape != op_mask.shape or right.shape != op_mask.shape:
            raise ValueError(
                f"{index} 番目のバッチのロジットの形が op_mask と違います: "
                f"{left.shape}、{right.shape}、{op_mask.shape}。"
            )
        has_option = op_mask.any(axis=1)
        if not has_option.any():
            continue
        # 有効候補が無い行は、確率が定義できないため、行ごと除いてから求める。
        rows = op_mask[has_option]
        difference = np.abs(
            _valid_probabilities(left[has_option], rows)
            - _valid_probabilities(right[has_option], rows)
        )
        row_maxima.append(difference.max(axis=1))
    if not row_maxima:
        raise ValueError("有効候補を持つ行がありません。")
    maxima = np.concatenate(row_maxima)
    return {"mean_row_max": float(maxima.mean()), "max": float(maxima.max())}


def run_torch_logits(
    model: nn.Module,
    batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    autocast: Callable[[], AbstractContextManager[Any]],
) -> list[np.ndarray]:
    """PyTorch のモデルで、バッチごとのロジットを float32 の配列として求める。

    `SFTTrainer.evaluate` と同じ引数 (`input_ids`、`attention_mask`、`op_indices`、`op_mask`、
    `question_type`) でモデルを呼ぶ。モデルは評価モードにし、勾配は計算しない。

    Args:
        model (nn.Module): 決定モデル。
        batches (Sequence[Mapping[str, Any]]): 検証のバッチ。
        device (torch.device): 計算するデバイス。モデルはこのデバイスにある前提とする。
        autocast (Callable[[], AbstractContextManager[Any]]): 順伝播を囲む文脈の生成関数 (混合精度)。

    Returns:
        list[np.ndarray]: バッチごとのロジット `[batch_size, num_options]` (float32)。
    """
    model.eval()
    results: list[np.ndarray] = []
    with torch.no_grad():
        for batch in batches:
            with autocast():
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    op_indices=batch["op_indices"].to(device),
                    op_mask=batch["op_mask"].to(device),
                    question_type=batch.get("question_types"),
                )
            results.append(logits.detach().float().cpu().numpy())
    return results


def run_onnx_logits(
    onnx_path: Path | str, batches: Sequence[Mapping[str, Any]]
) -> list[np.ndarray]:
    """ONNX Runtime (CPU) で、バッチごとのロジットを求める。

    入力は `build_onnx_inputs` で作る。出力の `logits` は、系列長をそろえても候補の幅が変わらない。

    Args:
        onnx_path (Path | str): FP32 か量子化後の ONNX のパス。
        batches (Sequence[Mapping[str, Any]]): 検証のバッチ。

    Returns:
        list[np.ndarray]: バッチごとのロジット `[batch_size, num_options]`。

    Raises:
        FileNotFoundError: `onnx_path` が無い場合。
    """
    run = onnx_logits_runner(onnx_path)
    return [
        np.asarray(run(build_onnx_inputs(batch)), dtype=np.float32) for batch in batches
    ]


def run_train_loop_parity(
    trainer: SFTTrainer,
    model: nn.Module,
    batches: Sequence[Mapping[str, Any]],
    recorded: Mapping[str, Any],
    onnx_models: Mapping[str, Path | str],
    device: torch.device | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> TrainLoopParityReport:
    """学習ループの検証値を再現し、書き出したモデルと同じ手順で比べる。

    手順は、モジュールの docstring の 3 段階である。学習ループの検証値を再現できない場合は、
    ONNX の段階を実行せずに戻す。ONNX の段階の名前は `onnx_models` のキーで、最初のものを基準に、
    後続の段階との差も求める。

    Args:
        trainer (SFTTrainer): 学習時の設定で作ったトレーナー。`evaluate` と混合精度の文脈に使う。
        model (nn.Module): チェックポイントから読み直したモデル。`device` へ移す。
        batches (Sequence[Mapping[str, Any]]): 学習時と同じ手順で作り直した検証のバッチ。
        recorded (Mapping[str, Any]): チェックポイントに記録された検証値 (`metrics.json`)。
        onnx_models (Mapping[str, Path | str]): 段階の名前と ONNX のパス。
        device (torch.device | None): PyTorch の計算先。None ならトレーナーの Accelerate のデバイス。
        tolerance (float): 学習時の検証値との一致で許す絶対誤差。

    Returns:
        TrainLoopParityReport: 比較結果。

    Raises:
        ValueError: `batches` が空の場合、または `onnx_models` の名前が `torch` と重なる場合。
        FileNotFoundError: ONNX のパスが無い場合 (再現できた場合に限る)。
    """
    if not batches:
        raise ValueError("検証のバッチが空です。")
    if TORCH_STAGE_NAME in onnx_models:
        raise ValueError(
            f"ONNX の段階の名前に '{TORCH_STAGE_NAME}' は使えません (PyTorch の段階の名前です)。"
        )
    target = device if device is not None else trainer.accelerator.device
    model.to(target)
    autocast = trainer.accelerator.autocast

    # 学習ループの検証は、混合精度の文脈の中で行われる。同じ文脈で再評価する。
    with autocast():
        reloaded = _numeric_metrics(
            trainer.evaluate(model, cast("DataLoader[dict[str, Any]]", batches))
        )
    recorded_check = find_metric_mismatches(recorded, reloaded, tolerance)

    torch_logits = run_torch_logits(model, batches, target, autocast)
    torch_metrics = collect_stage_metrics(torch_logits, batches)
    collection_check = find_metric_mismatches(reloaded, torch_metrics, tolerance)

    stages: dict[str, dict[str, float]] = {TORCH_STAGE_NAME: torch_metrics}
    differences: dict[str, dict[str, float]] = {}
    probabilities: dict[str, dict[str, float]] = {}
    if recorded_check.passed and collection_check.passed:
        logits_by_stage: dict[str, list[np.ndarray]] = {TORCH_STAGE_NAME: torch_logits}
        first_onnx: str | None = None
        for name, path in onnx_models.items():
            logits = run_onnx_logits(path, batches)
            logits_by_stage[name] = logits
            stages[name] = collect_stage_metrics(logits, batches)
            bases = (
                [TORCH_STAGE_NAME]
                if first_onnx is None
                else [TORCH_STAGE_NAME, first_onnx]
            )
            for base in bases:
                key = f"{name}_vs_{base}"
                differences[key] = compare_metrics(stages[base], stages[name])
                probabilities[key] = probability_differences(
                    logits_by_stage[base], logits, batches
                )
            if first_onnx is None:
                first_onnx = name
    return TrainLoopParityReport(
        recorded_check=recorded_check,
        collection_check=collection_check,
        reloaded=reloaded,
        stages=stages,
        differences=differences,
        probability_differences=probabilities,
    )


def load_parity_config(config_path: Path | str, output_dir: Path | str) -> SFTConfig:
    """学習時の設定を読み、検証の再現に合わせて書き換える。

    検証のバッチには影響しない設定だけを変える。長さ順のバッチ化は、訓練のバッチの作り方で、
    検証のバッチは変わらないため無効にする (トークン長を数える時間を省く)。
    位置バイアスの評価は、ロジットからは集計できないため無効にする。
    出力先は、`output_dir` の下の `trainer` に置き換える。

    Args:
        config_path (Path | str): 学習時の設定 (JSON)。
        output_dir (Path | str): 道具の出力先。

    Returns:
        SFTConfig: 書き換えた設定。
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"設定のファイルが見つかりません: {path}。")
    config = SFTConfig.from_json(path)
    return replace(
        config,
        length_grouping=False,
        evaluate_position_bias=False,
        output_dir=str(Path(output_dir) / "trainer"),
    )


def rebuild_validation_batches(trainer: SFTTrainer) -> list[dict[str, Any]]:
    """学習時と同じ手順で検証データを作り直し、検証のバッチを全て取り出す。

    `SFTTrainer.prepare_data` が、訓練のサンプルを先に読み、その後に検証のサンプルを読む。
    この順が、変換器の乱数の状態を学習時とそろえる。訓練の `DataLoader` は反復しない。

    Args:
        trainer (SFTTrainer): 学習時の設定で作ったトレーナー。

    Returns:
        list[dict[str, Any]]: 検証のバッチ (シャッフルなし、学習時のバッチサイズ)。
    """
    _, validation_loader, _ = trainer.prepare_data()
    return list(validation_loader)


def format_report(report: TrainLoopParityReport) -> str:
    """比較結果を、人が読む表にする。

    Args:
        report (TrainLoopParityReport): 比較結果。

    Returns:
        str: 再現の可否と、段階ごとの主な指標の表。
    """
    lines: list[str] = []
    if report.reproduced:
        lines.append(
            "学習ループの検証値の再現: 成功 "
            f"(記録との比較 {len(report.recorded_check.compared_keys)} 件、"
            f"集計との比較 {len(report.collection_check.compared_keys)} 件)。"
        )
    else:
        lines.append("学習ループの検証値の再現: 失敗。")
        lines.extend(
            f"  記録との不一致: {line}" for line in report.recorded_check.mismatches
        )
        lines.extend(
            f"  集計との不一致: {line}" for line in report.collection_check.mismatches
        )
        lines.append("ONNX の段階は、再現できなかったため実行していません。")

    stage_names = list(report.stages)
    keys = {key for metrics in report.stages.values() for key in metrics}
    ordered = [key for key in _REPORT_KEY_ORDER if key in keys]
    ordered += sorted(keys - set(ordered))

    def render(key: str, value: float | None, signed: bool = False) -> str:
        if value is None:
            return "-"
        if _is_count_key(key) and not signed:
            return f"{value:.0f}"
        return f"{value:+.4f}" if signed else f"{value:.4f}"

    width = max([len(key) for key in ordered] + [4])
    column = max([len(name) for name in stage_names] + [10])
    lines.append("")
    lines.append(
        f"{'指標':<{width}}  " + "  ".join(f"{name:>{column}}" for name in stage_names)
    )
    for key in ordered:
        cells = [render(key, report.stages[name].get(key)) for name in stage_names]
        lines.append(
            f"{key:<{width}}  " + "  ".join(f"{cell:>{column}}" for cell in cells)
        )

    for pair, difference in report.differences.items():
        lines.append("")
        lines.append(f"差 ({pair.replace('_vs_', ' − ')})")
        for key in ordered:
            if key in difference and not _is_count_key(key):
                lines.append(
                    f"  {key:<{width}}  {render(key, difference[key], signed=True):>{column}}"
                )
        probability = report.probability_differences.get(pair)
        if probability is not None:
            lines.append(
                f"  確率の差 (行ごとの最大): 平均 {probability['mean_row_max']:.3e}、"
                f"最大 {probability['max']:.3e}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """コマンドラインから、学習ループの検証値と書き出したモデルの評価値を比べる。

    Args:
        argv (Sequence[str] | None): 引数。None なら `sys.argv[1:]`。

    Returns:
        int: 終了コード (`common.exit_codes`)。学習ループの検証値を再現できた場合は 0、できなかった場合は 1。
    """
    parser = argparse.ArgumentParser(
        description="学習ループの検証値を、書き出したモデル (FP32 と INT8 の ONNX) で再現して比べる。"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="チェックポイントのディレクトリ (model.pt と metrics.json を持つ)。",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="学習時の設定 (JSON)。省略時は、チェックポイントの config.json、無ければ親の config.json。",
    )
    parser.add_argument(
        "--fp32-dir",
        type=Path,
        default=None,
        help="FP32 の model.onnx のディレクトリ。",
    )
    parser.add_argument(
        "--int8-dir",
        type=Path,
        default=None,
        help="INT8 の model.onnx のディレクトリ。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="結果の出力先。既に存在する場合は上書きせず、エラーにする。",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=(
            "PyTorch の計算先 (例: cpu、mps)。省略時は、学習時と同じく Accelerate が選ぶデバイス。"
            "混合精度 (bf16 など) で学習したチェックポイントは、省略して使う。"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="学習時の検証値との一致で許す絶対誤差。",
    )
    args = parser.parse_args(argv)
    if args.fp32_dir is None and args.int8_dir is None:
        parser.error("--fp32-dir か --int8-dir の少なくとも 1 つを指定してください。")
    if args.output_dir.exists():
        exit_usage_error(f"出力先が既に存在します: {args.output_dir}。")

    checkpoint: Path = args.checkpoint
    if not (checkpoint / "model.pt").is_file():
        exit_usage_error(
            f"チェックポイントの重みが見つかりません: {checkpoint / 'model.pt'}。"
        )
    for exported_dir in (args.fp32_dir, args.int8_dir):
        if exported_dir is not None and not (exported_dir / "model.onnx").is_file():
            exit_usage_error(
                f"ONNX モデルが見つかりません: {exported_dir / 'model.onnx'}。"
            )
    config_path: Path = args.config or next(
        (
            candidate
            for candidate in (
                checkpoint / "config.json",
                checkpoint.parent / "config.json",
            )
            if candidate.is_file()
        ),
        checkpoint / "config.json",
    )
    metrics_path = checkpoint / "metrics.json"
    if not metrics_path.is_file():
        exit_usage_error(f"チェックポイントの検証値が見つかりません: {metrics_path}。")
    if not config_path.is_file():
        exit_usage_error(f"学習の設定が見つかりません: {config_path}。")
    recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = load_parity_config(config_path, args.output_dir)

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    args.output_dir.mkdir(parents=True)
    model, tokenizer = load_model_from_checkpoint(
        checkpoint, backbone_name_or_path=config.model_name_or_path
    )
    op_token_id = tokenizer.convert_tokens_to_ids("[OP]")
    trainer = SFTTrainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
        op_token_id=cast(int, op_token_id),
    )
    batches = rebuild_validation_batches(trainer)
    onnx_models: dict[str, Path] = {}
    if args.fp32_dir is not None:
        onnx_models["fp32"] = args.fp32_dir / "model.onnx"
    if args.int8_dir is not None:
        onnx_models["int8"] = args.int8_dir / "model.onnx"
    report = run_train_loop_parity(
        trainer,
        model,
        batches,
        recorded,
        onnx_models,
        device=torch.device(args.device) if args.device else None,
        tolerance=args.tolerance,
    )
    (args.output_dir / "train_loop_parity.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(format_report(report))
    return EXIT_SUCCESS if report.reproduced else EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
