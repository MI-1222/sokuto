"""エクスポートの検証 (`export/validator.py`) のテスト。

層を減らしたランダム初期化の小さなモデルを書き出し、グラフを 1 箇所ずつ壊して、
壊した箇所に対応するゲートが不合格になることを確かめる。
型が混ざったバッチを、数値の一致の検証が受け渡すことも確かめる。
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import helper
from transformers import PreTrainedTokenizerFast

from contract import TENSOR_ATTENTION_MASK, TENSOR_LOGITS
from export import parity_gate, validator
from export.behavior_gate import BehaviorCheckReport, LogitsRunner
from export.exporter import export_onnx_model
from export.parity_gate import (
    DEFAULT_MIXED_BATCHES,
    TorchOnnxParityReport,
    build_mixed_type_batch,
)
from export.type_switch_task import build_tiny_decision_model
from export.validation_result import ValidationResult
from export.validator import (
    run_export_gates,
    validate_export,
    validate_onnx_parity,
)
from models.decision_head import (
    FiLMTypedDecisionHead,
    JevDecisionModel,
)

VOCAB_SIZE = 64
"""テスト用のモデルの語彙数。"""

GATE_NAMES = ["graph_audit", "torch_onnx_parity", "permutation", "padding"]
"""実行する検証ゲートの識別名 (実行順)。"""


@pytest.fixture(scope="module")
def model() -> JevDecisionModel:
    """全ての重みを乱数にした小さなモデル。

    初期化したままの重みでは注意が弱く、マスクの欠陥を出力から見分けられないため、乱数で埋め直す。
    """
    tiny = build_tiny_decision_model(vocab_size=VOCAB_SIZE)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in tiny.parameters():
            parameter.normal_(std=0.3, generator=generator)
    return tiny.eval()


@pytest.fixture(scope="module")
def exported_bytes(
    model: JevDecisionModel, tmp_path_factory: pytest.TempPathFactory
) -> bytes:
    """書き出した ONNX の内容。テストごとに別のファイルへ書き戻して使う。"""
    path = export_onnx_model(model, tmp_path_factory.mktemp("validator") / "m.onnx")
    return path.read_bytes()


@pytest.fixture
def onnx_path(exported_bytes: bytes, tmp_path: Path) -> Path:
    """テストが書き換えてよい ONNX ファイル。"""
    path = tmp_path / "model.onnx"
    path.write_bytes(exported_bytes)
    return path


def _remove_metadata(path: Path) -> None:
    """契約の版を含むメタデータを取り除く。出力の値は変わらない。"""
    proto = onnx.load_model(str(path))
    del proto.metadata_props[:]
    onnx.save_model(proto, str(path))


def _ignore_attention_mask(path: Path) -> None:
    """グラフが `attention_mask` の代わりに、全て 1 のテンソルを読むように書き換える。"""
    proto = onnx.load_model(str(path))
    replaced = "attention_mask_forced_ones"
    for node in proto.graph.node:
        for index, name in enumerate(node.input):
            if name == TENSOR_ATTENTION_MASK:
                node.input[index] = replaced
    # `mask * 0 + 1` で、形と型を保ったまま全て 1 にする。
    for name, value in (("mask_zero", 0), ("mask_one", 1)):
        proto.graph.initializer.append(
            helper.make_tensor(name, onnx.TensorProto.INT64, [], [value])
        )
    new_nodes = [
        helper.make_node(
            "Mul",
            [TENSOR_ATTENTION_MASK, "mask_zero"],
            ["mask_zeroed"],
            name="force_mask_mul",
        ),
        helper.make_node(
            "Add", ["mask_zeroed", "mask_one"], [replaced], name="force_mask_add"
        ),
    ]
    nodes = new_nodes + list(proto.graph.node)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(path))


def _gates_by_name(result: ValidationResult) -> dict[str, bool]:
    """ゲートの識別名と合否を返す。"""
    return {gate.name: gate.passed for gate in result.gates}


def test_validate_export_passes_and_records_every_gate(
    model: JevDecisionModel, onnx_path: Path
) -> None:
    """正しい ONNX は合格し、全ての形状の検証と全てのゲートの結果がサマリーに残る。"""
    result = validate_export(model, onnx_path)

    assert result.passed, [gate.failures for gate in result.gates]
    assert len(result.test_case_results) == 5
    assert [gate.name for gate in result.gates] == GATE_NAMES
    assert all(gate.passed and gate.failures == () for gate in result.gates)

    summary = json.loads(json.dumps(result.summary()))
    assert summary["passed"] is True
    assert [gate["name"] for gate in summary["gates"]] == GATE_NAMES
    assert all(gate["passed"] is True for gate in summary["gates"])
    errors = {gate["name"]: gate["max_abs_error"] for gate in summary["gates"]}
    assert errors["graph_audit"] is None
    for name in GATE_NAMES[1:]:
        assert 0.0 <= errors[name] < 1.0e-4, name


def test_validate_export_fails_when_audit_finds_a_violation(
    model: JevDecisionModel, onnx_path: Path
) -> None:
    """出力の値が正しくても、監査の違反があれば全体を不合格にする。"""
    _remove_metadata(onnx_path)

    result = validate_export(model, onnx_path)

    assert result.passed is False
    assert all(case.passed for case in result.test_case_results)
    assert _gates_by_name(result) == {
        "graph_audit": False,
        "torch_onnx_parity": True,
        "permutation": True,
        "padding": True,
    }
    audit = result.gates[0]
    assert any("sokuto.contract_version" in failure for failure in audit.failures)


def test_validate_export_detects_a_graph_ignoring_the_padding_mask(
    model: JevDecisionModel, onnx_path: Path
) -> None:
    """パディングのマスクを無視するグラフは、形状の検証を通っても、ゲートで不合格になる。"""
    _ignore_attention_mask(onnx_path)

    result = validate_export(model, onnx_path)

    assert all(case.passed for case in result.test_case_results)
    assert result.passed is False
    passed = _gates_by_name(result)
    assert passed["torch_onnx_parity"] is False
    assert passed["padding"] is False
    assert passed["graph_audit"] is True
    parity = next(gate for gate in result.gates if gate.name == "torch_onnx_parity")
    # ゲートの上限を超えた差と、その理由を結果に残す。
    assert parity.max_abs_error is not None
    assert parity.max_abs_error >= 1.0e-4
    assert any("最大絶対誤差" in failure for failure in parity.failures)


@pytest.mark.parametrize(
    ("function_name", "gate_name"),
    [
        ("check_permutation_equivariance", "permutation"),
        ("check_padding_invariance", "padding"),
    ],
    ids=["permutation", "padding"],
)
def test_validate_export_runs_behavior_checks_on_the_exported_graph(
    function_name: str,
    gate_name: str,
    model: JevDecisionModel,
    onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """振る舞いの確認は、書き出した ONNX と型が混ざる既定のバッチで行い、結果をゲートに残す。"""
    # PyTorch と出力が違うグラフにして、確認の対象が ONNX であることを見分ける。
    _ignore_attention_mask(onnx_path)
    received: list[tuple[LogitsRunner, list[Mapping[str, np.ndarray]]]] = []

    def failing_check(
        run: LogitsRunner, batches: list[Mapping[str, np.ndarray]]
    ) -> BehaviorCheckReport:
        received.append((run, list(batches)))
        return BehaviorCheckReport(
            num_comparisons=1,
            max_abs_error=0.5,
            passed=False,
            failures=("代用の失敗。",),
        )

    monkeypatch.setattr(validator, function_name, failing_check)

    result = validate_export(model, onnx_path, seed=7)

    gate = next(gate for gate in result.gates if gate.name == gate_name)
    assert gate.passed is False
    assert gate.max_abs_error == 0.5
    assert gate.failures == ("代用の失敗。",)

    assert len(received) == 1
    run, batches = received[0]
    assert len(batches) == len(DEFAULT_MIXED_BATCHES)
    for index, rows in enumerate(DEFAULT_MIXED_BATCHES):
        expected = build_mixed_type_batch(rows, vocab_size=VOCAB_SIZE, seed=7 + index)
        assert batches[index].keys() == expected.keys()
        for name, value in expected.items():
            np.testing.assert_array_equal(batches[index][name], value)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    np.testing.assert_array_equal(
        run(batches[3]), session.run([TENSOR_LOGITS], dict(batches[3]))[0]
    )


@pytest.mark.parametrize(
    ("function_name", "failing_report", "gate_name"),
    [
        (
            "run_torch_onnx_parity",
            TorchOnnxParityReport(
                num_batches=1,
                num_rows=1,
                num_valid_logits=1,
                max_abs_error=0.5,
                passed=False,
                failures=("代用の失敗。",),
            ),
            "torch_onnx_parity",
        ),
        (
            "check_permutation_equivariance",
            BehaviorCheckReport(
                num_comparisons=1,
                max_abs_error=0.5,
                passed=False,
                failures=("代用の失敗。",),
            ),
            "permutation",
        ),
        (
            "check_padding_invariance",
            BehaviorCheckReport(
                num_comparisons=1,
                max_abs_error=0.5,
                passed=False,
                failures=("代用の失敗。",),
            ),
            "padding",
        ),
    ],
    ids=["torch_onnx_parity", "permutation", "padding"],
)
def test_validate_export_fails_when_only_one_gate_fails(
    function_name: str,
    failing_report: object,
    gate_name: str,
    model: JevDecisionModel,
    onnx_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """形状の検証とほかのゲートが合格でも、1 つのゲートの不合格で全体を不合格にする。

    監査だけが不合格になる場合は、`test_validate_export_fails_when_audit_finds_a_violation` で扱う。
    """
    monkeypatch.setattr(validator, function_name, lambda *_, **__: failing_report)

    result = validate_export(model, onnx_path)

    assert all(case.passed for case in result.test_case_results)
    assert _gates_by_name(result) == {name: name != gate_name for name in GATE_NAMES}
    assert result.passed is False


@pytest.mark.parametrize(
    ("tolerance_rtol", "expected"),
    [(1.0, True), (0.0, False)],
    ids=["relative_tolerance_only", "zero_tolerance"],
)
def test_validate_export_applies_the_tolerances_to_the_shape_matrix(
    tolerance_rtol: float,
    expected: bool,
    model: JevDecisionModel,
    onnx_path: Path,
) -> None:
    """指定した上限は形状の検証に使う。全てのゲートが合格でも、形状の検証が不合格なら全体も不合格にする。"""
    result = validate_export(
        model, onnx_path, tolerance_atol=0.0, tolerance_rtol=tolerance_rtol
    )

    assert all(gate.passed for gate in result.gates)
    assert result.passed is expected


def test_validate_export_forwards_the_seed_to_every_comparison(
    model: JevDecisionModel, onnx_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指定したシードを、形状の検証と数値の一致のゲートの入力に使う。"""
    seeds: dict[str, object] = {}
    original_matrix = validator.validate_onnx_parity
    original_parity = parity_gate.run_torch_onnx_parity

    def recording_matrix(*args: Any, **kwargs: Any) -> ValidationResult:
        seeds["matrix"] = kwargs["seed"]
        return original_matrix(*args, **kwargs)

    def recording_parity(*args: Any, **kwargs: Any) -> TorchOnnxParityReport:
        seeds["parity"] = kwargs["seed"]
        return original_parity(*args, **kwargs)

    monkeypatch.setattr(validator, "validate_onnx_parity", recording_matrix)
    monkeypatch.setattr(validator, "run_torch_onnx_parity", recording_parity)

    validate_export(model, onnx_path, seed=7)

    assert seeds == {"matrix": 7, "parity": 7}


def test_run_export_gates_requires_an_existing_file(
    model: JevDecisionModel, tmp_path: Path
) -> None:
    """ONNX ファイルが無い場合は、理由を示して例外にする。"""
    with pytest.raises(
        FileNotFoundError, match=r"ONNX ファイルが見つかりません: .*missing\.onnx"
    ):
        run_export_gates(model, tmp_path / "missing.onnx")


def test_parity_validation_feeds_mixed_question_types(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """パリティ検証が、3 つの型を混ぜた同じ型の番号を PyTorch と ORT に渡すことを検証する。

    0 で初期化した FiLM のままでは、ORT に違う番号を渡しても出力が一致するため、乱数にする。
    """
    model, _ = lightweight_model_and_tokenizer
    assert isinstance(model.decision_head, FiLMTypedDecisionHead)
    torch.manual_seed(0)
    with torch.no_grad():
        model.decision_head.type_film.weight.normal_(std=0.5)
    onnx_file = tmp_path / "model.onnx"
    export_onnx_model(model=model, output_path=onnx_file)

    received: list[torch.Tensor] = []

    def record_question_type(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        received.append(cast(torch.Tensor, args[3]))

    handle = model.register_forward_pre_hook(record_question_type)
    try:
        val_result = validate_onnx_parity(
            model=model,
            onnx_path=onnx_file,
            test_cases=[("混在バッチ", 3, 32, 2), ("単一質問", 1, 32, 2)],
        )
    finally:
        handle.remove()

    assert val_result.passed is True
    assert [t.shape for t in received] == [(3,), (1,)]
    assert sorted(received[0].tolist()) == [0, 1, 2]
    # 件数が 1 のケースも、先頭のケースと違う型から始まる。
    assert received[1].tolist() == [1]
