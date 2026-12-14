"""ONNX ハイブリッド動的 INT8 量子化パイプラインのテストスイート。

量子化の実行、動的軸の保持、パリティ検証、決定ヘッドの復元、
および成果物バンドル・メタデータの整合性を検証する。
量子化から除外するノードの決定は `test_head_nodes.py` で確かめる。
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedTokenizerFast

from contract import (
    METADATA_KEY_CONTRACT_VERSION,
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from export.exporter import export_onnx_model
from export.head_nodes import find_nodes_to_exclude
from export.parity_gate import QuantizationGateCriteria
from export.quantize import (
    PARITY_DECISION_MARGIN,
    QuantizedModel,
    QuantizeResult,
    audit_quantized_bundle,
    create_quantized_bundle,
    load_decision_head,
    main,
    quantize_onnx_model,
    verify_quantized_parity,
)
from models.decision_head import FiLMTypedDecisionHead, JevDecisionModel
from testing.onnx_graphs import (
    constant_weight_matmul_names,
    two_stage_model,
)
from training.rlcd.rlcd_config import RLCDConfig


@pytest.mark.parametrize("head_op", ["MatMul", "Gemm"])
def test_quantize_onnx_model_keeps_head_fp32_and_reports_nodes(
    head_op: str, tmp_path: Path
) -> None:
    """ヘッドを FP32 に残し、除外と量子化のノードを元のグラフの名前で返すことを検証する。

    ORT の量子化は Gemm を `{名前}_MatMul` に置き換えるため、Gemm の除外と記録も確かめる。
    """
    source = tmp_path / "source.onnx"
    output = tmp_path / "quantized.onnx"
    onnx.save_model(two_stage_model(head_op=head_op), str(source))

    result = quantize_onnx_model(input_model_path=source, output_model_path=output)

    assert result.output_path == output.resolve()
    assert result.excluded_nodes == find_nodes_to_exclude(onnx.load_model(source))
    assert result.quantized_nodes == [
        "/decision_head/backbone_gemm",
        "/decision_head/backbone_matmul",
    ]
    quantized = onnx.load_model(str(output))
    integer_nodes = {
        n.name for n in quantized.graph.node if n.op_type == "MatMulInteger"
    }
    assert integer_nodes == {
        "/decision_head/backbone_gemm_MatMul_quant",
        "/decision_head/backbone_matmul_quant",
    }

    feed = {
        TENSOR_INPUT_IDS: np.array([[1, 2, 3, 4]], dtype=np.int64),
        TENSOR_OP_INDICES: np.array([[1, 3]], dtype=np.int64),
        TENSOR_QUESTION_TYPE: np.array([2], dtype=np.int64),
    }
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    logits = session.run([TENSOR_LOGITS], feed)[0]
    assert isinstance(logits, np.ndarray)
    assert logits.shape == (1, 2)


def test_quantize_onnx_model_matches_suffix_by_op_type(tmp_path: Path) -> None:
    """INT8 化したノードを、演算の種類に応じた接尾辞だけで対応付けることを検証する。

    除外した MatMul `head` と、INT8 化される MatMul `head_MatMul` が並ぶと、
    後者の `head_MatMul_quant` は Gemm の `head` の命名とも一致する。
    """
    model_proto = two_stage_model(head_op="MatMul")
    renamed = {
        "/backbone/film_matmul": "head",
        "/decision_head/backbone_matmul": "head_MatMul",
    }
    for node in model_proto.graph.node:
        node.name = renamed.get(node.name, node.name)
    source = tmp_path / "source.onnx"
    onnx.save_model(model_proto, str(source))

    result = quantize_onnx_model(
        input_model_path=source, output_model_path=tmp_path / "quantized.onnx"
    )

    assert "head" in result.excluded_nodes
    assert result.quantized_nodes == ["/decision_head/backbone_gemm", "head_MatMul"]


def test_quantize_onnx_model_execution_and_dynamic_axes(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """動的 INT8 量子化の実行および動的軸の保持を検証する。

    検証項目:
    - 量子化モデルが正常に生成されること。
    - 出力が `logits` の 1 つで、型が FLOAT32、形状の軸名が [batch_size, num_options] であること。
    - `input_ids`, `attention_mask`, `op_indices` の次元数が 2 であること。
    - `question_type` が int64 の `[batch_size]` のまま残ること。
    """
    model, _ = lightweight_model_and_tokenizer
    fp32_onnx = tmp_path / "model_fp32.onnx"
    int8_onnx = tmp_path / "model_int8.onnx"

    export_onnx_model(
        model=model,
        output_path=fp32_onnx,
        opset_version=17,
    )

    quantized_path = quantize_onnx_model(
        input_model_path=fp32_onnx,
        output_model_path=int8_onnx,
        per_channel=True,
    ).output_path

    assert quantized_path.exists()
    quant_proto = onnx.load_model(str(quantized_path))
    onnx.checker.check_model(quant_proto)

    # 入出力テンソル名の確認
    inp_names = [inp.name for inp in quant_proto.graph.input]
    assert TENSOR_INPUT_IDS in inp_names
    assert TENSOR_ATTENTION_MASK in inp_names
    assert TENSOR_OP_INDICES in inp_names
    assert TENSOR_QUESTION_TYPE in inp_names

    assert [out.name for out in quant_proto.graph.output] == ["logits"]
    logits_type = quant_proto.graph.output[0].type.tensor_type
    assert logits_type.elem_type == onnx.TensorProto.FLOAT
    assert [dim.dim_param for dim in logits_type.shape.dim] == [
        "batch_size",
        "num_options",
    ]

    # 次元数の確認
    for inp in quant_proto.graph.input:
        if inp.name in (TENSOR_INPUT_IDS, TENSOR_ATTENTION_MASK, TENSOR_OP_INDICES):
            assert len(inp.type.tensor_type.shape.dim) == 2

    question_type = next(
        inp.type.tensor_type
        for inp in quant_proto.graph.input
        if inp.name == TENSOR_QUESTION_TYPE
    )
    assert question_type.elem_type == onnx.TensorProto.INT64
    assert [dim.dim_param for dim in question_type.shape.dim] == ["batch_size"]


def _read_metadata_props(onnx_path: Path) -> dict[str, str]:
    """ONNX ファイルの `metadata_props` を読み込む。

    Args:
        onnx_path (Path): 読み込む ONNX ファイル。

    Returns:
        dict[str, str]: キーと値の辞書。
    """
    return {prop.key: prop.value for prop in onnx.load_model(onnx_path).metadata_props}


def test_contract_version_survives_quantization_and_graph_optimization(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """契約の版の記録が、量子化と ORT のグラフ最適化の後にも残ることを検証する。

    検証項目:
    - 量子化後のモデルの `metadata_props` に版があること。
    - FP32 と量子化後の両方で、全てのグラフ最適化を適用したセッションから版を読めること。
    - 最適化後に保存したモデルにも版があること。
    """
    model, _ = lightweight_model_and_tokenizer
    fp32_onnx = tmp_path / "model_fp32.onnx"
    int8_onnx = tmp_path / "model_int8.onnx"
    export_onnx_model(model=model, output_path=fp32_onnx)
    quantize_onnx_model(input_model_path=fp32_onnx, output_model_path=int8_onnx)

    assert _read_metadata_props(int8_onnx).get("sokuto.contract_version") == "2.0"

    for source in (fp32_onnx, int8_onnx):
        optimized = tmp_path / f"optimized_{source.name}"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = str(optimized)
        session = ort.InferenceSession(
            str(source), options, providers=["CPUExecutionProvider"]
        )

        session_metadata = session.get_modelmeta().custom_metadata_map
        assert session_metadata.get("sokuto.contract_version") == "2.0", source.name
        assert _read_metadata_props(optimized).get("sokuto.contract_version") == "2.0"


def test_quantization_does_not_add_contract_version(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """契約の版を持たないモデルを量子化しても、版が付かないことを検証する。"""
    model, _ = lightweight_model_and_tokenizer
    fp32_onnx = tmp_path / "model_fp32.onnx"
    int8_onnx = tmp_path / "model_int8.onnx"
    export_onnx_model(model=model, output_path=fp32_onnx)
    unversioned = onnx.load_model(str(fp32_onnx))
    del unversioned.metadata_props[:]
    onnx.save_model(unversioned, str(fp32_onnx))

    quantize_onnx_model(input_model_path=fp32_onnx, output_model_path=int8_onnx)

    assert "sokuto.contract_version" not in _read_metadata_props(int8_onnx)


def _record_ort_feeds(
    monkeypatch: pytest.MonkeyPatch,
) -> list[Mapping[str, np.ndarray]]:
    """以降の ORT の推論に渡る入力を記録する。

    Args:
        monkeypatch (pytest.MonkeyPatch): 推論の差し替えに使う fixture。

    Returns:
        list[Mapping[str, np.ndarray]]: 推論のたびに入力が追加されるリスト。
    """
    feeds: list[Mapping[str, np.ndarray]] = []
    original_run = ort.InferenceSession.run

    def recording_run(
        self: ort.InferenceSession,
        output_names: Sequence[str],
        input_feed: Mapping[str, np.ndarray],
    ) -> object:
        feeds.append(dict(input_feed))
        return original_run(self, output_names, input_feed)

    monkeypatch.setattr(ort.InferenceSession, "run", recording_run)
    return feeds


def test_verify_quantized_parity_feeds_question_type(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """量子化の検証が、型の番号を FP32 と INT8 の両方に渡すことを検証する。

    検証項目:
    - テキストの代表サンプルと合成入力の全ての推論に、`[batch_size]` の型の番号があること。
    - 続けて実行する FP32 と INT8 の推論が、同じ型の番号を受け取ること。
    - 代表サンプルは Choice、合成入力は 3 つの型を使うこと。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    fp32_onnx = tmp_path / "model_fp32.onnx"
    int8_onnx = tmp_path / "model_int8.onnx"
    export_onnx_model(model=model, output_path=fp32_onnx)
    quantize_onnx_model(input_model_path=fp32_onnx, output_model_path=int8_onnx)
    tokenizer.save_pretrained(tmp_path)

    feeds = _record_ort_feeds(monkeypatch)
    num_synthetic_samples = 6
    _, _, max_error, _ = verify_quantized_parity(
        fp32_model_path=fp32_onnx,
        int8_model_path=int8_onnx,
        tokenizer_path=tmp_path / "tokenizer.json",
        num_synthetic_samples=num_synthetic_samples,
    )

    assert np.isfinite(max_error)
    num_text_runs = len(feeds) - 2 * num_synthetic_samples
    assert num_text_runs > 0, "代表サンプルの推論がありません。"
    for feed in feeds:
        question_type = feed[TENSOR_QUESTION_TYPE]
        assert question_type.dtype == np.int64
        assert question_type.shape == (feed[TENSOR_INPUT_IDS].shape[0],)
    # 推論は、同じ入力を FP32、INT8 の順に実行する。
    for fp32_feed, int8_feed in zip(feeds[::2], feeds[1::2], strict=True):
        np.testing.assert_array_equal(
            fp32_feed[TENSOR_QUESTION_TYPE], int8_feed[TENSOR_QUESTION_TYPE]
        )
    for feed in feeds[:num_text_runs]:
        assert feed[TENSOR_QUESTION_TYPE].tolist() == [0]
    synthetic_ids = {
        type_id
        for feed in feeds[num_text_runs:]
        for type_id in feed[TENSOR_QUESTION_TYPE].tolist()
    }
    assert synthetic_ids == {0, 1, 2}


def test_verify_quantized_parity_accepts_graph_without_question_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """質問の型の入力を持たない旧契約のグラフは、型の番号を渡さずに検証できることを確かめる。"""

    class ThreeInputModel(nn.Module):
        def forward(
            self, input_ids: Tensor, attention_mask: Tensor, op_indices: Tensor
        ) -> Tensor:
            offset = (input_ids * attention_mask).sum(dim=1, keepdim=True)
            return (op_indices + offset * 0).float()

    onnx_file = tmp_path / "legacy.onnx"
    input_names = [TENSOR_INPUT_IDS, TENSOR_ATTENTION_MASK, TENSOR_OP_INDICES]
    torch.onnx.export(
        ThreeInputModel(),
        (
            torch.ones((1, 8), dtype=torch.long),
            torch.ones((1, 8), dtype=torch.long),
            torch.tensor([[1, 2]]),
        ),
        str(onnx_file),
        input_names=input_names,
        output_names=[TENSOR_LOGITS],
        dynamic_axes={name: {0: "batch_size", 1: "length"} for name in input_names},
        dynamo=False,
    )

    feeds = _record_ort_feeds(monkeypatch)
    passed, agreement_rate, max_error, _ = verify_quantized_parity(
        fp32_model_path=onnx_file,
        int8_model_path=onnx_file,
        num_synthetic_samples=3,
    )

    assert passed is True
    assert agreement_rate == 1.0
    assert max_error == 0.0
    assert feeds
    assert all(sorted(feed) == sorted(input_names) for feed in feeds)


class _ScriptedSession:
    """代表サンプルの推論に、決めたロジットを順に返す ORT のセッションの代役。

    決めたロジットを使い切った後の推論 (合成入力) には、0 のロジットを返す。
    0 のロジットは、FP32 と INT8 で差が出ず、コサイン類似度の計算からも外れる。
    """

    def __init__(self, logits: Sequence[Sequence[float]]) -> None:
        self._logits = [np.array([row], dtype=np.float32) for row in logits]

    def get_inputs(self) -> list[onnx.ValueInfoProto]:
        """契約 v2 の 4 つの入力を返す。名前だけを使う。"""
        names = [
            TENSOR_INPUT_IDS,
            TENSOR_ATTENTION_MASK,
            TENSOR_OP_INDICES,
            TENSOR_QUESTION_TYPE,
        ]
        return [onnx.helper.make_empty_tensor_value_info(name) for name in names]

    def run(
        self, output_names: Sequence[str], input_feed: Mapping[str, np.ndarray]
    ) -> list[np.ndarray]:
        """決めたロジットを先頭から返す。使い切った後は 0 のロジットを返す。"""
        op_indices = input_feed[TENSOR_OP_INDICES]
        if self._logits:
            logits = self._logits.pop(0)
            assert logits.shape == op_indices.shape, "候補数が代表サンプルと違います。"
            return [logits]
        return [np.zeros(op_indices.shape, dtype=np.float32)]


def _verify_with_scripted_logits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tokenizer: PreTrainedTokenizerFast,
    fp32_logits: Sequence[Sequence[float]],
    int8_logits: Sequence[Sequence[float]],
) -> tuple[bool, float | None, float, float]:
    """代表サンプルごとのロジットを決めて、量子化のパリティ検証を実行する。

    代表サンプルは、ロジットの行数と候補数に合わせて差し替える。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替えに使う fixture。
        tmp_path (Path): トークナイザーを書き出す一時ディレクトリ。
        tokenizer (PreTrainedTokenizerFast): `[OP]` を語彙に持つトークナイザー。
        fp32_logits (Sequence[Sequence[float]]): FP32 側の、代表サンプルごとのロジット。
        int8_logits (Sequence[Sequence[float]]): INT8 側の、代表サンプルごとのロジット。

    Returns:
        tuple[bool, float | None, float, float]: `verify_quantized_parity` の戻り値。
    """
    samples = [
        (f"質問{index}です。", [f"候補{option}" for option in range(len(row))])
        for index, row in enumerate(fp32_logits)
    ]
    monkeypatch.setattr("export.quantize.REPRESENTATIVE_SAMPLES", samples)
    sessions = {
        "fp32.onnx": _ScriptedSession(fp32_logits),
        "int8.onnx": _ScriptedSession(int8_logits),
    }
    monkeypatch.setattr(
        ort, "InferenceSession", lambda path, *_args, **_kwargs: sessions[path]
    )
    tokenizer.save_pretrained(tmp_path)
    return verify_quantized_parity(
        fp32_model_path="fp32.onnx",
        int8_model_path="int8.onnx",
        tokenizer_path=tmp_path / "tokenizer.json",
        num_synthetic_samples=2,
    )


CONFIDENT_LOGITS = [3.0, 0.0, 0.0, 0.0]
"""上位 2 候補の確率の差が約 0.71 の、判定がはっきりしたロジット。"""

CLOSE_CALL_LOGITS = [1.0, 0.98, 0.5, 0.5]
"""上位 2 候補の確率の差が約 0.006 の、拮抗したロジット。"""

CLOSE_CALL_FLIPPED_LOGITS = [0.98, 1.0, 0.5, 0.5]
"""`CLOSE_CALL_LOGITS` の上位 2 候補を入れ替えたロジット。コサイン類似度は約 0.9998。"""


def test_verify_quantized_parity_ignores_flip_on_close_call(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """拮抗した入力の判定の入れ替わりは、判定の一致に数えないことを検証する。

    上位 2 候補の確率の差が小さい入力は、量子化の誤差が小さくても判定が入れ替わる。
    判定がはっきりした入力が全て一致していれば、合格になる。
    """
    _, tokenizer = lightweight_model_and_tokenizer

    passed, agreement_rate, _, mean_error = _verify_with_scripted_logits(
        monkeypatch,
        tmp_path,
        tokenizer,
        fp32_logits=[CONFIDENT_LOGITS, CLOSE_CALL_LOGITS],
        int8_logits=[CONFIDENT_LOGITS, CLOSE_CALL_FLIPPED_LOGITS],
    )

    assert agreement_rate == 1.0
    assert mean_error < 0.25
    assert passed is True


def test_verify_quantized_parity_fails_flip_on_confident_decision(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """判定がはっきりした入力が 1 件でも入れ替わると、不合格になることを検証する。

    入れ替わる入力は、上位 2 候補の確率の差が約 0.105 で、判定の一致を数える下限 (0.1) を超える。
    ほかの入力を一致させ、コサイン類似度と平均絶対誤差は基準を満たすようにする。
    """
    _, tokenizer = lightweight_model_and_tokenizer
    agreeing = [CONFIDENT_LOGITS] * 9

    passed, agreement_rate, _, mean_error = _verify_with_scripted_logits(
        monkeypatch,
        tmp_path,
        tokenizer,
        fp32_logits=[[1.0, 0.7, 0.0, 0.0], *agreeing],
        int8_logits=[[0.85, 0.86, 0.0, 0.0], *agreeing],
    )

    assert agreement_rate == pytest.approx(0.9)
    assert mean_error < 0.25
    assert passed is False


def test_verify_quantized_parity_fails_without_confident_decision(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """判定の一致を数える入力が無い場合は、一致率を None とし、不合格にすることを検証する。

    全ての入力が拮抗していると、判定の一致を確かめられない。一致した扱いにしない。
    """
    _, tokenizer = lightweight_model_and_tokenizer

    passed, agreement_rate, _, _ = _verify_with_scripted_logits(
        monkeypatch,
        tmp_path,
        tokenizer,
        fp32_logits=[CLOSE_CALL_LOGITS, CLOSE_CALL_LOGITS],
        int8_logits=[CLOSE_CALL_LOGITS, CLOSE_CALL_LOGITS],
    )

    assert agreement_rate is None
    assert passed is False


def test_parity_decision_margin_matches_quantization_gate() -> None:
    """判定の一致を数える下限が、評価一式で量子化を判定する基準と同じであることを検証する。"""
    assert PARITY_DECISION_MARGIN == QuantizationGateCriteria().decision_margin


def test_create_quantized_bundle_generation(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """成果物バンドル作成関数がアセット複製とメタデータ出力を行うか検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    src_dir = tmp_path / "src_model"
    src_dir.mkdir(parents=True, exist_ok=True)
    _randomize_film(model)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "checkpoint")

    export_onnx_model(
        model=model,
        output_path=src_dir / "model.onnx",
        opset_version=17,
    )
    tokenizer.save_pretrained(src_dir)

    # 量子化前のモデルの SHA-256 が記録された状態から始める。
    calib_data = {
        "temperature_scale": 1.0,
        "threshold": 0.5,
        "contract_version": "2.0",
        "model_sha256": hashlib.sha256(
            (src_dir / "model.onnx").read_bytes()
        ).hexdigest(),
    }
    with open(src_dir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(calib_data, f)

    out_bundle_dir = tmp_path / "out_quantized_bundle"
    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=out_bundle_dir,
        checkpoint_dir=checkpoint_dir,
        per_channel=True,
        verify=False,
    )
    assert result.bundle_dir == out_bundle_dir.resolve()
    assert result.audit_violations == []
    assert result.audit_passed is True
    assert result.rejected is False
    assert not (out_bundle_dir / "model.onnx.rejected").exists()

    assert (out_bundle_dir / "model.onnx").exists()
    assert (out_bundle_dir / "tokenizer.json").exists()
    assert (out_bundle_dir / "calibration.json").exists()
    assert (out_bundle_dir / "quantize_metadata.json").exists()

    quantized_sha256 = hashlib.sha256(
        (out_bundle_dir / "model.onnx").read_bytes()
    ).hexdigest()
    assert quantized_sha256 != calib_data["model_sha256"]
    with open(out_bundle_dir / "calibration.json", encoding="utf-8") as f:
        assert json.load(f) == {**calib_data, "model_sha256": quantized_sha256}
    with open(src_dir / "calibration.json", encoding="utf-8") as f:
        assert json.load(f) == calib_data

    with open(out_bundle_dir / "quantize_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["per_channel"] is True
    assert "timestamp" in metadata
    res = metadata["quantize_result"]
    assert res["original_size_bytes"] > 0
    assert res["quantized_size_bytes"] > 0
    assert "compression_ratio" in res

    source = onnx.load_model(str(src_dir / "model.onnx"))
    quantized = onnx.load_model(str(out_bundle_dir / "model.onnx"))
    backbone_matmuls = constant_weight_matmul_names(source, "/backbone/")
    assert backbone_matmuls
    assert res["quantized_nodes"] == sorted(backbone_matmuls)
    assert {
        n.name.removesuffix("_quant")
        for n in quantized.graph.node
        if n.op_type == "MatMulInteger"
    } == backbone_matmuls
    assert res["excluded_nodes"] == find_nodes_to_exclude(source)
    assert not set(res["excluded_nodes"]) & set(res["quantized_nodes"])
    head_matmuls = constant_weight_matmul_names(source, "/decision_head/")
    assert head_matmuls
    assert head_matmuls <= set(res["excluded_nodes"])
    assert head_matmuls <= {
        n.name for n in quantized.graph.node if n.op_type == "MatMul"
    }
    assert res["excluded_nodes"] == result.excluded_nodes
    assert res["quantized_nodes"] == result.quantized_nodes
    assert res["audit_passed"] is True
    assert res["audit_violations"] == []
    assert res["rejected"] is False


def _randomize_film(model: JevDecisionModel) -> None:
    """型の FiLM の重みを乱数にする。

    0 のままだと、重みを値で照合する監査が、FiLM の重みの欠落を見分けられない。
    """
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        film = model.decision_head.type_film.weight
        film.copy_(torch.randn(film.shape, generator=generator))


def _save_checkpoint(state_dict: Mapping[str, Tensor], checkpoint_dir: Path) -> Path:
    """状態辞書を `model.pt` として保存し、チェックポイントのディレクトリを返す。"""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict), checkpoint_dir / "model.pt")
    return checkpoint_dir


def _export_source_bundle(
    model: JevDecisionModel, tokenizer: PreTrainedTokenizerFast, src_dir: Path
) -> None:
    """量子化前のバンドル (ONNX とトークナイザー) を作る。"""
    src_dir.mkdir(parents=True, exist_ok=True)
    export_onnx_model(model=model, output_path=src_dir / "model.onnx", opset_version=17)
    tokenizer.save_pretrained(src_dir)


def _prefixed_head_state(head: FiLMTypedDecisionHead) -> dict[str, Tensor]:
    """ヘッドの状態辞書に、`decision_head.` の接頭辞を付ける。"""
    return {f"decision_head.{key}": value for key, value in head.state_dict().items()}


def test_load_decision_head_restores_weights_and_shape_from_full_state_dict(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """バックボーンを含む状態辞書から、ヘッドの重みと形状だけを復元することを検証する。"""
    model, _ = lightweight_model_and_tokenizer
    _randomize_film(model)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")

    head = load_decision_head(checkpoint_dir)

    expected = model.decision_head.state_dict()
    actual = head.state_dict()
    assert list(actual) == list(expected)
    for key, value in expected.items():
        assert torch.equal(actual[key], value), f"{key} の重みが一致しません。"
    assert actual["sab.q_proj.weight"].shape == (64, 64)
    assert actual["option_scorer.dense.weight"].shape == (32, 64)
    assert not head.training
    assert not any(parameter.requires_grad for parameter in head.parameters())


def test_load_decision_head_accepts_state_dict_wrapped_in_dict(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """`state_dict` キーに包んだチェックポイントも読めることを検証する。"""
    model, _ = lightweight_model_and_tokenizer
    _randomize_film(model)
    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir()
    torch.save(
        {"state_dict": model.state_dict(), "epoch": 3}, checkpoint_dir / "model.pt"
    )

    head = load_decision_head(checkpoint_dir)

    for key, value in model.decision_head.state_dict().items():
        assert torch.equal(head.state_dict()[key], value)


def test_load_decision_head_accepts_rlcd_checkpoint_format(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """RLCD の学習が保存する形式 (設定とスコアを含む辞書) のチェックポイントも読めることを検証する。

    `weights_only=True` で読むため、設定の値に基本型以外が含まれていないことも確かめる。
    """
    model, _ = lightweight_model_and_tokenizer
    _randomize_film(model)
    torch.save(
        {
            "epoch": 2,
            "state_dict": model.state_dict(),
            "best_composite_score": 0.5,
            "config": RLCDConfig().to_dict(),
        },
        tmp_path / "model.pt",
    )

    head = load_decision_head(tmp_path)

    for key, value in model.decision_head.state_dict().items():
        assert torch.equal(head.state_dict()[key], value)


def test_load_decision_head_rejects_missing_model_file(tmp_path: Path) -> None:
    """`model.pt` が無い場合に FileNotFoundError になることを検証する。"""
    with pytest.raises(
        FileNotFoundError, match="チェックポイントファイルが見つかりません"
    ):
        load_decision_head(tmp_path)


def test_load_decision_head_rejects_non_dict_checkpoint(tmp_path: Path) -> None:
    """辞書でないチェックポイントが TypeError になることを検証する。"""
    torch.save([1, 2, 3], tmp_path / "model.pt")

    with pytest.raises(TypeError, match="辞書"):
        load_decision_head(tmp_path)


def test_load_decision_head_rejects_checkpoint_without_head_weights(
    tmp_path: Path,
) -> None:
    """決定ヘッドの重みが無いチェックポイントが ValueError になることを検証する。"""
    _save_checkpoint({"backbone.weight": torch.zeros(2, 2)}, tmp_path)

    with pytest.raises(ValueError, match="で始まる重みがありません"):
        load_decision_head(tmp_path)


@pytest.mark.parametrize(
    "missing_key",
    ["sab.q_proj.weight", "option_scorer.dense.weight"],
    ids=["hidden_size_key", "mlp_hidden_size_key"],
)
def test_load_decision_head_rejects_checkpoint_without_shape_defining_weight(
    tmp_path: Path, missing_key: str
) -> None:
    """形状を決める重みが無いチェックポイントが、その名前を示す ValueError になることを検証する。"""
    state = _prefixed_head_state(FiLMTypedDecisionHead(hidden_size=16))
    del state[f"decision_head.{missing_key}"]
    _save_checkpoint(state, tmp_path)

    with pytest.raises(ValueError, match=missing_key):
        load_decision_head(tmp_path)


def test_load_decision_head_rejects_checkpoint_with_missing_weight(
    tmp_path: Path,
) -> None:
    """形状を決めない重み (FiLM) が欠けたチェックポイントが RuntimeError になることを検証する。

    欠けた重みが初期値のまま読まれると、未学習のヘッドが基準になってしまう。
    """
    state = _prefixed_head_state(FiLMTypedDecisionHead(hidden_size=16))
    del state["decision_head.type_film.weight"]
    _save_checkpoint(state, tmp_path)

    with pytest.raises(RuntimeError, match="type_film"):
        load_decision_head(tmp_path)


def test_create_quantized_bundle_rejects_missing_checkpoint_before_writing(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """チェックポイントを読めない場合に、成果物を作らずに FileNotFoundError になることを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    out_dir = tmp_path / "out"

    with pytest.raises(FileNotFoundError, match="model.pt"):
        create_quantized_bundle(
            source_model_dir=src_dir,
            output_bundle_dir=out_dir,
            checkpoint_dir=tmp_path / "no_checkpoint",
            verify=False,
        )

    assert not out_dir.exists()


def test_create_quantized_bundle_reports_checkpoint_of_another_model(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """エクスポート元と違うチェックポイントを、ヘッドの重みの違反として報告することを検証する。

    成果物は残し、違反は結果とメタデータに記録する。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    torch.manual_seed(123)
    other_head = FiLMTypedDecisionHead(hidden_size=64, mlp_hidden_size=32)
    checkpoint_dir = _save_checkpoint(
        _prefixed_head_state(other_head), tmp_path / "other_ckpt"
    )
    out_dir = tmp_path / "out"

    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=out_dir,
        checkpoint_dir=checkpoint_dir,
        verify=False,
    )

    assert result.audit_passed is False
    assert any(
        line.startswith("fp32:") and "decision_head." in line
        for line in result.audit_violations
    )
    assert any(line.startswith("int8:") for line in result.audit_violations)
    assert not (out_dir / "model.onnx").exists()
    assert (out_dir / "model.onnx.rejected").is_file()
    assert result.rejected is True
    assert result.output_model_path == (out_dir / "model.onnx.rejected").resolve()
    metadata = json.loads((out_dir / "quantize_metadata.json").read_text("utf-8"))
    assert metadata["quantize_result"]["audit_passed"] is False
    assert metadata["quantize_result"]["rejected"] is True
    assert metadata["quantize_result"]["output_model_path"] == str(
        out_dir.resolve() / "model.onnx.rejected"
    )
    assert metadata["quantize_result"]["audit_violations"] == result.audit_violations


def test_create_quantized_bundle_reports_contract_version_mismatch(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """契約の版が現行と違う FP32 のバンドルを、FP32 と INT8 の両方の違反として報告することを検証する。

    旧契約 (v1) のモデルを量子化できなくなる影響の確認である。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    proto = onnx.load_model(str(src_dir / "model.onnx"))
    versions = [
        prop
        for prop in proto.metadata_props
        if prop.key == METADATA_KEY_CONTRACT_VERSION
    ]
    assert versions, "エクスポートが契約の版を書いていること。"
    versions[0].value = "1.0"
    onnx.save_model(proto, str(src_dir / "model.onnx"))
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")

    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=tmp_path / "out",
        checkpoint_dir=checkpoint_dir,
        verify=False,
    )

    assert result.audit_passed is False
    for prefix in ("fp32:", "int8:"):
        assert any(
            line.startswith(prefix) and METADATA_KEY_CONTRACT_VERSION in line
            for line in result.audit_violations
        ), result.audit_violations


def _write_unquantized_copy(
    input_model_path: Path | str,
    output_model_path: Path | str,
    per_channel: bool = True,
    reduce_range: bool = False,
) -> QuantizedModel:
    """量子化せずに複製し、記録だけを正しいものとして返す、欠陥のある量子化の代役。"""
    del per_channel, reduce_range
    source = onnx.load_model(str(input_model_path))
    onnx.save_model(source, str(output_model_path))
    return QuantizedModel(
        output_path=Path(output_model_path),
        excluded_nodes=find_nodes_to_exclude(source),
        quantized_nodes=[],
    )


def _quantize_everything(
    input_model_path: Path | str,
    output_model_path: Path | str,
    per_channel: bool = True,
    reduce_range: bool = False,
) -> QuantizedModel:
    """決定ヘッドも含めて量子化し、除外の記録だけを正しいものとして返す、欠陥のある量子化の代役。"""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    del reduce_range
    quantize_dynamic(
        model_input=str(input_model_path),
        model_output=str(output_model_path),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
    )
    source = onnx.load_model(str(input_model_path))
    return QuantizedModel(
        output_path=Path(output_model_path),
        excluded_nodes=find_nodes_to_exclude(source),
        quantized_nodes=[],
    )


@pytest.mark.parametrize(
    ("fake_quantize", "expected_fragment"),
    [
        (_write_unquantized_copy, "INT8 化されていません"),
        (_quantize_everything, "FP32 のままではありません"),
    ],
    ids=["backbone_not_quantized", "head_quantized"],
)
def test_create_quantized_bundle_reports_defective_quantization(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_quantize: Callable[..., QuantizedModel],
    expected_fragment: str,
) -> None:
    """バックボーンの量子化漏れと、ヘッドの量子化を、量子化後のグラフの違反として報告することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")
    monkeypatch.setattr("export.quantize.quantize_onnx_model", fake_quantize)

    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=tmp_path / "out",
        checkpoint_dir=checkpoint_dir,
        verify=False,
    )

    assert result.audit_passed is False
    int8_lines = [line for line in result.audit_violations if line.startswith("int8:")]
    assert any(expected_fragment in line for line in int8_lines), int8_lines
    assert not any(line.startswith("fp32:") for line in result.audit_violations)


def test_audit_quantized_bundle_returns_no_violation_for_correct_quantization(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """正しい量子化の結果に、違反が無いことを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    quantized = quantize_onnx_model(src_dir / "model.onnx", tmp_path / "int8.onnx")

    violations = audit_quantized_bundle(
        src_dir / "model.onnx",
        quantized.output_path,
        model.decision_head,
        quantized,
    )

    assert violations == []


def _prepare_cli_args(
    model: JevDecisionModel,
    tokenizer: PreTrainedTokenizerFast,
    tmp_path: Path,
    checkpoint_state: Mapping[str, Tensor],
) -> list[str]:
    """CLI の引数 (検証は省く) を作る。ONNX、トークナイザー、チェックポイントも用意する。"""
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(checkpoint_state, tmp_path / "ckpt")
    return [
        "--model-dir",
        str(src_dir),
        "--output-dir",
        str(tmp_path / "out"),
        "--checkpoint",
        str(checkpoint_dir),
        "--no-verify",
    ]


def test_main_requires_checkpoint_argument(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--checkpoint` を省くと、引数の誤りとして終了することを検証する。"""
    with pytest.raises(SystemExit) as exit_info:
        main(["--model-dir", "a", "--output-dir", "b"])

    assert exit_info.value.code == 2
    assert "--checkpoint" in capsys.readouterr().err


def test_main_exits_normally_when_audit_passes(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """監査に合格した場合は、終了せずに結果を JSON で出力することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    argv = _prepare_cli_args(model, tokenizer, tmp_path, model.state_dict())

    assert main(argv) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["audit_passed"] is True
    assert printed["parity_passed"] is None
    assert printed["top1_agreement_rate"] is None


def test_main_exits_with_code_1_when_audit_fails(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """監査に違反がある場合は、結果を出力した上で終了コード 1 で終了することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    torch.manual_seed(5)
    other_head = FiLMTypedDecisionHead(hidden_size=64, mlp_hidden_size=32)
    argv = _prepare_cli_args(
        model, tokenizer, tmp_path, _prefixed_head_state(other_head)
    )

    assert main(argv) == 1
    assert json.loads(capsys.readouterr().out)["audit_passed"] is False
    assert not (tmp_path / "out" / "model.onnx").exists()


def test_main_exits_with_code_2_when_checkpoint_is_missing(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """チェックポイントが無い場合は、成果物を作らずに、終了コード 2 で終了することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    argv = _prepare_cli_args(model, tokenizer, tmp_path, model.state_dict())
    (tmp_path / "ckpt" / "model.pt").unlink()

    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2
    assert "チェックポイントファイルが見つかりません" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_main_exits_with_code_1_when_checkpoint_is_corrupted(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """チェックポイントはあるが壊れていて読めない場合は、終了コード 1 で終了することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    argv = _prepare_cli_args(model, tokenizer, tmp_path, model.state_dict())
    (tmp_path / "ckpt" / "model.pt").write_bytes(b"not a checkpoint")

    assert main(argv) == 1


def test_main_exits_with_code_2_when_source_model_is_missing(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """入力の ONNX モデルが無い場合は、成果物を作らずに、終了コード 2 で終了することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    argv = _prepare_cli_args(model, tokenizer, tmp_path, model.state_dict())
    (tmp_path / "src" / "model.onnx").unlink()

    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2
    assert "入力 ONNX モデルが見つかりません" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_main_exits_with_code_2_when_source_tokenizer_is_missing(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """入力のトークナイザーが無い場合は、成果物を作らずに、終了コード 2 で終了することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    argv = _prepare_cli_args(model, tokenizer, tmp_path, model.state_dict())
    (tmp_path / "src" / "tokenizer.json").unlink()

    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2
    assert "トークナイザーが見つかりません" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_main_exits_with_code_1_when_only_parity_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """監査に合格してもパリティ検証に不合格の場合は、終了コード 1 で終了することを検証する。"""
    result = QuantizeResult(
        input_model_path=tmp_path / "in.onnx",
        output_model_path=tmp_path / "out.onnx",
        bundle_dir=tmp_path,
        original_size_bytes=10,
        quantized_size_bytes=5,
        compression_ratio=0.5,
        parity_passed=False,
        top1_agreement_rate=0.5,
        max_abs_error=1.0,
        mean_abs_error=0.5,
        excluded_nodes=[],
        quantized_nodes=[],
        audit_violations=[],
    )
    monkeypatch.setattr("export.quantize.create_quantized_bundle", lambda **_: result)
    (tmp_path / "model.onnx").write_bytes(b"")
    (tmp_path / "tokenizer.json").write_bytes(b"")
    (tmp_path / "model.pt").write_bytes(b"")

    argv = ["--model-dir", str(tmp_path), "--checkpoint", str(tmp_path)]
    assert main([*argv, "--output-dir", str(tmp_path / "out")]) == 1


def test_create_quantized_bundle_rejects_model_when_parity_fails(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """パリティ検証に不合格の場合に、`model.onnx` を出力先に残さないことを検証する。

    配布の手順が `model.onnx` の存在だけで成果物を採用しても、不合格のモデルを同梱しないため。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")
    monkeypatch.setattr(
        "export.quantize.verify_quantized_parity", lambda **_: (False, 0.5, 1.0, 0.5)
    )
    out_dir = tmp_path / "out"

    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=out_dir,
        checkpoint_dir=checkpoint_dir,
        verify=True,
    )

    assert result.parity_passed is False
    assert result.audit_passed is True
    assert result.rejected is True
    assert not (out_dir / "model.onnx").exists()
    assert (out_dir / "model.onnx.rejected").is_file()
    metadata = json.loads((out_dir / "quantize_metadata.json").read_text("utf-8"))
    assert metadata["quantize_result"]["rejected"] is True


def test_create_quantized_bundle_leaves_parity_unrecorded_when_verification_is_skipped(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """パリティ検証を省いた場合に、合否と一致率を測定値として記録しないことを検証する。

    検証していないモデルが、合格したモデルとして記録されるのを防ぐため。
    検証を省いただけでは、退避の対象にもならない。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")

    def fail_if_called(**_: object) -> tuple[bool, float | None, float, float]:
        raise AssertionError("検証を省いたのに、パリティ検証が呼ばれました。")

    monkeypatch.setattr("export.quantize.verify_quantized_parity", fail_if_called)
    out_dir = tmp_path / "out"

    result = create_quantized_bundle(
        source_model_dir=src_dir,
        output_bundle_dir=out_dir,
        checkpoint_dir=checkpoint_dir,
        verify=False,
    )

    assert result.parity_passed is None
    assert result.top1_agreement_rate is None
    assert result.rejected is False
    assert (out_dir / "model.onnx").is_file()
    assert not (out_dir / "model.onnx.rejected").exists()
    recorded = json.loads((out_dir / "quantize_metadata.json").read_text("utf-8"))[
        "quantize_result"
    ]
    assert recorded["parity_passed"] is None
    assert recorded["top1_agreement_rate"] is None
    assert recorded["rejected"] is False


def test_quantize_result_rejected_depends_only_on_audit_when_parity_is_unrecorded(
    tmp_path: Path,
) -> None:
    """合否が未記録 (None) のときは、不合格と見なさず、監査の違反だけで退避を判定することを検証する。"""

    def build(audit_violations: list[str]) -> QuantizeResult:
        return QuantizeResult(
            input_model_path=tmp_path / "in.onnx",
            output_model_path=tmp_path / "out.onnx",
            bundle_dir=tmp_path,
            original_size_bytes=10,
            quantized_size_bytes=5,
            compression_ratio=0.5,
            parity_passed=None,
            top1_agreement_rate=None,
            max_abs_error=0.0,
            mean_abs_error=0.0,
            excluded_nodes=[],
            quantized_nodes=[],
            audit_violations=audit_violations,
        )

    assert build([]).rejected is False
    assert build(["int8: 違反"]).rejected is True


def test_create_quantized_bundle_rejects_model_when_audit_raises(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """監査が例外で落ちた場合も、`model.onnx` を出力先に残さず、例外を送出することを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")

    def _raise(*_: object) -> list[str]:
        raise ValueError("グラフをたどれません。")

    monkeypatch.setattr("export.quantize.audit_quantized_bundle", _raise)
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="グラフをたどれません"):
        create_quantized_bundle(
            source_model_dir=src_dir,
            output_bundle_dir=out_dir,
            checkpoint_dir=checkpoint_dir,
            verify=False,
        )

    assert not (out_dir / "model.onnx").exists()
    assert (out_dir / "model.onnx.rejected").is_file()


def test_create_quantized_bundle_rejects_model_when_parity_raises(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """パリティ検証が例外で落ちた場合も、`model.onnx` を出力先に残さないことを検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    _randomize_film(model)
    src_dir = tmp_path / "src"
    _export_source_bundle(model, tokenizer, src_dir)
    checkpoint_dir = _save_checkpoint(model.state_dict(), tmp_path / "ckpt")

    def _raise(**_: object) -> tuple[bool, float, float, float]:
        raise RuntimeError("推論に失敗しました。")

    monkeypatch.setattr("export.quantize.verify_quantized_parity", _raise)
    out_dir = tmp_path / "out"

    with pytest.raises(RuntimeError, match="推論に失敗しました"):
        create_quantized_bundle(
            source_model_dir=src_dir,
            output_bundle_dir=out_dir,
            checkpoint_dir=checkpoint_dir,
            verify=True,
        )

    assert not (out_dir / "model.onnx").exists()
    assert (out_dir / "model.onnx.rejected").is_file()


def test_default_model_dir_points_to_repository_root_models() -> None:
    """既定の入力は、実行したディレクトリによらず、リポジトリのルートの `models/default` を指す。"""
    from export import quantize

    root = Path(quantize.__file__).resolve().parent.parent.parent
    assert quantize.DEFAULT_MODEL_DIR == root / "models" / "default"
    assert (root / "Cargo.toml").is_file()


def test_main_requires_output_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--output-dir` を省いた場合は、既存の成果物を上書きしないよう、引数の誤りとして終了コード 2 で止まる。"""
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()

    with pytest.raises(SystemExit) as raised:
        main(["--checkpoint", str(checkpoint)])

    assert raised.value.code == 2
    assert "--output-dir" in capsys.readouterr().err


def test_main_uses_default_model_dir_when_not_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--model-dir` を省くと、モジュールの既定の入力を使う。"""
    from export import quantize

    model_dir = tmp_path / "default"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"")
    (model_dir / "tokenizer.json").write_bytes(b"")
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"")
    captured: dict[str, object] = {}

    def stop(**kwargs: object) -> None:
        captured.update(kwargs)
        raise RuntimeError("量子化の処理は、実行しない。")

    monkeypatch.setattr(quantize, "DEFAULT_MODEL_DIR", model_dir)
    monkeypatch.setattr(quantize, "create_quantized_bundle", stop)

    code = quantize.main(
        ["--checkpoint", str(checkpoint), "--output-dir", str(tmp_path / "out")]
    )

    assert code == 1
    assert captured["source_model_dir"] == str(model_dir)
    assert captured["output_bundle_dir"] == str(tmp_path / "out")
