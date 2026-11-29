"""ONNX ハイブリッド動的 INT8 量子化パイプラインのテストスイート。

デシジョンヘッド (OptionGatherLayer, out_proj) の除外完全性、
動的軸の保持、および成果物バンドル・メタデータの整合性を網羅的に検証する。
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
    TOKEN_OPTION_MARKER,
)
from export.exporter import export_onnx_model
from export.quantize import (
    create_quantized_bundle,
    find_nodes_to_exclude,
    is_backbone_node,
    quantize_onnx_model,
    verify_quantized_parity,
)
from models.decision_head import JevDecisionModel


@pytest.fixture
def lightweight_model_and_tokenizer(
    tmp_path: Path,
) -> tuple[JevDecisionModel, PreTrainedTokenizerFast]:
    """テスト用の軽量バックボーンを持つ JevDecisionModel とトークナイザーを準備するフィクスチャ。

    Args:
        tmp_path (Path): pytest 提供の一時ディレクトリ。

    Returns:
        tuple[JevDecisionModel, PreTrainedTokenizerFast]: 軽量モデルとトークナイザーのタプル。
    """
    config = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    config.num_hidden_layers = 2
    if hasattr(config, "layer_types") and isinstance(config.layer_types, list):
        config.layer_types = config.layer_types[:2]
    config.hidden_size = 64
    config.intermediate_size = 128
    config.num_attention_heads = 4
    config._attn_implementation = "eager"

    raw_tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    assert raw_tokenizer is not None
    tokenizer = cast(PreTrainedTokenizerFast, raw_tokenizer)
    if TOKEN_OPTION_MARKER not in tokenizer.get_vocab():
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [TOKEN_OPTION_MARKER]}
        )

    backbone = AutoModel.from_config(config)
    backbone.resize_token_embeddings(len(tokenizer))

    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=32)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def test_is_backbone_node_classification() -> None:
    """バックボーン内外のノード名分類が正しく機能するか検証する。"""
    assert is_backbone_node("/backbone/layers.0/attn/q_proj/MatMul")
    assert is_backbone_node("backbone.embeddings.tok_embeddings.Gather")
    assert is_backbone_node("/model/encoder/layer.1/attention/self/MatMul")
    assert not is_backbone_node("/decision_head/dense/MatMul")
    assert not is_backbone_node("/decision_head/out_proj/MatMul")
    assert not is_backbone_node("/gather_layer/GatherElements")
    assert not is_backbone_node("/sab/q_proj/MatMul")


def test_find_nodes_to_exclude_logic(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """ONNX グラフからデシジョンヘッド関連ノードのみが厳格に除外されるか検証する。

    検証項目:
    - デシジョンヘッドの MatMul / Gemm が除外リストに含まれること。
    - バックボーンの MatMul が除外リストに含まれないこと。
    """
    model, _ = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "model.onnx"

    export_onnx_model(
        model=model,
        output_path=onnx_file,
        opset_version=17,
    )

    model_proto = onnx.load_model(str(onnx_file))
    excluded = find_nodes_to_exclude(model_proto)

    assert len(excluded) > 0

    # バックボーンのノードが誤って除外されていないことを確認
    for name in excluded:
        assert not is_backbone_node(name), (
            f"バックボーンノードが誤って除外リストに入っています: {name}。"
        )

    # 決定ヘッドノードが除外されていることを確認
    head_nodes = [
        n.name
        for n in model_proto.graph.node
        if "decision_head" in n.name and ("MatMul" in n.name or "Gemm" in n.name)
    ]
    assert head_nodes, "決定ヘッドの MatMul / Gemm がグラフに見つかりません。"
    for hn in head_nodes:
        assert hn in excluded, (
            f"決定ヘッドのノードが除外リストに含まれていません: {hn}。"
        )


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
    )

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


def test_create_quantized_bundle_generation(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """成果物バンドル作成関数がアセット複製とメタデータ出力を行うか検証する。"""
    model, tokenizer = lightweight_model_and_tokenizer
    src_dir = tmp_path / "src_model"
    src_dir.mkdir(parents=True, exist_ok=True)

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
        per_channel=True,
        verify=False,
    )
    assert result.bundle_dir == out_bundle_dir.resolve()
    assert result.parity_passed is True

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
