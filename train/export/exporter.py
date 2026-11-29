"""ONNX グラフエクスポートモジュール。

学習・較正された JevDecisionModel を、Rust ランタイムが直接実行可能な
静的計算グラフ (model.onnx) として出力する。
動的軸 (バッチサイズ、系列長、候補数) の完全分離および静的トポロジー検証を行う。
"""

import logging
from pathlib import Path
from typing import Any

import onnx
import torch
from torch import Tensor

from contract import (
    CONTRACT_VERSION,
    METADATA_KEY_CONTRACT_VERSION,
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from models.decision_head import NUM_QUESTION_TYPES, JevDecisionModel

logger = logging.getLogger(__name__)

DEFAULT_OPSET_VERSION: int = 17
"""推奨される標準 ONNX Opset バージョン。"""

MIN_DUMMY_NUM_OPTIONS: int = 2
"""ダミー入力の候補数の下限。有効な候補を残した行に、-1 のパディングを置ける最小の数。"""


def build_dummy_inputs(
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    num_options: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """トレースに使うダミー入力を、型の混在と候補のパディングを含めて作る。

    型の番号は、行の順に Choice、Score、Noul を繰り返す。
    候補の位置は系列内に等間隔に置き、末尾の行の最後の候補だけを -1 (パディング) にする。

    Args:
        vocab_size (int): バックボーンの語彙数。トークン ID はこの範囲から選ぶ。
        batch_size (int): バッチサイズ。型の種類数 (`NUM_QUESTION_TYPES`) 以上。
        seq_len (int): 系列長。`num_options` より大きい値。
        num_options (int): 候補数。`MIN_DUMMY_NUM_OPTIONS` 以上。

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor]: いずれも int64 で、順に次のテンソル。
            - `input_ids` `[batch_size, seq_len]`
            - `attention_mask` `[batch_size, seq_len]` (全て 1)。
            - `op_indices` `[batch_size, num_options]`
            - `question_type` `[batch_size]`

    Raises:
        ValueError: `batch_size` または `num_options` が下限より小さい場合、
            または `seq_len` が `num_options` 以下の場合。
    """
    if batch_size < NUM_QUESTION_TYPES:
        raise ValueError(
            f"ダミー入力のバッチサイズは {NUM_QUESTION_TYPES} 以上が必要です (全ての型を混ぜるため): {batch_size}。"
        )
    if num_options < MIN_DUMMY_NUM_OPTIONS:
        raise ValueError(
            f"ダミー入力の候補数は {MIN_DUMMY_NUM_OPTIONS} 以上が必要です (-1 のパディングを含めるため): {num_options}。"
        )
    if seq_len <= num_options:
        raise ValueError(
            f"ダミー入力の系列長は {num_options + 1} 以上が必要です (全ての候補の位置を系列内に置くため): {seq_len}。"
        )

    input_ids = torch.randint(
        0, min(vocab_size, 1000), (batch_size, seq_len), dtype=torch.long
    )
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    step = max(1, seq_len // (num_options + 1))
    op_positions = step * torch.arange(1, num_options + 1, dtype=torch.long)
    op_indices = op_positions.repeat(batch_size, 1)
    op_indices[-1, -1] = -1

    # 型の番号はテンソルで渡し、グラフの入力にする。文字列で渡すと、番号が定数としてグラフに入る。
    question_type = torch.arange(batch_size, dtype=torch.long) % NUM_QUESTION_TYPES

    return input_ids, attention_mask, op_indices, question_type


def export_onnx_model(
    model: JevDecisionModel,
    output_path: Path | str,
    opset_version: int = DEFAULT_OPSET_VERSION,
    dummy_batch_size: int = NUM_QUESTION_TYPES,
    dummy_seq_len: int = 16,
    dummy_num_options: int = 3,
    verbose: bool = False,
) -> Path:
    """JevDecisionModel を ONNX 形式でエクスポートし、グラフの整合性を検証する。

    内部処理手順:
    1. モデルを推論評価モード (`model.eval()`) に設定し、勾配計算を無効化する。
    2. バックボーンの未サポートカーネルを回避するため、アテンション実装を `eager` に設定する。
    3. `build_dummy_inputs` で、3 つの型と -1 の候補を含む `int64` のダミー入力テンソルを生成する。
    4. `torch.onnx.export` を TorchScript 方式 (`dynamo=False`) で呼び出し、動的軸をバッチ・系列長・候補数に分離してエクスポートする。
    5. `onnx.checker` および `onnx.shape_inference` で静的トポロジーおよび次元伝播を検証する。
    6. 契約の版を `metadata_props` に記録して保存する。

    Args:
        model (JevDecisionModel): エクスポート対象の Jev 決定モデル。
        output_path (Path | str): 出力先 ONNX ファイルパス (`model.onnx`)。
        opset_version (int): ONNX Opset バージョン (デフォルト: 17)。
        dummy_batch_size (int): トレーシングに使用するダミーバッチサイズ (型の種類数以上)。
        dummy_seq_len (int): トレーシングに使用するダミー系列長 (`dummy_num_options` より大きい値)。
        dummy_num_options (int): トレーシングに使用するダミー候補数 (`MIN_DUMMY_NUM_OPTIONS` 以上)。
        verbose (bool): エクスポートログの詳細出力フラグ。

    Returns:
        Path: 保存された ONNX ファイルパス。

    Raises:
        ValueError: 出力パスが無効な場合、トポロジー検査に失敗した場合、
            ダミー入力のバッチサイズか候補数が下限より小さい場合、
            または `dummy_seq_len` が `dummy_num_options` 以下の場合。
    """
    export_file = Path(output_path)
    export_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. モデルの評価モード化および勾配追跡の停止
    model.eval()
    model.requires_grad_(False)

    # 2. ModernBERT のアテンション展開設定 (FlashAttention / SDPA 回避)
    if hasattr(model.backbone, "config"):
        model.backbone.config._attn_implementation = "eager"
        model.backbone.config.attn_implementation = "eager"

    # 3. ダミー入力の作成 (すべて int64 型)
    dummy_inputs = build_dummy_inputs(
        vocab_size=getattr(model.backbone.config, "vocab_size", 50368),
        batch_size=dummy_batch_size,
        seq_len=dummy_seq_len,
        num_options=dummy_num_options,
    )

    # テンソル契約の取得
    input_names = model.get_input_names()
    output_names = model.get_output_names()
    dynamic_axes = model.get_dynamic_axes()

    logger.info(
        "ONNX エクスポートを開始します (出力先: %s, opset: %d)...",
        export_file,
        opset_version,
    )
    logger.info("入力テンソル名: %s, 出力テンソル名: %s", input_names, output_names)
    logger.info("動的軸定義: %s", dynamic_axes)

    # 4. torch.onnx.export の実行。
    # TorchScript 方式 (`dynamo=False`) に固定する。`dynamo=True` はノード名の付け方が変わるため、
    # `export/quantize.py` の除外判定が全ての MatMul を除外し、エラーを出さずに量子化されないモデルになる。
    # 方式を変える場合は、除外判定の作り替えと、量子化によるバッチ間のずれの再測定が必要である。
    torch.onnx.export(
        model,
        dummy_inputs,
        str(export_file),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
        verbose=verbose,
    )

    # 5. ONNX グラフの構文チェックと形状推論
    logger.info("エクスポートされた ONNX グラフのトポロジー検査を実行中...")
    model_proto = onnx.load_model(str(export_file))
    onnx.checker.check_model(model_proto)

    logger.info("ONNX 形状推論 (Shape Inference) を実行中...")
    inferred_proto = onnx.shape_inference.infer_shapes(model_proto)

    # 量子化と ORT のグラフ最適化はこの記録を引き継ぐため、後段では入れ直さない。
    inferred_proto.metadata_props.add(
        key=METADATA_KEY_CONTRACT_VERSION, value=CONTRACT_VERSION
    )
    onnx.save_model(inferred_proto, str(export_file))

    # 契約仕様 (テンソル名と次元数) の簡易検証
    _validate_contract_names_and_ranks(inferred_proto)

    logger.info(
        "ONNX グラフのエクスポートおよび静的検証が完了しました: %s", export_file
    )
    return export_file


def _validate_contract_names_and_ranks(model_proto: Any) -> None:
    """ONNX グラフの入出力テンソル名、ランク、型の番号の dtype が契約を満たすか検証する。

    Args:
        model_proto (Any): ONNX モデルプロトコルバッファ。

    Raises:
        ValueError: テンソル名、ランク、`question_type` の dtype が契約仕様を満たさない場合。
    """
    graph = model_proto.graph
    expected_inputs = [
        TENSOR_INPUT_IDS,
        TENSOR_ATTENTION_MASK,
        TENSOR_OP_INDICES,
        TENSOR_QUESTION_TYPE,
    ]
    actual_inputs = [inp.name for inp in graph.input]

    for exp in expected_inputs:
        if exp not in actual_inputs:
            raise ValueError(
                f"ONNX 入力テンソル契約違反: 期待される入力 '{exp}' がグラフ内に見つかりません: {actual_inputs}。"
            )

    question_type_input = next(
        inp for inp in graph.input if inp.name == TENSOR_QUESTION_TYPE
    )
    question_type = question_type_input.type.tensor_type
    if question_type.elem_type != onnx.TensorProto.INT64:
        raise ValueError(
            f"ONNX 入力テンソル契約違反: '{TENSOR_QUESTION_TYPE}' は int64 である必要がありますが、型番号 {question_type.elem_type} です。"
        )
    if len(question_type.shape.dim) != 1:
        raise ValueError(
            f"ONNX 入力テンソル契約違反: '{TENSOR_QUESTION_TYPE}' の次元数は 1 [batch_size] である必要がありますが、{len(question_type.shape.dim)} 次元です。"
        )

    expected_outputs = [TENSOR_LOGITS]
    actual_outputs = [out.name for out in graph.output]

    for exp in expected_outputs:
        if exp not in actual_outputs:
            raise ValueError(
                f"ONNX 出力テンソル契約違反: 期待される出力 '{exp}' がグラフ内に見つかりません: {actual_outputs}。"
            )

    # 出力 logits の次元数が 2 であることを確認
    logits_output = next(out for out in graph.output if out.name == TENSOR_LOGITS)
    rank = len(logits_output.type.tensor_type.shape.dim)
    if rank != 2:
        raise ValueError(
            f"ONNX 出力テンソル契約違反: '{TENSOR_LOGITS}' の次元数は 2 [batch_size, num_options] である必要がありますが、{rank} 次元です。"
        )
