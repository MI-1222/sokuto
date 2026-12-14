"""ONNX INT8 PTQ (Post-Training Quantization) 量子化パイプライン。

学習・エクスポート済みの FP32 ONNX モデルに対して、動的 INT8 量子化 (Dynamic Quantization) を適用する。
決定ヘッド側の演算を FP32 に残す Selective Quantization を行い、
成果物バンドルの完全性検証、FP32 モデルとのパリティ検証、量子化の前後のグラフの監査を実施する。

パリティ検証かグラフの監査に不合格の場合は、`model.onnx` を `model.onnx.rejected` に改名して退避し、
CLI は終了コード 1 で終了する (検証が例外で落ちた場合も改名する)。
例外で終了した場合の終了コードも 1 である。
`--no-verify` はパリティ検証だけを省き、グラフの監査は省かない。
"""

import argparse
import datetime
import json
import logging
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

# train ディレクトリ直下のモジュールを検索可能にする
_TRAIN_DIR = Path(__file__).resolve().parent.parent
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from common.verdict import format_verdict
from contract import (
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from data.schema import QuestionType
from export.bundle import write_bundle_calibration
from export.graph_audit import audit_exported_graph, audit_quantized_graph
from export.head_nodes import (
    HEAD_INITIALIZER_PREFIX,
    QUANTIZED_OP_TYPES,
    find_nodes_to_exclude,
)
from models.decision_head import (
    NUM_QUESTION_TYPES,
    QUESTION_TYPE_IDS,
    FiLMTypedDecisionHead,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR: Path = _TRAIN_DIR.parent / "models" / "default"
"""`--model-dir` の既定値。実行したディレクトリによらず、リポジトリのルートの `models/default/` を指す (`export.run_export` の出力先と同じ)。"""

CHECKPOINT_FILE_NAME: str = "model.pt"
"""チェックポイントのディレクトリに置く、重みのファイル名。"""

REJECTED_MODEL_SUFFIX: str = ".rejected"
"""検証に不合格のモデルの、改名後のファイル名に足す接尾辞。`model.onnx.rejected` になる。"""

HEAD_HIDDEN_SIZE_KEY: str = "sab.q_proj.weight"
"""ヘッドの隠れ層の次元 (行数) を示す重みの名前。接頭辞は含まない。"""

HEAD_MLP_HIDDEN_SIZE_KEY: str = "option_scorer.dense.weight"
"""ヘッドの MLP の中間層の次元 (行数) を示す重みの名前。接頭辞は含まない。"""


@dataclass
class QuantizedModel:
    """量子化したモデルと、ノードごとの扱い。

    ノード名は、どちらも量子化前のグラフの名前で、昇順に並ぶ。

    Attributes:
        output_path (Path): 出力 INT8 ONNX ファイルパス。
        excluded_nodes (list[str]): 量子化から除外したノード (対象外の種類の演算を含む)。
        quantized_nodes (list[str]): INT8 の演算に置き換わったノード。
    """

    output_path: Path
    excluded_nodes: list[str]
    quantized_nodes: list[str]


@dataclass
class QuantizeResult:
    """量子化処理およびパリティ検証の結果データクラス。

    Attributes:
        input_model_path (Path): 入力 FP32 ONNX ファイルパス。
        output_model_path (Path): 出力 INT8 ONNX ファイルパス。
            不合格の場合は、改名後のパス (`model.onnx.rejected`)。
        bundle_dir (Path): 成果物バンドル格納ディレクトリ。
        original_size_bytes (int): 量子化前のファイルサイズ (バイト)。
        quantized_size_bytes (int): 量子化後のファイルサイズ (バイト)。
        compression_ratio (float): 圧縮率 (1.0 - quantized / original)。
        parity_passed (bool | None): パリティ検証に合格したかどうか。
            検証を省いた場合は None で、合格とも不合格とも見なさない。
        top1_agreement_rate (float | None): FP32 と INT8 の Top-1 決定一致率。
            FP32 側の上位 2 候補の確率の差が `PARITY_DECISION_MARGIN` 以上の入力での値。
            該当する入力が無く、判定の一致を確かめられなかった場合と、検証を省いた場合は None。
        max_abs_error (float): ロジットの最大絶対誤差。検証を省いた場合は、測定せず 0.0 を入れる。
        mean_abs_error (float): ロジットの平均絶対誤差。検証を省いた場合は、測定せず 0.0 を入れる。
        excluded_nodes (list[str]): 量子化から除外したノードの名前。
        quantized_nodes (list[str]): INT8 の演算に置き換わったノードの名前。
        audit_violations (list[str]): グラフの監査の違反。先頭に `fp32:` か `int8:` が付く。
            違反が無ければ空。
    """

    input_model_path: Path
    output_model_path: Path
    bundle_dir: Path
    original_size_bytes: int
    quantized_size_bytes: int
    compression_ratio: float
    parity_passed: bool | None
    top1_agreement_rate: float | None
    max_abs_error: float
    mean_abs_error: float
    excluded_nodes: list[str]
    quantized_nodes: list[str]
    audit_violations: list[str]

    @property
    def audit_passed(self) -> bool:
        """グラフの監査に違反が無かったかどうか。"""
        return not self.audit_violations

    @property
    def rejected(self) -> bool:
        """パリティ検証かグラフの監査に不合格で、モデルを改名して退避したかどうか。

        検証を省いた場合 (`parity_passed` が None) は、検証の不合格に数えない。
        """
        return self.parity_passed is False or not self.audit_passed

    def to_dict(self) -> dict[str, Any]:
        """辞書形式に変換する。

        Returns:
            dict[str, Any]: シリアライズ可能な検証結果辞書。
        """
        return {
            "input_model_path": str(self.input_model_path),
            "output_model_path": str(self.output_model_path),
            "bundle_dir": str(self.bundle_dir),
            "original_size_bytes": self.original_size_bytes,
            "quantized_size_bytes": self.quantized_size_bytes,
            "compression_ratio": self.compression_ratio,
            "parity_passed": self.parity_passed,
            "top1_agreement_rate": self.top1_agreement_rate,
            "max_abs_error": self.max_abs_error,
            "mean_abs_error": self.mean_abs_error,
            "excluded_nodes": self.excluded_nodes,
            "quantized_nodes": self.quantized_nodes,
            "audit_passed": self.audit_passed,
            "audit_violations": self.audit_violations,
            "rejected": self.rejected,
        }


def quantize_onnx_model(
    input_model_path: Path | str,
    output_model_path: Path | str,
    per_channel: bool = True,
    reduce_range: bool = False,
) -> QuantizedModel:
    """ONNX モデルに対してハイブリッド動的 INT8 量子化を実行する。

    重みが定数の MatMul と Gemm を INT8 化し、`find_nodes_to_exclude` が選ぶ
    決定ヘッド側のノードは FP32 に残す。出力名と入力の次元数の検証も併せて実施する。

    Args:
        input_model_path (Path | str): 入力 FP32 ONNX ファイルパス。
        output_model_path (Path | str): 出力 INT8 ONNX ファイルパス。
        per_channel (bool): チャンネル単位での重み量子化フラグ (デフォルト: True)。
        reduce_range (bool): 7bit への範囲縮小フラグ (デフォルト: False)。

    Returns:
        QuantizedModel: 生成したファイルのパスと、除外したノード、量子化したノードの一覧。

    Raises:
        FileNotFoundError: 入力ファイルが存在しない場合。
        ValueError: 除外するノードを決められない場合、
            または出力テンソル契約か入力の次元数が満たされない場合。
    """
    input_path = Path(input_model_path).resolve()
    output_path = Path(output_model_path).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"入力モデルが見つかりません: {input_path}。")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("ONNX モデルを読み込み、除外対象ノードを特定中: %s...", input_path)
    model_proto = onnx.load(str(input_path))
    nodes_to_exclude = find_nodes_to_exclude(model_proto)
    logger.info("量子化から除外するノード数: %d", len(nodes_to_exclude))
    # ORT の動的量子化は、Gemm を `{名前}_MatMul` の MatMul に置き換えてから除外を判定する。
    gemm_aliases = [
        f"{node.name}_MatMul"
        for node in model_proto.graph.node
        if node.op_type == "Gemm" and node.name in nodes_to_exclude
    ]

    logger.info("動的 INT8 量子化を実行中 (per_channel=%s)...", per_channel)
    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        op_types_to_quantize=list(QUANTIZED_OP_TYPES),
        per_channel=per_channel,
        reduce_range=reduce_range,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=nodes_to_exclude + gemm_aliases,
    )

    # 出力モデルの構造および整合性検証
    logger.info("量子化後 ONNX グラフの整合性および契約を検証中...")
    quantized_proto = onnx.load(str(output_path))
    onnx.checker.check_model(quantized_proto)

    output_names = [out.name for out in quantized_proto.graph.output]
    if TENSOR_LOGITS not in output_names:
        raise ValueError(
            f"量子化後のモデルに出力テンソル '{TENSOR_LOGITS}' が存在しません: {output_names}。"
        )

    # 動的軸の存在検証
    for inp in quantized_proto.graph.input:
        if inp.name in (TENSOR_INPUT_IDS, TENSOR_ATTENTION_MASK, TENSOR_OP_INDICES):
            dims = inp.type.tensor_type.shape.dim
            if len(dims) != 2:
                raise ValueError(
                    f"入力テンソル '{inp.name}' の次元数が不正です (期待値: 2, 実際: {len(dims)})。"
                )

    # 量子化した結果は、出力のグラフにある `MatMulInteger` の名前から、元のノードに対応付ける。
    # 接尾辞は演算ごとに分ける。分けないと、MatMul `x` の判定が MatMul `x_MatMul` の結果と一致する。
    integer_nodes = {
        node.name
        for node in quantized_proto.graph.node
        if node.op_type == "MatMulInteger"
    }
    integer_suffixes = {"MatMul": "_quant", "Gemm": "_MatMul_quant"}
    quantized_nodes = sorted(
        node.name
        for node in model_proto.graph.node
        if node.op_type in integer_suffixes
        and f"{node.name}{integer_suffixes[node.op_type]}" in integer_nodes
    )
    logger.info("INT8 化したノード数: %d", len(quantized_nodes))

    logger.info("動的 INT8 量子化が完了しました: %s", output_path)
    return QuantizedModel(
        output_path=output_path,
        excluded_nodes=nodes_to_exclude,
        quantized_nodes=quantized_nodes,
    )


REPRESENTATIVE_SAMPLES: list[tuple[str, list[str]]] = [
    (
        "商品の発送状況を確認したいです。",
        ["配送中", "準備中", "配達完了", "キャンセル"],
    ),
    (
        "パスワードを再発行したいです。",
        ["メール送信", "再設定画面へ", "問い合わせ", "ログイン"],
    ),
    (
        "この製品は防水機能が付いていますか？",
        ["完全防水", "生活防水", "非防水", "未確認"],
    ),
    (
        "契約プランをアップグレードしたいです。",
        ["プレミアムプラン", "スタンダードプラン", "ライトプラン"],
    ),
    (
        "初期不良の疑いがあります。",
        ["交換を依頼", "修理を依頼", "返品を依頼", "様子見"],
    ),
    (
        "アカウントを退会する方法を教えてください。",
        ["退会手続きへ", "一時休止", "プラン解約", "継続"],
    ),
    (
        "支払い方法を変更したいです。",
        ["クレジットカード", "銀行振込", "コンビニ決済", "電子マネー"],
    ),
    (
        "領収書を発行してほしいです。",
        ["PDFでダウンロード", "郵送希望", "電子領収書", "再発行"],
    ),
    (
        "画面がフリーズして動きません。",
        ["再起動する", "キャッシュ削除", "アプリ再インストール", "端末初期化"],
    ),
    (
        "最新バージョンへのアップデートが必要です。",
        ["今すぐ更新", "後で通知", "自動更新", "キャンセル"],
    ),
]
"""パリティ検証に使用する代表的な日本語タスクサンプル群。"""

PARITY_DECISION_MARGIN: float = 0.1
"""判定の一致を数える入力の、FP32 側の上位 2 候補の確率の差の下限。

確率は、ロジットの温度 1 の softmax である。
拮抗した入力は、量子化の誤差が小さくても判定が入れ替わるため、判定の一致に数えない。
評価一式で FP32 と量子化後のモデルを比べる判定 (`export.parity_gate.QuantizationGateCriteria`) の
`decision_margin` と同じ値にする。
"""


def _top_two_probability_margin(logits: np.ndarray) -> float:
    """ロジットの温度 1 の softmax で、上位 2 候補の確率の差を求める。

    Args:
        logits (np.ndarray): 1 つの質問の、有効な候補のロジット (1 次元)。

    Returns:
        float: 上位 2 候補の確率の差。候補が 1 つの場合は、その確率 (1.0)。
    """
    shifted = np.exp(logits - np.max(logits))
    probabilities = np.sort(shifted / shifted.sum())[::-1]
    if probabilities.size < 2:
        return float(probabilities[0])
    return float(probabilities[0] - probabilities[1])


def verify_quantized_parity(
    fp32_model_path: Path | str,
    int8_model_path: Path | str,
    tokenizer_path: Path | str | None = None,
    num_synthetic_samples: int = 20,
    seq_len: int = 48,
) -> tuple[bool, float | None, float, float]:
    """FP32 モデルと INT8 モデルの出力ロジットおよび決定一致率を突き合わせ検証する。

    代表的な自然言語サンプルによる意味空間での Top-1 決定一致率、
    および多様な候補数・無効候補パディング (-1) を含む合成テンソルでの
    動的軸ロバスト性とコサイン類似度・MAE を総合評価する。
    グラフに質問の型の入力がある場合は、代表サンプルには Choice を、合成テンソルには 3 つの型を渡す。

    判定の一致は、FP32 側の上位 2 候補の確率の差が `PARITY_DECISION_MARGIN` 以上の入力でだけ数え、
    その全てが一致することを求める。該当する入力が無い場合は、判定の一致を確かめられないため不合格とする。
    代表サンプルの判定が 1 件も無い場合 (トークナイザーが無い場合など) は、合成入力の先頭の行で判定を数える。
    この検証は系列長を推論サーバーと同じ 4 の倍数にそろえないため、値はサーバーの経路の差とは一致しない。

    Args:
        fp32_model_path (Path | str): 元の FP32 モデルファイルパス。
        int8_model_path (Path | str): 量子化後の INT8 モデルファイルパス。
        tokenizer_path (Path | str | None): トークナイザーファイルパス (`tokenizer.json`)。
        num_synthetic_samples (int): 合成検証サンプル数 (デフォルト: 20)。
        seq_len (int): 基準系列長 (デフォルト: 48)。

    Returns:
        tuple[bool, float | None, float, float]: (合格フラグ, Top-1一致率, 最大絶対誤差, 平均絶対誤差)。
            Top-1 一致率は、判定の一致を数えた入力での値。該当する入力が無い場合は None。
    """
    opts = ort.SessionOptions()
    opts.log_severity_level = 3

    fp32_sess = ort.InferenceSession(
        str(fp32_model_path), opts, providers=["CPUExecutionProvider"]
    )
    int8_sess = ort.InferenceSession(
        str(int8_model_path), opts, providers=["CPUExecutionProvider"]
    )

    # 質問の型の入力を持たないグラフ (旧契約) も検証できるように、入力の有無を調べる。
    accepts_question_type = any(
        inp.name == TENSOR_QUESTION_TYPE for inp in fp32_sess.get_inputs()
    )

    # 判定を比べた入力の数と、判定の一致を数える入力 (上位 2 候補の差が下限以上) の一致の有無。
    total_decisions = 0
    confident_agreements: list[bool] = []
    all_abs_errors: list[float] = []
    cosine_sims: list[float] = []

    # 1. 自然言語テキストによる実質的パリティ検証 (tokenizer.json が利用可能な場合)
    tok_file = Path(tokenizer_path) if tokenizer_path is not None else None
    if tok_file is not None and tok_file.exists():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_file))
            op_token_id = tok.token_to_id("[OP]")
            if op_token_id is not None:
                for text, options in REPRESENTATIVE_SAMPLES:
                    full_text = text
                    for opt in options:
                        full_text += f" [OP] {opt}"

                    enc = tok.encode(full_text)
                    input_ids = np.array([enc.ids], dtype=np.int64)
                    attention_mask = np.array([enc.attention_mask], dtype=np.int64)
                    op_indices_list = [
                        i for i, tid in enumerate(enc.ids) if tid == op_token_id
                    ]
                    if not op_indices_list:
                        continue
                    op_indices = np.array([op_indices_list], dtype=np.int64)

                    feed = {
                        TENSOR_INPUT_IDS: input_ids,
                        TENSOR_ATTENTION_MASK: attention_mask,
                        TENSOR_OP_INDICES: op_indices,
                    }
                    if accepts_question_type:
                        # 代表サンプルは、全て Choice の質問である。
                        feed[TENSOR_QUESTION_TYPE] = np.array(
                            [QUESTION_TYPE_IDS[QuestionType.CHOICE]], dtype=np.int64
                        )

                    fp32_runs = fp32_sess.run([TENSOR_LOGITS], feed)
                    int8_runs = int8_sess.run([TENSOR_LOGITS], feed)
                    fp32_res = fp32_runs[0]
                    int8_res = int8_runs[0]
                    assert isinstance(fp32_res, np.ndarray)
                    assert isinstance(int8_res, np.ndarray)
                    fp32_out = fp32_res[0]
                    int8_out = int8_res[0]

                    fp32_choice = int(np.argmax(fp32_out))
                    int8_choice = int(np.argmax(int8_out))

                    total_decisions += 1
                    if _top_two_probability_margin(fp32_out) >= PARITY_DECISION_MARGIN:
                        confident_agreements.append(fp32_choice == int8_choice)

                    abs_err = np.abs(fp32_out - int8_out)
                    all_abs_errors.extend(abs_err.tolist())

                    norm_fp32 = np.linalg.norm(fp32_out)
                    norm_int8 = np.linalg.norm(int8_out)
                    if norm_fp32 > 1e-6 and norm_int8 > 1e-6:
                        cos_sim = float(
                            np.dot(fp32_out, int8_out) / (norm_fp32 * norm_int8)
                        )
                        cosine_sims.append(cos_sim)
        except (ImportError, RuntimeError, ValueError) as e:
            logger.warning("テキストベースのパリティ検証をスキップしました: %s。", e)

    # 2. 合成入力テンソルによる動的軸ストレステスト
    rng = np.random.RandomState(42)

    for i in range(num_synthetic_samples):
        cur_options = 2 + (i % 6)
        cur_seq_len = max(seq_len, (cur_options + 2) * 5)
        batch_size = 1 if i % 2 == 0 else 2

        input_ids = rng.randint(0, 1000, size=(batch_size, cur_seq_len), dtype=np.int64)
        attention_mask = np.ones((batch_size, cur_seq_len), dtype=np.int64)

        step = max(1, cur_seq_len // (cur_options + 2))
        op_list = [step * (j + 1) for j in range(cur_options)]

        op_indices_list: list[list[int]] = []
        for b in range(batch_size):
            b_ops = list(op_list)
            if b > 0 and cur_options > 2:
                b_ops[-1] = -1
            op_indices_list.append(b_ops)

        op_indices = np.array(op_indices_list, dtype=np.int64)

        feed_dict = {
            TENSOR_INPUT_IDS: input_ids,
            TENSOR_ATTENTION_MASK: attention_mask,
            TENSOR_OP_INDICES: op_indices,
        }
        if accepts_question_type:
            feed_dict[TENSOR_QUESTION_TYPE] = (
                np.arange(batch_size, dtype=np.int64) + i
            ) % NUM_QUESTION_TYPES

        fp32_runs = fp32_sess.run([TENSOR_LOGITS], feed_dict)
        int8_runs = int8_sess.run([TENSOR_LOGITS], feed_dict)

        fp32_out = fp32_runs[0]
        int8_out = int8_runs[0]
        assert isinstance(fp32_out, np.ndarray)
        assert isinstance(int8_out, np.ndarray)

        for b in range(batch_size):
            valid_mask = op_indices[b] != -1
            if not np.any(valid_mask):
                continue

            fp32_b = fp32_out[b][valid_mask]
            int8_b = int8_out[b][valid_mask]

            abs_err = np.abs(fp32_b - int8_b)
            all_abs_errors.extend(abs_err.tolist())

            norm_fp32 = np.linalg.norm(fp32_b)
            norm_int8 = np.linalg.norm(int8_b)
            if norm_fp32 > 1e-6 and norm_int8 > 1e-6:
                cos_sim = float(np.dot(fp32_b, int8_b) / (norm_fp32 * norm_int8))
                cosine_sims.append(cos_sim)

            # テキスト評価が行われなかった場合の決定一致率フォールバック
            if total_decisions == 0:
                total_decisions += 1
                if _top_two_probability_margin(fp32_b) >= PARITY_DECISION_MARGIN:
                    confident_agreements.append(
                        int(np.argmax(fp32_b)) == int(np.argmax(int8_b))
                    )

    agreement_rate = (
        float(np.mean(confident_agreements)) if confident_agreements else None
    )
    max_err = float(np.max(all_abs_errors)) if all_abs_errors else 0.0
    mean_err = float(np.mean(all_abs_errors)) if all_abs_errors else 0.0
    mean_cos = float(np.mean(cosine_sims)) if cosine_sims else 1.0

    # 判定の一致を数えた入力が全て一致し、平均コサイン類似度が 0.99 以上、平均絶対誤差が 0.25 未満で合格とする。
    # 判定の一致を数えた入力が無い場合は、一致を確かめられないため不合格とする。
    passed = agreement_rate == 1.0 and mean_err < 0.25 and mean_cos >= 0.99

    if agreement_rate is None:
        logger.warning(
            "上位 2 候補の確率の差が %.2f 以上の入力が無く、判定の一致を確かめられません (判定を比べた入力 %d 件)。",
            PARITY_DECISION_MARGIN,
            total_decisions,
        )
    agreement_text = "-" if agreement_rate is None else f"{agreement_rate * 100.0:.1f}%"
    logger.info(
        "パリティ検証完了: Top-1 一致率=%s (判定の一致を数えた入力 %d/%d 件), コサイン類似度=%.4f, 最大絶対誤差=%.4f, 平均絶対誤差=%.4f, 合否=%s",
        agreement_text,
        len(confident_agreements),
        total_decisions,
        mean_cos,
        max_err,
        mean_err,
        format_verdict(passed),
    )

    return passed, agreement_rate, max_err, mean_err


def load_decision_head(checkpoint_dir: Path | str) -> FiLMTypedDecisionHead:
    """チェックポイントから、決定ヘッドだけを復元する。

    `model.pt` の `decision_head.` で始まる重みだけを使い、バックボーンは読み込まない。
    形状は重みの形から決める。隠れ層の次元は `sab.q_proj.weight` の行数、
    MLP の中間層の次元は `option_scorer.dense.weight` の行数である。
    重みの形に影響しないアテンションヘッド数は、既定値を使う。

    `model.pt` は、状態辞書そのものか、`state_dict` を持つ辞書に対応する。

    Args:
        checkpoint_dir (Path | str): `model.pt` を含むチェックポイントのディレクトリ。

    Returns:
        FiLMTypedDecisionHead: 重みを読み込んだ評価モードのヘッド。

    Raises:
        FileNotFoundError: `model.pt` が無い場合。
        TypeError: `model.pt` が辞書でない場合。
        ValueError: `decision_head.` の重みが無い場合、または形状を決める重みが無い場合。
        RuntimeError: 重みの名前か形状が、現行のヘッドと一致しない場合。
    """
    model_pt_path = Path(checkpoint_dir) / CHECKPOINT_FILE_NAME
    if not model_pt_path.exists():
        raise FileNotFoundError(
            f"チェックポイントファイルが見つかりません: {model_pt_path}。"
        )

    # 状態辞書は数値の配列と基本型だけで構成されるため、任意のオブジェクトの復元は許可しない。
    checkpoint_data: Any = torch.load(
        model_pt_path, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint_data, dict):
        raise TypeError(
            f"サポートされていないチェックポイント形式です (辞書ではありません): {type(checkpoint_data)}。"
        )
    state_dict: dict[str, Any] = checkpoint_data.get("state_dict", checkpoint_data)

    head_state = {
        key.removeprefix(HEAD_INITIALIZER_PREFIX): value
        for key, value in state_dict.items()
        if key.startswith(HEAD_INITIALIZER_PREFIX)
    }
    if not head_state:
        raise ValueError(
            f"チェックポイントに '{HEAD_INITIALIZER_PREFIX}' で始まる重みがありません: {model_pt_path}。"
        )

    sizes: list[int] = []
    for key in (HEAD_HIDDEN_SIZE_KEY, HEAD_MLP_HIDDEN_SIZE_KEY):
        if key not in head_state:
            raise ValueError(
                f"ヘッドの形状を決める重み '{HEAD_INITIALIZER_PREFIX}{key}' が"
                f"チェックポイントにありません: {model_pt_path}。"
            )
        sizes.append(int(head_state[key].shape[0]))
    hidden_size, mlp_hidden_size = sizes

    head = FiLMTypedDecisionHead(
        hidden_size=hidden_size, mlp_hidden_size=mlp_hidden_size
    )
    # 欠けた重みが初期値のまま残ると、未学習のヘッドが監査の基準になるため、完全な一致を求める。
    head.load_state_dict(head_state)
    head.eval()
    head.requires_grad_(False)
    return head


def audit_quantized_bundle(
    fp32_model_path: Path | str,
    int8_model_path: Path | str,
    head: FiLMTypedDecisionHead,
    quantized: QuantizedModel,
) -> list[str]:
    """量子化の前後のグラフを、エクスポート元の決定ヘッドと照らして監査する。

    FP32 のグラフは、契約の入力と版、ヘッドの全ての重みを調べる。
    量子化後のグラフは、それに加えて、量子化の対象と除外が記録どおりに反映されていることを調べる。
    詳細は `export.graph_audit` の `audit_exported_graph` と `audit_quantized_graph` を参照する。

    Args:
        fp32_model_path (Path | str): 量子化前の ONNX のパス。
        int8_model_path (Path | str): 量子化後の ONNX のパス。
        head (FiLMTypedDecisionHead): エクスポート元のモデルの決定ヘッド。
        quantized (QuantizedModel): 量子化の結果。ノードの記録を照合する。

    Returns:
        list[str]: 違反の説明。先頭に、対象のグラフを示す `fp32:` か `int8:` が付く。違反が無ければ空。

    Raises:
        ValueError: グラフの接続をたどれない場合。
    """
    fp32_proto = onnx.load_model(str(fp32_model_path))
    int8_proto = onnx.load_model(str(int8_model_path))
    violations = [f"fp32: {line}" for line in audit_exported_graph(fp32_proto, head)]
    violations += [
        f"int8: {line}"
        for line in audit_exported_graph(int8_proto, head)
        + audit_quantized_graph(
            fp32_proto,
            int8_proto,
            head,
            quantized.excluded_nodes,
            quantized.quantized_nodes,
        )
    ]
    return violations


def reject_model(model_path: Path) -> Path:
    """検証に不合格のモデルを、同じディレクトリで `<名前>.rejected` に改名して退避する。

    配布の手順は `model.onnx` の存在だけで成果物を採用しうるため、
    不合格のモデルを、その名前では残さない。改名後の名前に同名のファイルがあれば置き換える。

    Args:
        model_path (Path): 退避するモデルのパス。

    Returns:
        Path: 改名後のパス。
    """
    rejected_path = model_path.with_name(model_path.name + REJECTED_MODEL_SUFFIX)
    model_path.replace(rejected_path)
    logger.warning(
        "検証に不合格のため、モデルを退避しました: %s -> %s",
        model_path.name,
        rejected_path.name,
    )
    return rejected_path


def create_quantized_bundle(
    source_model_dir: Path | str,
    output_bundle_dir: Path | str,
    checkpoint_dir: Path | str,
    per_channel: bool = True,
    verify: bool = True,
) -> QuantizeResult:
    """量子化モデルおよび関連設定ファイル群を統合した成果物バンドルを生成する。

    量子化の後に、チェックポイントの決定ヘッドを基準にして、量子化の前後のグラフを監査する。
    パリティ検証か監査に不合格の場合は、`model.onnx` を `model.onnx.rejected` に改名して退避する。
    結果の `audit_violations` と、メタデータは残す。検証が例外で落ちた場合も、改名してから送出する。

    Args:
        source_model_dir (Path | str): 元モデルファイル群が存在するディレクトリ。
        output_bundle_dir (Path | str): 量子化後バンドルの出力先ディレクトリ。
        checkpoint_dir (Path | str): 元モデルのエクスポート元のチェックポイントのディレクトリ。
            監査の基準にする決定ヘッドの重みを読む。
        per_channel (bool): チャンネル単位量子化フラグ。
        verify (bool): パリティ検証を実施するかどうか。
            False の場合は、結果の `parity_passed` と `top1_agreement_rate` を None にする。

    Returns:
        QuantizeResult: 量子化、検証、監査の要約結果。

    Raises:
        FileNotFoundError: 入力ディレクトリ、必須ファイル、チェックポイントの `model.pt` が存在しない場合。
        ValueError: チェックポイントから決定ヘッドを復元できない場合、またはグラフの接続をたどれない場合。
        TypeError: チェックポイントの `model.pt` が辞書でない場合。
        RuntimeError: チェックポイントの重みが、現行の決定ヘッドと一致しない場合。
    """
    src_dir = Path(source_model_dir).resolve()
    out_dir = Path(output_bundle_dir).resolve()

    src_model = src_dir / "model.onnx"
    if not src_model.exists():
        raise FileNotFoundError(f"入力 ONNX モデルが見つかりません: {src_model}。")

    # 監査の基準は量子化の前に読み、読めない場合は成果物を作らずに止める。
    head = load_decision_head(checkpoint_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_model = out_dir / "model.onnx"

    original_size = os.path.getsize(src_model)

    # 1. 量子化の実行
    quantized = quantize_onnx_model(
        input_model_path=src_model,
        output_model_path=out_model,
        per_channel=per_channel,
    )

    quantized_size = os.path.getsize(out_model)
    compression_ratio = 1.0 - (quantized_size / max(1, original_size))

    # 2. トークナイザーおよび設定ファイルの複製
    for filename in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config.json",
    ]:
        src_file = src_dir / filename
        if src_file.exists():
            dest_file = out_dir / filename
            shutil.copy2(src_file, dest_file)
            logger.info("ファイルを複製しました: %s -> %s", src_file.name, dest_file)

    # 量子化でモデルが変わるため、較正設定は複製せず、量子化後のモデルの情報を記録し直す。
    src_calib = src_dir / "calibration.json"
    if src_calib.exists():
        write_bundle_calibration(src_calib, out_model, out_dir / "calibration.json")
        logger.info("量子化後のモデルの情報を calibration.json に記録しました。")

    # 3. パリティ検証と、4. グラフの監査。例外で落ちた場合も、不合格のモデルを残さない。
    passed: bool | None = None
    agreement: float | None = None
    max_err = 0.0
    mean_err = 0.0
    try:
        if verify:
            passed, agreement, max_err, mean_err = verify_quantized_parity(
                fp32_model_path=src_model,
                int8_model_path=out_model,
                tokenizer_path=src_dir / "tokenizer.json",
            )
        audit_violations = audit_quantized_bundle(src_model, out_model, head, quantized)
    except Exception:
        reject_model(out_model)
        raise
    if passed is False or audit_violations:
        out_model = reject_model(out_model)

    result = QuantizeResult(
        input_model_path=src_model,
        output_model_path=out_model,
        bundle_dir=out_dir,
        original_size_bytes=original_size,
        quantized_size_bytes=quantized_size,
        compression_ratio=compression_ratio,
        parity_passed=passed,
        top1_agreement_rate=agreement,
        max_abs_error=max_err,
        mean_abs_error=mean_err,
        excluded_nodes=quantized.excluded_nodes,
        quantized_nodes=quantized.quantized_nodes,
        audit_violations=audit_violations,
    )

    # 5. メタデータの保存
    meta_path = out_dir / "quantize_metadata.json"
    metadata = {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "quantize_result": result.to_dict(),
        "per_channel": per_channel,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("量子化メタデータを保存しました: %s", meta_path)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリーポイント。

    パリティ検証か、グラフの監査に不合格の場合は、終了コード 1 で終了する。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略時は `sys.argv` を使う。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    parser = argparse.ArgumentParser(
        description="Sokuto ONNX INT8 PTQ 量子化スクリプト。"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="元モデルファイル群が存在するディレクトリパス (デフォルト: リポジトリのルートの `models/default`)。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="量子化後成果物バンドルの出力先ディレクトリパス。既存の成果物を上書きしないよう、必ず指定する。",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="元モデルのエクスポート元のチェックポイントのディレクトリパス。"
        "グラフの監査の基準にする決定ヘッドの重みを、`model.pt` から読む。",
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        default=True,
        help="重みテンソルをチャンネル単位で量子化する (デフォルト: True)。",
    )
    parser.add_argument(
        "--no-per-channel",
        dest="per_channel",
        action="store_false",
        help="重みテンソルをテンソル全体単位で量子化する。",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="FP32 モデルとのパリティ検証を実行する (デフォルト: True)。",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="パリティ検証をスキップする。合否と一致率は null で、誤差は測定せず 0.0 になる。"
        "グラフの監査はスキップしない。",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    )

    source_model = Path(args.model_dir) / "model.onnx"
    if not source_model.is_file():
        exit_usage_error(f"入力 ONNX モデルが見つかりません: {source_model}。")
    source_tokenizer = Path(args.model_dir) / "tokenizer.json"
    if not source_tokenizer.is_file():
        exit_usage_error(f"トークナイザーが見つかりません: {source_tokenizer}。")
    checkpoint_file = Path(args.checkpoint) / CHECKPOINT_FILE_NAME
    if not checkpoint_file.is_file():
        exit_usage_error(
            f"チェックポイントファイルが見つかりません: {checkpoint_file}。"
        )

    try:
        result = create_quantized_bundle(
            source_model_dir=args.model_dir,
            output_bundle_dir=args.output_dir,
            checkpoint_dir=args.checkpoint,
            per_channel=args.per_channel,
            verify=args.verify,
        )
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        if result.rejected:
            return EXIT_FAILURE
    except Exception:
        logger.exception("量子化処理に失敗しました。")
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
