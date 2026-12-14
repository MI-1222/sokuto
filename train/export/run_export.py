"""ONNX エクスポートおよび成果物バンドル生成 CLI スクリプト。

学習済みチェックポイントおよび事後較正パラメータから、
Rust 本番推論ランタイム向けの配布バンドル (models/default/) を一括生成する。
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, EXIT_USAGE
from contract import TOKEN_OPTION_MARKER
from export.bundle import create_artifact_bundle
from export.exporter import DEFAULT_OPSET_VERSION, export_onnx_model
from export.validator import DEFAULT_ATOL, DEFAULT_RTOL, validate_export
from models.backbone import (
    DEFAULT_BACKBONE_MODEL_ID,
)
from models.decision_head import JevDecisionModel

LOG_FORMAT = "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
"""エクスポートのコマンドが使うログの形式。"""

LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
"""ログの時刻の書式。"""

logger = logging.getLogger("run_export")


def find_latest_checkpoint(base_dir: Path | str) -> Path | None:
    """指定ディレクトリ配下から最新のチェックポイントを探索する。

    Args:
        base_dir (Path | str): 探索ベースディレクトリ (`runs/sft` 等)。

    Returns:
        Path | None: 発見されたチェックポイントディレクトリパス。
    """
    search_path = Path(base_dir)
    if not search_path.exists():
        return None

    candidates = sorted(
        search_path.glob("**/best_checkpoint"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def find_latest_calibration(base_dir: Path | str) -> Path | None:
    """指定ディレクトリ配下から最新の calibration.json を探索する。

    Args:
        base_dir (Path | str): 探索ベースディレクトリ (`runs/calibration` 等)。

    Returns:
        Path | None: 発見された calibration.json ファイルパス。
    """
    search_path = Path(base_dir)
    if not search_path.exists():
        return None

    candidates = sorted(
        search_path.glob("**/calibration.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_model_from_checkpoint(
    checkpoint_dir: Path,
    backbone_name_or_path: str = DEFAULT_BACKBONE_MODEL_ID,
) -> tuple[JevDecisionModel, PreTrainedTokenizerFast]:
    """チェックポイントディレクトリからモデルとトークナイザーを復元する。

    チェックポイントディレクトリまたはその親ディレクトリに `config.json` が存在し、
    `model_name_or_path` が定義されている場合はそれを最優先でバックボーンとして使用する。

    Args:
        checkpoint_dir (Path): チェックポイントディレクトリ。
        backbone_name_or_path (str): バックボーン識別子のデフォルト値。

    Returns:
        tuple[JevDecisionModel, PreTrainedTokenizerFast]:
            - 復元された JevDecisionModel インスタンス。
            - 復元されたトークナイザー。

    Raises:
        FileNotFoundError: model.pt が見つからない場合。
        ValueError: チェックポイントの形式が辞書でない場合。
        RuntimeError: 重みの名前か形状が、現行のモデルの構成と一致しない場合。
    """
    model_pt_path = checkpoint_dir / "model.pt"
    if not model_pt_path.exists():
        raise FileNotFoundError(
            f"チェックポイントファイルが見つかりません: {model_pt_path}。"
        )

    # config.json からのバックボーン自動検出
    resolved_backbone = backbone_name_or_path
    for candidate_config in [
        checkpoint_dir / "config.json",
        checkpoint_dir.parent / "config.json",
    ]:
        if candidate_config.exists():
            try:
                with open(candidate_config, encoding="utf-8") as f:
                    cfg_data = json.load(f)
                if isinstance(cfg_data, dict) and "model_name_or_path" in cfg_data:
                    resolved_backbone = str(cfg_data["model_name_or_path"])
                    logger.info(
                        "config.json よりバックボーンモデルを自動検出しました: %s",
                        resolved_backbone,
                    )
                    break
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(
                    "config.json のパースに失敗しました (%s): %s",
                    candidate_config,
                    e,
                )

    # トークナイザーの読み込み元 (チェックポイント同梱優先、なければベース)
    tok_dir = checkpoint_dir / "tokenizer"
    tok_path = str(tok_dir) if tok_dir.exists() else resolved_backbone

    logger.info(
        "バックボーン (%s) およびトークナイザー (%s) を初期化中...",
        resolved_backbone,
        tok_path,
    )
    # トークナイザーの準備
    loaded_tokenizer = AutoTokenizer.from_pretrained(tok_path)
    tokenizer = cast(PreTrainedTokenizerFast, loaded_tokenizer)
    if TOKEN_OPTION_MARKER not in tokenizer.get_vocab():
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [TOKEN_OPTION_MARKER]}
        )

    # バックボーンの準備
    backbone = AutoModel.from_pretrained(
        resolved_backbone,
        dtype=torch.float32,
    )
    backbone.resize_token_embeddings(len(tokenizer))

    model = JevDecisionModel(backbone=backbone)
    logger.info("チェックポイント重みをロード中: %s...", model_pt_path)
    checkpoint_data: Any = torch.load(
        model_pt_path, map_location="cpu", weights_only=False
    )

    state_dict: dict[str, Any]
    if isinstance(checkpoint_data, dict) and "state_dict" in checkpoint_data:
        state_dict = checkpoint_data["state_dict"]
    elif isinstance(checkpoint_data, dict):
        state_dict = checkpoint_data
    else:
        raise ValueError(
            f"サポートされていないチェックポイント形式です: {type(checkpoint_data)}。"
        )

    # 欠けた重みは初期値のまま残り、未学習のヘッドがエクスポートされるため、完全な一致を求める。
    model.load_state_dict(state_dict)

    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def run_pipeline(args: argparse.Namespace) -> int:
    """エクスポートパイプラインを実行する。

    Args:
        args (argparse.Namespace): パース済みコマンドライン引数。

    Returns:
        int: 終了コード (0: 成功, 1: 失敗, 2: チェックポイントか、指定した較正設定が無い)。
    """
    train_root = Path(__file__).resolve().parent.parent
    project_root = train_root.parent

    # 1. チェックポイントディレクトリの解決
    checkpoint_dir: Path | None
    if args.checkpoint:
        checkpoint_dir = Path(args.checkpoint)
    else:
        candidate_dirs: list[Path] = []
        for run_sub in ["sft", "smoke_test", "rlcd"]:
            found = find_latest_checkpoint(train_root / "runs" / run_sub)
            if found:
                candidate_dirs.append(found)
        if candidate_dirs:
            # 最終更新日時が最新のチェックポイントを選択
            candidate_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            checkpoint_dir = candidate_dirs[0]
        else:
            checkpoint_dir = None

    if checkpoint_dir is None or not checkpoint_dir.exists():
        logger.error(
            "有効なチェックポイントが見つかりません。--checkpoint でパスを指定してください。"
        )
        return EXIT_USAGE
    if not (checkpoint_dir / "model.pt").is_file():
        logger.error(
            "チェックポイントの重みが見つかりません: %s。", checkpoint_dir / "model.pt"
        )
        return EXIT_USAGE

    logger.info("使用チェックポイント: %s", checkpoint_dir)

    # 2. calibration.json の解決
    calibration_path: Path | None
    if args.calibration:
        calibration_path = Path(args.calibration)
        if not calibration_path.is_file():
            logger.error("較正設定が見つかりません: %s。", calibration_path)
            return EXIT_USAGE
    else:
        calibration_path = find_latest_calibration(train_root / "runs" / "calibration")

    if calibration_path:
        logger.info("使用較正設定: %s", calibration_path)
    else:
        logger.warning(
            "較正設定が見つかりません。デフォルト設定を自動生成してバンドルします。"
        )

    # 3. モデルとトークナイザーのロード
    try:
        model, tokenizer = load_model_from_checkpoint(
            checkpoint_dir,
            backbone_name_or_path=args.backbone,
        )
    except Exception:
        logger.exception("モデルの復元に失敗しました。")
        return EXIT_FAILURE

    # 4. 出力先ディレクトリの設定
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = project_root / "models" / "default"

    temp_onnx_path = output_dir / "model.onnx"

    # 5. ONNX グラフのエクスポート
    logger.info("=== STEP 1: ONNX グラフエクスポート ===")
    try:
        export_onnx_model(
            model=model,
            output_path=temp_onnx_path,
            opset_version=args.opset,
        )
    except Exception:
        logger.exception("ONNX エクスポートに失敗しました。")
        return EXIT_FAILURE

    # 6. 数値整合性検証と検証ゲート。
    validation_result = None
    if not args.skip_validation:
        logger.info("=== STEP 2: 数値整合性検証と検証ゲート ===")
        try:
            validation_result = validate_export(
                model=model,
                onnx_path=temp_onnx_path,
                tolerance_atol=args.tolerance,
                tolerance_rtol=args.rtol,
            )
            if not validation_result.passed:
                failed_cases = [
                    case.name
                    for case in validation_result.test_case_results
                    if not case.passed
                ]
                failed_gates = [
                    f"{gate.name}: {' '.join(gate.failures)}"
                    for gate in validation_result.gates
                    if not gate.passed
                ]
                logger.error(
                    "検証に失敗しました。形状の検証 (atol=%s, rtol=%s) の不合格: %s、ゲートの不合格: %s",
                    args.tolerance,
                    args.rtol,
                    failed_cases or "なし",
                    failed_gates or "なし",
                )
                return EXIT_FAILURE
        except Exception:
            logger.exception("検証中に例外が発生しました。")
            return EXIT_FAILURE
    else:
        logger.info("数値整合性検証と検証ゲートをスキップしました。")

    # 7. 成果物バンドル化
    logger.info("=== STEP 3: 成果物バンドル生成 ===")
    try:
        backbone = cast(PreTrainedModel, model.backbone)
        bundle_path = create_artifact_bundle(
            output_dir=output_dir,
            onnx_path=temp_onnx_path,
            tokenizer=tokenizer,
            backbone=backbone,
            calibration_path=calibration_path,
            validation_result=validation_result,
        )
    except Exception:
        logger.exception("成果物バンドルの構築に失敗しました。")
        return EXIT_FAILURE

    logger.info("==========================================")
    logger.info("🎉 ONNX エクスポート & バンドル化が完了しました！")
    logger.info("出力成果物ディレクトリ: %s", bundle_path.resolve())
    logger.info("==========================================")
    return EXIT_SUCCESS


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリーポイント関数。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    parser = argparse.ArgumentParser(
        description="Jev 決定モデルの ONNX エクスポートおよび配布バンドル生成"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="ロードする学習済みチェックポイントディレクトリパス",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_BACKBONE_MODEL_ID,
        help=f"使用するバックボーンモデル識別子 (デフォルト: {DEFAULT_BACKBONE_MODEL_ID})",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="同梱する calibration.json のファイルパス",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="成果物バンドルの出力先ディレクトリパス (デフォルト: models/default)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET_VERSION,
        help=f"ONNX Opset バージョン (デフォルト: {DEFAULT_OPSET_VERSION})",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_ATOL,
        help=(
            "形状の検証の絶対誤差の項 atol。判定は |差| <= atol + rtol * |ORT の値| で、"
            f"ゲートの上限は変えない (デフォルト: {DEFAULT_ATOL})"
        ),
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help=(
            "形状の検証の相対誤差の項 rtol。ロジットが大きい要素の許容を広げる "
            f"(デフォルト: {DEFAULT_RTOL})"
        ),
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="ONNX Runtime による数値整合性検証と検証ゲートをスキップする",
    )

    args = parser.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
