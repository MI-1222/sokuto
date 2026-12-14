"""RLCD (Reinforcement Learning from Calibrated Decisions) 実行エントリーポイント。

事前学習・SFT 済みの Jev 決定モデルを読み込み、厳密適格スコア複合報酬に基づく
ポリシー最適化 (GRPO / Listwise DPO) を実行する。
報酬は確率の較正を狙うが、較正が改善するかは、実行ごとに評価で確かめる必要がある。
"""

import argparse
import copy
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from models.backbone import prepare_backbone_and_tokenizer
from models.decision_head import JevDecisionModel
from training.rlcd.rlcd_config import RLCDConfig
from training.rlcd.rlcd_trainer import RLCDTrainer
from training.sft.config import SFTConfig
from training.sft.sft_data import (
    build_train_val_samples,
    create_sft_dataset,
    sft_collate_fn,
)

# マルチワーカー実行時の Hugging Face Tokenizers デッドロックを防止
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = logging.getLogger("run_rlcd")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。

    Args:
        argv (Sequence[str] | None): 引数の列。None の場合は sys.argv[1:] を解析。

    Returns:
        argparse.Namespace: 解析済み引数オブジェクト。
    """
    parser = argparse.ArgumentParser(
        description="Sokuto RLCD (較正決定強化学習) 実行スクリプト。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="参照および初期化に使用する SFT 最良チェックポイントディレクトリ。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/rlcd/run_latest",
        help="RLCD チェックポイント保存先ディレクトリ (実行したディレクトリからの相対パス。train/ での実行を想定)。",
    )
    parser.add_argument(
        "--optimization-mode",
        type=str,
        default="grpo",
        choices=["grpo", "listwise_dpo"],
        help="RLCD 最適化方式。",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="学習エポック数。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="ミニバッチサイズ。",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
        help="勾配蓄積ステップ数。",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="基本学習率。デシジョンヘッドに使う。"
        "バックボーンを凍結しない場合 (--no-freeze-backbone) は、バックボーンに 0.1 倍、埋め込みに 0.5 倍を使う。",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=4,
        help="GRPO における摂動サンプル数 G。",
    )
    parser.add_argument(
        "--perturbation-std",
        type=float,
        default=0.10,
        help="ロジット摂動ノイズの標準偏差 sigma。",
    )
    parser.add_argument(
        "--kl-coeff",
        type=float,
        default=0.05,
        help="参照モデルからの乖離を抑止する KL ペナルティ係数。",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="バックボーンを完全凍結しヘッド層のみ更新するかどうか。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="乱数シード。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """RLCD 実行メインルーチン。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    logger.info("=== RLCD 学習パイプライン開始: %s ===", checkpoint_dir)

    sft_config_path = checkpoint_dir / "config.json"
    if not sft_config_path.is_file():
        exit_usage_error(f"SFT 設定が見つかりません: {sft_config_path}。")
    if not (checkpoint_dir / "model.pt").is_file():
        exit_usage_error(
            f"チェックポイントの重みが見つかりません: {checkpoint_dir / 'model.pt'}。"
        )

    sft_config = SFTConfig.from_json(sft_config_path)
    sft_config.batch_size = args.batch_size

    # 1. バックボーンとトークナイザーの準備
    backbone, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        model_name_or_path=sft_config.model_name_or_path
    )
    if (checkpoint_dir / "tokenizer").exists():
        tokenizer = cast(
            PreTrainedTokenizerFast,
            AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer"),
        )

    # 2. Policy モデルの構築と重みロード
    policy_model = JevDecisionModel(
        backbone=backbone,
        mlp_hidden_size=sft_config.mlp_hidden_size,
    )
    model_weights = torch.load(
        checkpoint_dir / "model.pt",
        map_location="cpu",
        weights_only=False,
    )
    policy_model.load_state_dict(model_weights)

    # 3. Reference モデルの構築 (ディープコピーとパラメータ固定)
    ref_model = copy.deepcopy(policy_model)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    # 4. データローダーの準備
    train_samples, val_samples = build_train_val_samples(sft_config)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_dataset = create_sft_dataset(
        train_samples, tokenizer, op_token_id, sft_config, is_train=True
    )
    val_dataset = create_sft_dataset(
        val_samples, tokenizer, op_token_id, sft_config, is_train=False
    )

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: sft_collate_fn(b, pad_token_id=pad_id),
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: sft_collate_fn(b, pad_token_id=pad_id),
    )
    logger.info(
        "データセット準備完了: 訓練サンプル=%d, 検証サンプル=%d。",
        len(train_samples),
        len(val_samples),
    )

    # 5. RLCD 設定の構築
    rlcd_config = RLCDConfig(
        optimization_mode=args.optimization_mode,
        num_generations=args.num_generations,
        perturbation_std=args.perturbation_std,
        kl_coeff=args.kl_coeff,
        learning_rate=args.learning_rate,
        freeze_backbone=args.freeze_backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    # 6. RLCDTrainer の初期化と学習実行
    trainer = RLCDTrainer(
        config=rlcd_config,
        policy_model=policy_model,
        ref_model=ref_model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        tokenizer=tokenizer,
        base_config_path=sft_config_path,
    )

    result = trainer.train()
    logger.info(
        "=== RLCD 学習完了: 最良 Composite Score = %.4f ===",
        result.get("best_composite_score", 0.0),
    )
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
