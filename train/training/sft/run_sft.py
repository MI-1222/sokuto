"""SFT (教師あり指示学習) 実行エントリーポイントスクリプト。

コマンドライン引数および YAML/JSON 設定ファイルを受け付け、
Jev アーキテクチャの SFT 学習ループを実行して再現性のある成果物を出力する。
"""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# マルチワーカー実行時の Hugging Face Tokenizers のデッドロックを防ぐ。
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from training.sft.config import SFTConfig
from training.sft.trainer import SFTTrainer

logger = logging.getLogger("run_sft")


CLI_CONFIG_FIELDS: dict[str, str] = {
    "model_name_or_path": "model_name_or_path",
    "dataset_names": "dataset_names",
    "max_samples_per_dataset": "max_samples_per_dataset",
    "negative_ratio": "negative_ratio",
    "lr_backbone": "learning_rate_backbone",
    "lr_embed": "learning_rate_embed",
    "lr_head": "learning_rate_head",
    "weight_decay": "weight_decay",
    "num_epochs": "num_epochs",
    "batch_size": "batch_size",
    "gradient_accumulation_steps": "gradient_accumulation_steps",
    "mixed_precision": "mixed_precision",
    "output_dir": "output_dir",
    "seed": "seed",
    "early_stopping_patience": "early_stopping_patience",
    "eval_metric": "eval_metric",
    "evaluate_position_bias": "evaluate_position_bias",
    "max_sequence_length": "max_sequence_length",
    "gradient_checkpointing": "gradient_checkpointing",
}
"""CLI の引数 (argparse の `dest`) と、その引数で上書きする `SFTConfig` のフィールドの対応。

`--config` 以外の引数は、すべてこの表に載せる。
"""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。

    Args:
        argv (Sequence[str] | None): 引数の列。None の場合は sys.argv[1:] を解析。

    Returns:
        argparse.Namespace: 解析済み引数オブジェクト。
    """
    parser = argparse.ArgumentParser(
        description="Sokuto SFT (教師あり指示学習) 実行スクリプト。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="ベースとなる設定ファイルパス (YAML または JSON)。",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default=None,
        help="バックボーンモデル識別子またはローカルパス。",
    )
    parser.add_argument(
        "--dataset-names",
        nargs="+",
        default=None,
        help="学習に使用するデータセット識別子リスト。",
    )
    parser.add_argument(
        "--max-samples-per-dataset",
        type=int,
        default=None,
        help="データセットあたりの最大取得サンプル数 (データバランシング用)。",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=None,
        help="合成ネガティブサンプルの混入比率。",
    )
    parser.add_argument(
        "--lr-backbone",
        type=float,
        default=None,
        help="事前学習済みバックボーンの学習率。",
    )
    parser.add_argument(
        "--lr-embed",
        type=float,
        default=None,
        help="[OP] を含む入力埋め込み層の学習率。",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=None,
        help="デシジョンヘッドの学習率。",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="オプティマイザの重み減衰率。",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help="学習エポック数。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="ミニバッチサイズ。",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="勾配累積ステップ数。",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        choices=["no", "fp16", "bf16"],
        default=None,
        help="混合精度モード。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="成果物出力ディレクトリ。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="乱数シード。",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="早期終了の許容エポック数。",
    )
    parser.add_argument(
        "--eval-metric",
        type=str,
        default=None,
        help="早期終了および最良判定に使用する評価メトリクス名 (composite_metric、loss、score_mae、choice_ece など)。大きいほど良いか小さいほど良いかは指標ごとに決まり、不明な名前は拒否する。",
    )
    parser.add_argument(
        "--evaluate-position-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Choice 型選択肢順序シャッフル不変性 (位置バイアス) を評価するかどうか。",
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=None,
        help="トークナイズ時の最大系列長。",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="勾配チェックポインティングを有効化して VRAM/メモリ消費を抑制するかどうか。",
    )

    return parser.parse_args(argv)


def build_config_from_args(parsed_args: argparse.Namespace) -> SFTConfig:
    """解析済み引数から SFTConfig を構築する。

    設定ファイルが指定されている場合はそれをロードし、
    明示的に指定された CLI 引数で上書きする。対応は `CLI_CONFIG_FIELDS` に従う。

    Args:
        parsed_args (argparse.Namespace): 解析済み引数。

    Returns:
        SFTConfig: 構築された学習設定。
    """
    if parsed_args.config is not None:
        config_path = Path(parsed_args.config)
        if not config_path.is_file():
            exit_usage_error(f"設定ファイルが見つかりません: {config_path}。")
        logger.info("設定ファイルを読み込み中: %s...", config_path)
        if config_path.suffix.lower() in [".yaml", ".yml"]:
            config = SFTConfig.from_yaml(config_path)
        else:
            config = SFTConfig.from_json(config_path)
    else:
        config = SFTConfig()

    # CLI で明示した引数だけで上書きする。
    for dest, field_name in CLI_CONFIG_FIELDS.items():
        value = getattr(parsed_args, dest)
        if value is not None:
            setattr(config, field_name, value)

    return config


def run_sft_pipeline(config: SFTConfig) -> dict[str, Any]:
    """SFT 学習パイプラインを実行する。

    Args:
        config (SFTConfig): 学習ハイパーパラメータ設定。

    Returns:
        dict[str, Any]: 実行結果サマリー辞書。
    """
    logger.info("=== SFT パイプライン開始 ===")
    logger.info("バックボーンモデル: %s", config.model_name_or_path)
    logger.info("対象データセット: %s", config.dataset_names)
    logger.info(
        "学習率: Backbone=%.2e, Embed=%.2e, Head=%.2e",
        config.learning_rate_backbone,
        config.learning_rate_embed,
        config.learning_rate_head,
    )
    logger.info(
        "エポック数: %d, バッチサイズ: %d (累積: %d)",
        config.num_epochs,
        config.batch_size,
        config.gradient_accumulation_steps,
    )

    trainer = SFTTrainer(config=config)
    result = trainer.train()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI メインエントリーポイント。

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
    config = build_config_from_args(args)
    run_sft_pipeline(config)
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
