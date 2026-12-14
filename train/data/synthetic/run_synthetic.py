"""Evol-Instruct 合成データ生成パイプライン CLI エントリーポイント。

実行例:
    uv run python -m data.synthetic.run_synthetic --mock --num-samples 30 --output-dir runs/test_synthetic
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from data.synthetic.client import BaseLLMClient, HttpLLMClient, MockLLMClient
from data.synthetic.config import DEFAULT_OUTPUT_DIR, SyntheticPipelineConfig
from data.synthetic.pipeline import SyntheticPipeline


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        argparse.Namespace: パースされた引数。
    """
    parser = argparse.ArgumentParser(
        description="Jev Evol-Instruct 合成データ生成パイプライン実行 CLI"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="生成する有効サンプルの目標総数 (デフォルト: 50)。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="JSONL 出力先ディレクトリ (デフォルト: `train/data/synthetic/output`)。",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="APIを呼び出さず、決定論的な MockLLMClient で生成・検証を実行するフラグ。",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="非同期 API 呼び出しの最大同時実行数 (デフォルト: 5)。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="乱数シード (デフォルト: 42)。",
    )
    parser.add_argument(
        "--generator-model",
        type=str,
        default="claude-3-7-sonnet-20250219",
        help="生成用モデル名 (デフォルト: claude-3-7-sonnet-20250219)。",
    )
    parser.add_argument(
        "--validator-model",
        type=str,
        default="gpt-4o",
        help="クロスバリデーション用モデル名 (デフォルト: gpt-4o)。",
    )
    return parser.parse_args(argv)


logger = logging.getLogger(__name__)


async def main_async(argv: Sequence[str] | None = None) -> int:
    """非同期メイン実行ルーチン。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は失敗、2 は引数や前提の誤り。
        試行したのに通過したサンプルが 0 件の場合は失敗 (1) とし、`--mock` が無く API キーが無い場合は 2 で止まる。
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = SyntheticPipelineConfig(
        generator_model=args.generator_model,
        validator_model=args.validator_model,
        output_dir=Path(args.output_dir),
        total_target_samples=args.num_samples,
        max_concurrency=args.concurrency,
        seed=args.seed,
        dry_run=args.mock,
    )

    gen_client: BaseLLMClient
    val_client: BaseLLMClient

    if args.mock:
        logger.info("MockLLMClient を使用してオフライン実行します。")
        gen_client = MockLLMClient()
        val_client = MockLLMClient()
    else:
        logger.info(
            "HTTP API クライアントを初期化します (Generator: %s, Validator: %s)。",
            config.generator_model,
            config.validator_model,
        )
        gen_client = HttpLLMClient(
            model_name=config.generator_model,
            max_concurrency=config.max_concurrency,
        )
        val_client = HttpLLMClient(
            model_name=config.validator_model,
            max_concurrency=config.max_concurrency,
        )
        if not gen_client.api_key:
            exit_usage_error(
                "APIキーが設定されていません。ANTHROPIC_API_KEY または OPENAI_API_KEY を設定するか、"
                "--mock オプションを指定してください。"
            )

    pipeline = SyntheticPipeline(
        config=config,
        generator_client=gen_client,
        validator_client=val_client,
    )

    stats = await pipeline.run()
    logger.info(
        "パイプライン完了: 試行 %d 件中 %d 件通過 (Choice: %d, Score: %d, Noul: %d)",
        stats.total_attempted,
        stats.total_passed,
        stats.choice_count,
        stats.score_count,
        stats.noul_count,
    )
    if stats.total_attempted > 0 and stats.total_passed == 0:
        logger.error("通過したサンプルが 0 件のため、失敗として終了します。")
        return EXIT_FAILURE
    return EXIT_SUCCESS


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリーポイント関数。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    return asyncio.run(main_async(argv))


if __name__ == "__main__":
    sys.exit(main())
