"""Sokuto 学習パイプラインの統一エントリーポイントモジュール。

CLI 引数を解析し、SFT (教師あり指示学習) パイプラインを実行する。
`training.run_sft` の `main` と同じ処理である。
"""

from collections.abc import Sequence

from training import run_sft


def main(argv: Sequence[str] | None = None) -> None:
    """学習スクリプトのメイン実行関数。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。
    """
    run_sft.main(argv)


if __name__ == "__main__":
    main()
