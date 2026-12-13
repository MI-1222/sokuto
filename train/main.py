"""Sokuto 学習パイプラインの統一エントリーポイントモジュール。

CLI 引数を解析し、SFT (教師あり指示学習) パイプラインを実行する。
`training.sft.run_sft` の `main` と同じ処理である。
"""

import sys
from collections.abc import Sequence

from training.sft import run_sft


def main(argv: Sequence[str] | None = None) -> int:
    """学習スクリプトのメイン実行関数。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    return run_sft.main(argv)


if __name__ == "__main__":
    sys.exit(main())
