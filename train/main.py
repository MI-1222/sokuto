"""Sokuto 学習パイプラインの統一エントリーポイントモジュール。

CLI 引数を解析し、SFT (教師あり指示学習) パイプラインを実行する。
`training.run_sft` の `main` と同じ処理である。
"""

from training import run_sft


def main() -> None:
    """学習スクリプトのメイン実行関数。"""
    run_sft.main()


if __name__ == "__main__":
    main()
