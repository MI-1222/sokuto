"""コマンドの終了コードの決まり。

コマンドの `main(argv)` は終了コードを返し、`if __name__ == "__main__":` で `sys.exit(main())` に渡す。

- `EXIT_SUCCESS` (0): 成功。合否を判定するコマンドでは合格。
- `EXIT_FAILURE` (1): 合否の判定が不合格、または実行中の失敗。
- `EXIT_USAGE` (2): 引数や前提の誤り。argparse の引数の誤りと同じ値である。

`main` が実行の前に確かめる前提の誤り (保存先が既に有る、必要な引数の組が足りない、
指定した設定、モデル、評価セットなどの入力のファイルやディレクトリが無い) は、`exit_usage_error` で知らせる。
引数の値を検査する関数は `UsageError` を送出し、`main` が捕まえて 2 にする。
それ以外の、処理の途中で送出された例外 (入力のファイルはあるが、壊れていて読めない場合を含む) は捕まえず、
Python の既定どおり終了コード 1 になる。
判定の不合格は、`main` から `EXIT_FAILURE` を返して知らせる。
読めない入力の例外を捕まえて、理由を示して止める場合は、`exit_failure` を使う (終了コード 1)。
"""

import sys
from typing import NoReturn

EXIT_SUCCESS = 0
"""成功、または合格。"""

EXIT_FAILURE = 1
"""不合格、または実行中の失敗。"""

EXIT_USAGE = 2
"""引数や前提の誤り。"""


class UsageError(ValueError):
    """引数の値の誤り。

    引数から作った値を検査する関数が送出し、コマンドの `main` が捕まえて `exit_usage_error` に渡す。
    `ValueError` の派生なので、コマンドの外から呼んだ場合は、ふつうの `ValueError` として扱える。
    """


class CommandExit(SystemExit):
    """理由の文を持つ `SystemExit`。

    `str()` は理由の文を返す。終了コードは `code` に入る。
    理由の文は、送出する前に標準エラーへ書く (`SystemExit` の数値のコードは、Python が表示しないため)。

    Attributes:
        message (str): 理由の文。
    """

    def __init__(self, code: int, message: str) -> None:
        """終了コードと理由の文を持たせる。

        Args:
            code (int): 終了コード。
            message (str): 理由の文。
        """
        super().__init__(code)
        self.message = message

    def __str__(self) -> str:
        """理由の文を返す。"""
        return self.message


def exit_usage_error(message: str) -> NoReturn:
    """引数や前提の誤りを標準エラーに書き、終了コード `EXIT_USAGE` で終わる。

    Args:
        message (str): 誤りの内容。

    Raises:
        CommandExit: 常に送出する。終了コードは `EXIT_USAGE`。
    """
    print(f"エラー: {message}", file=sys.stderr)
    raise CommandExit(EXIT_USAGE, message)


def exit_failure(message: str) -> NoReturn:
    """実行中の失敗を標準エラーに書き、終了コード `EXIT_FAILURE` で終わる。

    入力のファイルが読めない場合など、`main` の途中で理由を示して止める場合に使う。

    Args:
        message (str): 失敗の内容。

    Raises:
        CommandExit: 常に送出する。終了コードは `EXIT_FAILURE`。
    """
    print(f"エラー: {message}", file=sys.stderr)
    raise CommandExit(EXIT_FAILURE, message)
