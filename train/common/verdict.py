"""評価と出力前の確認の日本語のレポートで、合否を表示する文言。

`PASS` と `FAIL` で表示する英語のレポートは、この文言を使わない。
"""

PASSED_TEXT = "合格"
"""合格を表す文言。"""

FAILED_TEXT = "不合格"
"""不合格を表す文言。"""


def format_verdict(passed: bool) -> str:
    """合否を、表示と保存に使う文言にする。

    Args:
        passed (bool): 合格したかどうか。

    Returns:
        str: `PASSED_TEXT` または `FAILED_TEXT`。
    """
    return PASSED_TEXT if passed else FAILED_TEXT
