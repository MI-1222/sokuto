"""合否の文言のテスト。"""

from common.verdict import format_verdict


def test_format_verdict_returns_text_for_each_result() -> None:
    """合格と不合格を、それぞれの文言にする。"""
    assert format_verdict(True) == "合格"
    assert format_verdict(False) == "不合格"
