"""`eval.counterfactual.prompt_recipe` のテスト。"""

from eval.counterfactual.prompt_recipe import CONTRAST_SETS_DIR, ContrastSetSuite


def test_contrast_set_suites_validity() -> None:
    """作成された 3 つの Contrast Sets JSON がスキーマ要件を満たすことを検証する。"""
    json_files = list(CONTRAST_SETS_DIR.glob("*.json"))
    assert len(json_files) == 3

    expected_domains = {"banking_fee", "ec_return", "security_triage"}
    found_domains = set()

    for jf in json_files:
        suite = ContrastSetSuite.load_json(jf)
        suite.validate()
        assert len(suite.pairs) >= 50
        found_domains.add(suite.domain)

        # 全ペアの Minimal Edit 性・反転性を確認する。
        for pair in suite.pairs:
            assert pair.base_state != pair.cf_state
            assert pair.expected_base != pair.expected_cf
            assert len(pair.flipped_factor) > 0

    assert found_domains == expected_domains
