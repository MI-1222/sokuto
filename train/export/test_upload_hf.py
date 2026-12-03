"""モデルカードの雛形を検証するテストモジュール。"""

import pytest

from export.upload_hf import TIER_CONFIG, generate_model_card

ALL_TIERS = ["tier1", "tier2"]


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_ece_without_evidence_is_not_published(tier: str) -> None:
    """測定の記録が無い ECE (6.29%、2.61%) を、カードに載せない。"""
    card = generate_model_card(tier)

    assert "6.29%" not in card, f"{tier} のカードに、根拠の無い ECE が残っています。"
    assert "2.61%" not in card, f"{tier} のカードに、根拠の無い ECE が残っています。"


@pytest.mark.parametrize(
    ("tier", "expected_ece"), [("tier1", "27.8%"), ("tier2", "32.5%")]
)
def test_measured_ece_is_published_with_conditions(
    tier: str, expected_ece: str
) -> None:
    """配布モデルの Adaptive ECE を、測定の条件とともに載せる。"""
    card = generate_model_card(tier)

    assert expected_ece in card, f"{tier} のカードに、実測の ECE がありません。"
    for condition in ["Banking77-ja", "K=8", "770 問", "Adaptive ECE"]:
        assert condition in card, (
            f"{tier} のカードに、測定条件 {condition} がありません。"
        )


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_calibration_is_described_as_insufficient(tier: str) -> None:
    """較正が不十分であることを書き、較正済みの確率として読ませない。"""
    card = generate_model_card(tier)

    assert "較正は不十分" in card, f"{tier} のカードに、較正の限界の記述がありません。"


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_repository_url_points_to_current_repository(tier: str) -> None:
    """リポジトリのリンクが、現行の `MI-1222/sokuto` を指す。"""
    card = generate_model_card(tier)

    assert "https://github.com/MI-1222/sokuto)" in card, (
        f"{tier} のカードに、現行のリポジトリへのリンクがありません。"
    )
    assert "local-jev" not in card, (
        f"{tier} のカードに、旧リポジトリの名前が残っています。"
    )


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_training_data_and_license_are_stated(tier: str) -> None:
    """学習データの 4 種と、MARC-ja のライセンスが未確認であることを書く。"""
    card = generate_model_card(tier)

    for dataset in ["JNLI", "JCommonsenseQA", "JSTS", "MARC-ja"]:
        assert dataset in card, (
            f"{tier} のカードに、学習データ {dataset} の記述がありません。"
        )
    assert "CC BY-SA 4.0" in card, (
        f"{tier} のカードに、JGLUE のライセンスがありません。"
    )
    assert "確かめられていません" in card, (
        f"{tier} のカードに、MARC-ja のライセンスが未確認である旨がありません。"
    )


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_contract_v1_compatibility_flag_is_stated(tier: str) -> None:
    """旧構成 (契約 v1) であることと、互換フラグの指定を書く。"""
    card = generate_model_card(tier)

    assert "契約 v1" in card, f"{tier} のカードに、契約 v1 の記述がありません。"
    assert "SOKUTO_ALLOW_CONTRACT_V1=1" in card, (
        f"{tier} のカードに、互換フラグの指定がありません。"
    )


def test_tier1_states_gating_thresholds_are_not_tuned() -> None:
    """Tier 1 のカードに、ゲーティング閾値が未調整であることを書く。"""
    card = generate_model_card("tier1")

    assert "gating_thresholds" in card, (
        "Tier 1 のカードに、閾値の欠落の記述がありません。"
    )
    assert "調整されていません" in card, (
        "Tier 1 のカードに、未調整である旨がありません。"
    )


def test_tier2_does_not_claim_gating_thresholds_are_missing() -> None:
    """閾値を同梱している Tier 2 のカードに、Tier 1 の欠落の記述を混ぜない。"""
    card = generate_model_card("tier2")

    assert "調整されていません" not in card, (
        "Tier 2 のカードに、Tier 1 の記述が混ざっています。"
    )


def test_tier_config_has_no_unmeasured_ece_field() -> None:
    """設定に、根拠の無い ECE の値 (`ece`) を持たせない。"""
    for tier, conf in TIER_CONFIG.items():
        assert "ece" not in conf, f"{tier} の設定に、根拠の無い ece が残っています。"
