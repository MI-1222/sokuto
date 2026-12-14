"""モデルカードの雛形を検証するテストモジュール。"""

from pathlib import Path

import pytest
from huggingface_hub.utils import filter_repo_objects

from export import upload_hf
from export.upload_hf import TIER_CONFIG, generate_model_card

ALL_TIERS = ["tier1", "tier2"]


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_ece_without_evidence_is_not_published(tier: str) -> None:
    """測定の記録が無い ECE (6.29%、2.61%) を、カードに載せない。"""
    card = generate_model_card(tier)

    assert "6.29%" not in card, f"{tier} のカードに、根拠の無い ECE が残っています。"
    assert "2.61%" not in card, f"{tier} のカードに、根拠の無い ECE が残っています。"


@pytest.mark.parametrize(
    ("tier", "expected_ece"), [("tier1", "27.2%"), ("tier2", "32.1%")]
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


def test_tier1_states_measured_id_false_rejection() -> None:
    """Tier 1 のカードの ID 誤棄却の件数を、配布の設定の実測に合わせる。"""
    card = generate_model_card("tier1")

    assert "13 件中 12 件 (92.3%)" in card, (
        "Tier 1 のカードの ID 誤棄却の件数が、実測と違います。"
    )


def test_tier2_does_not_claim_gating_thresholds_are_missing() -> None:
    """閾値を同梱している Tier 2 のカードに、Tier 1 の欠落の記述を混ぜない。"""
    card = generate_model_card("tier2")

    assert "調整されていません" not in card, (
        "Tier 2 のカードに、Tier 1 の記述が混ざっています。"
    )


@pytest.mark.parametrize("tier", ALL_TIERS)
def test_runtime_limitations_are_stated(tier: str) -> None:
    """測定した環境、環境による判定の違い、長い入力での強制終了を書く。"""
    card = generate_model_card(tier)

    for phrase in [
        "Apple M4 Pro",
        "SME",
        "確かめていません",
        "実機の Linux と x86_64 は測っていません",
        "強制終了",
        "呼び出し側",
    ]:
        assert phrase in card, f"{tier} のカードに、{phrase} の記述がありません。"
    for link in [
        "blob/main/docs/benchmarks/quantization-parity.md#4-cpu-の環境による-int8-の結果の差",
        "blob/main/docs/operations/optimization.md#32-linux-コンテナの実測と長い入力の限界",
    ]:
        assert link in card, f"{tier} のカードに、詳細へのリンク {link} がありません。"


@pytest.mark.parametrize(
    ("tier", "expected", "unexpected"),
    [
        ("tier1", ["約 14〜15%", "約 1.1 GiB", "約 3.1〜3.8 GiB"], "約 5.0〜5.1 GiB"),
        ("tier2", ["約 0.14", "約 2.0 GiB", "約 5.0〜5.1 GiB"], "約 3.1〜3.8 GiB"),
    ],
)
def test_runtime_limitation_values_match_tier(
    tier: str, expected: list[str], unexpected: str
) -> None:
    """環境による差とメモリの実測は、その Tier の値だけを載せる。"""
    card = generate_model_card(tier)

    for value in expected:
        assert value in card, f"{tier} のカードに、実測の値 {value} がありません。"
    assert unexpected not in card, f"{tier} のカードに、別の Tier の値があります。"


def test_tier_config_has_no_unmeasured_ece_field() -> None:
    """設定に、根拠の無い ECE の値 (`ece`) を持たせない。"""
    for tier, conf in TIER_CONFIG.items():
        assert "ece" not in conf, f"{tier} の設定に、根拠の無い ece が残っています。"


class FakeHub:
    """Hub への送信を記録する代役。

    `upload_folder` の除外の指定は、`huggingface_hub` の実際の絞り込みで適用する。
    """

    def __init__(self) -> None:
        """空のリポジトリを用意する。"""
        self.files: dict[str, bytes] = {}
        self.files_at_tag: dict[str, bytes] = {}

    def upload_folder(
        self,
        *,
        folder_path: str,
        ignore_patterns: list[str] | None = None,
        **_: object,
    ) -> None:
        """ディレクトリのファイルを記録する。"""
        root = Path(folder_path)
        names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
        for name in filter_repo_objects(names, ignore_patterns=ignore_patterns):
            self.files[name] = (root / name).read_bytes()

    def upload_file(
        self, *, path_or_fileobj: bytes, path_in_repo: str, **_: object
    ) -> None:
        """単一のファイルを記録する。"""
        self.files[path_in_repo] = path_or_fileobj

    def create_tag(self, **_: object) -> None:
        """タグを付けた時点のファイルを記録する。"""
        self.files_at_tag = dict(self.files)


@pytest.mark.parametrize("local_card", ["古いカード\n", None])
def test_upload_publishes_card_from_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_card: str | None
) -> None:
    """手元のカードの有無によらず、雛形のカードを公開し、手元は書き換えない。"""
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    readme_path = tmp_path / "README.md"
    if local_card is not None:
        readme_path.write_text(local_card, encoding="utf-8")
    hub = FakeHub()
    monkeypatch.setattr(upload_hf, "HfApi", lambda **_: hub)
    monkeypatch.setattr(upload_hf, "create_repo", lambda **_: None)
    monkeypatch.setitem(upload_hf.TIER_CONFIG["tier1"], "local_dir", tmp_path)

    upload_hf.upload_tier("tier1", tag="v0.0.0")

    expected = generate_model_card("tier1").encode("utf-8")
    assert hub.files["README.md"] == expected, "公開したカードが雛形と違います。"
    assert hub.files["model.onnx"] == b"onnx", "モデルが公開されていません。"
    assert hub.files_at_tag == hub.files, "タグの後にファイルが変わっています。"
    if local_card is None:
        assert not readme_path.exists(), "手元にカードが作られています。"
    else:
        assert readme_path.read_text(encoding="utf-8") == local_card, (
            "手元のカードが書き換えられています。"
        )


def test_main_rejects_tag_only_without_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--tag-only` だけで `--tag` が無い場合は、何も公開せずに終了コード 2 で止まる。"""
    calls: list[object] = []
    monkeypatch.setattr(
        upload_hf, "upload_tier", lambda *args, **kwargs: calls.append(args)
    )

    with pytest.raises(SystemExit) as raised:
        upload_hf.main(["--tag-only"])

    assert raised.value.code == 2
    assert calls == []


def test_main_rejects_missing_model_directories_without_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """選んだ Tier のモデルのディレクトリが全て無く、`--tag` も無い場合は、何も公開せずに終了コード 2 で止まる。"""
    calls: list[object] = []
    monkeypatch.setattr(
        upload_hf, "upload_tier", lambda *args, **kwargs: calls.append(args)
    )
    for tier in ("tier1", "tier2"):
        monkeypatch.setitem(upload_hf.TIER_CONFIG[tier], "local_dir", tmp_path / tier)

    for argv in (["--tier", "tier1"], ["--tier", "all"], ["--tag", ""]):
        with pytest.raises(
            SystemExit, match="モデルのディレクトリが見つかりません"
        ) as raised:
            upload_hf.main(argv)
        assert raised.value.code == 2
    assert calls == []


def test_main_continues_when_only_some_model_directories_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """一部の Tier のディレクトリだけが無い場合は、止めずに、全ての Tier を処理へ渡す。"""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        upload_hf, "upload_tier", lambda *args, **kwargs: calls.append(args)
    )
    (tmp_path / "tier2").mkdir()
    monkeypatch.setitem(upload_hf.TIER_CONFIG["tier1"], "local_dir", tmp_path / "none")
    monkeypatch.setitem(upload_hf.TIER_CONFIG["tier2"], "local_dir", tmp_path / "tier2")

    assert upload_hf.main([]) == 0
    assert calls == [("tier1",), ("tier2",)]


def test_upload_creates_only_tag_when_model_directory_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ディレクトリが無く `--tag` がある場合は、ファイルを公開せず、タグだけを作る。"""
    hub = FakeHub()
    tagged: list[object] = []
    monkeypatch.setattr(hub, "create_tag", lambda **kwargs: tagged.append(kwargs))
    monkeypatch.setattr(upload_hf, "HfApi", lambda **_: hub)
    monkeypatch.setattr(upload_hf, "create_repo", lambda **_: None)
    monkeypatch.setitem(upload_hf.TIER_CONFIG["tier1"], "local_dir", tmp_path / "none")

    assert upload_hf.main(["--tier", "tier1", "--tag", "v0.0.0"]) == 0
    assert hub.files == {}
    assert len(tagged) == 1
