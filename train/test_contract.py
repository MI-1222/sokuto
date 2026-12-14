"""成果物の契約 (`contract.py`) のテスト。"""

import json
from pathlib import Path

from contract import DEFAULT_MASK_VALUE, CalibrationConfig


def test_calibration_config_model_info_round_trip(tmp_path: Path) -> None:
    """契約の版とモデルの SHA-256 が、保存と読み込みで保たれることを確かめる。"""
    path = tmp_path / "calibration.json"
    CalibrationConfig(contract_version="2.0", model_sha256="a" * 64).save(path)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["contract_version"] == "2.0"
    assert written["model_sha256"] == "a" * 64

    loaded = CalibrationConfig.load(path)
    assert loaded.contract_version == "2.0"
    assert loaded.model_sha256 == "a" * 64


def test_calibration_config_omits_unset_model_info(tmp_path: Path) -> None:
    """モデルと対応付けていない設定は、版と SHA-256 のキーを出力しない。"""
    path = tmp_path / "calibration.json"
    CalibrationConfig().save(path)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert "contract_version" not in written
    assert "model_sha256" not in written

    loaded = CalibrationConfig.load(path)
    assert loaded.contract_version is None
    assert loaded.model_sha256 is None


def test_default_mask_value_matches_runtime_expectation() -> None:
    """無効な候補のロジットに入れる値は -1e4 である。

    書き出したモデルのグラフにも定数として入るため、変えると書き出し済みのモデルと食い違う。
    """
    assert DEFAULT_MASK_VALUE == -1e4
