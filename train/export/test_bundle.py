"""成果物バンドルの作成 (`export/bundle.py`) のテスト。

`calibration.json` の書き出し (契約の版と SHA-256 の記録、ほかの項目の保持) を最小の ONNX モデルで、
バンドルのファイル一式を、軽量モデルを書き出したグラフで確かめる。
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper
from transformers import PreTrainedTokenizerFast

from contract import CalibrationConfig
from export import bundle
from export.bundle import (
    create_artifact_bundle,
    get_git_info,
    write_bundle_calibration,
)
from export.exporter import export_onnx_model
from export.validator import validate_onnx_parity
from models.decision_head import JevDecisionModel

# 読み込みと保存を型経由で行うと失われる項目と、未知の項目を含む較正設定。
SOURCE_CALIBRATION: dict[str, Any] = {
    "version": "1.0",
    "default_temperature": 1.25,
    "temperature_map": {
        "choice": {"2": 1.5, "3+": 0.75},
        "score": {"2-5": 1.1},
        "noul": 0.9,
        "noul_bias": 0.35,
    },
    "gating_thresholds": {
        "high_threshold": 0.8,
        "energy_threshold": 1.0,
        "energy_temperature": 0.15,
        "loose_energy_threshold": 0.2,
    },
    "note": "日本語の未知の項目",
}


def _save_model(path: Path, metadata: dict[str, str]) -> Path:
    """指定したメタデータを持つ最小の ONNX モデルを保存する。"""
    value_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    value_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "minimal",
        [value_in],
        [value_out],
    )
    model = helper.make_model(graph)
    helper.set_model_props(model, metadata)
    onnx.save(model, path)
    return path


def _write_json(path: Path, data: Any) -> Path:
    """JSON ファイルを書き出す。"""
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    """JSON ファイルを読み込む。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    """ファイル内容の SHA-256 を 16 進表記で返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("version", ["2.0", "2.1"], ids=["current", "minor"])
def test_write_bundle_calibration_records_model_info(
    tmp_path: Path, version: str
) -> None:
    """モデルのメタデータの版と、モデルファイルの SHA-256 を記録することを確かめる。"""
    model_path = _save_model(
        tmp_path / "model.onnx", {"sokuto.contract_version": version}
    )
    source = _write_json(tmp_path / "source.json", SOURCE_CALIBRATION)
    dest = tmp_path / "calibration.json"

    write_bundle_calibration(source, model_path, dest)

    assert _read_json(dest) == {
        **SOURCE_CALIBRATION,
        "contract_version": version,
        "model_sha256": _sha256(model_path),
    }


def test_write_bundle_calibration_default_config(tmp_path: Path) -> None:
    """入力を指定しない場合は、既定の較正設定にモデルの情報を記録する。"""
    model_path = _save_model(
        tmp_path / "model.onnx", {"sokuto.contract_version": "2.0"}
    )
    dest = tmp_path / "calibration.json"

    write_bundle_calibration(None, model_path, dest)

    assert _read_json(dest) == {
        **CalibrationConfig().to_dict(),
        "contract_version": "2.0",
        "model_sha256": _sha256(model_path),
    }


@pytest.mark.parametrize(
    "metadata",
    [{}, {"onnx.infer": "onnxruntime.quant"}],
    ids=["no_metadata", "unrelated_metadata"],
)
def test_write_bundle_calibration_unversioned_model(
    tmp_path: Path, metadata: dict[str, str]
) -> None:
    """版を持たないモデルでは、入力に残る版を消し、SHA-256 だけを記録する。"""
    model_path = _save_model(tmp_path / "model.onnx", metadata)
    source = _write_json(
        tmp_path / "source.json",
        {**SOURCE_CALIBRATION, "contract_version": "2.0", "model_sha256": "0" * 64},
    )
    dest = tmp_path / "calibration.json"

    write_bundle_calibration(source, model_path, dest)

    assert _read_json(dest) == {
        **SOURCE_CALIBRATION,
        "model_sha256": _sha256(model_path),
    }


def test_write_bundle_calibration_overwrites_stale_values(tmp_path: Path) -> None:
    """別のモデルの版と SHA-256 が入力に残っていても、対象のモデルの値に置き換える。"""
    model_path = _save_model(
        tmp_path / "model.onnx", {"sokuto.contract_version": "2.0"}
    )
    source = _write_json(
        tmp_path / "source.json",
        {**SOURCE_CALIBRATION, "contract_version": "9.9", "model_sha256": "f" * 64},
    )
    dest = tmp_path / "calibration.json"

    write_bundle_calibration(source, model_path, dest)

    written = _read_json(dest)
    assert written["contract_version"] == "2.0"
    assert written["model_sha256"] == _sha256(model_path)


def test_write_bundle_calibration_keeps_source_file(tmp_path: Path) -> None:
    """入力と出力が別のファイルの場合は、入力を書き換えない。"""
    model_path = _save_model(
        tmp_path / "model.onnx", {"sokuto.contract_version": "2.0"}
    )
    source = _write_json(tmp_path / "source.json", SOURCE_CALIBRATION)
    before = source.read_bytes()

    write_bundle_calibration(source, model_path, tmp_path / "calibration.json")

    assert source.read_bytes() == before


def test_write_bundle_calibration_in_place(tmp_path: Path) -> None:
    """入力と出力が同じファイルでも、項目を保ったまま記録する。"""
    model_path = _save_model(
        tmp_path / "model.onnx", {"sokuto.contract_version": "2.0"}
    )
    target = _write_json(tmp_path / "calibration.json", SOURCE_CALIBRATION)

    write_bundle_calibration(target, model_path, target)

    assert _read_json(target) == {
        **SOURCE_CALIBRATION,
        "contract_version": "2.0",
        "model_sha256": _sha256(model_path),
    }


@pytest.mark.parametrize(
    "content",
    ["[1, 2]", '"text"', "null", "{broken", ""],
    ids=["array", "string", "null", "broken", "empty"],
)
def test_write_bundle_calibration_rejects_invalid_source(
    tmp_path: Path, content: str
) -> None:
    """入力が JSON のオブジェクトでない場合は、出力せずに `ValueError` を返す。"""
    model_path = _save_model(tmp_path / "model.onnx", {})
    source = tmp_path / "source.json"
    source.write_text(content, encoding="utf-8")
    dest = tmp_path / "calibration.json"

    with pytest.raises(ValueError):
        write_bundle_calibration(source, model_path, dest)

    assert not dest.exists()


@pytest.mark.parametrize("missing", ["source", "model"])
def test_write_bundle_calibration_missing_file(tmp_path: Path, missing: str) -> None:
    """指定した入力かモデルが存在しない場合は、出力せずに `FileNotFoundError` を返す。"""
    model_path = tmp_path / "model.onnx"
    source = tmp_path / "source.json"
    if missing != "model":
        _save_model(model_path, {})
    if missing != "source":
        _write_json(source, SOURCE_CALIBRATION)
    dest = tmp_path / "calibration.json"

    with pytest.raises(FileNotFoundError):
        write_bundle_calibration(source, model_path, dest)

    assert not dest.exists()


def test_artifact_bundle_creation(
    lightweight_model_and_tokenizer: tuple[JevDecisionModel, PreTrainedTokenizerFast],
    tmp_path: Path,
) -> None:
    """成果物バンドルが完全なファイル一式を生成するか検証する。

    検証項目:
    - model.onnx, tokenizer.json, tokenizer_config.json, config.json, calibration.json, export_metadata.json が存在すること。
    - calibration.json に契約の版と、配置した model.onnx の SHA-256 が記録されていること。
    - export_metadata.json に環境情報および検証サマリーが正しく記録されていること。
    """
    model, tokenizer = lightweight_model_and_tokenizer
    onnx_file = tmp_path / "src_model.onnx"
    export_onnx_model(model=model, output_path=onnx_file)

    val_result = validate_onnx_parity(
        model=model,
        onnx_path=onnx_file,
        test_cases=[("簡易テスト", 1, 32, 2)],
    )

    bundle_dir = tmp_path / "bundle_output"
    create_artifact_bundle(
        output_dir=bundle_dir,
        onnx_path=onnx_file,
        tokenizer=tokenizer,
        backbone=model.backbone,
        calibration_path=None,
        validation_result=val_result,
    )

    expected_files = [
        "model.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "calibration.json",
        "export_metadata.json",
    ]

    for fname in expected_files:
        target_file = bundle_dir / fname
        assert target_file.exists(), f"ファイルが存在しません: {fname}。"

    calibration = json.loads(
        (bundle_dir / "calibration.json").read_text(encoding="utf-8")
    )
    assert calibration["contract_version"] == "2.0"
    assert (
        calibration["model_sha256"]
        == hashlib.sha256((bundle_dir / "model.onnx").read_bytes()).hexdigest()
    )

    metadata_path = bundle_dir / "export_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert "git_commit" in metadata
    assert "environment" in metadata
    assert metadata["validation_summary"]["passed"] is True


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (("abc123", True), ("abc123", True)),
        (("abc123", False), ("abc123", False)),
        ((None, None), ("unknown", False)),
    ],
    ids=["dirty", "clean", "unavailable"],
)
def test_get_git_info_falls_back_to_unknown(
    state: tuple[str | None, bool | None],
    expected: tuple[str, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git の情報を取得できなければ、`unknown` と False を記録に使う。"""
    monkeypatch.setattr(bundle, "read_git_state", lambda: state)

    assert get_git_info() == expected
