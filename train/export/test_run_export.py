"""エクスポートパイプラインの、チェックポイント読み込みと検証のテストモジュール。"""

import argparse
import json
from pathlib import Path
from typing import Any

import onnx
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from contract import TOKEN_OPTION_MARKER, CalibrationConfig
from export import run_export
from export.exporter import DEFAULT_OPSET_VERSION, export_onnx_model
from export.run_export import load_model_from_checkpoint, run_pipeline
from export.validation_result import ValidationResult
from export.validator import DEFAULT_ATOL, DEFAULT_RTOL
from models.decision_head import JevDecisionModel
from testing.cli import (
    assert_import_leaves_root_logger_unconfigured,
    assert_main_configures_logging_and_reads_argv,
)


def _write_checkpoint(
    root: Path, randomize: bool = False
) -> tuple[Path, dict[str, torch.Tensor]]:
    """ローカルだけで読み込める小さなバックボーン、トークナイザー、重みを書き出す。

    Args:
        root (Path): 書き出し先のディレクトリ。
        randomize (bool): 全ての重みを乱数にするか。検証ゲートが欠陥を見分けられる出力にする。

    Returns:
        tuple[Path, dict[str, torch.Tensor]]: チェックポイントディレクトリと、保存した重み。
    """
    vocab = {"[PAD]": 0, "[UNK]": 1, TOKEN_OPTION_MARKER: 2}
    # 検証の入力はパディングの ID より大きい語彙を要するため、語を足す。
    vocab.update({f"w{index}": index for index in range(len(vocab), 16)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    config = ModernBertConfig(
        vocab_size=len(vocab),
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
        cls_token_id=None,
        sep_token_id=None,
    )

    backbone_dir = root / "backbone"
    ModernBertModel(config).save_pretrained(backbone_dir)

    checkpoint_dir = root / "checkpoint"
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
    (checkpoint_dir / "config.json").write_text(
        json.dumps({"model_name_or_path": str(backbone_dir)}), encoding="utf-8"
    )

    # 既定値と同じ中間層次元で保存し、読み込み側の構成と合わせる。
    model = JevDecisionModel(backbone=ModernBertModel(config))
    if randomize:
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.3, generator=generator)
    state_dict = model.state_dict()
    torch.save(state_dict, checkpoint_dir / "model.pt")
    return checkpoint_dir, state_dict


def test_load_model_from_checkpoint_restores_every_weight(tmp_path: Path) -> None:
    """現行の構成で保存した重みが、全て読み込まれることを検証する。"""
    checkpoint_dir, saved = _write_checkpoint(tmp_path)

    model, _ = load_model_from_checkpoint(checkpoint_dir)

    loaded = model.state_dict()
    assert loaded.keys() == saved.keys()
    for name, tensor in saved.items():
        torch.testing.assert_close(loaded[name], tensor)


@pytest.mark.parametrize(
    ("old_prefix", "new_prefix"),
    [
        ("decision_head.option_scorer.", "choice_head."),
        ("decision_head.type_film.", None),
    ],
    ids=["old_head_names", "missing_film"],
)
def test_load_model_from_checkpoint_rejects_mismatched_head_weights(
    tmp_path: Path,
    old_prefix: str,
    new_prefix: str | None,
) -> None:
    """ヘッドの重みが揃わないチェックポイントが、未学習の重みのまま読み込まれずエラーになることを検証する。"""
    checkpoint_dir, saved = _write_checkpoint(tmp_path)
    mismatched: dict[str, torch.Tensor] = {}
    for name, tensor in saved.items():
        if not name.startswith(old_prefix):
            mismatched[name] = tensor
        elif new_prefix is not None:
            mismatched[new_prefix + name.removeprefix(old_prefix)] = tensor
    assert set(mismatched) != set(saved)
    torch.save(mismatched, checkpoint_dir / "model.pt")

    with pytest.raises(RuntimeError, match="decision_head"):
        load_model_from_checkpoint(checkpoint_dir)


def _pipeline_args(root: Path, checkpoint_dir: Path) -> argparse.Namespace:
    """一時ディレクトリだけを読み書きする、エクスポートの引数を作る。

    較正設定と出力先を指定し、`train/runs/` の探索と `models/default` への書き出しを避ける。
    """
    calibration = root / "calibration.json"
    calibration.write_text(json.dumps(CalibrationConfig().to_dict()), encoding="utf-8")
    return argparse.Namespace(
        checkpoint=str(checkpoint_dir),
        backbone="unused",
        calibration=str(calibration),
        output_dir=str(root / "bundle"),
        opset=DEFAULT_OPSET_VERSION,
        tolerance=DEFAULT_ATOL,
        rtol=DEFAULT_RTOL,
        skip_validation=False,
    )


def test_run_pipeline_bundles_gate_results(tmp_path: Path) -> None:
    """検証に合格すると、全てのゲートの結果を記録したバンドルができることを検証する。"""
    checkpoint_dir, _ = _write_checkpoint(tmp_path, randomize=True)
    args = _pipeline_args(tmp_path, checkpoint_dir)

    assert run_pipeline(args) == 0

    metadata = json.loads(
        (tmp_path / "bundle" / "export_metadata.json").read_text(encoding="utf-8")
    )
    summary = metadata["validation_summary"]
    assert summary["passed"] is True
    assert {gate["name"]: gate["passed"] for gate in summary["gates"]} == {
        "graph_audit": True,
        "torch_onnx_parity": True,
        "permutation": True,
        "padding": True,
    }


def test_run_pipeline_stops_before_bundling_when_a_gate_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ゲートだけが不合格の場合も、バンドルを作らずに失敗し、理由を記録することを検証する。"""
    checkpoint_dir, _ = _write_checkpoint(tmp_path, randomize=True)
    args = _pipeline_args(tmp_path, checkpoint_dir)

    def export_without_metadata(**kwargs: Any) -> Path:
        # 出力の値を変えずに契約の版だけを落とし、監査だけが不合格になるグラフにする。
        path = export_onnx_model(**kwargs)
        proto = onnx.load_model(str(path))
        del proto.metadata_props[:]
        onnx.save_model(proto, str(path))
        return path

    monkeypatch.setattr(run_export, "export_onnx_model", export_without_metadata)

    assert run_pipeline(args) == 1

    assert not (tmp_path / "bundle" / "export_metadata.json").exists()
    assert not (tmp_path / "bundle" / "calibration.json").exists()
    # 検証の側のログとは別に、エクスポートを止めた理由をまとめて記録する。
    summary = " ".join(
        record.getMessage() for record in caplog.records if record.name == "run_export"
    )
    assert "graph_audit" in summary
    assert "sokuto.contract_version" in summary


def test_run_pipeline_passes_the_tolerances_and_exported_graph_to_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指定した許容値と、書き出した ONNX が検証に渡ることを検証する。"""
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    args = _pipeline_args(tmp_path, checkpoint_dir)
    args.tolerance = 0.25
    args.rtol = 0.5
    received: dict[str, Any] = {}

    def recording(**kwargs: Any) -> ValidationResult:
        received.update(kwargs)
        return ValidationResult(passed=False, max_abs_error=0.0)

    monkeypatch.setattr(run_export, "validate_export", recording)

    assert run_pipeline(args) == 1

    assert received["tolerance_atol"] == 0.25
    assert received["tolerance_rtol"] == 0.5
    assert received["onnx_path"] == tmp_path / "bundle" / "model.onnx"
    assert isinstance(received["model"], JevDecisionModel)


def test_run_pipeline_skips_gates_with_skip_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """検証を省く指定では、ゲートを実行せずにバンドルを作ることを検証する。"""
    checkpoint_dir, _ = _write_checkpoint(tmp_path)
    args = _pipeline_args(tmp_path, checkpoint_dir)
    args.skip_validation = True

    def unexpected(*_: object, **__: object) -> None:
        raise AssertionError("検証を省く指定で、検証が呼ばれました。")

    monkeypatch.setattr(run_export, "validate_export", unexpected)

    assert run_pipeline(args) == 0

    metadata = json.loads(
        (tmp_path / "bundle" / "export_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["validation_summary"] is None


def test_run_export_import_leaves_root_logger_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """読み込んだだけでは、ルートのロガーの設定を変えない。"""
    assert_import_leaves_root_logger_unconfigured("export.run_export", monkeypatch)


def test_run_export_main_configures_logging_and_reads_argv(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`main` は、引数を解析する前に、ログの出力を設定する。"""
    assert_main_configures_logging_and_reads_argv(
        "export.run_export",
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        "%Y-%m-%d %H:%M:%S",
        monkeypatch,
        capsys,
    )


def test_main_returns_usage_error_for_missing_checkpoint(tmp_path: Path) -> None:
    """指定したチェックポイントが無い場合は、終了コード 2 を返し、何も書き出さない。"""
    output_dir = tmp_path / "out"

    code = run_export.main(
        ["--checkpoint", str(tmp_path / "missing"), "--output-dir", str(output_dir)]
    )

    assert code == 2
    assert not output_dir.exists()


def test_main_returns_usage_error_for_checkpoint_without_weights(
    tmp_path: Path,
) -> None:
    """チェックポイントのディレクトリに `model.pt` が無い場合は、終了コード 2 を返し、何も書き出さない。"""
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    output_dir = tmp_path / "out"

    code = run_export.main(
        ["--checkpoint", str(checkpoint), "--output-dir", str(output_dir)]
    )

    assert code == 2
    assert not output_dir.exists()


def test_main_returns_usage_error_for_missing_calibration(tmp_path: Path) -> None:
    """指定した較正設定のファイルが無い場合は、終了コード 2 を返し、既定の較正で書き出さない。"""
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"")
    output_dir = tmp_path / "out"

    code = run_export.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--calibration",
            str(tmp_path / "missing.json"),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 2
    assert not output_dir.exists()
