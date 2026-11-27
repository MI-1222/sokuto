"""エクスポートパイプラインのチェックポイント読み込みのテストモジュール。"""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from contract import TOKEN_OPTION_MARKER
from export.run_export import load_model_from_checkpoint
from models.decision_head import JevDecisionModel


def _write_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """ローカルだけで読み込める小さなバックボーン、トークナイザー、重みを書き出す。

    Args:
        root (Path): 書き出し先のディレクトリ。

    Returns:
        tuple[Path, dict[str, torch.Tensor]]: チェックポイントディレクトリと、保存した重み。
    """
    vocab = {"[PAD]": 0, "[UNK]": 1, TOKEN_OPTION_MARKER: 2}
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
    state_dict = JevDecisionModel(backbone=ModernBertModel(config)).state_dict()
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
