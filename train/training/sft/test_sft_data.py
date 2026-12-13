"""SFT のサンプル、Dataset、バッチの組み立て (`training/sft/sft_data.py`) のテスト。"""

from typing import Any, ClassVar, cast

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from data.formatter import format_prompt
from data.schema import QuestionType, UnifiedSample
from models.backbone import DEFAULT_MODERNBERT_MODEL_ID, prepare_backbone_and_tokenizer
from training.sft import sft_data
from training.sft.config import SFTConfig
from training.sft.sft_data import (
    SFTDataset,
    build_train_val_samples,
    create_sft_dataset,
    sft_collate_fn,
)


def _collate_item(num_options: int, flags: list[bool] | None) -> dict[str, Any]:
    """`sft_collate_fn` へ渡す、1 サンプル分の辞書を作る。

    Args:
        num_options (int): 候補数。
        flags (list[bool] | None): 説明文の有無。`None` なら `has_description` を含めない。

    Returns:
        dict[str, Any]: 単一サンプルの辞書。
    """
    item: dict[str, Any] = {
        "input_ids": torch.arange(1, 7, dtype=torch.long),
        "attention_mask": torch.ones(6, dtype=torch.long),
        "op_indices": torch.arange(num_options, dtype=torch.long),
        "label": torch.tensor(0, dtype=torch.long),
        "question_type": "choice",
        "is_negative": False,
    }
    if flags is not None:
        item["has_description"] = torch.tensor(flags, dtype=torch.bool)
    return item


def test_sft_collate_fn_pads_has_description_with_false() -> None:
    """`has_description` が `[batch_size, max_options]` になり、不足する位置は `False` で埋まることを確かめる。"""
    batch = [
        _collate_item(4, [True, False, True, False]),
        _collate_item(2, [False, True]),
    ]

    collated = sft_collate_fn(batch, pad_token_id=0)

    flags = collated["has_description"]
    assert flags.dtype == torch.bool
    assert flags.tolist() == [[True, False, True, False], [False, True, False, False]]
    assert flags.shape == collated["op_mask"].shape


def test_sft_collate_fn_omits_has_description_when_any_item_lacks_it() -> None:
    """一部でも `has_description` が無い場合は、推測で埋めずに出力から省くことを確かめる。"""
    batch = [_collate_item(2, [True, False]), _collate_item(2, None)]

    collated = sft_collate_fn(batch, pad_token_id=0)

    assert "has_description" not in collated


def test_sft_dataset_item_has_description_follows_shuffled_candidates() -> None:
    """`SFTDataset` の出力が、並べ替えの後の順の `has_description` を含むことを確かめる。"""
    _, tokenizer, op_token_id = prepare_backbone_and_tokenizer(
        DEFAULT_MODERNBERT_MODEL_ID
    )
    criteria = {
        "activate_my_card": "新しく届いたカードを有効にする",
        "lost_or_stolen": "",
        "card_arrival": "カードの配送状況",
        "pin_blocked": "",
    }
    sample = UnifiedSample(
        dataset_name="banking77",
        sample_id="b_dataset_flags",
        question_type=QuestionType.CHOICE,
        state="I lost my card.",
        instructions="カテゴリを選択せよ。",
        criteria=criteria,
        target="lost_or_stolen",
    )
    dataset = SFTDataset(
        samples=[sample], tokenizer=tokenizer, op_token_id=op_token_id, is_train=True
    )

    orders: list[list[str]] = []
    for epoch in range(4):
        dataset.set_epoch(epoch)
        item = dataset[0]
        # `JevDataset` と同じ式で並べ替えのシードを求め、期待する候補の順を再現する。
        seed = (dataset.base_seed + epoch * 1_000_003 + 0) & 0xFFFFFFFF
        _, option_keys = format_prompt(sample, shuffle_options=True, seed=seed)
        orders.append(option_keys)
        expected = [bool(criteria[key].strip()) for key in option_keys]
        assert item["has_description"].tolist() == expected
        assert option_keys[int(item["label"])] == "lost_or_stolen"
    # 並べ替えが毎回恒等では、追従の検査にならない。
    assert any(order != list(criteria) for order in orders)


class _RecordingBuilder:
    """呼ばれた順と引数を記録する、テスト用のデータセット構築器。"""

    calls: ClassVar[list[tuple[Any, ...]]] = []

    def __init__(self, seed: int, negative_ratio: float) -> None:
        _RecordingBuilder.calls.append(("init", seed, negative_ratio))
        self.negative_injector = self

    def stream_samples(
        self,
        dataset_names: list[str] | None,
        split: str,
        max_samples_per_dataset: int | None,
    ) -> list[UnifiedSample]:
        _RecordingBuilder.calls.append(
            ("stream", tuple(dataset_names or ()), split, max_samples_per_dataset)
        )
        return [_choice_sample(f"{split}_0")]

    def inject(self, samples: list[UnifiedSample], split: str) -> list[UnifiedSample]:
        _RecordingBuilder.calls.append(("inject", split, len(samples)))
        return [*samples, _choice_sample(f"{split}_negative")]


def _choice_sample(sample_id: str) -> UnifiedSample:
    """ID だけが違う Choice のサンプルを作る。"""
    return UnifiedSample(
        dataset_name="banking77",
        sample_id=sample_id,
        question_type=QuestionType.CHOICE,
        state="I lost my card.",
        instructions="カテゴリを選択せよ。",
        criteria={"lost_or_stolen": "", "card_arrival": ""},
        target="lost_or_stolen",
    )


def test_build_train_val_samples_injects_negatives_into_train_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """訓練にだけ負例を混ぜ、構築器の作成、訓練、負例の注入、検証の順に呼ぶ。"""
    _RecordingBuilder.calls = []
    monkeypatch.setattr(sft_data, "UnifiedDatasetBuilder", _RecordingBuilder)
    config = SFTConfig(
        seed=7,
        negative_ratio=0.2,
        dataset_names=["banking77", "sst5"],
        max_samples_per_dataset=3,
    )

    train_samples, val_samples = build_train_val_samples(config)

    assert [s.sample_id for s in train_samples] == ["train_0", "train_negative"]
    assert [s.sample_id for s in val_samples] == ["validation_0"]
    assert _RecordingBuilder.calls == [
        ("init", 7, 0.2),
        ("stream", ("banking77", "sst5"), "train", 3),
        ("inject", "train", 1),
        ("stream", ("banking77", "sst5"), "validation", 3),
    ]


@pytest.mark.parametrize("is_train", [True, False])
def test_create_sft_dataset_reads_length_and_seed_from_config(is_train: bool) -> None:
    """最大系列長とシードを設定から読み、訓練用かどうかを引数で決める。"""
    config = SFTConfig(max_sequence_length=128, seed=11)
    tokenizer = cast(PreTrainedTokenizerFast, object())
    samples = [_choice_sample("a")]

    dataset = create_sft_dataset(samples, tokenizer, 99, config, is_train=is_train)

    assert isinstance(dataset, SFTDataset)
    assert dataset.samples == samples
    assert dataset.max_length == 128
    assert dataset.base_seed == 11
    assert dataset.is_train is is_train
    assert dataset.op_token_id == 99
