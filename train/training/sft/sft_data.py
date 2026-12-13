"""SFT の学習と検証に使うサンプル、Dataset、バッチの組み立て。

SFT の学習ループ (`training.sft.trainer`) と、SFT のチェックポイントから始める RLCD (`training.rlcd.run_rlcd`) は、
同じ手順で訓練と検証のサンプルを集める。
手順を 1 か所にまとめ、2 つの入口で同じサンプルが同じ順に集まるようにする。
"""

from typing import Any

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerFast

from data.builders import UnifiedDatasetBuilder
from data.dataset import JevDataset, pad_jev_collate_fn
from data.schema import UnifiedSample
from training.sft.config import SFTConfig


class SFTDataset(JevDataset):
    """評価と集計に使うメタデータ (質問の型、合成の負例か) も返す Dataset。"""

    def __getitem__(self, index: int) -> dict[str, Any]:
        """サンプルをトークナイズし、評価用のメタデータを付けて返す。

        Args:
            index (int): サンプルの位置。

        Returns:
            dict[str, Any]: トークンのテンソルと、`question_type`、`is_negative`。
        """
        item: dict[str, Any] = super().__getitem__(index)
        sample = self.samples[index]
        item["question_type"] = sample.question_type.value
        item["is_negative"] = bool(sample.metadata.get("is_synthetic_negative", False))
        return item


def sft_collate_fn(
    batch: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, Any]:
    """候補数と系列長の違うサンプルをパディングし、評価用のメタデータと一緒にまとめる。

    Args:
        batch (list[dict[str, Any]]): `SFTDataset` が返す、1 サンプル分の辞書の列。
        pad_token_id (int): パディングのトークン ID。

    Returns:
        dict[str, Any]: パディングしたテンソルと、`question_types`、`is_negatives`。
            全サンプルが `has_description` を持つ場合だけ、同じ名前のマスクも入る。
    """
    tensor_batch: list[dict[str, Tensor]] = []
    for item in batch:
        tensor_batch.append(
            {
                "input_ids": item["input_ids"],
                "attention_mask": item["attention_mask"],
                "op_indices": item["op_indices"],
                "label": item["label"],
            }
        )

    collated: dict[str, Any] = dict(
        pad_jev_collate_fn(tensor_batch, pad_token_id=pad_token_id)
    )
    # 説明文の有無は、全サンプルが持つ場合だけ、候補数の不足分を False で埋めて渡す。
    if all("has_description" in item for item in batch):
        max_options = collated["op_mask"].size(1)
        has_description = torch.zeros((len(batch), max_options), dtype=torch.bool)
        for row, item in enumerate(batch):
            flags = item["has_description"]
            has_description[row, : flags.size(0)] = flags
        collated["has_description"] = has_description
    collated["question_types"] = [item.get("question_type", "") for item in batch]
    collated["is_negatives"] = torch.tensor(
        [item.get("is_negative", False) for item in batch], dtype=torch.bool
    )
    return collated


def build_train_val_samples(
    config: SFTConfig,
) -> tuple[list[UnifiedSample], list[UnifiedSample]]:
    """設定のデータセットから、訓練と検証のサンプルを集める。

    訓練のサンプルにだけ、合成の負例を混ぜる。
    ビルダーの作成、訓練の読み込み、負例の注入、検証の読み込みの順に呼ぶ。
    変換器と負例の注入の多くは、呼び出しのたびにシードから乱数を作り直す。
    ただし、呼び出しをまたいで乱数の状態を持つもの (長文の動的な合成) もあり、
    順序を変えると、集まるサンプルの並びが変わることがある。

    Args:
        config (SFTConfig): シード、負例の割合、データセット名、1 データセットあたりの上限を読む。

    Returns:
        tuple[list[UnifiedSample], list[UnifiedSample]]: 訓練と検証のサンプル。
    """
    builder = UnifiedDatasetBuilder(
        seed=config.seed,
        negative_ratio=config.negative_ratio,
    )
    train_samples = list(
        builder.stream_samples(
            dataset_names=config.dataset_names,
            split="train",
            max_samples_per_dataset=config.max_samples_per_dataset,
        )
    )
    train_samples = builder.negative_injector.inject(train_samples, split="train")
    val_samples = list(
        builder.stream_samples(
            dataset_names=config.dataset_names,
            split="validation",
            max_samples_per_dataset=config.max_samples_per_dataset,
        )
    )
    return train_samples, val_samples


def create_sft_dataset(
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    op_token_id: int,
    config: SFTConfig,
    *,
    is_train: bool,
) -> SFTDataset:
    """設定の最大系列長とシードで `SFTDataset` を作る。

    Args:
        samples (list[UnifiedSample]): Dataset に入れるサンプル。
        tokenizer (PreTrainedTokenizerFast): トークナイザ。
        op_token_id (int): `[OP]` のトークン ID。
        config (SFTConfig): `max_sequence_length` と `seed` を読む。
        is_train (bool): 訓練用か。訓練用は、Choice の候補の順をエポックごとに入れ替える。

    Returns:
        SFTDataset: 作った Dataset。
    """
    return SFTDataset(
        samples=samples,
        tokenizer=tokenizer,
        op_token_id=op_token_id,
        max_length=config.max_sequence_length,
        is_train=is_train,
        base_seed=config.seed,
    )
