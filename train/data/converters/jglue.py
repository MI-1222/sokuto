"""JGLUE の変換器が共有する、Hugging Face からの読み込み。

JGLUE の公式の test には正解ラベルが無いため、`val` と `test` を指定したときも、
ラベルのある validation を読む。代用したことは、サンプルのメタデータに残す。
"""

from abc import abstractmethod
from collections.abc import Iterator
from typing import ClassVar

from datasets import Dataset, load_dataset

from data.converters.base import BaseDatasetConverter
from data.schema import UnifiedSample

JGLUE_REPOSITORY: str = "shunk031/JGLUE"
"""JGLUE を読む Hugging Face のリポジトリ。"""

JGLUE_REVISION: str = "refs/convert/parquet"
"""読み込みに使う版。読み込みのスクリプトを使わず、Parquet に変換した版を読む。"""

_VALIDATION_ALIASES: tuple[str, ...] = ("validation", "val", "test")


def resolve_jglue_split(split: str) -> tuple[str, dict[str, str]]:
    """指定のスプリットを、実際に読む JGLUE のスプリットに置き換える。

    Args:
        split (str): 指定のスプリット。

    Returns:
        tuple[str, dict[str, str]]: 実際に読むスプリットと、サンプルのメタデータに足す項目。
            項目は `requested_split` と `actual_split`。validation 以外を validation で代用した場合は、
            `fallback_reason` (`test_split_unlabeled`) も入る。
    """
    actual_split = "validation" if split in _VALIDATION_ALIASES else split
    metadata_extra = {"requested_split": split, "actual_split": actual_split}
    if split in _VALIDATION_ALIASES and split != "validation":
        metadata_extra["fallback_reason"] = "test_split_unlabeled"
    return actual_split, metadata_extra


class JGlueConverter(BaseDatasetConverter):
    """JGLUE のタスクの変換器の基底クラス。

    子クラスは、`subset` (JGLUE のタスクのディレクトリ名) と `convert_dataset` を定める。

    Attributes:
        subset (ClassVar[str]): JGLUE のタスクのディレクトリ名 (`JNLI` など)。
    """

    subset: ClassVar[str]

    @abstractmethod
    def convert_dataset(
        self,
        dataset: Dataset,
        split: str,
        metadata_extra: dict[str, str] | None = None,
    ) -> Iterator[UnifiedSample]:
        """読み込んだ Dataset を走査して、UnifiedSample を順に生成する。

        Args:
            dataset (Dataset): 読み込んだ Dataset。
            split (str): 指定のスプリット。
            metadata_extra (dict[str, str] | None): 各サンプルのメタデータに足す項目。

        Yields:
            Iterator[UnifiedSample]: 統一サンプル列。
        """
        raise NotImplementedError

    def convert_split(self, split: str) -> Iterator[UnifiedSample]:
        """Hugging Face から JGLUE のタスクを読み、変換する。

        `val` と `test` を指定したときは、ラベルのある validation を読む。

        Args:
            split (str): スプリット名 ('train', 'validation', 'test' 等)。

        Yields:
            Iterator[UnifiedSample]: 統一サンプル列。
        """
        actual_split, metadata_extra = resolve_jglue_split(split)
        ds = load_dataset(
            JGLUE_REPOSITORY,
            data_dir=self.subset,
            revision=JGLUE_REVISION,
            split=actual_split,
        )
        assert isinstance(ds, Dataset)
        yield from self.convert_dataset(ds, split=split, metadata_extra=metadata_extra)
