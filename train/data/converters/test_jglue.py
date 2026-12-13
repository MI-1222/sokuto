"""JGLUE の変換器の共通部分 (`data/converters/jglue.py`) のテスト。"""

from typing import Any

import pytest
from datasets import Dataset

from data.converters import jglue
from data.converters.jglue import resolve_jglue_split
from data.converters.jglue_jcommonsenseqa import JGlueJCommonsenseQAConverter
from data.converters.jglue_jnli import JGlueJNLIConverter
from data.converters.jglue_jsts import JGlueJSTSConverter
from data.converters.jglue_marc_ja import JGlueMarcJaConverter


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("train", ("train", {"requested_split": "train", "actual_split": "train"})),
        (
            "validation",
            (
                "validation",
                {"requested_split": "validation", "actual_split": "validation"},
            ),
        ),
        (
            "val",
            (
                "validation",
                {
                    "requested_split": "val",
                    "actual_split": "validation",
                    "fallback_reason": "test_split_unlabeled",
                },
            ),
        ),
        (
            "test",
            (
                "validation",
                {
                    "requested_split": "test",
                    "actual_split": "validation",
                    "fallback_reason": "test_split_unlabeled",
                },
            ),
        ),
    ],
)
def test_resolve_jglue_split_reads_validation_for_val_and_test(
    split: str, expected: tuple[str, dict[str, str]]
) -> None:
    """`val` と `test` は validation で代用し、代用したことをメタデータに残す。"""
    assert resolve_jglue_split(split) == expected


@pytest.mark.parametrize(
    ("converter", "subset"),
    [
        (JGlueJNLIConverter(), "JNLI"),
        (JGlueJSTSConverter(), "JSTS"),
        (JGlueMarcJaConverter(), "MARC-ja"),
        (JGlueJCommonsenseQAConverter(), "JCommonsenseQA"),
    ],
    ids=["jnli", "jsts", "marc_ja", "jcommonsenseqa"],
)
def test_convert_split_loads_subset_and_passes_requested_split(
    converter: jglue.JGlueConverter,
    subset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """タスクのディレクトリと版を指定して読み、指定のスプリットとメタデータを変換に渡す。"""
    loaded = Dataset.from_list([{"dummy": 0}])
    load_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    convert_calls: list[dict[str, Any]] = []

    def fake_load_dataset(*args: Any, **kwargs: Any) -> Dataset:
        load_calls.append((args, kwargs))
        return loaded

    def fake_convert_dataset(
        dataset: Dataset, split: str, metadata_extra: dict[str, str] | None = None
    ) -> Any:
        convert_calls.append(
            {"dataset": dataset, "split": split, "metadata_extra": metadata_extra}
        )
        return iter(())

    monkeypatch.setattr(jglue, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(converter, "convert_dataset", fake_convert_dataset)

    assert list(converter.convert_split("test")) == []

    assert load_calls == [
        (
            ("shunk031/JGLUE",),
            {
                "data_dir": subset,
                "revision": "refs/convert/parquet",
                "split": "validation",
            },
        )
    ]
    assert convert_calls == [
        {
            "dataset": loaded,
            "split": "test",
            "metadata_extra": resolve_jglue_split("test")[1],
        }
    ]


def test_convert_split_records_fallback_in_sample_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """test を validation で代用したことが、変換したサンプルのメタデータに入る。"""
    rows = Dataset.from_list(
        [
            {
                "sentence_pair_id": "0",
                "sentence1": "犬が走っている。",
                "sentence2": "動物が動いている。",
                "label": 0,
            }
        ]
    )
    monkeypatch.setattr(jglue, "load_dataset", lambda *args, **kwargs: rows)

    samples = list(JGlueJNLIConverter(mode="choice").convert_split("test"))

    assert len(samples) == 1
    metadata = samples[0].metadata
    assert metadata["split"] == "test"
    assert metadata["requested_split"] == "test"
    assert metadata["actual_split"] == "validation"
    assert metadata["fallback_reason"] == "test_split_unlabeled"
