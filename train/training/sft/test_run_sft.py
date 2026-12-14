"""SFT の CLI (`training/sft/run_sft.py`) のテスト。"""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from training.sft.config import SFTConfig
from training.sft.run_sft import CLI_CONFIG_FIELDS, build_config_from_args, parse_args


def test_run_sft_cli_argument_parsing(tmp_path: Path) -> None:
    """run_sft の CLI 引数解析および設定上書きの動作検証。"""
    # 1. 既定の設定を確かめる。
    args = parse_args([])
    config = build_config_from_args(args)
    assert config.learning_rate_backbone == 2e-5
    assert config.learning_rate_embed == 5e-5
    assert config.learning_rate_head == 2e-4
    assert config.num_epochs == 5

    # 2. CLI の引数による上書きを確かめる。
    cli_args = [
        "--model-name-or-path",
        "custom/model",
        "--dataset-names",
        "jglue_jnli",
        "jglue_jsts",
        "--lr-backbone",
        "1e-5",
        "--lr-embed",
        "3e-5",
        "--lr-head",
        "1e-4",
        "--num-epochs",
        "10",
        "--batch-size",
        "32",
        "--output-dir",
        str(tmp_path / "custom_run"),
    ]
    parsed = parse_args(cli_args)
    custom_config = build_config_from_args(parsed)
    assert custom_config.model_name_or_path == "custom/model"
    assert custom_config.dataset_names == ["jglue_jnli", "jglue_jsts"]
    assert custom_config.learning_rate_backbone == 1e-5
    assert custom_config.learning_rate_embed == 3e-5
    assert custom_config.learning_rate_head == 1e-4
    assert custom_config.num_epochs == 10
    assert custom_config.batch_size == 32
    assert custom_config.output_dir == str(tmp_path / "custom_run")


def test_cli_config_fields_cover_every_option_except_config() -> None:
    """`--config` 以外の全ての引数が対応表に載り、対応先が `SFTConfig` のフィールドである。"""
    dests = set(vars(parse_args([]))) - {"config"}
    config_fields = {field.name for field in dataclasses.fields(SFTConfig)}

    assert set(CLI_CONFIG_FIELDS) == dests
    assert set(CLI_CONFIG_FIELDS.values()) <= config_fields


def test_cli_arguments_override_config_file(tmp_path: Path) -> None:
    """設定ファイルの値を、明示した CLI の引数だけが上書きする。"""
    config_path = tmp_path / "sft.yaml"
    config_path.write_text(
        SFTConfig(seed=1, num_epochs=3, evaluate_position_bias=True).to_yaml(),
        encoding="utf-8",
    )

    config = build_config_from_args(
        parse_args(
            ["--config", str(config_path), "--seed", "5", "--no-evaluate-position-bias"]
        )
    )

    assert config.seed == 5
    assert config.evaluate_position_bias is False
    assert config.num_epochs == 3


# 引数ごとに、既定値と違う値と、上書きされるフィールドの名前。
# 対応先の取り違えを見つけるため、フィールドの名前は対応表から引かずに書く。
CLI_OVERRIDE_CASES: list[tuple[list[str], str, Any]] = [
    (["--model-name-or-path", "custom/model"], "model_name_or_path", "custom/model"),
    (["--dataset-names", "a", "b"], "dataset_names", ["a", "b"]),
    (["--max-samples-per-dataset", "17"], "max_samples_per_dataset", 17),
    (["--negative-ratio", "0.37"], "negative_ratio", 0.37),
    (["--lr-backbone", "1.1e-5"], "learning_rate_backbone", 1.1e-5),
    (["--lr-embed", "1.2e-5"], "learning_rate_embed", 1.2e-5),
    (["--lr-head", "1.3e-5"], "learning_rate_head", 1.3e-5),
    (["--weight-decay", "0.41"], "weight_decay", 0.41),
    (["--num-epochs", "7"], "num_epochs", 7),
    (["--batch-size", "19"], "batch_size", 19),
    (["--gradient-accumulation-steps", "23"], "gradient_accumulation_steps", 23),
    (["--mixed-precision", "fp16"], "mixed_precision", "fp16"),
    (["--output-dir", "custom_runs"], "output_dir", "custom_runs"),
    (["--seed", "29"], "seed", 29),
    (["--early-stopping-patience", "31"], "early_stopping_patience", 31),
    (["--eval-metric", "choice_ece"], "eval_metric", "choice_ece"),
    (["--no-evaluate-position-bias"], "evaluate_position_bias", False),
    (["--max-sequence-length", "37"], "max_sequence_length", 37),
    (["--gradient-checkpointing"], "gradient_checkpointing", True),
]


def test_cli_override_cases_cover_every_option() -> None:
    """上書きのテストの表が、`--config` 以外の全ての引数を含む。"""
    assert {field for _, field, _ in CLI_OVERRIDE_CASES} == set(
        CLI_CONFIG_FIELDS.values()
    )
    assert len(CLI_OVERRIDE_CASES) == len(CLI_CONFIG_FIELDS)


@pytest.mark.parametrize(
    ("argv", "field_name", "expected"),
    CLI_OVERRIDE_CASES,
    ids=[field for _, field, _ in CLI_OVERRIDE_CASES],
)
def test_each_cli_argument_overrides_only_its_field(
    argv: list[str], field_name: str, expected: Any
) -> None:
    """各引数は、対応するフィールドだけを上書きし、ほかのフィールドは既定値のまま残す。"""
    default = dataclasses.asdict(SFTConfig())
    assert default[field_name] != expected

    config = dataclasses.asdict(build_config_from_args(parse_args(argv)))

    assert config[field_name] == expected
    assert {k: v for k, v in config.items() if k != field_name} == {
        k: v for k, v in default.items() if k != field_name
    }


def test_unspecified_cli_arguments_are_none() -> None:
    """指定しない引数は None になり、設定ファイルの値を上書きしない。"""
    parsed = parse_args([])

    assert all(getattr(parsed, dest) is None for dest in CLI_CONFIG_FIELDS)
