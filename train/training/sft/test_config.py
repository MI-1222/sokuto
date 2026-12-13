"""SFT の設定 (`training/sft/config.py`) のテスト。"""

import json
from pathlib import Path

from training.sft.config import SFTConfig


def test_sft_config_yaml_json_serialization(tmp_path: Path) -> None:
    """SFTConfig の YAML および JSON 双方向シリアライズの検証。"""
    config = SFTConfig(
        model_name_or_path="test/model-id",
        batch_size=8,
        learning_rate_backbone=1e-5,
        learning_rate_embed=3e-5,
        learning_rate_head=5e-4,
        num_epochs=5,
        early_stopping_patience=2,
        eval_metric="choice_accuracy",
        seed=123,
        output_dir=str(tmp_path / "runs"),
    )

    # 1. YAML の検証
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    loaded_yaml = SFTConfig.from_yaml(yaml_path)
    assert loaded_yaml.model_name_or_path == "test/model-id"
    assert loaded_yaml.batch_size == 8
    assert loaded_yaml.learning_rate_embed == 3e-5
    assert loaded_yaml.learning_rate_head == 5e-4
    assert loaded_yaml.early_stopping_patience == 2
    assert loaded_yaml.eval_metric == "choice_accuracy"
    assert loaded_yaml.seed == 123

    # 2. JSON の検証
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    loaded_json = SFTConfig.from_json(json_path)
    assert loaded_json.num_epochs == 5
    assert loaded_json.learning_rate_embed == 3e-5
    assert loaded_json.output_dir == str(tmp_path / "runs")

    # 3. 自動判別 save() の検証
    auto_yaml = tmp_path / "auto.yml"
    config.save(auto_yaml)
    assert auto_yaml.exists()
    assert SFTConfig.from_yaml(auto_yaml).batch_size == 8


def test_sft_config_score_loss_type_defaults_to_rps_and_roundtrips(
    tmp_path: Path,
) -> None:
    """`score_loss_type` の既定が `rps` で、YAML と JSON を経由しても保たれることを確かめる。

    旧い設定ファイル (キー無し) は既定の `rps` として読み込まれる。
    """
    assert SFTConfig().score_loss_type == "rps"

    config = SFTConfig(score_loss_type="emd")
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).score_loss_type == "emd"
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).score_loss_type == "emd"

    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.score_loss_type == "rps"


def test_sft_config_label_smoothing_default_and_roundtrip(tmp_path: Path) -> None:
    """`label_smoothing` の既定と、YAML、JSON を経由した保持を確かめる。

    既定は平滑化の無い CE である。旧い設定ファイル (キー無し) は既定で読み込まれる。
    """
    assert SFTConfig().label_smoothing == 0.0

    config = SFTConfig(label_smoothing=0.01)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).label_smoothing == 0.01
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).label_smoothing == 0.01

    assert SFTConfig.from_dict({"batch_size": 8}).label_smoothing == 0.0


def test_sft_config_noul_loss_fields_default_and_roundtrip(tmp_path: Path) -> None:
    """`noul_loss_type` と `noul_label_smoothing` の既定と、YAML、JSON を経由した保持を確かめる。

    既定は平滑化の無い BCE である。旧い設定ファイル (キー無し) は既定で読み込まれる。
    """
    default = SFTConfig()
    assert default.noul_loss_type == "bce"
    assert default.noul_label_smoothing == 0.0

    config = SFTConfig(noul_loss_type="asl", noul_label_smoothing=0.05)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    loaded_yaml = SFTConfig.from_yaml(yaml_path)
    assert loaded_yaml.noul_loss_type == "asl"
    assert loaded_yaml.noul_label_smoothing == 0.05
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    loaded_json = SFTConfig.from_json(json_path)
    assert loaded_json.noul_loss_type == "asl"
    assert loaded_json.noul_label_smoothing == 0.05

    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.noul_loss_type == "bce"
    assert legacy.noul_label_smoothing == 0.0


def test_sft_config_description_bias_weight_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """`description_bias_weight` の既定が 0 (無効) で、YAML、JSON を経由しても保たれることを確かめる。

    旧い設定ファイル (キー無し) は既定の 0 として読み込まれる。
    """
    assert SFTConfig().description_bias_weight == 0.0

    config = SFTConfig(description_bias_weight=0.03)
    yaml_path = tmp_path / "config.yaml"
    config.save_yaml(yaml_path)
    assert SFTConfig.from_yaml(yaml_path).description_bias_weight == 0.03
    json_path = tmp_path / "config.json"
    config.save_json(json_path)
    assert SFTConfig.from_json(json_path).description_bias_weight == 0.03

    assert SFTConfig.from_dict({"batch_size": 8}).description_bias_weight == 0.0


def test_sft_config_type_sampling_alpha_default_and_roundtrip(tmp_path: Path) -> None:
    """`type_sampling_alpha` の既定が 0.5 で、YAML、JSON を経由しても保たれることを確かめる。"""
    assert SFTConfig().type_sampling_alpha == 0.5

    config = SFTConfig(type_sampling_alpha=1.0)
    yaml_path = config.save_yaml(tmp_path / "config.yaml")
    assert SFTConfig.from_yaml(yaml_path).type_sampling_alpha == 1.0
    json_path = config.save_json(tmp_path / "config.json")
    assert SFTConfig.from_json(json_path).type_sampling_alpha == 1.0

    # キーが無い旧い設定は、既定値で読み込まれる。
    assert SFTConfig.from_dict({"batch_size": 8}).type_sampling_alpha == 0.5


def test_sft_config_type_diagnostics_fields_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """型ごとの勾配ノルムの間隔と、確信を持った誤りの閾値の既定、保存、旧い設定の読み込みを確かめる。"""
    default = SFTConfig()
    assert default.type_grad_norm_interval == 100
    assert default.confident_wrong_threshold == 0.05

    config = SFTConfig(type_grad_norm_interval=7, confident_wrong_threshold=0.2)
    yaml_path = config.save_yaml(tmp_path / "config.yaml")
    restored_yaml = SFTConfig.from_yaml(yaml_path)
    assert restored_yaml.type_grad_norm_interval == 7
    assert restored_yaml.confident_wrong_threshold == 0.2
    json_path = config.save_json(tmp_path / "config.json")
    restored_json = SFTConfig.from_json(json_path)
    assert restored_json.type_grad_norm_interval == 7
    assert restored_json.confident_wrong_threshold == 0.2

    # キーが無い旧い設定は、既定値で読み込まれる。
    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.type_grad_norm_interval == 100
    assert legacy.confident_wrong_threshold == 0.05


def test_sft_config_length_grouping_fields_default_and_roundtrip(
    tmp_path: Path,
) -> None:
    """長さ順のバッチ化の設定の既定、保存、旧い設定の読み込みを確かめる。"""
    default = SFTConfig()
    assert default.length_grouping is True
    assert default.length_group_chunk_multiplier == 50

    config = SFTConfig(length_grouping=False, length_group_chunk_multiplier=7)
    restored_yaml = SFTConfig.from_yaml(config.save_yaml(tmp_path / "config.yaml"))
    assert restored_yaml.length_grouping is False
    assert restored_yaml.length_group_chunk_multiplier == 7
    restored_json = SFTConfig.from_json(config.save_json(tmp_path / "config.json"))
    assert restored_json.length_grouping is False
    assert restored_json.length_group_chunk_multiplier == 7

    # キーが無い旧い設定は、既定値で読み込まれる。
    legacy = SFTConfig.from_dict({"batch_size": 8})
    assert legacy.length_grouping is True
    assert legacy.length_group_chunk_multiplier == 50


def test_sft_config_from_json_ignores_removed_fields(tmp_path: Path) -> None:
    """以前の版が保存した、今は無い項目 (InSeNT、Late Chunking) を含む設定も読める。"""
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "num_epochs": 2,
                "use_yarn": True,
                "original_max_position": 8192,
                "pooling_strategy": "mean",
                "top_k_chunks": 5,
                "insent_weight": 0.1,
                "insent_temperature": 0.05,
                "insent_lambda_seq": 0.2,
            }
        ),
        encoding="utf-8",
    )

    config = SFTConfig.from_json(path)

    assert config.num_epochs == 2
    assert config.use_yarn is True
    saved_keys = set(config.to_dict())
    for removed in (
        "original_max_position",
        "pooling_strategy",
        "top_k_chunks",
        "insent_weight",
        "insent_temperature",
        "insent_lambda_seq",
    ):
        assert removed not in saved_keys, removed
