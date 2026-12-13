"""SFT の要約の組み立て (`training/sft/summary.py`) のテスト。"""

from pathlib import Path

import pytest

from training.sft.summary import render_sft_summary


@pytest.mark.parametrize(
    ("padding_plan", "expected_line"),
    [
        (
            {"before": 0.25, "after": 0.125},
            "- **Padding Ratio (plan, first epoch)**: 25.0% -> 12.5%\n",
        ),
        (None, None),
    ],
    ids=["length_grouping", "no_length_grouping"],
)
def test_render_sft_summary_writes_padding_line_only_with_plan(
    padding_plan: dict[str, float] | None, expected_line: str | None
) -> None:
    """長さ順のバッチ化の計画があるときだけ、パディングの割合の行を出す。"""
    text = render_sft_summary(
        run_dir=Path("runs/sft/example"),
        model_name_or_path="answerdotai/ModernBERT-base",
        epochs_trained=3,
        best_epoch=2,
        eval_metric="composite_metric",
        best_metric=0.71234,
        initial_accuracy=0.25,
        padding_plan=padding_plan,
        best_val_metrics={"accuracy": 0.8, "loss": 0.5},
    )

    padding_line = expected_line if expected_line is not None else ""
    assert text == (
        "# SFT Training Summary\n\n"
        "- **Run Directory**: `runs/sft/example`\n"
        "- **Model**: `answerdotai/ModernBERT-base`\n"
        "- **Epochs Trained**: 3\n"
        "- **Best Epoch**: 2\n"
        "- **Best composite_metric**: 0.7123\n"
        "- **Initial Zero-Shot Accuracy**: 0.2500\n"
        f"{padding_line}\n"
        "## Final Validation Metrics (Best Checkpoint)\n\n"
        '```json\n{\n  "accuracy": 0.8,\n  "loss": 0.5\n}\n```\n'
    )
