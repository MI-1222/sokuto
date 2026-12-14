"""SFT の実行の終わりに書き出す要約 (`final_summary.md`) の組み立て。"""

import json
from pathlib import Path
from typing import Any


def render_sft_summary(
    *,
    run_dir: Path,
    model_name_or_path: str,
    epochs_trained: int,
    best_epoch: int,
    eval_metric: str,
    best_metric: float,
    initial_accuracy: float,
    padding_plan: dict[str, float] | None,
    best_val_metrics: dict[str, Any],
) -> str:
    """SFT の要約を Markdown の文字列にする。

    Args:
        run_dir (Path): 実行の出力先。
        model_name_or_path (str): バックボーンの識別子かパス。
        epochs_trained (int): 学習したエポック数。
        best_epoch (int): 最良のエポック。改善が無ければ 0 (ゼロショットの検証)。
        eval_metric (str): 最良の判定に使った指標の名前。
        best_metric (float): 最良のエポックの指標の値。
        initial_accuracy (float): ゼロショットの検証の正解率。
        padding_plan (dict[str, float] | None): 長さ順のバッチ化で、まとめる前後のパディングの割合。
            キーは `before` と `after`。バッチ化が無効なら None で、行を出さない。
        best_val_metrics (dict[str, Any]): 最良のエポックの検証の指標。JSON で埋め込む。

    Returns:
        str: `final_summary.md` の内容。
    """
    padding_plan_line = (
        f"- **Padding Ratio (plan, first epoch)**: "
        f"{padding_plan['before']:.1%} -> {padding_plan['after']:.1%}\n"
        if padding_plan is not None
        else ""
    )
    return (
        f"# SFT Training Summary\n\n"
        f"- **Run Directory**: `{run_dir}`\n"
        f"- **Model**: `{model_name_or_path}`\n"
        f"- **Epochs Trained**: {epochs_trained}\n"
        f"- **Best Epoch**: {best_epoch}\n"
        f"- **Best {eval_metric}**: {best_metric:.4f}\n"
        f"- **Initial Zero-Shot Accuracy**: {initial_accuracy:.4f}\n"
        f"{padding_plan_line}\n"
        f"## Final Validation Metrics (Best Checkpoint)\n\n"
        f"```json\n{json.dumps(best_val_metrics, indent=2, ensure_ascii=False)}\n```\n"
    )
