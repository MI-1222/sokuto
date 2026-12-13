"""型ごとの損失・勾配ノルム・確信を持った誤りの診断 (`training/sft/diagnostics.py`) の単体テスト。"""

import math
from typing import Any

import pytest
import torch
from torch import nn
from transformers import ModernBertConfig, ModernBertModel

from models.decision_head import JevDecisionModel
from training.losses.loss import TypeLosses
from training.sft.diagnostics import (
    TypeDiagnosticsTracker,
    build_score_row_mask,
    collect_shared_parameters,
    compute_type_grad_norms,
    count_confident_wrong_scores,
)


def _tiny_modernbert(num_layers: int = 2) -> ModernBertModel:
    """層を減らした、ランダム初期化の ModernBERT を作る (ダウンロード不要)。"""
    config = ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    return ModernBertModel(config)


def _param_ids(params: list[nn.Parameter]) -> set[int]:
    return {id(p) for p in params}


def test_collect_shared_parameters_returns_head_and_last_backbone_layer() -> None:
    """決定ヘッドの全パラメータと、バックボーン最終層のパラメータだけを集めることを確かめる。"""
    backbone = _tiny_modernbert(num_layers=2)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=16)

    params = collect_shared_parameters(model)

    expected = _param_ids(list(model.decision_head.parameters())) | _param_ids(
        list(backbone.layers[-1].parameters())
    )
    assert _param_ids(params) == expected
    # 重複を含まない。
    assert len(params) == len(expected)
    # 最終層より前の層と、埋め込みは含まない。
    assert not (_param_ids(params) & _param_ids(list(backbone.layers[0].parameters())))
    assert not (_param_ids(params) & _param_ids(list(backbone.embeddings.parameters())))


def test_collect_shared_parameters_skips_frozen_parameters() -> None:
    """勾配を要しないパラメータは、集めないことを確かめる。"""
    backbone = _tiny_modernbert(num_layers=2)
    model = JevDecisionModel(backbone=backbone, mlp_hidden_size=16)
    frozen = next(iter(backbone.layers[-1].parameters()))
    frozen.requires_grad_(False)

    params = collect_shared_parameters(model)

    assert id(frozen) not in _param_ids(params)
    assert all(p.requires_grad for p in params)


def test_collect_shared_parameters_rejects_backbone_without_layers() -> None:
    """`layers` を持たないバックボーンは、黙って範囲を狭めず `ValueError` になることを確かめる。"""
    model = nn.Module()
    model.decision_head = nn.Linear(2, 2)  # type: ignore[assignment]
    model.backbone = nn.Linear(2, 2)  # type: ignore[assignment]

    with pytest.raises(ValueError, match="layers"):
        collect_shared_parameters(model)


def test_collect_shared_parameters_rejects_model_without_decision_head() -> None:
    """`decision_head` の無いモデルは、`ValueError` になることを確かめる。"""
    model = nn.Module()
    model.backbone = _tiny_modernbert()  # type: ignore[assignment]

    with pytest.raises(ValueError, match="decision_head"):
        collect_shared_parameters(model)


def test_collect_shared_parameters_rejects_empty_layers() -> None:
    """`layers` が空のバックボーンは、`ValueError` になることを確かめる。"""
    backbone = nn.Module()
    backbone.layers = nn.ModuleList()  # type: ignore[assignment]
    model = nn.Module()
    model.decision_head = nn.Linear(2, 2)  # type: ignore[assignment]
    model.backbone = backbone  # type: ignore[assignment]

    with pytest.raises(ValueError, match="layers"):
        collect_shared_parameters(model)


def test_compute_type_grad_norms_matches_hand_computed_norms() -> None:
    """型ごとの勾配ノルムが、手計算の値と一致することを確かめる。

    w = [w0, w1] に対し、choice = 3 w0 + 4 w1 の勾配は (3, 4) でノルム 5、
    noul = w0 の勾配は (1, 0) でノルム 1。
    """
    w = nn.Parameter(torch.tensor([0.5, -0.25]))
    type_losses = {
        "choice": (w * torch.tensor([3.0, 4.0])).sum(),
        "noul": w[0] * 1.0,
    }

    norms = compute_type_grad_norms(type_losses, [w])

    assert norms == {
        "choice": pytest.approx(5.0, abs=1e-6),
        "noul": pytest.approx(1.0, abs=1e-6),
    }


def test_compute_type_grad_norms_combines_norms_over_all_parameters() -> None:
    """複数のパラメータにまたがる勾配を、1 つのベクトルとしてまとめた L2 ノルムにすることを確かめる。"""
    a = nn.Parameter(torch.tensor([1.0]))
    b = nn.Parameter(torch.tensor([1.0, 1.0]))
    loss = 3.0 * a.sum() + 4.0 * b[0]  # 勾配は a: 3、b: (4, 0)。

    norms = compute_type_grad_norms({"score": loss}, [a, b])

    assert norms["score"] == pytest.approx(5.0, abs=1e-6)


def test_compute_type_grad_norms_does_not_touch_grad_and_keeps_graph() -> None:
    """`.grad` に書き込まず、計算グラフも残るため、後続の逆伝播が通ることを確かめる。"""
    w = nn.Parameter(torch.tensor([2.0, 3.0]))
    loss = (w * w).sum()

    compute_type_grad_norms({"choice": loss}, [w])

    assert w.grad is None
    loss.backward()
    assert w.grad is not None
    assert w.grad.tolist() == [4.0, 6.0]


def test_compute_type_grad_norms_counts_unused_parameters_as_zero() -> None:
    """損失に関与しないパラメータは、0 として数え、エラーにしないことを確かめる。"""
    used = nn.Parameter(torch.tensor([1.0]))
    unused = nn.Parameter(torch.tensor([1.0]))

    norms = compute_type_grad_norms({"choice": 3.0 * used.sum()}, [used, unused])

    assert norms["choice"] == pytest.approx(3.0, abs=1e-6)


def test_compute_type_grad_norms_returns_zero_for_loss_without_graph() -> None:
    """計算グラフを持たない損失のノルムは、0.0 になることを確かめる。"""
    w = nn.Parameter(torch.tensor([1.0]))

    norms = compute_type_grad_norms({"choice": torch.tensor(1.0)}, [w])

    assert norms == {"choice": 0.0}


def test_compute_type_grad_norms_of_empty_losses_is_empty() -> None:
    """損失が空なら、空の辞書を返すことを確かめる。"""
    w = nn.Parameter(torch.tensor([1.0]))

    assert compute_type_grad_norms({}, [w]) == {}


def _confident_wrong_inputs(
    probs_logits: list[list[float]],
    labels: list[int],
    is_score: list[bool],
    mask: list[list[bool]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = torch.tensor(probs_logits, dtype=torch.float32)
    op_mask = (
        torch.tensor(mask, dtype=torch.bool)
        if mask is not None
        else torch.ones_like(logits, dtype=torch.bool)
    )
    return (
        logits,
        torch.tensor(labels, dtype=torch.long),
        op_mask,
        torch.tensor(is_score, dtype=torch.bool),
    )


@pytest.mark.parametrize(
    ("question_types", "expected"),
    [
        (["score", "choice", "noul", "score"], [True, False, False, True]),
        (["Score", "SCORE", "sCoRe"], [True, True, True]),
        ([" score", "scores"], [False, False]),
        (["unknown", None, "other"], [False, False, False]),
        (None, [False, False, False]),
        (["score", "score", "choice", "score"], [True, True, False]),
    ],
    ids=[
        "mixed-types",
        "case-variants",
        "padded-or-misspelled-names-are-choice",
        "unknown-and-none-are-choice",
        "no-question-types",
        "extra-types-are-ignored",
    ],
)
def test_build_score_row_mask_marks_score_rows(
    question_types: list[str | None] | None, expected: list[bool]
) -> None:
    """質問種別から、Score の行だけが True の bool テンソルになることを確かめる。

    大文字小文字は損失と同じ規則で区別せず、種別が無い行と未知の種別 (前後に空白のある名前を含む) は Choice の扱いになる。
    種別がバッチより長い場合は、余りを無視する。
    """
    mask = build_score_row_mask(question_types, batch_size=len(expected), device="cpu")

    assert mask.dtype == torch.bool
    assert mask.shape == (len(expected),)
    assert mask.tolist() == expected


def test_build_score_row_mask_rejects_question_types_shorter_than_batch() -> None:
    """質問種別がバッチより短い場合に、ValueError になることを確かめる。"""
    with pytest.raises(ValueError, match="質問種別"):
        build_score_row_mask(["score"], batch_size=2, device="cpu")


def test_count_confident_wrong_scores_counts_only_below_threshold() -> None:
    """正解の段階の確率が閾値未満の Score だけを数えることを確かめる。

    ロジット (ln 99, 0, 0) の softmax は (0.99, 0.005, 0.005) になる。
    正解が段階 1 なら確率は 0.005 で閾値 0.05 未満、段階 0 なら 0.99 で数えない。
    """
    big = math.log(99.0)
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[big, 0.0, 0.0], [big, 0.0, 0.0]],
        labels=[1, 0],
        is_score=[True, True],
    )

    wrong, total = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.05
    )

    assert wrong.item() == 1
    assert total.item() == 2


def test_count_confident_wrong_scores_uses_strict_inequality_at_threshold() -> None:
    """確率が閾値と等しい場合は数えない (閾値未満のみ) ことを確かめる。

    4 候補が全て同じロジットなら、確率は 2 進数で正確に 0.25 になる。
    """
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[0.0, 0.0, 0.0, 0.0]], labels=[2], is_score=[True]
    )

    at_threshold, _ = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.25
    )
    above_threshold, _ = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.5
    )

    assert at_threshold.item() == 0
    assert above_threshold.item() == 1


def test_count_confident_wrong_scores_ignores_non_score_samples() -> None:
    """Score 以外のサンプルは、確率が閾値未満でも件数に含めないことを確かめる。"""
    big = math.log(99.0)
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[big, 0.0, 0.0], [big, 0.0, 0.0]],
        labels=[1, 1],
        is_score=[False, True],
    )

    wrong, total = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.05
    )

    assert wrong.item() == 1
    assert total.item() == 1


def test_count_confident_wrong_scores_ignores_masked_candidates() -> None:
    """無効候補のロジットは、確率の計算に影響しないことを確かめる。

    無効な候補のロジットが非常に大きくても、有効 2 候補の確率は 0.5 ずつになる。
    """
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[0.0, 0.0, 50.0]],
        labels=[0],
        is_score=[True],
        mask=[[True, True, False]],
    )

    wrong, _ = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.4
    )
    wrong_above, _ = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.6
    )

    assert wrong.item() == 0
    assert wrong_above.item() == 1


def test_count_confident_wrong_scores_excludes_samples_without_options() -> None:
    """有効候補が 0 の Score のサンプルは、どちらの件数にも含めないことを確かめる。"""
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[0.0, 0.0], [0.0, 0.0]],
        labels=[0, 0],
        is_score=[True, True],
        mask=[[False, False], [True, True]],
    )

    wrong, total = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=1.0
    )

    assert total.item() == 1
    assert wrong.item() == 1


def test_count_confident_wrong_scores_returns_zero_dim_tensors() -> None:
    """件数は、デバイスと同期しない 0 次元の整数テンソルで返すことを確かめる。"""
    logits, labels, op_mask, is_score = _confident_wrong_inputs(
        [[0.0, 0.0]], labels=[0], is_score=[False]
    )

    wrong, total = count_confident_wrong_scores(
        logits, labels, op_mask, is_score, threshold=0.5
    )

    assert wrong.dim() == 0 and total.dim() == 0
    assert not wrong.is_floating_point() and not total.is_floating_point()
    assert wrong.item() == 0 and total.item() == 0


def _type_losses(**entries: tuple[float, int]) -> TypeLosses:
    """(平均損失, 件数) の組から、損失の型別の内訳を作る。"""
    return TypeLosses(
        means={k: torch.tensor(v[0]) for k, v in entries.items()},
        counts={k: v[1] for k, v in entries.items()},
    )


def test_type_diagnostics_tracker_weights_type_losses_by_sample_count() -> None:
    """型ごとの損失が、バッチ内の件数で重みを付けた平均になることを確かめる。

    choice は (1.0 を 1 件) と (4.0 を 3 件) で、(1 + 12) / 4 = 3.25 になる。
    """
    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(_type_losses(choice=(1.0, 1), score=(2.0, 2)))
    tracker.update_losses(_type_losses(choice=(4.0, 3)))

    summary = tracker.summary()

    assert summary["loss_choice"] == pytest.approx(3.25, abs=1e-6)
    assert summary["loss_score"] == pytest.approx(2.0, abs=1e-6)


def test_type_diagnostics_tracker_omits_types_without_samples() -> None:
    """サンプルが無かった型の損失は、0 と偽らず、キーごと省くことを確かめる。"""
    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(_type_losses(choice=(1.0, 2)))

    summary = tracker.summary()

    assert "loss_choice" in summary
    assert "loss_score" not in summary
    assert "loss_noul" not in summary


def test_type_diagnostics_tracker_does_not_keep_the_graph() -> None:
    """損失の集計が、計算グラフを保持しないことを確かめる。"""
    w = nn.Parameter(torch.tensor([1.0]))
    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(
        TypeLosses(means={"choice": (w * 2.0).sum()}, counts={"choice": 1})
    )

    assert w.grad is None
    assert tracker.summary()["loss_choice"] == pytest.approx(2.0, abs=1e-6)
    assert not any(t.requires_grad for t in tracker._loss_sums.values())


def test_type_diagnostics_tracker_accumulates_confident_wrong_counts() -> None:
    """確信を持って誤った件数と Score の件数を累積し、割合を求めることを確かめる。"""
    tracker = TypeDiagnosticsTracker()
    tracker.update_confident_wrong(torch.tensor(1), torch.tensor(4))
    tracker.update_confident_wrong(torch.tensor(2), torch.tensor(4))

    summary = tracker.summary()

    assert summary["score_confident_wrong"] == 3
    assert summary["score_samples"] == 8
    assert summary["score_confident_wrong_rate"] == pytest.approx(3 / 8, abs=1e-9)


def test_type_diagnostics_tracker_omits_rate_without_score_samples() -> None:
    """Score のサンプルが無ければ、割合のキーを省くことを確かめる (件数は 0)。"""
    tracker = TypeDiagnosticsTracker()

    summary = tracker.summary()

    assert summary["score_confident_wrong"] == 0
    assert summary["score_samples"] == 0
    assert "score_confident_wrong_rate" not in summary


def test_type_diagnostics_tracker_confident_wrong_summary_reports_counts() -> None:
    """確信を持って誤った件数の要約が、損失や勾配ノルムを含まず、件数と割合だけを返すことを確かめる。"""
    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(
        TypeLosses(means={"choice": torch.tensor(2.0)}, counts={"choice": 1})
    )
    tracker.update_confident_wrong(torch.tensor(1), torch.tensor(4))
    tracker.update_confident_wrong(torch.tensor(2), torch.tensor(4))

    summary = tracker.confident_wrong_summary()

    assert summary == {
        "score_confident_wrong": 3,
        "score_samples": 8,
        "score_confident_wrong_rate": pytest.approx(3 / 8, abs=1e-9),
    }


def test_type_diagnostics_tracker_confident_wrong_summary_omits_rate_without_samples() -> (
    None
):
    """Score のサンプルが無ければ、件数を 0 で返し、割合のキーを省くことを確かめる。"""
    tracker = TypeDiagnosticsTracker()

    assert tracker.confident_wrong_summary() == {
        "score_confident_wrong": 0,
        "score_samples": 0,
    }


def test_type_diagnostics_tracker_summary_includes_confident_wrong_summary() -> None:
    """`summary` が、`confident_wrong_summary` と同じ値を含むことを確かめる (訓練の指標の形を保つ)。"""
    tracker = TypeDiagnosticsTracker()
    tracker.update_confident_wrong(torch.tensor(1), torch.tensor(5))

    summary = tracker.summary()

    for name, value in tracker.confident_wrong_summary().items():
        assert summary[name] == value, name


def test_type_diagnostics_tracker_collects_grad_norm_records_in_order() -> None:
    """型ごとの勾配ノルムの測定結果が、加えた順に出力されることを確かめる。"""
    tracker = TypeDiagnosticsTracker()
    first: dict[str, Any] = {"step": 100, "choice": 1.5}
    second: dict[str, Any] = {"step": 200, "choice": 2.5}
    tracker.add_grad_norm_record(first)
    tracker.add_grad_norm_record(second)

    assert tracker.summary()["type_grad_norms"] == [first, second]


def test_type_diagnostics_tracker_reports_empty_grad_norms_when_not_measured() -> None:
    """測定が無ければ、勾配ノルムの一覧が空であることを確かめる。"""
    assert TypeDiagnosticsTracker().summary()["type_grad_norms"] == []


def test_type_diagnostics_tracker_reset_clears_everything() -> None:
    """`reset` が、損失、件数、測定結果を全て初期状態に戻すことを確かめる。"""
    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(_type_losses(choice=(1.0, 2)))
    tracker.update_confident_wrong(torch.tensor(1), torch.tensor(2))
    tracker.add_grad_norm_record({"step": 1})

    tracker.reset()
    summary = tracker.summary()

    assert "loss_choice" not in summary
    assert summary["score_confident_wrong"] == 0
    assert summary["score_samples"] == 0
    assert summary["type_grad_norms"] == []


def test_type_diagnostics_tracker_summary_is_json_serializable() -> None:
    """集計結果が、そのまま JSON に書き出せる (Python の組み込み型のみ) ことを確かめる。"""
    import json

    tracker = TypeDiagnosticsTracker()
    tracker.update_losses(_type_losses(choice=(1.0, 2), noul=(0.5, 1)))
    tracker.update_confident_wrong(torch.tensor(1), torch.tensor(2))
    tracker.add_grad_norm_record({"step": 3, "choice": 0.25})

    json.dumps(tracker.summary())
