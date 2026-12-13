"""SFT 学習ループおよびモデル検証・保存モジュール。

Hugging Face Accelerate を用いて、可変長・可変候補数の指示データに対する
教師ありファインチューニングを実行する。
損失は質問の型ごとに使い分ける (既定は Choice が CE、Score が RPS、Noul が BCE)。
バックボーン、埋め込み、ヘッドで学習率を分け、Choice の候補順と型ごとの抽出順をエポックごとに変える。
勾配クリッピング、検証指標による最良チェックポイントの選択、再現性メタデータの記録も行う。
"""

import json
import logging
import os
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# マルチワーカー実行時の Hugging Face Tokenizers デッドロックを防止
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from accelerate import Accelerator
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    PreTrainedTokenizerFast,
    get_cosine_schedule_with_warmup,
)

from common.device import describe_device
from common.git_state import read_git_commit, read_git_dirty
from common.seed import set_seed
from data.length_grouping import (
    LengthGroupedBatchSampler,
    compute_padding_ratio,
    compute_token_lengths,
    validate_length_grouping_settings,
)
from data.schema import UnifiedSample
from data.type_sampler import TypeTemperatureSampler, validate_type_sampling_alpha
from models.backbone import prepare_backbone_and_tokenizer, save_tokenizer_for_runtime
from models.decision_head import JevDecisionModel
from models.long_context import apply_yarn_to_modernbert
from training import position_bias
from training.config import SFTConfig
from training.diagnostics import (
    TypeDiagnosticsTracker,
    build_score_row_mask,
    collect_shared_parameters,
    compute_type_grad_norms,
    count_confident_wrong_scores,
    validate_type_diagnostics_settings,
)
from training.loss import JevMultiTaskLoss
from training.metric_selection import (
    initial_best_value,
    is_improvement,
    read_eval_metric,
    resolve_metric_direction,
)
from training.metrics import MetricsTracker
from training.optim import get_optimizer_grouped_parameters
from training.position_bias import measure_position_bias
from training.sft_data import (
    SFTDataset,
    build_train_val_samples,
    create_sft_dataset,
    sft_collate_fn,
)
from training.summary import render_sft_summary
from training.validation_metrics import ValidationSampleCollector

logger = logging.getLogger(__name__)


def collect_run_metadata(config: SFTConfig) -> dict[str, Any]:
    """実行環境の情報(Git コミット、ライブラリバージョン、ハードウェア情報)を収集する。

    Args:
        config (SFTConfig): SFT 設定オブジェクト。

    Returns:
        dict[str, Any]: 環境メタデータ辞書。
    """
    git_commit = read_git_commit() or "unknown"
    git_dirty = bool(read_git_dirty())

    import accelerate
    import transformers

    device_name = describe_device()

    return {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": device_name,
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
        },
        "config": config.to_dict(),
    }


class SFTTrainer:
    """Jev モデルの SFT (教師あり指示学習) を統括する Trainer クラス。

    Attributes:
        config (SFTConfig): SFT 設定。
        accelerator (Accelerator): Hugging Face Accelerate インスタンス。
        model (JevDecisionModel): Jev 決定モデル。
        tokenizer (PreTrainedTokenizerFast): トークナイザー。
        op_token_id (int): [OP] トークン ID。
        run_dir (Path): 今回の実行成果物の保存先ディレクトリ。
    """

    def __init__(
        self,
        config: SFTConfig,
        model: JevDecisionModel | None = None,
        tokenizer: PreTrainedTokenizerFast | None = None,
        op_token_id: int | None = None,
        accelerator: Accelerator | None = None,
    ) -> None:
        """Trainer を初期化する。

        Args:
            config (SFTConfig): 学習ハイパーパラメータ設定。
            model (JevDecisionModel | None): 学習対象モデル。未指定時はバックボーンから自動生成。
            tokenizer (PreTrainedTokenizerFast | None): トークナイザー。
            op_token_id (int | None): [OP] トークン ID。
            accelerator (Accelerator | None): Accelerate インスタンス。
        """
        validate_type_sampling_alpha(config.type_sampling_alpha)
        if config.length_grouping:
            validate_length_grouping_settings(
                config.batch_size, config.length_group_chunk_multiplier
            )
        validate_type_diagnostics_settings(
            config.type_grad_norm_interval, config.confident_wrong_threshold
        )
        resolve_metric_direction(config.eval_metric)
        self.config = config
        self.accelerator = accelerator or Accelerator(
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
        )

        set_seed(config.seed)

        # 実行成果物ディレクトリの作成 (タイムスタンプ付き)
        timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
        model_tag = Path(config.model_name_or_path).name.replace("/", "_")
        self.run_dir = (
            Path(config.output_dir) / f"sft_{timestamp}_{model_tag}"
        ).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)

        if model is None or tokenizer is None or op_token_id is None:
            backbone, tok, op_id = prepare_backbone_and_tokenizer(
                model_name_or_path=config.model_name_or_path
            )
            self.tokenizer = tok
            self.op_token_id = op_id
            self.model = JevDecisionModel(
                backbone=backbone,
                mlp_hidden_size=config.mlp_hidden_size,
            )
        else:
            self.model = model
            self.tokenizer = tokenizer
            self.op_token_id = op_token_id

        # 長系列 YaRN RoPE スケーリングの適用 (局所窓層を保護し大域層のみ拡張)
        if getattr(config, "use_yarn", False) and hasattr(self.model, "backbone"):
            apply_yarn_to_modernbert(
                self.model.backbone,
                target_max_position=getattr(config, "target_max_position", 16384),
                alpha=getattr(config, "yarn_alpha", 1.0),
                beta=getattr(config, "yarn_beta", 32.0),
            )

        # 勾配チェックポインティングの適用 (長系列時の VRAM 節約)
        if (
            getattr(config, "gradient_checkpointing", False)
            and hasattr(self.model, "backbone")
            and hasattr(self.model.backbone, "gradient_checkpointing_enable")
        ):
            self.model.backbone.gradient_checkpointing_enable()
            logger.info("バックボーンの勾配チェックポインティングを有効化しました。")

        self.loss_fn: nn.Module = JevMultiTaskLoss(
            label_smoothing=config.label_smoothing,
            focal_gamma=config.focal_gamma,
            score_loss_type=config.score_loss_type,
            score_loss_power=config.score_loss_power,
            noul_loss_type=config.noul_loss_type,
            noul_pos_weight=config.noul_pos_weight,
            noul_label_smoothing=config.noul_label_smoothing,
            contrastive_weight=config.contrastive_weight,
            contrastive_temperature=config.contrastive_temperature,
            choice_weight=config.choice_weight,
            score_weight=config.score_weight,
            noul_weight=config.noul_weight,
            description_bias_weight=config.description_bias_weight,
            insent_weight=getattr(config, "insent_weight", 0.0),
            insent_temperature=getattr(config, "insent_temperature", 0.05),
            insent_lambda_seq=getattr(config, "insent_lambda_seq", 0.2),
        )
        self.metrics_tracker = MetricsTracker()
        # 訓練エポックの、型ごとの損失、勾配ノルム、Score の確信を持った誤りの集計。
        self.type_diagnostics = TypeDiagnosticsTracker()

        # `prepare_data` が訓練 DataLoader 用に作る。差し替えたデータでは None のままである。
        self.train_sampler: TypeTemperatureSampler | None = None
        # 長さ順のバッチ化が有効な場合に、`prepare_data` が作る。`train_sampler` を包む。
        self.train_batch_sampler: LengthGroupedBatchSampler | None = None
        # 長さ順のバッチ化の、最初のエポックの計画。まとめる前 (`before`) とまとめた後 (`after`) の
        # パディングの割合を持つ。無効な場合と、差し替えたデータでは None のままである。
        self.padding_plan: dict[str, float] | None = None

        self.metrics_history: list[dict[str, Any]] = []
        self.val_samples: list[UnifiedSample] = []

    def prepare_data(
        self,
    ) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
        """指示データセットを構築し、DataLoader を生成する。

        Returns:
            tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], SFTDataset]:
                - 訓練用 DataLoader。
                - 検証用 DataLoader。
                - 訓練用 SFTDataset (エポック連動シャッフル呼び出し用)。
        """
        train_samples, val_samples = build_train_val_samples(self.config)
        self.val_samples = val_samples

        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        train_dataset = create_sft_dataset(
            train_samples, self.tokenizer, self.op_token_id, self.config, is_train=True
        )
        val_dataset = create_sft_dataset(
            val_samples, self.tokenizer, self.op_token_id, self.config, is_train=False
        )

        # 型の抽出確率を件数の α 乗に比例させる。合成負例は Choice の件数に入る。
        self.train_sampler = TypeTemperatureSampler(
            [sample.question_type.value for sample in train_samples],
            alpha=self.config.type_sampling_alpha,
            seed=self.config.seed,
        )
        self.train_batch_sampler = None
        self.padding_plan = None
        train_loader: DataLoader[dict[str, Any]]
        if self.config.length_grouping:
            # 型の抽出確率を保ったまま、長さの近いサンプルを同じバッチへまとめる。
            # トークン長は、学習の前に 1 回だけ求める。
            token_lengths = compute_token_lengths(
                train_samples,
                self.tokenizer,
                self.op_token_id,
                self.config.max_sequence_length,
            )
            self.train_batch_sampler = LengthGroupedBatchSampler(
                self.train_sampler,
                token_lengths,
                batch_size=self.config.batch_size,
                chunk_multiplier=self.config.length_group_chunk_multiplier,
                seed=self.config.seed,
            )
            plain_batches, grouped_batches = self.train_batch_sampler.plan_epoch()
            self.padding_plan = {
                "before": compute_padding_ratio(token_lengths, plain_batches),
                "after": compute_padding_ratio(token_lengths, grouped_batches),
            }
            logger.info(
                "長さ順のバッチ化: パディングの割合 %.1f%% -> %.1f%% (最初のエポックの計画)。",
                self.padding_plan["before"] * 100.0,
                self.padding_plan["after"] * 100.0,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_sampler=self.train_batch_sampler,
                collate_fn=lambda b: sft_collate_fn(b, pad_token_id=pad_id),
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config.batch_size,
                sampler=self.train_sampler,
                collate_fn=lambda b: sft_collate_fn(b, pad_token_id=pad_id),
            )

        val_loader: DataLoader[dict[str, Any]] = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=lambda b: sft_collate_fn(b, pad_token_id=pad_id),
        )

        logger.info(
            "データセット準備完了: 訓練サンプル=%d, 検証サンプル=%d。",
            len(train_samples),
            len(val_samples),
        )
        return train_loader, val_loader, train_dataset

    def train_epoch(
        self,
        epoch: int,
        model: nn.Module,
        train_loader: DataLoader[dict[str, Any]],
        train_dataset: SFTDataset,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Any,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """単一エポックの訓練を実行する。

        処理の内容は次のとおりである。
        1. train_dataset.set_epoch(epoch) を呼び出し、候補シャッフルシードを更新する。
           型のサンプラーと、長さ順のバッチサンプラーがあれば、抽出順とバッチの順も更新する。
        2. 各バッチでフォワード計算、op_mask によるマスク付き損失計算を実施する。
        3. 勾配蓄積と clip_grad_norm_ を経てオプティマイザを更新する。
        4. 型ごとの損失と、Score で確信を持って誤ったサンプルの件数を、毎バッチ集計する。
           `type_grad_norm_interval` のバッチごとに、逆伝播の前に型ごとの勾配ノルムを測る。
           勾配ノルムは、決定ヘッドとバックボーン最終層のパラメータについて、
           型ごとの平均損失 (型の重みを掛ける前) を微分して求める。

        Args:
            epoch (int): 現在のエポック番号。
            model (nn.Module): 学習モデル。
            train_loader (DataLoader[dict[str, Any]]): 訓練 DataLoader。
            train_dataset (SFTDataset): 訓練データセット。
            optimizer (torch.optim.Optimizer): オプティマイザ。
            lr_scheduler (Any): 学習率スケジューラ。
            progress_callback (Callable[[dict[str, Any]], None] | None): 進捗通知コールバック。

        Returns:
            dict[str, Any]: 訓練エポックのメトリクス集計結果。`MetricsTracker` の指標に加えて、
                `loss_<型>` (型ごとの損失の、サンプル数で重みを付けた平均。エポックに現れた型のみ)、
                `score_confident_wrong`、`score_samples`、`score_confident_wrong_rate`、
                `type_grad_norms` (測定ごとの記録の一覧。各記録は、エポック番号 `epoch`、
                エポック内のバッチ番号 `step` (1 始まり)、型ごとの勾配ノルム、
                そのバッチの `score_confident_wrong` と `score_samples` を持つ)、
                `padding_ratio` (attention mask が 0 のトークンの割合。バッチが 0 件なら省く) を含む。
        """
        # エポック連動動的シャッフルを更新 (位置バイアス排除)
        train_dataset.set_epoch(epoch)
        # Accelerate の prepare 後の DataLoader は、反復の開始時に、自身の反復回数 (0 始まり) で、
        # サンプラーのエポックを上書きする。どの経路でも同じ順序になるよう、1 を引いて渡す。
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch - 1)
        # バッチサンプラーは、元のサンプラーにもエポックを伝える。
        if self.train_batch_sampler is not None:
            self.train_batch_sampler.set_epoch(epoch - 1)

        model.train()
        self.metrics_tracker.reset()
        self.type_diagnostics.reset()
        grad_norm_interval = self.config.type_grad_norm_interval

        total_batches = len(train_loader)
        device = next(model.parameters()).device
        # パディングの割合の集計。有効なトークン数は、同期を避けるためエポックの終わりまでデバイスに置く。
        padded_tokens = 0
        real_tokens = torch.zeros((), dtype=torch.long, device=device)
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            padded_tokens += attention_mask.numel()
            real_tokens += attention_mask.sum()
            op_indices = batch["op_indices"].to(device)
            op_mask = batch["op_mask"].to(device)
            labels = batch["labels"].to(device)

            with self.accelerator.accumulate(model):
                q_types = batch.get("question_types")
                if self.config.contrastive_weight > 0.0:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        op_indices=op_indices,
                        op_mask=op_mask,
                        question_type=q_types,
                        return_features=True,
                    )
                    logits, state_repr, option_vectors = outputs  # type: ignore[misc]
                else:
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        op_indices=op_indices,
                        op_mask=op_mask,
                        question_type=q_types,
                    )
                    state_repr = None
                    option_vectors = None

                if isinstance(self.loss_fn, JevMultiTaskLoss):
                    has_description = batch.get("has_description")
                    loss, type_losses = self.loss_fn(
                        logits=logits,
                        labels=labels,
                        op_mask=op_mask,
                        question_types=batch.get("question_types"),
                        state_repr=state_repr,
                        option_repr=option_vectors,
                        has_description=(
                            has_description.to(device)
                            if has_description is not None
                            else None
                        ),
                        return_type_losses=True,
                    )  # type: ignore[misc]
                    self.type_diagnostics.update_losses(type_losses)
                    confident_wrong, score_samples = count_confident_wrong_scores(
                        logits=logits,
                        labels=labels,
                        op_mask=op_mask,
                        is_score=build_score_row_mask(q_types, logits.size(0), device),
                        threshold=self.config.confident_wrong_threshold,
                    )
                    self.type_diagnostics.update_confident_wrong(
                        confident_wrong, score_samples
                    )
                    # 型ごとの勾配は、グラフが解放される前 (逆伝播の前) に測る。
                    if grad_norm_interval > 0 and (step + 1) % grad_norm_interval == 0:
                        grad_norms = compute_type_grad_norms(
                            type_losses.means,
                            collect_shared_parameters(
                                self.accelerator.unwrap_model(model)
                            ),
                        )
                        record: dict[str, Any] = {
                            "epoch": epoch,
                            "step": step + 1,
                            **grad_norms,
                            "score_confident_wrong": int(confident_wrong.item()),
                            "score_samples": int(score_samples.item()),
                        }
                        self.type_diagnostics.add_grad_norm_record(record)
                        logger.info(
                            "型ごとの勾配ノルム (エポック %d, バッチ %d): %s。",
                            epoch,
                            step + 1,
                            record,
                        )
                else:
                    loss = self.loss_fn(
                        logits=logits,
                        labels=labels,
                        op_mask=op_mask,
                    )

                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        model.parameters(), max_norm=self.config.max_grad_norm
                    )

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            loss_val = float(loss.item())
            self.metrics_tracker.update(
                loss=loss_val,
                logits=logits.detach(),
                labels=labels.detach(),
                op_mask=op_mask.detach(),
                question_types=batch["question_types"],
                is_negatives=batch["is_negatives"],
            )

            # MPS アロケータのキャッシュ累積によるメモリ枯渇を防止
            if step % 20 == 0 and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            if progress_callback is not None and (
                step % 10 == 0 or step == total_batches - 1
            ):
                current_metrics = self.metrics_tracker.compute()
                progress_callback(
                    {
                        "stage": "train",
                        "epoch": epoch,
                        "step": step,
                        "total_steps": total_batches,
                        "loss": current_metrics["loss"],
                        "accuracy": current_metrics["accuracy"],
                    }
                )

        epoch_metrics = {
            **self.metrics_tracker.compute(),
            **self.type_diagnostics.summary(),
        }
        # バッチが 0 件のエポックは、割合を 0 と偽らず省く。
        if padded_tokens > 0:
            epoch_metrics["padding_ratio"] = (
                padded_tokens - int(real_tokens.item())
            ) / padded_tokens
        return epoch_metrics

    def evaluate(
        self,
        model: nn.Module,
        val_loader: DataLoader[dict[str, Any]],
    ) -> dict[str, Any]:
        """検証データセットに対する評価を実行し、多面的メトリクスを算出する。

        Args:
            model (nn.Module): 評価対象モデル。
            val_loader (DataLoader[dict[str, Any]]): 検証 DataLoader。

        Returns:
            dict[str, Any]: 検証メトリクス集計結果。
        """
        model.eval()
        self.metrics_tracker.reset()
        eval_type_diagnostics = TypeDiagnosticsTracker()
        # 較正と順序の指標は、サンプルごとの確率を集め、検証の終わりに一度に計算する。
        distribution_collector = ValidationSampleCollector()

        device = next(model.parameters()).device
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                op_indices = batch["op_indices"].to(device)
                op_mask = batch["op_mask"].to(device)
                labels = batch["labels"].to(device)

                q_types = batch.get("question_types")
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    op_indices=op_indices,
                    op_mask=op_mask,
                    question_type=q_types,
                )
                if isinstance(self.loss_fn, JevMultiTaskLoss):
                    has_description = batch.get("has_description")
                    loss, type_losses = self.loss_fn(
                        logits=logits,
                        labels=labels,
                        op_mask=op_mask,
                        question_types=batch.get("question_types"),
                        has_description=(
                            has_description.to(device)
                            if has_description is not None
                            else None
                        ),
                        return_type_losses=True,
                    )  # type: ignore[misc]
                    eval_type_diagnostics.update_losses(type_losses)
                else:
                    loss = self.loss_fn(
                        logits=logits,
                        labels=labels,
                        op_mask=op_mask,
                    )

                loss_val = float(loss.item())
                self.metrics_tracker.update(
                    loss=loss_val,
                    logits=logits,
                    labels=labels,
                    op_mask=op_mask,
                    question_types=batch["question_types"],
                    is_negatives=batch["is_negatives"],
                )
                distribution_collector.add(
                    logits=logits,
                    labels=labels,
                    op_mask=op_mask,
                    question_types=batch["question_types"],
                )
                # 確信を持って誤った Score の件数は、損失の種類によらず、ロジットから数える。
                confident_wrong, score_samples = count_confident_wrong_scores(
                    logits=logits,
                    labels=labels,
                    op_mask=op_mask,
                    is_score=build_score_row_mask(
                        batch["question_types"], logits.size(0), device
                    ),
                    threshold=self.config.confident_wrong_threshold,
                )
                eval_type_diagnostics.update_confident_wrong(
                    confident_wrong, score_samples
                )

        metrics = self.metrics_tracker.compute()
        metrics.update(eval_type_diagnostics.type_loss_summary())
        metrics.update(eval_type_diagnostics.confident_wrong_summary())
        metrics.update(distribution_collector.compute())

        # 位置バイアス検証の実行 (Choice 型の順序不変性評価)
        if self.config.evaluate_position_bias and self.val_samples:
            bias_metrics = self.evaluate_position_bias(model=model)
            metrics.update(bias_metrics)

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return metrics

    def evaluate_position_bias(
        self,
        model: nn.Module,
        val_samples: list[UnifiedSample] | None = None,
        max_samples: int = position_bias.DEFAULT_MAX_SAMPLES,
        threshold: float = position_bias.DEFAULT_THRESHOLD,
    ) -> dict[str, Any]:
        """Choice の候補の並べ替えに対する、予測確率の変化 (位置バイアス) を測る。

        測り方は `measure_position_bias` を参照する。並べ替えのシードは `config.seed` から決める。

        Args:
            model (nn.Module): 評価するモデル。
            val_samples (list[UnifiedSample] | None): 検証のサンプル。未指定なら `self.val_samples`。
            max_samples (int): 測るサンプル数の上限。先頭から数える。
            threshold (float): 変化の許容幅。

        Returns:
            dict[str, Any]: 位置バイアスの指標。
        """
        return measure_position_bias(
            model=model,
            samples=val_samples if val_samples is not None else self.val_samples,
            tokenizer=self.tokenizer,
            op_token_id=self.op_token_id,
            max_length=self.config.max_sequence_length,
            seed=self.config.seed,
            max_samples=max_samples,
            threshold=threshold,
        )

    def save_checkpoint(
        self,
        model: nn.Module,
        val_metrics: dict[str, Any],
        is_best: bool = False,
    ) -> Path:
        """チェックポイントおよびトークナイザー、実行設定を保存する。

        Args:
            model (nn.Module): 保存対象モデル。
            val_metrics (dict[str, Any]): 検証メトリクス。
            is_best (bool): 最良モデルフラグ。

        Returns:
            Path: 保存先ディレクトリパス。
        """
        checkpoint_dir = self.run_dir / (
            "best_checkpoint" if is_best else "latest_checkpoint"
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(model)
        torch.save(unwrapped.state_dict(), checkpoint_dir / "model.pt")

        # Rust 推論ランタイム用の tokenizer.json 一式を保存
        save_tokenizer_for_runtime(self.tokenizer, checkpoint_dir / "tokenizer")

        # バックボーン設定の保存 (Hugging Face AutoConfig 互換性の担保)
        if (
            hasattr(unwrapped, "backbone")
            and hasattr(unwrapped.backbone, "config")
            and hasattr(unwrapped.backbone.config, "save_pretrained")
        ):
            unwrapped.backbone.config.save_pretrained(checkpoint_dir)

        # 再現性のための設定ファイルもチェックポイント内に同期保存 (完全性保証)
        self.config.save_yaml(checkpoint_dir / "config.yaml")
        self.config.save_json(checkpoint_dir / "config.json")

        metrics_file = checkpoint_dir / "metrics.json"
        metrics_file.write_text(
            json.dumps(val_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(
            "チェックポイントを保存しました (is_best=%s): %s。",
            is_best,
            checkpoint_dir,
        )
        return checkpoint_dir

    def train(
        self,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """SFT 学習ループ全体を実行し、成果物一式を出力する。

        Args:
            progress_callback (Callable[[dict[str, Any]], None] | None): 進捗通知コールバック。

        Returns:
            dict[str, Any]: 最終結果サマリー辞書。長さ順のバッチ化が有効なら、`padding_plan`
                (最初のエポックの、まとめる前後のパディングの割合) を含む。無効なら None。
        """
        logger.info("=== SFT 学習開始 (出力先: %s) ===", self.run_dir)

        # 1. 再現性メタデータおよび設定の保存
        self.config.save_yaml(self.run_dir / "config.yaml")
        self.config.save_json(self.run_dir / "config.json")

        metadata = collect_run_metadata(self.config)
        (self.run_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 2. データ準備
        train_loader, val_loader, train_dataset = self.prepare_data()

        # 3. 最適化オプティマイザ・スケジューラ構築 (3系統 Differential LR)
        optimizer_params = get_optimizer_grouped_parameters(
            model=self.model,
            lr_backbone=self.config.learning_rate_backbone,
            lr_embed=self.config.learning_rate_embed,
            lr_head=self.config.learning_rate_head,
            weight_decay=self.config.weight_decay,
        )
        optimizer = AdamW(optimizer_params)

        num_update_steps_per_epoch = max(
            1, len(train_loader) // self.config.gradient_accumulation_steps
        )
        max_train_steps = self.config.num_epochs * num_update_steps_per_epoch
        num_warmup_steps = int(max_train_steps * self.config.warmup_ratio)

        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=max_train_steps,
        )
        # 勾配チェックポインティングの適用 (VRAM/メモリ削減)
        if getattr(self.config, "gradient_checkpointing", False):
            raw_backbone = getattr(self.model, "backbone", None)
            if raw_backbone is not None and hasattr(
                raw_backbone, "gradient_checkpointing_enable"
            ):
                raw_backbone.gradient_checkpointing_enable()
                logger.info(
                    "勾配チェックポインティング (Gradient Checkpointing) を有効化しました。"
                )

        # 4. Accelerate によるラップ
        (
            prepared_model,
            prepared_optimizer,
            prepared_train_loader,
            prepared_val_loader,
            prepared_scheduler,
        ) = self.accelerator.prepare(
            self.model, optimizer, train_loader, val_loader, lr_scheduler
        )

        # 5. 初期ゼロショット検証 (ランダム水準の記録)
        initial_val_metrics = self.evaluate(prepared_model, prepared_val_loader)
        eval_key = self.config.eval_metric
        eval_direction = resolve_metric_direction(eval_key)
        initial_eval_metric = read_eval_metric(initial_val_metrics, eval_key)
        logger.info(
            "初期ゼロショット検証: Loss=%.4f, Acc=%.4f (%s=%.4f)。",
            initial_val_metrics["loss"],
            initial_val_metrics["accuracy"],
            eval_key,
            initial_eval_metric,
        )
        self.metrics_history.append(
            {"epoch": 0, "stage": "zero_shot", "metrics": initial_val_metrics}
        )

        # 6. 学習ループ
        best_metric_val = initial_best_value(eval_direction)
        best_epoch = 0
        patience_counter = 0

        for epoch in range(1, self.config.num_epochs + 1):
            logger.info("--- エポック %d/%d 開始 ---", epoch, self.config.num_epochs)

            train_metrics = self.train_epoch(
                epoch=epoch,
                model=prepared_model,
                train_loader=prepared_train_loader,
                train_dataset=train_dataset,
                optimizer=prepared_optimizer,
                lr_scheduler=prepared_scheduler,
                progress_callback=progress_callback,
            )

            val_metrics = self.evaluate(prepared_model, prepared_val_loader)
            if eval_key in val_metrics:
                current_metric = read_eval_metric(val_metrics, eval_key)
            else:
                # ゼロショットの検証には出ていた指標が、エポックの検証で定義できなかった場合
                # (正解と予測が単一の段階に揃った Score の QWK など)。学習は止めず、改善とみなさない。
                current_metric = float("nan")
                logger.warning(
                    "エポック %d の検証の結果に指標 %s が無いため、改善とみなしません。",
                    epoch,
                    eval_key,
                )
            logger.info(
                "エポック %d 完了: Train Loss=%.4f, Val Loss=%.4f, Val Acc=%.4f (%s=%.4f)。",
                epoch,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                eval_key,
                current_metric,
            )

            self.metrics_history.append(
                {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                }
            )

            is_best = is_improvement(current_metric, best_metric_val, eval_direction)
            if is_best:
                best_metric_val = current_metric
                best_epoch = epoch
                patience_counter = 0
                self.save_checkpoint(prepared_model, val_metrics, is_best=True)
            else:
                patience_counter += 1

            self.save_checkpoint(prepared_model, val_metrics, is_best=False)

            # メトリクス履歴の順次更新
            (self.run_dir / "metrics_history.json").write_text(
                json.dumps(self.metrics_history, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": "epoch_end",
                        "epoch": epoch,
                        "train_metrics": train_metrics,
                        "val_metrics": val_metrics,
                        "is_best": is_best,
                    }
                )

            # 早期終了判定
            if (
                self.config.early_stopping_patience is not None
                and patience_counter >= self.config.early_stopping_patience
            ):
                logger.info(
                    "早期終了 (Early Stopping): %d エポック連続で %s の改善が見られなかったため学習を打ち切ります。",
                    patience_counter,
                    eval_key,
                )
                break

        # 7. 最終サマリーの書き出し
        best_val_data = (
            self.metrics_history[best_epoch].get("val", {})
            if best_epoch < len(self.metrics_history)
            else {}
        )
        summary_text = render_sft_summary(
            run_dir=self.run_dir,
            model_name_or_path=self.config.model_name_or_path,
            epochs_trained=min(epoch, self.config.num_epochs),
            best_epoch=best_epoch,
            eval_metric=eval_key,
            best_metric=best_metric_val,
            initial_accuracy=initial_val_metrics["accuracy"],
            padding_plan=self.padding_plan,
            best_val_metrics=best_val_data,
        )
        (self.run_dir / "final_summary.md").write_text(summary_text, encoding="utf-8")
        logger.info(
            "SFT 学習完了。最良 %s: %.4f (Epoch %d)。",
            eval_key,
            best_metric_val,
            best_epoch,
        )

        best_accuracy = float(best_val_data.get("accuracy", best_metric_val))
        return {
            "run_dir": str(self.run_dir),
            "best_epoch": best_epoch,
            "best_accuracy": best_accuracy,
            "best_metric": best_metric_val,
            "eval_metric": eval_key,
            "initial_accuracy": initial_val_metrics["accuracy"],
            "padding_plan": self.padding_plan,
            "metrics_history": self.metrics_history,
        }
