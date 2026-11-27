"""事後温度最適化 (Temperature Optimizer) モジュール。

ホールドアウト検証データからロジットおよび有効候補マスクをキャッシュし、
質問プリミティブ別・候補数バケット別に 1 変数凸最適化 (Bounded Brent 法) を用いて
負の対数尤度 (NLL) を最小化する最適温度係数 tau* を同定する。
"""

import logging
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch import Tensor, nn
from torch.utils.data import DataLoader

from calibration.config import (
    CHOICE_BUCKETS,
    NOUL_BUCKET,
    SCORE_BUCKETS,
    CalibrationRunConfig,
    matches_bucket_expr,
)
from calibration.diagram import export_all_diagrams
from calibration.evaluator import (
    CalibrationEvaluator,
    compute_accuracy,
    compute_masked_nll,
)
from calibration.reporter import CalibrationReporter
from contract import CalibrationConfig, TemperatureMap
from data.schema import QuestionType
from models.decision_head import EXPORT_GRAPH_QUESTION_TYPE

logger = logging.getLogger(__name__)


@dataclass
class LogitCache:
    """検証データから収集した推論結果のインメモリキャッシュ構造体。

    Attributes:
        logits (Tensor): 未マスクの生ロジットテンソル `[N, max_options]` (CPU)。
        op_mask (Tensor): 有効候補マスクテンソル `[N, max_options]` (CPU)。
        labels (Tensor): 正解インデックス `[N]` (CPU)。
        question_types (list[str]): 各サンプルの質問タイプ文字列。
        candidate_counts (list[int]): 各サンプルの有効候補数。
    """

    logits: Tensor
    op_mask: Tensor
    labels: Tensor
    question_types: list[str]
    candidate_counts: list[int]

    @property
    def total_samples(self) -> int:
        """キャッシュ内の総サンプル数を取得する。"""
        return int(self.logits.size(0))

    def filter_by_bucket(
        self,
        target_type: str | QuestionType,
        bucket_expr: str | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """質問タイプおよび候補数バケットに一致するサンプルをスライス抽出する。

        Args:
            target_type (str | QuestionType): 抽出対象の質問タイプ。
            bucket_expr (str | None): 候補数バケット文字列 (None の場合はバケット条件不問)。

        Returns:
            tuple[Tensor, Tensor, Tensor]: 抽出された (logits, labels, op_mask)。
        """
        type_str = (
            target_type.value
            if isinstance(target_type, QuestionType)
            else str(target_type)
        )

        indices: list[int] = []
        for i in range(self.total_samples):
            if self.question_types[i] != type_str:
                continue

            if bucket_expr is not None and not matches_bucket_expr(
                bucket_expr, self.candidate_counts[i]
            ):
                continue

            indices.append(i)

        if not indices:
            empty_k = self.logits.size(-1) if self.total_samples > 0 else 0
            return (
                torch.empty(0, empty_k, dtype=self.logits.dtype),
                torch.empty(0, dtype=self.labels.dtype),
                torch.empty(0, empty_k, dtype=self.op_mask.dtype),
            )

        idx_tensor = torch.tensor(indices, dtype=torch.long)
        sub_logits = self.logits[idx_tensor]
        sub_labels = self.labels[idx_tensor]
        sub_mask = self.op_mask[idx_tensor]

        # バケット内の最大有効候補数に合わせて末尾のパディング列をトリムする。
        max_active = (
            int(sub_mask.sum(dim=-1).max().item()) if sub_mask.size(0) > 0 else 0
        )
        if 0 < max_active < sub_logits.size(-1):
            sub_logits = sub_logits[:, :max_active]
            sub_mask = sub_mask[:, :max_active]

        return (
            sub_logits,
            sub_labels,
            sub_mask,
        )


def compute_bucket_chance_level(op_mask: Tensor) -> float:
    """バケット内の有効候補マスクから期待偶然確率 (Chance Level) を動的に算出する。

    数理仕様:
    バケット内に候補数 K_i が異なるサンプルが混在する場合でも、
    各サンプルの偶然確率 1 / K_i の算術平均をとることで公平なチャンスレベルを導出する。
    $$\\text{Chance Level} = \\frac{1}{N} \\sum_{i=1}^N \\frac{1}{K_i}$$

    Args:
        op_mask (Tensor): 有効候補マスク `[N, K]`。

    Returns:
        float: 期待偶然確率 (0.0 〜 1.0)。サンプル数が 0 の場合は 0.0。
    """
    if op_mask.size(0) == 0:
        return 0.0
    candidate_counts = op_mask.sum(dim=-1).float()
    valid_mask = candidate_counts > 0
    if not valid_mask.any():
        return 0.0
    sample_chance = 1.0 / candidate_counts[valid_mask]
    return float(sample_chance.mean().item())


def collect_env_metadata(config: CalibrationRunConfig) -> dict[str, Any]:
    """実行環境および Git 追跡情報を収集する。

    Args:
        config (CalibrationRunConfig): 較正設定。

    Returns:
        dict[str, Any]: 環境メタデータ辞書。
    """
    git_commit = "unknown"
    git_dirty = False
    try:
        commit_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if commit_res.returncode == 0:
            git_commit = commit_res.stdout.strip()

        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        if status_res.returncode == 0:
            git_dirty = len(status_res.stdout.strip()) > 0
    except (subprocess.SubprocessError, OSError) as e:
        logger.warning("Git 情報の取得に失敗しました: %s.", e)

    device_name = "cpu"
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_name = "Apple Silicon MPS"

    return {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "device_name": device_name,
        "config": config.to_dict(),
    }


class TemperatureOptimizer:
    """質問タイプ別・バケット別に最適温度係数を探索・適用するオプティマイザ。"""

    def __init__(self, config: CalibrationRunConfig | None = None) -> None:
        """オプティマイザを初期化する。

        Args:
            config (CalibrationRunConfig | None): 較正設定。未指定時はデフォルト設定を利用。
        """
        self.config = config or CalibrationRunConfig()
        self.evaluator = CalibrationEvaluator(num_bins=self.config.num_bins)

    def collect_logits(
        self,
        model: nn.Module,
        dataloader: DataLoader[dict[str, Any]],
        device: torch.device,
        max_samples: int = 0,
    ) -> LogitCache:
        """検証データローダーに対して単一フォワードパス推論を実行し、ロジット群をキャッシュする。

        Args:
            model (nn.Module): 評価対象モデル。
            dataloader (DataLoader[dict[str, Any]]): 検証 DataLoader。
            device (torch.device): 推論実行デバイス。
            max_samples (int): 収集サンプル数の上限 (0 で全件)。

        Returns:
            LogitCache: 収集されたインメモリキャッシュ。
        """
        model.eval()

        logits_list: list[Tensor] = []
        op_mask_list: list[Tensor] = []
        labels_list: list[Tensor] = []
        qtypes_list: list[str] = []
        counts_list: list[int] = []

        collected_count = 0
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                op_indices = batch["op_indices"].to(device)
                op_mask = batch["op_mask"].to(device)
                labels = batch["labels"].to(device)

                batch_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    op_indices=op_indices,
                    # 配布するグラフと同じ経路のロジットで較正する。
                    question_type=EXPORT_GRAPH_QUESTION_TYPE,
                )

                batch_qtypes = batch["question_types"]
                batch_counts = op_mask.sum(dim=-1).cpu().tolist()

                logits_list.append(batch_logits.cpu())
                op_mask_list.append(op_mask.cpu())
                labels_list.append(labels.cpu())

                for q in batch_qtypes:
                    q_str = q.value if isinstance(q, QuestionType) else str(q)
                    qtypes_list.append(q_str)

                counts_list.extend([int(c) for c in batch_counts])

                collected_count += int(input_ids.size(0))
                if max_samples > 0 and collected_count >= max_samples:
                    break

        # バッチ間で選択肢数が異なる場合に備え、最大選択肢数に合わせてパディングして結合する。
        if logits_list:
            max_options = max(t.size(-1) for t in logits_list)
            padded_logits: list[Tensor] = []
            padded_op_mask: list[Tensor] = []
            for logits_tensor, mask_tensor in zip(
                logits_list, op_mask_list, strict=True
            ):
                diff = max_options - logits_tensor.size(-1)
                if diff > 0:
                    logits_tensor = F.pad(logits_tensor, (0, diff), value=0.0)
                    mask_tensor = F.pad(mask_tensor, (0, diff), value=False)
                padded_logits.append(logits_tensor)
                padded_op_mask.append(mask_tensor)

            all_logits = torch.cat(padded_logits, dim=0)
            all_op_mask = torch.cat(padded_op_mask, dim=0)
            all_labels = torch.cat(labels_list, dim=0)
        else:
            all_logits = torch.empty(0, 0)
            all_op_mask = torch.empty(0, 0, dtype=torch.bool)
            all_labels = torch.empty(0, dtype=torch.long)

        if max_samples > 0 and all_logits.size(0) > max_samples:
            all_logits = all_logits[:max_samples]
            all_op_mask = all_op_mask[:max_samples]
            all_labels = all_labels[:max_samples]
            qtypes_list = qtypes_list[:max_samples]
            counts_list = counts_list[:max_samples]

        return LogitCache(
            logits=all_logits,
            op_mask=all_op_mask,
            labels=all_labels,
            question_types=qtypes_list,
            candidate_counts=counts_list,
        )

    def optimize_scalar(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
        tau_min: float | None = None,
        tau_max: float | None = None,
        reg_lambda: float | None = None,
    ) -> float:
        """単一バケットのロジットに対して正則化付き 1 変数凸最適化を行い、最適温度 tau* を算出する。

        目的関数:
        ホールドアウトデータに対する負の対数尤度 (Masked NLL) と
        対数温度事前分布ペナルティ (lambda * (ln tau)^2) の和を最小化する。
        $$\\mathcal{L}_{\\text{obj}}(\\tau) = \\mathcal{L}_{\\text{NLL}}(\\tau) + \\lambda (\\ln \\tau)^2$$
        最適化前後で精度不変性 (Accuracy Invariance) が保たれていることを自動検証する。

        Args:
            logits (Tensor): 未マスクの生ロジットテンソル `[N, K]`。
            labels (Tensor): 正解インデックス `[N]`。
            op_mask (Tensor): 有効候補マスク `[N, K]`。
            tau_min (float | None): 探索下限 (None 時は config 値)。
            tau_max (float | None): 探索上限 (None 時は config 値)。
            reg_lambda (float | None): 正則化ペナルティ係数 lambda (None 時は config 値)。

        Returns:
            float: 最適温度係数 tau*。
        """
        min_tau = tau_min if tau_min is not None else self.config.tau_min
        max_tau = tau_max if tau_max is not None else self.config.tau_max
        lam = reg_lambda if reg_lambda is not None else self.config.reg_lambda

        if logits.size(0) == 0:
            return self.config.default_temperature

        def objective(tau: float) -> float:
            safe_tau = max(tau, 1e-4)
            nll = compute_masked_nll(logits, labels, op_mask, temperature=safe_tau)
            penalty = lam * (np.log(safe_tau) ** 2)
            return nll + penalty

        res = minimize_scalar(
            objective,
            bounds=(min_tau, max_tau),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 100},
        )

        opt_tau = float(res.x)

        # 精度不変性の検証
        acc_before = compute_accuracy(logits, labels, op_mask)
        acc_after = compute_accuracy(logits / opt_tau, labels, op_mask)
        if not np.isclose(acc_before, acc_after, atol=1e-4):
            logger.warning(
                "温度スケーリング後に精度不変性が破られました (前: %.4f, 後: %.4f)。",
                acc_before,
                acc_after,
            )

        return float(np.clip(opt_tau, min_tau, max_tau))

    def _calibrate_single_bucket(
        self,
        b_logits: Tensor,
        b_labels: Tensor,
        b_op_mask: Tensor,
        question_type: str,
        bucket_expr: str,
    ) -> tuple[float, dict[str, Any]]:
        """単一バケットに対してサンプル数判定、精度ゲーティング、および最適化を実行する。

        数理判定仕様:
        1. サンプル数が min_samples_per_bucket 未満の場合は SPARSE_FALLBACK。
        2. 検証正解率が (期待偶然確率 * accuracy_gating_factor) 以下の場合は ACCURACY_GATED。
        3. 上記を満たす場合のみ正則化付き凸最適化を実行し OPTIMIZED。

        Args:
            b_logits (Tensor): ロジットテンソル `[N, K]`。
            b_labels (Tensor): 正解インデックス `[N]`。
            b_op_mask (Tensor): 有効候補マスク `[N, K]`。
            question_type (str): 質問プリミティブ名。
            bucket_expr (str): バケット表現。

        Returns:
            tuple[float, dict[str, Any]]: (導出温度, バケットメトリクス辞書)。
        """
        sample_count = int(b_logits.size(0))
        chance_level = compute_bucket_chance_level(b_op_mask)
        gating_threshold = chance_level * self.config.accuracy_gating_factor
        acc_pre = compute_accuracy(b_logits, b_labels, b_op_mask)

        if sample_count < self.config.min_samples_per_bucket:
            tau = self.config.default_temperature
            is_fallback = True
            status = "SPARSE_FALLBACK"
            reason = "サンプル数不足"
        elif acc_pre <= gating_threshold:
            tau = self.config.default_temperature
            is_fallback = True
            status = "ACCURACY_GATED"
            reason = f"精度ゲーティング作動 (正解率 {acc_pre:.4f} <= 閾値 {gating_threshold:.4f})"
        else:
            tau = self.optimize_scalar(b_logits, b_labels, b_op_mask)
            is_fallback = False
            status = "OPTIMIZED"
            reason = "正則化付き最適化完了"

        tau = round(tau, 4)
        eval_pre = self.evaluator.evaluate(
            b_logits, b_labels, b_op_mask, temperature=1.0
        )
        eval_post = self.evaluator.evaluate(
            b_logits, b_labels, b_op_mask, temperature=tau
        )

        metrics = {
            "question_type": question_type,
            "bucket": bucket_expr,
            "samples": sample_count,
            "is_fallback": is_fallback,
            "status": status,
            "reason": reason,
            "temperature": tau,
            "chance_level": round(chance_level, 4),
            "gating_threshold": round(gating_threshold, 4),
            "accuracy_pre": round(acc_pre, 4),
            "pre_calibration": eval_pre,
            "post_calibration": eval_post,
            "ece_delta": round(eval_post["ece"] - eval_pre["ece"], 4),
            "nll_delta": round(eval_post["nll"] - eval_pre["nll"], 4),
        }
        return tau, metrics

    def calibrate(
        self,
        cache: LogitCache,
    ) -> tuple[CalibrationConfig, dict[str, Any]]:
        """キャッシュされたロジットを用いて全バケットの温度探索を実行する。

        Choice, Score, Noul 各バケットについて独立に最適温度を導出し、
        最適化前後の較正メトリクス (ECE, NLL, Brier, Accuracy) の比較を生成する。

        Args:
            cache (LogitCache): 検証データのロジットキャッシュ。

        Returns:
            tuple[CalibrationConfig, dict[str, Any]]: (Rust 連携用契約設定, 評価レポート辞書)。
        """
        choice_temps: dict[str, float] = {}
        score_temps: dict[str, float] = {}
        bucket_metrics: dict[str, Any] = {}

        # 1. Choice 型のバケット別探索
        for b_expr in CHOICE_BUCKETS:
            b_logits, b_labels, b_op_mask = cache.filter_by_bucket(
                QuestionType.CHOICE, b_expr
            )
            tau, metrics = self._calibrate_single_bucket(
                b_logits, b_labels, b_op_mask, "choice", b_expr
            )
            choice_temps[b_expr] = tau
            bucket_metrics[f"choice_{b_expr}"] = metrics

        # 2. Score 型のバケット別探索
        for b_expr in SCORE_BUCKETS:
            b_logits, b_labels, b_op_mask = cache.filter_by_bucket(
                QuestionType.SCORE, b_expr
            )
            tau, metrics = self._calibrate_single_bucket(
                b_logits, b_labels, b_op_mask, "score", b_expr
            )
            score_temps[b_expr] = tau
            bucket_metrics[f"score_{b_expr}"] = metrics

        # 3. Noul 型の探索
        n_logits, n_labels, n_op_mask = cache.filter_by_bucket(QuestionType.NOUL)
        noul_temp, noul_metrics = self._calibrate_single_bucket(
            n_logits, n_labels, n_op_mask, "noul", NOUL_BUCKET
        )
        bucket_metrics["noul"] = noul_metrics

        # 4. 全体加重集計
        total_pre_ece = 0.0
        total_post_ece = 0.0
        total_pre_nll = 0.0
        total_post_nll = 0.0
        total_pre_brier = 0.0
        total_post_brier = 0.0
        total_pre_acc = 0.0
        total_post_acc = 0.0
        total_eval_samples = 0

        # 全体ダイアグラム用のビン加重集計 (10 ビン)
        num_bins = self.config.num_bins
        overall_pre_bins: list[dict[str, Any]] = [
            {
                "bin_index": i,
                "bin_lower": round(i / num_bins, 3),
                "bin_upper": round((i + 1) / num_bins, 3),
                "count": 0,
                "confidence": round((i + 0.5) / num_bins, 4),
                "accuracy": 0.0,
                "gap": round(abs(0.0 - round((i + 0.5) / num_bins, 4)), 4),
            }
            for i in range(num_bins)
        ]
        overall_post_bins = [dict(b) for b in overall_pre_bins]

        for m in bucket_metrics.values():
            s = m["samples"]
            if s > 0:
                pre_e = m["pre_calibration"]
                post_e = m["post_calibration"]
                total_pre_ece += pre_e.get("ece", 0.0) * s
                total_post_ece += post_e.get("ece", 0.0) * s
                total_pre_nll += pre_e.get("nll", 0.0) * s
                total_post_nll += post_e.get("nll", 0.0) * s
                total_pre_brier += pre_e.get("brier_score", 0.0) * s
                total_post_brier += post_e.get("brier_score", 0.0) * s
                total_pre_acc += pre_e.get("accuracy", 0.0) * s
                total_post_acc += post_e.get("accuracy", 0.0) * s
                total_eval_samples += s

                # 各ビンの統計量を加重合成
                for src_bins, tgt_bins in [
                    (pre_e.get("reliability_diagram", []), overall_pre_bins),
                    (post_e.get("reliability_diagram", []), overall_post_bins),
                ]:
                    for b_src in src_bins:
                        idx = b_src["bin_index"]
                        cnt = b_src["count"]
                        if cnt > 0 and idx < num_bins:
                            prev_cnt = tgt_bins[idx]["count"]
                            new_cnt = prev_cnt + cnt
                            prev_acc = tgt_bins[idx]["accuracy"]
                            prev_conf = tgt_bins[idx]["confidence"]
                            new_acc = (
                                prev_acc * prev_cnt + b_src["accuracy"] * cnt
                            ) / new_cnt
                            new_conf = (
                                prev_conf * prev_cnt + b_src["confidence"] * cnt
                            ) / new_cnt
                            tgt_bins[idx]["count"] = new_cnt
                            tgt_bins[idx]["accuracy"] = round(new_acc, 4)
                            tgt_bins[idx]["confidence"] = round(new_conf, 4)
                            tgt_bins[idx]["gap"] = round(abs(new_acc - new_conf), 4)

        overall_pre_ece = (
            round(total_pre_ece / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_post_ece = (
            round(total_post_ece / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_pre_nll = (
            round(total_pre_nll / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_post_nll = (
            round(total_post_nll / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_pre_brier = (
            round(total_pre_brier / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_post_brier = (
            round(total_post_brier / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_pre_acc = (
            round(total_pre_acc / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )
        overall_post_acc = (
            round(total_post_acc / total_eval_samples, 4)
            if total_eval_samples > 0
            else 0.0
        )

        # 確信度 0.8 ウィンドウ ([0.75, 0.85]) の加重合成
        acc_08_bin = overall_post_bins[int(0.8 * num_bins)] if num_bins > 0 else {}
        cnt_08 = acc_08_bin.get("count", 0)
        acc_08 = acc_08_bin.get("accuracy", 0.0)
        overall_acc_08 = {
            "target_conf": 0.8,
            "window": 0.05,
            "count": cnt_08,
            "accuracy": acc_08,
            "in_target_range": bool(0.78 <= acc_08 <= 0.82),
        }

        overall_summary = {
            "total_samples": total_eval_samples,
            "pre_calibration": {
                "ece": overall_pre_ece,
                "nll": overall_pre_nll,
                "brier_score": overall_pre_brier,
                "accuracy": overall_pre_acc,
                "reliability_diagram": overall_pre_bins,
            },
            "post_calibration": {
                "ece": overall_post_ece,
                "nll": overall_post_nll,
                "brier_score": overall_post_brier,
                "accuracy": overall_post_acc,
                "reliability_diagram": overall_post_bins,
                "accuracy_at_08": overall_acc_08,
            },
            "ece_improvement": round(overall_pre_ece - overall_post_ece, 4),
            "target_ece_met": bool(overall_post_ece < 0.10),
            "buckets": bucket_metrics,
        }

        # 5. CalibrationConfig インスタンス構築
        calib_config = CalibrationConfig(
            version="1.0",
            default_temperature=self.config.default_temperature,
            temperature_map=TemperatureMap(
                choice=choice_temps,
                score=score_temps,
                noul=noul_temp,
            ),
        )

        return calib_config, overall_summary

    def save_run_artifacts(
        self,
        output_dir: Path | str,
        calib_config: CalibrationConfig,
        metrics_summary: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """較正結果の永続化成果物一式を指定ディレクトリへ保存する。

        保存物:
        1. calibration.json (Rust 側契約ファイル)
        2. calibration_run_config.yaml (実行設定)
        3. calibration_metrics.json (最適化前後の性能メトリクス)
        4. run_metadata.json (環境情報・Git 情報)
        5. summary.md (人間向け確認レポート)
        6. plots/ (信頼性ダイアグラム画像 PNG / SVG)
        7. calibration_report.json / calibration_report.md (Phase 4 Exit Criteria 判定レポート)

        Args:
            output_dir (Path | str): 保存先ディレクトリ。
            calib_config (CalibrationConfig): Rust 契約用キャリブレーション設定。
            metrics_summary (dict[str, Any]): 最適化前後の性能比較。
            metadata (dict[str, Any] | None): 実行メタデータ。

        Returns:
            Path: 生成された成果物ディレクトリパス。
        """
        run_path = Path(output_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        plots_dir = run_path / "plots"

        # 1. calibration.json
        calib_config.save(run_path / "calibration.json")

        # 2. calibration_run_config.yaml
        self.config.save(run_path / "calibration_run_config.yaml")

        # 3. calibration_metrics.json
        import json

        (run_path / "calibration_metrics.json").write_text(
            json.dumps(metrics_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 4. run_metadata.json
        run_metadata = metadata or collect_env_metadata(self.config)
        (run_path / "run_metadata.json").write_text(
            json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 5. summary.md
        summary_md = self._generate_summary_markdown(calib_config, metrics_summary)
        (run_path / "summary.md").write_text(summary_md, encoding="utf-8")

        # 6. 信頼性ダイアグラム画像の描画・保存
        try:
            diagram_files = export_all_diagrams(metrics_summary, plots_dir)
        except (RuntimeError, ValueError, OSError, TypeError) as e:
            logger.warning("ダイアグラム描画中に警告が発生しました: %s.", e)
            diagram_files = {}

        # 7. Exit Criteria 判定 & 総合レポート生成
        reporter = CalibrationReporter(run_path)
        reporter.generate_report(metrics_summary, diagram_paths=diagram_files)

        logger.info("キャリブレーション成果物を保存しました: %s.", run_path)
        return run_path

    def _generate_summary_markdown(
        self,
        calib_config: CalibrationConfig,
        metrics_summary: dict[str, Any],
    ) -> str:
        """人手確認用のサマリーレポート Markdown を生成する。

        Args:
            calib_config (CalibrationConfig): 較正設定。
            metrics_summary (dict[str, Any]): メトリクス集計結果。

        Returns:
            str: 整形された Markdown 文字列。
        """
        pre_ece = metrics_summary["pre_calibration"]["ece"]
        post_ece = metrics_summary["post_calibration"]["ece"]
        pre_nll = metrics_summary["pre_calibration"]["nll"]
        post_nll = metrics_summary["post_calibration"]["nll"]
        status = "達成" if metrics_summary["target_ece_met"] else "未達"

        lines = [
            "# 📊 Sokuto: 事後温度較正 (Post-hoc Calibration) サマリーレポート",
            "",
            f"- **実行日時**: {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"- **目標 ECE (< 0.10)**: **{status}** (事後 ECE: `{post_ece:.4f}`, 事前: `{pre_ece:.4f}`)",
            f"- **平均 NLL 改善**: `{pre_nll:.4f}` → `{post_nll:.4f}` (Δ: `{post_nll - pre_nll:+.4f}`)",
            f"- **総検証サンプル数**: {metrics_summary['total_samples']} 件",
            f"- **較正ハイパーパラメータ**: 正則化強度 $\\lambda = {self.config.reg_lambda}$, ゲーティング倍率 = {self.config.accuracy_gating_factor}",
            "",
            "## 1. 導出された最適温度マップ (`calibration.json`)",
            "",
            "```json",
            calib_config.to_json(),
            "```",
            "",
            "## 2. バケット別較正性能の比較",
            "",
            "| 質問タイプ | バケット | サンプル数 | 最適温度 $\\tau^*$ | 事前 ECE | 事後 ECE | 事前精度 | Chance Level | 状態 (判定理由) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]

        for m in metrics_summary["buckets"].values():
            q_type = m["question_type"]
            bucket = m["bucket"]
            samples = m["samples"]
            tau = m["temperature"]
            b_pre_ece = m["pre_calibration"]["ece"]
            b_post_ece = m["post_calibration"]["ece"]
            acc_pre = m.get("accuracy_pre", m["pre_calibration"].get("accuracy", 0.0))
            chance_level = m.get("chance_level", 0.0)
            status_type = m.get(
                "status", "OPTIMIZED" if not m["is_fallback"] else "SPARSE_FALLBACK"
            )
            if status_type == "OPTIMIZED":
                status_label = "✅ 最適化完了"
            elif status_type == "ACCURACY_GATED":
                status_label = f"🛡️ 精度ゲーティング ({m.get('reason', '偶然水準以下')})"
            else:
                status_label = "⚠️ サンプル不足"

            lines.append(
                f"| {q_type} | `{bucket}` | {samples} | **{tau:.4f}** | {b_pre_ece:.4f} | {b_post_ece:.4f} | {acc_pre:.4f} | {chance_level:.4f} | {status_label} |"
            )

        lines.extend(
            [
                "",
                "## 3. Rust ランタイム (`crates/sokuto-core`) への反映方法",
                "",
                "生成された `calibration.json` は、Rust ランタイムの `CalibrationConfig` スキーマと完全互換です。",
                "モデル成果物ディレクトリへ配置して直接利用できます:",
                "```bash",
                "cp calibration.json ../models/calibration.json",
                "```",
            ]
        )

        return "\n".join(lines) + "\n"
