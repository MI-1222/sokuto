"""検証の分布指標 (較正と順序の指標) を、エポックの終わりに一度に計算するモジュール。

検証のバッチごとに、サンプルの確率と正解を型別に集め、`compute` で型ごとの指標にまとめる。
訓練のステップでは使わない。

指標の定義は、評価ハーネス (`eval.harness.metrics`) と同じである。

    - Choice: 最大確率に対する Adaptive ECE (`choice_ece`)。
    - Score: 最大確率の段階の QWK (`score_qwk`)、期待値の絶対誤差を K - 1 で割った平均
      (`score_mae_normalized`)、正規化 RPS (`score_normalized_rps`)、
      段階ごとの二値 Adaptive ECE の平均 (`score_ece`)。
      二峰性の診断値として、予測分布の標準偏差の平均 (`score_predictive_std`) と、
      最大確率の段階と期待値の絶対差の平均 (`score_argmax_expectation_gap`) も出す。
      この 2 つは段階の幅の単位で、小さいほど良いとは限らないため、最良の判定には使わない。
    - Noul: 真である確率の ROC AUC (`noul_auc`) と Adaptive ECE (`noul_ece`)。

確率は、有効候補だけの softmax である。Noul の真は、先頭の候補 (ラベル 0) とする。
Score は段階数 K ごとに値の意味が変わるため、K ごとに計算し、件数で重みを付けて平均する。
K が 1 種類の場合は、評価ハーネスの値と一致する。
ECE の区間の数は、型ごと (Score は K ごと) の件数から `eval.harness.metrics.adaptive_bin_count` で決める。
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from contract import DEFAULT_MASK_VALUE
from eval.harness.metrics import (
    adaptive_bin_count,
    adaptive_ece,
    mean_argmax_expectation_gap,
    mean_predictive_std,
    normalized_rps,
    quadratic_weighted_kappa,
    roc_auc,
)
from training.losses.type_keys import (
    CHOICE_TYPE_KEY,
    NOUL_TYPE_KEY,
    SCORE_TYPE_KEY,
    resolve_question_type_key,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_NOUL_CANDIDATE_COUNT = 2
"""Noul の有効候補数。先頭が真、次が偽である。"""

_TRUE_POSITION = 0
"""Noul で、真を表す候補の位置 (ラベル 0)。"""


@dataclass(frozen=True)
class _Chunk:
    """1 バッチ分の、同じ型の行の確率と正解。

    Attributes:
        probabilities (FloatArray): 有効候補だけの softmax `[rows, num_options]`。無効な位置は 0。
        labels (IntArray): 正解の添字 `[rows]`。
        counts (IntArray): 行ごとの有効候補数 `[rows]`。
    """

    probabilities: FloatArray
    labels: IntArray
    counts: IntArray


def _stack(chunks: list[_Chunk]) -> _Chunk:
    """複数のチャンクを、候補数の最大にそろえて縦に連結する。"""
    width = max(chunk.probabilities.shape[1] for chunk in chunks)
    padded = [
        np.pad(chunk.probabilities, ((0, 0), (0, width - chunk.probabilities.shape[1])))
        for chunk in chunks
    ]
    return _Chunk(
        probabilities=np.concatenate(padded, axis=0),
        labels=np.concatenate([chunk.labels for chunk in chunks]),
        counts=np.concatenate([chunk.counts for chunk in chunks]),
    )


def _weighted_mean(values: list[float], weights: list[int]) -> float:
    """件数で重みを付けた平均を返す。"""
    return float(np.average(values, weights=weights))


class ValidationSampleCollector:
    """検証のバッチから、型別のサンプルの確率と正解を集めて指標を計算する。

    有効候補は、各行の先頭から連続して並ぶ前提である (`JevMultiTaskLoss` と同じ)。
    """

    def __init__(self) -> None:
        """集めたサンプルを空にして初期化する。"""
        self._chunks: dict[str, list[_Chunk]] = {
            CHOICE_TYPE_KEY: [],
            SCORE_TYPE_KEY: [],
            NOUL_TYPE_KEY: [],
        }

    def add(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
        question_types: list[str],
    ) -> None:
        """バッチのサンプルを、型別に集める。

        ロジットは float32 にしてから、有効候補だけで softmax を取る。
        ホストへの転送は、バッチで 1 回である。
        質問種別は `resolve_question_type_key` で正規化し、未指定や未知の値は Choice とする。
        有効候補が 0 の行 (Choice) と、段階数が 1 の行 (Score) は、指標の対象から除く。

        Args:
            logits (Tensor): 候補ロジット `[batch_size, num_options]`。
            labels (Tensor): 正解の添字 `[batch_size]`。Noul は 0 が真、1 が偽。
            op_mask (Tensor): 有効候補マスク `[batch_size, num_options]`。
            question_types (list[str]): サンプルごとの質問種別。バッチ以上の長さが必要。

        Raises:
            ValueError: `question_types` がバッチより短い、対象の行の正解が [0, 有効候補数) の外、
                または Noul の行の有効候補が 2 件でない場合。
        """
        batch_size = logits.size(0)
        if len(question_types) < batch_size:
            raise ValueError(
                "質問種別の数がバッチの大きさより少なくなっています: "
                f"{len(question_types)} 件と {batch_size} 件。"
            )
        type_keys = np.array(
            [resolve_question_type_key(kind) for kind in question_types[:batch_size]]
        )

        mask = op_mask.to(logits.device)
        probabilities = torch.softmax(
            logits.detach().float().masked_fill(~mask, DEFAULT_MASK_VALUE), dim=-1
        )
        probabilities = torch.where(
            mask, probabilities, torch.zeros_like(probabilities)
        )
        counts = mask.sum(dim=-1)
        # 確率、正解、有効候補数を、ホストへの 1 回の転送で取り出す。
        # 添字と件数は float32 で正確に表せる範囲 (2^24 未満) である。
        packed = (
            torch.cat(
                [
                    probabilities,
                    labels.to(logits.device).float().unsqueeze(1),
                    counts.float().unsqueeze(1),
                ],
                dim=1,
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        row_probabilities = packed[:, :-2]
        row_labels = packed[:, -2].astype(np.int64)
        row_counts = packed[:, -1].astype(np.int64)

        for type_key, chunks in self._chunks.items():
            selected = type_keys == type_key
            if type_key == CHOICE_TYPE_KEY:
                selected &= row_counts >= 1
            elif type_key == SCORE_TYPE_KEY:
                selected &= row_counts >= 2
            if not selected.any():
                continue
            chunk = _Chunk(
                probabilities=row_probabilities[selected],
                labels=row_labels[selected],
                counts=row_counts[selected],
            )
            self._validate(type_key, chunk)
            chunks.append(chunk)

    @staticmethod
    def _validate(type_key: str, chunk: _Chunk) -> None:
        """対象の行の、有効候補数と正解の範囲を検査する。"""
        if type_key == NOUL_TYPE_KEY and np.any(chunk.counts != _NOUL_CANDIDATE_COUNT):
            raise ValueError(
                f"Noul の有効候補は {_NOUL_CANDIDATE_COUNT} 件である必要があります: "
                f"{sorted(set(chunk.counts.tolist()))} 件の行があります。"
            )
        bad = (chunk.labels < 0) | (chunk.labels >= chunk.counts)
        if bad.any():
            raise ValueError(
                f"{type_key} の正解が [0, 有効候補数) の範囲外です: "
                f"正解 {chunk.labels[bad].tolist()}、有効候補数 {chunk.counts[bad].tolist()}。"
            )

    def compute(self) -> dict[str, float]:
        """集めたサンプルから、型ごとの分布指標を計算する。

        サンプルが無い型の指標は含めない。
        QWK は、段階数ごとに、正解と予測がすべて同じ 1 つの段階に揃って定義できないグループを、
        平均から除く。どのグループも定義できなければ含めない。
        AUC は、陽性か陰性が 0 件の場合は含めない。

        Returns:
            dict[str, float]: `choice_ece`、`score_qwk`、`score_mae_normalized`、
                `score_normalized_rps`、`score_ece`、`score_predictive_std`、
                `score_argmax_expectation_gap`、`noul_auc`、`noul_ece` のうち計算できたもの。
        """
        metrics: dict[str, float] = {}
        if self._chunks[CHOICE_TYPE_KEY]:
            metrics.update(self._choice_metrics(_stack(self._chunks[CHOICE_TYPE_KEY])))
        if self._chunks[SCORE_TYPE_KEY]:
            metrics.update(self._score_metrics(_stack(self._chunks[SCORE_TYPE_KEY])))
        if self._chunks[NOUL_TYPE_KEY]:
            metrics.update(self._noul_metrics(_stack(self._chunks[NOUL_TYPE_KEY])))
        return metrics

    @staticmethod
    def _choice_metrics(chunk: _Chunk) -> dict[str, float]:
        """Choice の `choice_ece` を計算する。確信度は最大確率、正誤は最大確率の候補で決める。"""
        confidences = chunk.probabilities.max(axis=1)
        correct = chunk.probabilities.argmax(axis=1) == chunk.labels
        num_bins = adaptive_bin_count(correct.size)
        return {"choice_ece": adaptive_ece(confidences, correct, num_bins)}

    @staticmethod
    def _score_metrics(chunk: _Chunk) -> dict[str, float]:
        """Score の指標を、段階数ごとに計算して、件数で重みを付けて平均する。"""
        sizes: list[int] = []
        qwk_sizes: list[int] = []
        qwk_values: list[float] = []
        mae_values: list[float] = []
        rps_values: list[float] = []
        ece_values: list[float] = []
        std_values: list[float] = []
        gap_values: list[float] = []
        for num_stages in np.unique(chunk.counts):
            rows = chunk.counts == num_stages
            probabilities = chunk.probabilities[rows][:, :num_stages]
            labels = chunk.labels[rows]
            count = labels.size
            num_bins = adaptive_bin_count(count)
            stage_indices = np.arange(num_stages, dtype=np.float64)
            expectations = probabilities @ stage_indices

            sizes.append(count)
            mae_values.append(
                float(np.abs(expectations - labels).mean()) / (num_stages - 1)
            )
            rps_values.append(normalized_rps(probabilities, labels))
            std_values.append(mean_predictive_std(probabilities))
            gap_values.append(mean_argmax_expectation_gap(probabilities))
            ece_values.append(
                float(
                    np.mean(
                        [
                            adaptive_ece(
                                probabilities[:, stage], labels == stage, num_bins
                            )
                            for stage in range(num_stages)
                        ]
                    )
                )
            )
            qwk = quadratic_weighted_kappa(
                probabilities.argmax(axis=1).astype(np.int64), labels, int(num_stages)
            )
            if qwk is not None:
                qwk_sizes.append(count)
                qwk_values.append(qwk)

        metrics = {
            "score_mae_normalized": _weighted_mean(mae_values, sizes),
            "score_normalized_rps": _weighted_mean(rps_values, sizes),
            "score_ece": _weighted_mean(ece_values, sizes),
            "score_predictive_std": _weighted_mean(std_values, sizes),
            "score_argmax_expectation_gap": _weighted_mean(gap_values, sizes),
        }
        if qwk_values:
            metrics["score_qwk"] = _weighted_mean(qwk_values, qwk_sizes)
        return metrics

    @staticmethod
    def _noul_metrics(chunk: _Chunk) -> dict[str, float]:
        """Noul の `noul_auc` と `noul_ece` を計算する。真の確率は先頭の候補の確率である。"""
        true_probabilities = chunk.probabilities[:, _TRUE_POSITION]
        is_true = chunk.labels == _TRUE_POSITION
        metrics = {
            "noul_ece": adaptive_ece(
                true_probabilities, is_true, adaptive_bin_count(is_true.size)
            )
        }
        auc = roc_auc(true_probabilities, is_true)
        if auc is not None:
            metrics["noul_auc"] = auc
        return metrics
