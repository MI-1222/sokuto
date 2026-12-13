"""数理的複合損失エンジンモジュール。

可変候補数に対応するバッチにおいて、Choice (Label Smoothing + Focal),
Score (正規化 RPS、または EMD / Wasserstein 順序尺度損失),
Noul (2 候補の softmax の CE、または ASL),
および補助対照損失 (InfoNCE) を統合し、幾何構造に合致した動的損失計算と
パディング領域への確率漏洩の完全遮断を実現する。

型ごとの損失は `choice_losses`、`score_losses`、`noul_losses`、補助の損失は `auxiliary_losses` にある。
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from data.schema import QuestionType
from training.auxiliary_losses import (
    InfoNCEContrastiveLoss,
    description_bias_penalty,
)
from training.choice_losses import LabelSmoothedFocalLoss
from training.insent_loss import InSeNTLoss
from training.noul_losses import AsymmetricBCELoss, AsymmetricLoss
from training.score_losses import EarthMoverDistanceLoss, RankedProbabilityScoreLoss
from training.type_keys import (
    CHOICE_TYPE_KEY,
    NOUL_TYPE_KEY,
    SCORE_TYPE_KEY,
    resolve_question_type_key,
)

_CHOICE_TYPE_ID = 0
_SCORE_TYPE_ID = 1
_NOUL_TYPE_ID = 2
_TYPE_IDS = {
    CHOICE_TYPE_KEY: _CHOICE_TYPE_ID,
    SCORE_TYPE_KEY: _SCORE_TYPE_ID,
    NOUL_TYPE_KEY: _NOUL_TYPE_ID,
}
"""型名から、損失の計算で行を分類する番号への対応。"""


@dataclass(frozen=True)
class TypeLosses:
    """`JevMultiTaskLoss` の損失の型別の内訳。

    Attributes:
        means (dict[str, Tensor]): 型名から、その型のサンプルの平均損失 (型の重みを掛ける前、
            計算グラフ付きのスカラー) への対応。バッチにその型のサンプルが無ければ含まれない。
        counts (dict[str, int]): 型名から、平均に使ったサンプル数への対応。`means` と同じ型だけを持つ。
            有効候補が 0 のサンプルは損失から除かれるため、数えない。
    """

    means: dict[str, Tensor]
    counts: dict[str, int]


class JevMultiTaskLoss(nn.Module):
    """Jev アーキテクチャ用 数理的複合損失エンジン。

    Choice (動的平滑化 + Focal), Score (RPS / EMD), Noul (BCE / ASL),
    および補助対照損失 (InfoNCE) を統合し、異種タスク混在バッチに対して
    サンプル単位で幾何損失を動的ディスパッチして集約する。

    Score と Noul も、Choice と同じく `[OP]` ごとのスカラーのロジットから損失を計算する。
    既定の Score は、有効候補のロジットの softmax に K−1 で正規化した RPS をかける。
    既定の Noul は、2 候補の softmax の CE (= σ(z_真 − z_偽) の BCE) であり、
    真の比率をそのまま確率として出す点で最小になる。

    Attributes:
        choice_loss_fn (LabelSmoothedFocalLoss): Choice 用損失層。
        score_loss_fn (RankedProbabilityScoreLoss | EarthMoverDistanceLoss): Score 用損失層 (RPS または EMD)。
        noul_loss_fn (AsymmetricBCELoss | AsymmetricLoss): Noul 用損失層。
        contrastive_loss_fn (InfoNCEContrastiveLoss): 補助対照損失層。
        contrastive_weight (float): 対照損失の結合係数 $\\lambda_c$。
        choice_weight (float): Choice 損失の重み係数。
        score_weight (float): Score 損失の重み係数。
        noul_weight (float): Noul 損失の重み係数。
        description_bias_weight (float): 説明文の有無による偏りの罰則の係数 $\\lambda_d$ (0 で無効)。
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
        score_loss_type: str = "rps",
        score_loss_power: int = 2,
        noul_loss_type: str = "bce",
        noul_pos_weight: float = 1.0,
        noul_label_smoothing: float = 0.0,
        contrastive_weight: float = 0.0,
        contrastive_temperature: float = 0.07,
        choice_weight: float = 1.0,
        score_weight: float = 1.0,
        noul_weight: float = 1.0,
        insent_weight: float = 0.0,
        insent_temperature: float = 0.05,
        insent_lambda_seq: float = 0.2,
        description_bias_weight: float = 0.0,
    ) -> None:
        """複合損失エンジンを初期化する。

        Args:
            label_smoothing (float): Choice 型のラベル平滑化係数 (0 で平滑化無し)。
            focal_gamma (float): Choice 型の Focal Loss 変調係数。
            score_loss_type (str): Score 型損失種別 ('rps' または 'emd')。大文字小文字は区別しない。
            score_loss_power (int): Score 型 EMD 損失のべき数 (1: Smooth L1, 2: 二乗)。
            noul_loss_type (str): Noul 型損失種別 ('bce' または 'asl')。既定の 'bce' は、
                `noul_pos_weight` が 1.0 なら 2 候補の softmax の CE と一致する。
            noul_pos_weight (float): Noul 型 BCE 適用時の正例重み係数 (1.0 で重み無し)。
            noul_label_smoothing (float): Noul 型 BCE 適用時のラベル平滑化係数 (0 で平滑化無し)。
                'asl' では使われない。
            contrastive_weight (float): 補助対照損失の重み係数 (0.0 で無効化)。
            contrastive_temperature (float): 補助対照損失の温度パラメータ。
            choice_weight (float): Choice 型損失の重み係数。
            score_weight (float): Score 型損失の重み係数。
            noul_weight (float): Noul 型損失の重み係数。
            insent_weight (float): InSeNT 対照損失の重み係数 (0.0 で無効化)。
            insent_temperature (float): InSeNT 対照損失の温度パラメータ。
            insent_lambda_seq (float): InSeNT の In-Sequence 損失比率。
            description_bias_weight (float): 説明文の有無による偏りの罰則
                (`description_bias_penalty`) の係数。0 で無効。

        Raises:
            ValueError: `score_loss_type` が 'rps' でも 'emd' でもない場合、
                `noul_loss_type` が 'bce' でも 'asl' でもない場合、
                'bce' のとき `noul_label_smoothing` が 0 以上 1 未満でない場合、
                または `description_bias_weight` が負の場合。
        """
        super().__init__()
        if description_bias_weight < 0.0:
            raise ValueError(
                "description_bias_weight は 0 以上である必要があります: "
                f"{description_bias_weight!r} が指定されました。"
            )
        self.choice_loss_fn = LabelSmoothedFocalLoss(
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

        normalized_score_loss_type = score_loss_type.lower()
        if normalized_score_loss_type == "emd":
            self.score_loss_fn: EarthMoverDistanceLoss | RankedProbabilityScoreLoss = (
                EarthMoverDistanceLoss(power=score_loss_power)
            )
        elif normalized_score_loss_type == "rps":
            self.score_loss_fn = RankedProbabilityScoreLoss()
        else:
            raise ValueError(
                "score_loss_type は 'rps' または 'emd' である必要があります: "
                f"{score_loss_type!r} が指定されました。"
            )

        normalized_noul_loss_type = noul_loss_type.lower()
        if normalized_noul_loss_type == "bce":
            self.noul_loss_fn: AsymmetricBCELoss | AsymmetricLoss = AsymmetricBCELoss(
                pos_weight=noul_pos_weight,
                label_smoothing=noul_label_smoothing,
            )
        elif normalized_noul_loss_type == "asl":
            self.noul_loss_fn = AsymmetricLoss()
        else:
            raise ValueError(
                "noul_loss_type は 'bce' または 'asl' である必要があります: "
                f"{noul_loss_type!r} が指定されました。"
            )

        self.contrastive_loss_fn = InfoNCEContrastiveLoss(
            temperature=contrastive_temperature
        )
        self.insent_loss_fn = InSeNTLoss(
            temperature=insent_temperature,
            lambda_seq=insent_lambda_seq,
        )

        self.contrastive_weight = contrastive_weight
        self.choice_weight = choice_weight
        self.score_weight = score_weight
        self.noul_weight = noul_weight
        self.insent_weight = insent_weight
        self.description_bias_weight = description_bias_weight

    @staticmethod
    def _resolve_type_ids(
        question_types: list[str | QuestionType] | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        """サンプルごとの質問種別を、型の番号のテンソルに変換する。

        Args:
            question_types (list[str | QuestionType] | None): サンプルごとの質問種別。
                未指定なら全て Choice として扱う。バッチより長い分は無視する。
            batch_size (int): バッチの大きさ。
            device (torch.device): テンソルを置くデバイス。

        Returns:
            Tensor: 型の番号 `[batch_size]` (Choice: 0, Score: 1, Noul: 2)。

        Raises:
            ValueError: `question_types` がバッチの大きさより短い場合。
        """
        if question_types is None:
            return torch.zeros(batch_size, dtype=torch.long, device=device)
        if len(question_types) < batch_size:
            raise ValueError(
                "question_types の長さがバッチの大きさに足りません: "
                f"question_types は {len(question_types)} 件、バッチは {batch_size} 件です。"
            )
        type_ids = [
            _TYPE_IDS[resolve_question_type_key(question_type)]
            for question_type in question_types[:batch_size]
        ]
        return torch.tensor(type_ids, dtype=torch.long, device=device)

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        op_mask: Tensor,
        question_types: list[str | QuestionType] | None = None,
        state_repr: Tensor | None = None,
        option_repr: Tensor | None = None,
        query_embeddings: Tensor | None = None,
        chunk_embeddings: Tensor | None = None,
        target_chunk_indices: Tensor | None = None,
        chunk_mask: Tensor | None = None,
        has_description: Tensor | None = None,
        return_dict: bool = False,
        return_type_losses: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, float]] | tuple[Tensor, TypeLosses]:
        """異種タスク混在バッチに対する複合数理損失を算出する。

        処理の内容は次のとおりである。
        1. 各サンプル $i$ の有効候補数 $K_i$ を `op_mask` から求め、前提 (有効候補が先頭から連続すること、
           Noul の有効候補数が 2 であること、Choice と Score の正解が $[0, K_i)$ に収まること) を検査する。
           検査と型別の件数の取り出しは、ホストへの 1 回の転送で行う。
        2. タスク種別 (`choice`, `score`, `noul`) ごとに、サブ損失をバッチ全体に対するテンソル演算で一度に計算する。
           無効候補はマスクで遮断し、有効候補が 0 のサンプルと、その型でない行は平均から除く。
        3. `contrastive_weight > 0` かつ特徴量が提供されている場合、有効候補マーカーとの InfoNCE 類似度損失を算出する。
        4. タスクごとに平均損失を求め、タスク重みで合算する (ゼロ除算ガード適用)。
        5. `insent_weight > 0` かつチャンク情報が提供されている場合、InSeNT 対照損失を加算する。
        6. `description_bias_weight > 0` の場合、説明文の有無による偏りの罰則
           (`description_bias_penalty`) を係数倍して加算する。型では除外せず、フラグだけで対象を決める。
           Noul の候補は常に説明文ありのため、Noul のサンプルは罰則に寄与しない。
           Score は、空の説明文の候補と空でない候補が混在するサンプルだけが寄与する。
        7. `return_dict=True` の場合はメトリクス内訳辞書を併せて返却する。

        Args:
            logits (Tensor): ロジットテンソル `[batch_size, max_options]`。
            labels (Tensor): 正解インデックス `[batch_size]`。
            op_mask (Tensor): 有効候補マスク `[batch_size, max_options]`。
            question_types (list[str | QuestionType] | None): 各サンプルの質問種別リスト。未指定時は全て Choice として処理。
            state_repr (Tensor | None): 文脈表現ベクトル `[batch_size, hidden_size]`。
            option_repr (Tensor | None): 候補マーカーベクトル `[batch_size, max_options, hidden_size]`。
            query_embeddings (Tensor | None): 質問表現ベクトル `[batch_size, hidden_size]` (InSeNT 用)。
            chunk_embeddings (Tensor | None): 集約チャンク表現 `[batch_size, num_chunks, hidden_size]`。
            target_chunk_indices (Tensor | None): 各サンプルの正解条項インデックス `[batch_size]`。
            chunk_mask (Tensor | None): 有効チャンクマスク `[batch_size, num_chunks]`。
            has_description (Tensor | None): 候補ごとの説明文の有無 `[batch_size, max_options]`
                (有: True)。`description_bias_weight > 0` のときに必須。
            return_dict (bool): メトリクス辞書を同時に返却するかどうか。
                値の取り出しごとにデバイスとの同期が起きる。
            return_type_losses (bool): 型別の平均損失 (計算グラフ付きのテンソル) を同時に返却するかどうか。
                同期は起きない。`return_dict` とは同時に指定できない。

        Returns:
            Tensor | tuple[Tensor, dict[str, float]] | tuple[Tensor, TypeLosses]:
                - 通常時: スカラー総損失テンソル。
                - 辞書返却時: (total_loss, loss_dict) のタプル。
                - 型別損失の返却時: (total_loss, type_losses) のタプル。

        Raises:
            ValueError: 有効候補が各行の先頭から連続していない場合。
                Noul のサンプルの有効候補数が 1 以上で 2 でない場合。
                Noul の損失は先頭 2 候補 (真、偽) の差だけを使うため、ほかの候補数では誤った値になる。
                有効候補が 0 のサンプルは、型によらず損失から除く。
                有効候補が 2 以上の Choice か Score のサンプルで、正解が有効候補の範囲外の場合
                (有効候補が 1 以下なら損失は 0 のため、正解は検査しない)。
                `question_types` がバッチの大きさより短い場合。
                また、`description_bias_weight > 0` なのに `has_description` が無い場合、
                `has_description` の形が `logits` と一致しない場合、
                または `return_dict` と `return_type_losses` を同時に指定した場合。
        """
        if return_dict and return_type_losses:
            raise ValueError(
                "return_dict と return_type_losses は同時に指定できません。"
            )
        if self.description_bias_weight > 0.0 and has_description is None:
            raise ValueError(
                "description_bias_weight が 0 より大きい場合は、"
                "has_description を渡す必要があります。"
            )

        batch_size, num_options = logits.shape
        device = logits.device

        type_ids = self._resolve_type_ids(question_types, batch_size, device)
        valid = op_mask.bool()
        num_valid = valid.sum(dim=1)
        has_options = num_valid > 0
        positions = torch.arange(num_options, device=device).unsqueeze(0)
        is_noul = type_ids == _NOUL_TYPE_ID

        # 前提の検査と、型別の件数、有効候補数の取り出しを、ホストへの 1 回の転送にまとめる。
        is_prefix_row = (positions < num_valid.unsqueeze(1)) == valid
        noul_row_invalid = is_noul & has_options & (num_valid != 2)
        needs_label = ~is_noul & (num_valid > 1)
        label_invalid = needs_label & ((labels < 0) | (labels >= num_valid))
        summary = torch.cat(
            [
                torch.stack(
                    [
                        ~is_prefix_row.all(),
                        noul_row_invalid.any(),
                        label_invalid.any(),
                    ]
                ).long(),
                torch.stack(
                    [
                        ((type_ids == type_id) & has_options).sum()
                        for type_id in (
                            _CHOICE_TYPE_ID,
                            _SCORE_TYPE_ID,
                            _NOUL_TYPE_ID,
                        )
                    ]
                ).long(),
                num_valid.long(),
            ]
        ).tolist()
        prefix_violated, noul_violated, label_violated = (bool(x) for x in summary[:3])
        choice_count, score_count, noul_count = summary[3:6]
        num_valid_list: list[int] = summary[6:]

        if prefix_violated:
            first_row = int((~is_prefix_row.all(dim=1)).nonzero()[0].item())
            raise ValueError(
                "有効候補は各行の先頭から連続して並ぶ必要があります: "
                f"サンプル {first_row} の有効候補が先頭から連続していません。"
            )
        if noul_violated:
            first_row = int(noul_row_invalid.nonzero()[0].item())
            raise ValueError(
                "Noul のサンプルの有効候補数は 2 (真、偽) である必要があります: "
                f"サンプル {first_row} の有効候補数は {num_valid_list[first_row]} です。"
            )
        if label_violated:
            first_row = int(label_invalid.nonzero()[0].item())
            raise ValueError(
                "Choice と Score の正解は、有効候補の範囲 [0, 有効候補数) に収まる必要があります: "
                f"サンプル {first_row} の正解は {int(labels[first_row].item())}、"
                f"有効候補数は {num_valid_list[first_row]} です。"
            )

        def masked_mean(per_sample: Tensor, type_id: int, count: int) -> Tensor:
            """型 `type_id` の有効なサンプルだけで、サンプル別の損失を平均する。"""
            in_type = (type_ids == type_id) & has_options
            return torch.where(
                in_type, per_sample, torch.zeros_like(per_sample)
            ).sum() / float(count)

        zero = torch.tensor(0.0, device=device)
        mean_choice = (
            masked_mean(
                self.choice_loss_fn.forward_per_sample(logits, labels, valid),
                _CHOICE_TYPE_ID,
                choice_count,
            )
            if choice_count > 0
            else zero
        )
        mean_score = (
            masked_mean(
                self.score_loss_fn.forward_per_sample(logits, labels, valid),
                _SCORE_TYPE_ID,
                score_count,
            )
            if score_count > 0
            else zero
        )
        mean_noul = (
            masked_mean(
                self.noul_loss_fn.forward_per_sample(logits, labels, valid),
                _NOUL_TYPE_ID,
                noul_count,
            )
            if noul_count > 0
            else zero
        )

        # 補助対照損失は、既定で無効のため、サンプルごとのループのまま計算する。
        contrast_losses: list[Tensor] = []
        if (
            self.contrastive_weight > 0.0
            and state_repr is not None
            and option_repr is not None
        ):
            for i, num_valid_i in enumerate(num_valid_list):
                if num_valid_i == 0:
                    continue
                contrast_losses.append(
                    self.contrastive_loss_fn(
                        state_repr[i], option_repr[i, :num_valid_i], labels[i]
                    )
                )
        mean_contrast = torch.stack(contrast_losses).mean() if contrast_losses else zero

        # タスク損失の加重合成
        total_task_weight = 0.0
        weighted_task_loss = torch.tensor(0.0, device=device)

        if choice_count > 0:
            weighted_task_loss = weighted_task_loss + self.choice_weight * mean_choice
            total_task_weight += self.choice_weight
        if score_count > 0:
            weighted_task_loss = weighted_task_loss + self.score_weight * mean_score
            total_task_weight += self.score_weight
        if noul_count > 0:
            weighted_task_loss = weighted_task_loss + self.noul_weight * mean_noul
            total_task_weight += self.noul_weight

        if total_task_weight > 0.0:
            task_loss = weighted_task_loss / total_task_weight
        else:
            task_loss = torch.tensor(0.0, device=device)

        # 補助対照損失の加算
        total_loss = task_loss
        if contrast_losses and self.contrastive_weight > 0.0:
            total_loss = total_loss + self.contrastive_weight * mean_contrast

        # 説明文の有無による偏りの罰則の加算
        description_bias: Tensor | None = None
        if self.description_bias_weight > 0.0:
            assert has_description is not None
            description_bias = description_bias_penalty(
                logits, op_mask, has_description
            )
            total_loss = total_loss + self.description_bias_weight * description_bias

        # InSeNT 対照損失の加算 (長系列 & Late Chunking 時)
        insent_loss_val = 0.0
        if (
            self.insent_weight > 0.0
            and chunk_embeddings is not None
            and target_chunk_indices is not None
        ):
            # 質問側表現: query_embeddings または state_repr または option_repr の平均。
            q_emb = (
                query_embeddings
                if query_embeddings is not None
                else (
                    state_repr
                    if state_repr is not None
                    else (option_repr.mean(dim=1) if option_repr is not None else None)
                )
            )
            if q_emb is None:
                raise ValueError(
                    "InSeNT 損失の計算には質問側の表現 (query_embeddings, state_repr, または option_repr) が必須です。"
                    "chunk_embeddings への自己対照フォールバックは数理的に推奨されません。"
                )

            insent_loss = self.insent_loss_fn(
                query_embeddings=q_emb,
                chunk_embeddings=chunk_embeddings,
                target_chunk_indices=target_chunk_indices,
                chunk_mask=chunk_mask,
            )
            total_loss = total_loss + self.insent_weight * insent_loss
            insent_loss_val = float(insent_loss.detach().item())

        if return_type_losses:
            means: dict[str, Tensor] = {}
            counts: dict[str, int] = {}
            for key, count, mean in (
                (CHOICE_TYPE_KEY, choice_count, mean_choice),
                (SCORE_TYPE_KEY, score_count, mean_score),
                (NOUL_TYPE_KEY, noul_count, mean_noul),
            ):
                if count > 0:
                    means[key] = mean
                    counts[key] = count
            return total_loss, TypeLosses(means=means, counts=counts)

        if not return_dict:
            return total_loss

        loss_dict: dict[str, float] = {
            "loss": float(total_loss.detach().item()),
            "loss_choice": float(mean_choice.detach().item())
            if choice_count > 0
            else 0.0,
            "loss_score": float(mean_score.detach().item()) if score_count > 0 else 0.0,
            "loss_noul": float(mean_noul.detach().item()) if noul_count > 0 else 0.0,
            "loss_contrast": float(mean_contrast.detach().item())
            if contrast_losses
            else 0.0,
            "loss_insent": insent_loss_val,
            "loss_description_bias": float(description_bias.detach().item())
            if description_bias is not None
            else 0.0,
        }

        return total_loss, loss_dict
