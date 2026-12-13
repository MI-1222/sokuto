"""Choice の候補の並べ替えに対する、予測確率の変化 (位置バイアス) の測定。"""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedTokenizerFast

from data.formatter import format_prompt, tokenize_sample
from data.schema import QuestionType, UnifiedSample

DEFAULT_MAX_SAMPLES: int = 200
"""位置バイアスを測るサンプル数の上限の既定値。"""

DEFAULT_THRESHOLD: float = 0.03
"""サンプルごとの確率の変化の最大値を、合格とみなす上限の既定値。"""


@torch.no_grad()
def measure_position_bias(
    model: nn.Module,
    samples: list[UnifiedSample],
    tokenizer: PreTrainedTokenizerFast,
    op_token_id: int,
    max_length: int,
    seed: int,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Choice 型候補の選択肢順序シャッフルに対する予測確率の不変性 (位置バイアス) を評価する。

    処理の内容は次のとおりである。
    1. Choice 型の検証サンプルを抽出する。
    2. 元の選択肢順序でモデルに入力し、各候補の Softmax 確率 p_orig を算出する。
    3. 選択肢を、サンプルごとに決めたシードの乱数で並べ替えた入力を作成し (逆順ではない。
       1 サンプルにつき 1 通りだけ)、Softmax 確率 p_permuted を算出する。
    4. 各選択肢について、元の順序と置換後の順序の間で予測確率の絶対差分 |p_orig[k] - p_permuted[k]| を計測する。
    5. 最大乖離幅 (max_delta)、平均乖離幅 (mean_delta)、および閾値 (デフォルト: 0.03) 以内に収まった割合 (pass_rate) を集計する。

    評価に使うのは、検証サンプルの先頭から数えた `max_samples` 件の Choice (候補が 2 つ以上) であり、
    候補数 K による層別も、ランダムな抽出もしない。
    検証データの並びによっては、特定のデータセットと K に偏る。
    並べ替えは 1 サンプルにつき 1 通りで、可能な順列の一部しか測らない。
    `position_bias_max_delta` は全サンプルの最大値、`position_bias_mean_delta` は全候補の平均である。
    `position_bias_pass_rate` は、サンプルごとの最大乖離幅が閾値以下のサンプルの割合である。

    Args:
        model (nn.Module): 評価対象モデル。
        samples (list[UnifiedSample]): 検証サンプルリスト。
        tokenizer (PreTrainedTokenizerFast): トークナイザ。
        op_token_id (int): `[OP]` のトークン ID。
        max_length (int): トークナイズの最大系列長。
        seed (int): 並べ替えのシードの基準値。サンプルごとに `seed + 位置 + 1000` を使う。
        max_samples (int): 評価に使用する最大サンプル数。先頭から数える。
        threshold (float): 位置バイアス許容変動閾値。

    Returns:
        dict[str, Any]: 位置バイアス評価指標辞書。
    """
    choice_samples = [
        s
        for s in samples
        if s.question_type == QuestionType.CHOICE and len(s.criteria) >= 2
    ][:max_samples]

    if not choice_samples:
        return {
            "position_bias_max_delta": 0.0,
            "position_bias_mean_delta": 0.0,
            "position_bias_pass_rate": 1.0,
            "position_bias_evaluated_samples": 0,
        }

    device = next(model.parameters()).device
    model.eval()

    deltas: list[float] = []
    max_sample_deltas: list[float] = []

    for sample_idx, sample in enumerate(choice_samples):
        num_options = len(sample.criteria)
        # 1. 元の順序で推論する。
        _, orig_keys = format_prompt(sample, shuffle_options=False)
        orig_tokenized = tokenize_sample(
            sample=sample,
            tokenizer=tokenizer,
            op_token_id=op_token_id,
            max_length=max_length,
            shuffle_options=False,
        )
        input_ids_orig = orig_tokenized["input_ids"].unsqueeze(0).to(device)
        attention_mask_orig = orig_tokenized["attention_mask"].unsqueeze(0).to(device)
        op_indices_orig = orig_tokenized["op_indices"].unsqueeze(0).to(device)

        logits_orig = model(
            input_ids_orig,
            attention_mask_orig,
            op_indices_orig,
            QuestionType.CHOICE,
        )
        probs_orig = F.softmax(logits_orig[0, :num_options], dim=-1)

        # 2. 選択肢を並べ替えた順序で推論する。
        perm_seed = seed + sample_idx + 1000
        _, perm_keys = format_prompt(sample, shuffle_options=True, seed=perm_seed)
        perm_tokenized = tokenize_sample(
            sample=sample,
            tokenizer=tokenizer,
            op_token_id=op_token_id,
            max_length=max_length,
            shuffle_options=True,
            seed=perm_seed,
        )
        input_ids_perm = perm_tokenized["input_ids"].unsqueeze(0).to(device)
        attention_mask_perm = perm_tokenized["attention_mask"].unsqueeze(0).to(device)
        op_indices_perm = perm_tokenized["op_indices"].unsqueeze(0).to(device)

        logits_perm = model(
            input_ids_perm,
            attention_mask_perm,
            op_indices_perm,
            QuestionType.CHOICE,
        )
        probs_perm = F.softmax(logits_perm[0, :num_options], dim=-1)

        # 3. 同じ候補のキーごとに、確率の差を測る。
        sample_diffs: list[float] = []
        for key in sample.criteria:
            orig_pos = orig_keys.index(key)
            perm_pos = perm_keys.index(key)
            p_orig = float(probs_orig[orig_pos].item())
            p_perm = float(probs_perm[perm_pos].item())
            diff = abs(p_orig - p_perm)
            deltas.append(diff)
            sample_diffs.append(diff)

        max_sample_deltas.append(max(sample_diffs) if sample_diffs else 0.0)

    mean_delta = float(np.mean(deltas)) if deltas else 0.0
    max_delta = float(np.max(max_sample_deltas)) if max_sample_deltas else 0.0
    passed_samples = sum(1 for d in max_sample_deltas if d <= threshold)
    pass_rate = passed_samples / len(choice_samples) if choice_samples else 1.0

    return {
        "position_bias_max_delta": round(max_delta, 4),
        "position_bias_mean_delta": round(mean_delta, 4),
        "position_bias_pass_rate": round(pass_rate, 4),
        "position_bias_evaluated_samples": len(choice_samples),
    }
