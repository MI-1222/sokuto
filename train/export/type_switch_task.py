"""型で正解の規則が変わる人工タスクと、それを過学習させる小さなモデル。

質問の型が、学習からエクスポート、推論まで正しく伝わることを、データに依存せずに確かめるための材料である。
入力 (State、指示文、候補の文) は 3 つの型でトークン列まで同じにし、正解を決める属性だけを型ごとに変える。
このため、型を無視するモデルの正解率は 75% を超えない。

トークナイザーは本タスク専用の 1 文字単位のものを作る。モデルのファイルや通信が要らず、
Rust のランタイムも同じ `tokenizer.json` を読める。
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from torch import Tensor, nn
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from contract import MAX_SEQUENCE_LENGTH, TOKEN_OPTION_MARKER
from data.dataset import jev_collate_fn
from data.formatter import tokenize_sample
from data.schema import QuestionType, UnifiedSample
from export.sequence_padding import PADDING_TOKEN_ID
from models.decision_head import FILM_PARAMETER_NAME, JevDecisionModel
from training.losses.loss import JevMultiTaskLoss

TYPE_SWITCH_ATTRIBUTES: tuple[tuple[str, tuple[str, str]], ...] = (
    ("色", ("赤", "青")),
    ("形", ("丸", "角")),
    ("大きさ", ("大", "小")),
)
"""State に書く属性の名前と値。`TYPE_SWITCH_QUESTION_TYPES` の同じ位置の型の正解を決める。"""

TYPE_SWITCH_QUESTION_TYPES: tuple[QuestionType, ...] = (
    QuestionType.CHOICE,
    QuestionType.SCORE,
    QuestionType.NOUL,
)
"""State ごとに作る質問の型。型番号の順に並べる。"""

TYPE_SWITCH_SERIALS: tuple[str, ...] = tuple("甲乙丙丁戊己庚辛壬癸子丑")
"""State を増やすための番号。正解には関係しない。"""

TYPE_SWITCH_INSTRUCTIONS: str = "言明「条件を満たす」の真偽を判定せよ。"
"""全ての型で共通の指示文。サーバーが Noul の指示文を書き換えない形にする。"""

TYPE_SWITCH_OPTION_TEXTS: tuple[str, str] = ("真 (True)", "偽 (False)")
"""全ての型で共通の候補の文。Noul の暗黙の候補と同じ文にする。"""

TINY_HIDDEN_SIZE: int = 64
"""小さなモデルの隠れ層の次元数。"""


@dataclass(frozen=True)
class OverfitSettings:
    """人工タスクを過学習させる設定。

    既定値は、シード 0〜31 と 42 の全てで 1750 ステップ以内に収束し、ロジットの絶対値が 33 未満だった組み合わせである。
    測定は CPU のスレッド数 4 で行った。学習の結果は、同じシードでもスレッド数で変わる。
    実行系の間の丸め誤差はロジットが大きいほど増え、振る舞いの確認は差を絶対値の上限で判定する。
    ヘッドの学習率の倍率と重み減衰は、ロジットを小さく保って全シードを収束させる値にしている。
    重み減衰が無いと同じシード群の 4 つが収束せず、重み減衰が無いまま倍率を 10 にするとロジットの絶対値が数百になった。

    Attributes:
        seed (int): バッチを抽出する乱数のシード。
        max_steps (int): 学習ステップ数の上限。
        batch_size (int): バッチサイズ。
        backbone_learning_rate (float): バックボーンの学習率。
        head_lr_multiplier (float): ヘッドの学習率の、バックボーンに対する倍率。
        warmup_steps (int): 学習率を 0 から線形に上げるステップ数。
        max_grad_norm (float): 勾配ノルムの上限。
        check_interval (int): 収束を調べる間隔 (ステップ)。
        min_correct_probability (float): 収束とみなす、正解の候補の確率の最小値。
        weight_decay (float): FiLM 以外のパラメータにかける重み減衰。
    """

    seed: int = 42
    max_steps: int = 2000
    batch_size: int = 48
    backbone_learning_rate: float = 1.0e-3
    head_lr_multiplier: float = 3.0
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    check_interval: int = 50
    min_correct_probability: float = 0.9
    weight_decay: float = 1.0


@dataclass(frozen=True)
class OverfitReport:
    """過学習の結果。

    Attributes:
        steps (int): 実行した学習ステップ数。
        accuracy (float): 全サンプルの正解率。
        min_correct_probability (float): 全サンプルでの、正解の候補の確率の最小値。
        converged (bool): 全サンプルに正解し、確率の最小値が設定の下限以上になったか。
    """

    steps: int
    accuracy: float
    min_correct_probability: float
    converged: bool


def build_type_switch_samples() -> list[UnifiedSample]:
    """型で正解の規則が変わる人工タスクのサンプルを作る。

    State は番号と 3 つの属性の全ての組み合わせで、State ごとに 3 つの型の質問を続けて並べる。
    各型の正解の添字は、`TYPE_SWITCH_ATTRIBUTES` の同じ位置の属性の値の添字である。

    Returns:
        list[UnifiedSample]: 番号の数 × 8 × 3 件のサンプル。
    """
    samples: list[UnifiedSample] = []
    value_indices = list(itertools.product((0, 1), repeat=len(TYPE_SWITCH_ATTRIBUTES)))
    for serial, indices in itertools.product(TYPE_SWITCH_SERIALS, value_indices):
        state = f"番号は{serial}。" + "".join(
            f"{name}は{values[index]}。"
            for (name, values), index in zip(
                TYPE_SWITCH_ATTRIBUTES, indices, strict=True
            )
        )
        for question_type, label in zip(
            TYPE_SWITCH_QUESTION_TYPES, indices, strict=True
        ):
            if question_type == QuestionType.NOUL:
                criteria: dict[str, str] = {}
                target = ("true", "false")[label]
            else:
                keys = (
                    ("c0", "c1") if question_type == QuestionType.CHOICE else ("0", "1")
                )
                criteria = dict(zip(keys, TYPE_SWITCH_OPTION_TEXTS, strict=True))
                target = keys[label]
            samples.append(
                UnifiedSample(
                    dataset_name="type_switch",
                    sample_id=f"type-switch-{len(samples) // 3:03d}-{question_type.value}",
                    question_type=question_type,
                    state=state,
                    instructions=TYPE_SWITCH_INSTRUCTIONS,
                    criteria=criteria,
                    target=target,
                )
            )
    return samples


def permute_question_type_order(
    samples: Sequence[UnifiedSample],
) -> list[UnifiedSample]:
    """State ごとの質問の型の並びを、順列を順に切り替えて並べ替える。

    `build_type_switch_samples` の並びは、型の番号が State の中の位置と一致する。
    型を質問の定義ではなく、バッチやリクエストの中の行の位置から決める実装を型の切り替えの確認で検出するため、
    推論にはこの関数で並べ替えたサンプルを使う。State の順と、State ごとの質問は変えない。

    Args:
        samples (Sequence[UnifiedSample]): 同じ State が連続するサンプル。

    Returns:
        list[UnifiedSample]: `n` 番目の State の質問を、並びの全順列の `n` 番目 (順列の数で割った余り) の順にした一覧。
    """
    permuted: list[UnifiedSample] = []
    groups = itertools.groupby(samples, key=lambda sample: sample.state)
    for index, (_, members) in enumerate(groups):
        orders = list(itertools.permutations(members))
        permuted += orders[index % len(orders)]
    return permuted


def build_type_switch_tokenizer(
    samples: Sequence[UnifiedSample],
) -> PreTrainedTokenizerFast:
    """サンプルの文字を語彙にした、1 文字単位のトークナイザーを作る。

    特殊トークンの番号は `<unk>` が 0、`<cls>` が 1、`<sep>` が 2、`<pad>` が 3 で、
    `[OP]` は 1 トークンになる。

    Args:
        samples (Sequence[UnifiedSample]): 語彙に入れる State と指示文を持つサンプル。

    Returns:
        PreTrainedTokenizerFast: `tokenizer.json` として保存できるトークナイザー。

    Raises:
        ValueError: サンプルが空の場合。
    """
    if not samples:
        raise ValueError("トークナイザーの語彙にするサンプルがありません。")
    # 整形で足される固定の文字列と候補の文も、語彙に入れる。
    texts = ["State: \nInstructions: \nCriteria: ", *TYPE_SWITCH_OPTION_TEXTS]
    for sample in samples:
        texts += [sample.state, sample.instructions]
    characters = sorted({char for text in texts for char in text if not char.isspace()})

    vocab = {"<unk>": 0, "<cls>": 1, "<sep>": 2, "<pad>": PADDING_TOKEN_ID}
    for char in characters:
        vocab[char] = len(vocab)
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Split(Regex("."), behavior="isolated"),
        ]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="<unk>",
        cls_token="<cls>",
        sep_token="<sep>",
        pad_token="<pad>",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": [TOKEN_OPTION_MARKER]})
    return tokenizer


def build_tiny_decision_model(vocab_size: int, seed: int = 42) -> JevDecisionModel:
    """層を減らしたランダム初期化の小さな決定モデルを作る。

    バックボーンは配布モデルと同じ構造の ModernBERT で、全体注意と局所注意の層を 1 つずつ持つ。
    乱数の状態は呼び出しの前後で変えない。

    Args:
        vocab_size (int): 語彙数。
        seed (int): 重みの初期化のシード。

    Returns:
        JevDecisionModel: ドロップアウトの無い、CPU 上の決定モデル。

    Raises:
        ValueError: 語彙数がパディングの ID 以下の場合。
    """
    if vocab_size <= PADDING_TOKEN_ID:
        raise ValueError(
            f"語彙数はパディングの ID ({PADDING_TOKEN_ID}) より大きい必要があります: {vocab_size}。"
        )
    config = ModernBertConfig(
        vocab_size=vocab_size,
        hidden_size=TINY_HIDDEN_SIZE,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=TINY_HIDDEN_SIZE * 2,
        max_position_embeddings=MAX_SEQUENCE_LENGTH,
        local_attention=128,
        layer_types=["full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        pad_token_id=PADDING_TOKEN_ID,
        bos_token_id=1,
        cls_token_id=1,
        eos_token_id=2,
        sep_token_id=2,
        attention_dropout=0.0,
        embedding_dropout=0.0,
        mlp_dropout=0.0,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        # `torch.manual_seed` は他のデバイスのシードも設定するため、CPU の生成器だけに設定する。
        torch.default_generator.manual_seed(seed)
        return JevDecisionModel(
            backbone=ModernBertModel(config), mlp_hidden_size=TINY_HIDDEN_SIZE
        )


def _evaluate(
    model: JevDecisionModel,
    encoded: Sequence[dict[str, Tensor]],
    question_types: list[str | QuestionType],
) -> tuple[float, float]:
    """全サンプルの正解率と、正解の候補の確率の最小値を求める。"""
    batch = jev_collate_fn(list(encoded), PADDING_TOKEN_ID)
    model.eval()
    with torch.no_grad():
        logits = cast(
            Tensor,
            model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["op_indices"],
                question_types,
                op_mask=batch["op_mask"],
            ),
        )
    labels = batch["labels"]
    accuracy = (logits.argmax(dim=-1) == labels).double().mean().item()
    correct = logits.softmax(dim=-1).gather(1, labels.unsqueeze(1))
    return accuracy, correct.min().item()


def build_parameter_groups(
    model: JevDecisionModel, settings: OverfitSettings
) -> list[dict[str, Any]]:
    """過学習に使うオプティマイザの、学習率と重み減衰ごとのパラメータの組を作る。

    Args:
        model (JevDecisionModel): 学習するモデル。
        settings (OverfitSettings): 学習の設定。

    Returns:
        list[dict[str, Any]]: `params`、`lr`、`weight_decay` を持つ組。全てのパラメータを 1 回ずつ含む。
    """
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        rate = settings.backbone_learning_rate
        if not name.startswith("backbone."):
            rate *= settings.head_lr_multiplier
        # 0 で初期化する FiLM の重みは、本番の学習と同じく減衰させない。
        decay = 0.0 if FILM_PARAMETER_NAME in name else settings.weight_decay
        groups.setdefault((rate, decay), []).append(parameter)
    return [
        {"params": parameters, "lr": rate, "weight_decay": decay}
        for (rate, decay), parameters in groups.items()
    ]


def overfit_type_switch(
    model: JevDecisionModel,
    tokenizer: PreTrainedTokenizerFast,
    samples: Sequence[UnifiedSample],
    settings: OverfitSettings | None = None,
) -> OverfitReport:
    """型ごとの損失 (`JevMultiTaskLoss`) で、モデルをサンプルに過学習させる。

    モデルはその場で更新し、終了後は評価モードにする。収束した時点で打ち切る。

    Args:
        model (JevDecisionModel): 学習するモデル (CPU 上)。
        tokenizer (PreTrainedTokenizerFast): サンプルを整形するトークナイザー。
        samples (Sequence[UnifiedSample]): 学習するサンプル。
        settings (OverfitSettings | None): 学習の設定。省略時は既定値。

    Returns:
        OverfitReport: 打ち切った時点の結果。上限まで収束しなければ `converged` が偽になる。

    Raises:
        ValueError: サンプルが空の場合、設定のステップ数、バッチサイズ、間隔が 1 未満の場合。
    """
    settings = settings or OverfitSettings()
    if not samples:
        raise ValueError("学習するサンプルがありません。")
    if min(settings.max_steps, settings.batch_size, settings.check_interval) < 1:
        raise ValueError(
            "学習ステップ数、バッチサイズ、収束を調べる間隔は 1 以上である必要があります: "
            f"{settings.max_steps}、{settings.batch_size}、{settings.check_interval}。"
        )

    op_token_id = cast(int, tokenizer.convert_tokens_to_ids(TOKEN_OPTION_MARKER))
    encoded = [tokenize_sample(sample, tokenizer, op_token_id) for sample in samples]
    question_types: list[str | QuestionType] = [
        sample.question_type for sample in samples
    ]

    optimizer = torch.optim.AdamW(build_parameter_groups(model, settings))
    warmup = max(settings.warmup_steps, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup)
    )
    loss_function = JevMultiTaskLoss(label_smoothing=0.0)
    generator = torch.Generator().manual_seed(settings.seed)

    step = 0
    accuracy = 0.0
    min_probability = 0.0
    converged = False
    while step < settings.max_steps and not converged:
        step += 1
        order = torch.randperm(len(samples), generator=generator)
        indices = order[: settings.batch_size].tolist()
        batch = jev_collate_fn([encoded[i] for i in indices], PADDING_TOKEN_ID)
        batch_types = [question_types[i] for i in indices]

        model.train()
        # 候補の余りの枠は位置 0 で埋まるため、有効な候補はマスクで渡す。
        logits = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["op_indices"],
            batch_types,
            op_mask=batch["op_mask"],
        )
        loss = loss_function(
            cast(Tensor, logits), batch["labels"], batch["op_mask"], batch_types
        )
        optimizer.zero_grad()
        cast(Tensor, loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if step % settings.check_interval == 0 or step == settings.max_steps:
            accuracy, min_probability = _evaluate(model, encoded, question_types)
            converged = (
                accuracy == 1.0 and min_probability >= settings.min_correct_probability
            )

    model.eval()
    return OverfitReport(
        steps=step,
        accuracy=accuracy,
        min_correct_probability=min_probability,
        converged=converged,
    )
