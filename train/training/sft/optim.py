"""SFT のオプティマイザに渡す、パラメータのグループ分け。

バックボーン、埋め込み、決定ヘッドで学習率を分け、バイアスと正規化層、FiLM の埋め込みには重み減衰をかけない。
"""

from typing import Any

from models.decision_head import FILM_PARAMETER_NAME, JevDecisionModel


def get_optimizer_grouped_parameters(
    model: JevDecisionModel,
    lr_backbone: float,
    lr_embed: float,
    lr_head: float,
    weight_decay: float,
    head_weight_decay: float = 0.001,
) -> list[dict[str, Any]]:
    """バックボーン、埋め込み層、およびデシジョンヘッドの学習率を分離し、重み減衰をグループ化する。

    処理の内容は次のとおりである。
    1. バイアス項および正規化層(LayerNorm / RMSNorm / norm)の重みは weight_decay=0.0 とする。
       FiLM の埋め込み (`FILM_PARAMETER_NAME` を名前に含むもの) も weight_decay=0.0 とする。
    2. 埋め込み層 (embeddings / tok_embeddings) には lr_embed を適用する。
    3. デシジョンヘッド (decision_head / gather_layer) には lr_head を適用する。
    4. それ以外のバックボーン Transformer レイヤーには lr_backbone を適用する。

    Args:
        model (JevDecisionModel): Jev 決定モデル。
        lr_backbone (float): バックボーン Transformer レイヤーの学習率。
        lr_embed (float): [OP] を含む入力埋め込み層の学習率。
        lr_head (float): デシジョンヘッドの学習率。
        weight_decay (float): バックボーンおよび埋め込み層の重み減衰率。
        head_weight_decay (float): デシジョンヘッドの重み減衰率(デフォルト: 0.001)。

    Returns:
        list[dict[str, Any]]: 最適化パラメータグループリスト。
    """
    no_decay = [
        "bias",
        "LayerNorm.weight",
        "layer_norm.weight",
        "norm.weight",
        "norm.bias",
        FILM_PARAMETER_NAME,
    ]

    head_decay = []
    head_no_decay = []
    embed_decay = []
    embed_no_decay = []
    backbone_decay = []
    backbone_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = any(nd in name for nd in no_decay)

        if name.startswith(("decision_head", "gather_layer")):
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)
        elif "embeddings" in name or "tok_embeddings" in name:
            if is_no_decay:
                embed_no_decay.append(param)
            else:
                embed_decay.append(param)
        else:
            if is_no_decay:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

    groups: list[dict[str, Any]] = []
    if backbone_decay:
        groups.append(
            {"params": backbone_decay, "lr": lr_backbone, "weight_decay": weight_decay}
        )
    if backbone_no_decay:
        groups.append(
            {"params": backbone_no_decay, "lr": lr_backbone, "weight_decay": 0.0}
        )
    if embed_decay:
        groups.append(
            {"params": embed_decay, "lr": lr_embed, "weight_decay": weight_decay}
        )
    if embed_no_decay:
        groups.append({"params": embed_no_decay, "lr": lr_embed, "weight_decay": 0.0})
    if head_decay:
        groups.append(
            {"params": head_decay, "lr": lr_head, "weight_decay": head_weight_decay}
        )
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr_head, "weight_decay": 0.0})

    # 全ての学習するパラメータが、どれかのグループに入ったことを確かめる。
    total_grouped_params = sum(len(g["params"]) for g in groups)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert total_grouped_params == len(trainable_params), (
        f"オプティマイザのパラメータグループ分類漏れが発生しました: "
        f"grouped={total_grouped_params}, total_trainable={len(trainable_params)}。"
    )

    return groups
