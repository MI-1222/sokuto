"""推論ランタイムと同じ形で系列長をそろえるための定数と関数。

ランタイム (`sokuto-runtime` の `engine/padding.rs`) は、モデルに渡す系列長を 4 の倍数にそろえる。
動的 INT8 量子化のモデルは、そろえるかどうかでロジットが変わるため、
エクスポート側でモデルを直接呼ぶ処理も、同じ形の入力を作る。
定数を変える場合は、ランタイムの値と一緒に直す。
"""

SEQUENCE_LENGTH_MULTIPLE: int = 4
"""系列長の単位。ランタイムの `SEQUENCE_LENGTH_MULTIPLE` と合わせる。"""

PADDING_TOKEN_ID: int = 3
"""系列長をそろえるために足すトークンの ID。ランタイムの `PADDING_TOKEN_ID` と合わせる。"""


def padded_sequence_length(length: int) -> int:
    """系列長を `SEQUENCE_LENGTH_MULTIPLE` の倍数に切り上げる。

    Args:
        length (int): そろえる前の系列長。

    Returns:
        int: `length` 以上で最小の倍数。

    Raises:
        ValueError: `length` が負の場合。
    """
    if length < 0:
        raise ValueError(f"系列長が負です: {length}。")
    return -(-length // SEQUENCE_LENGTH_MULTIPLE) * SEQUENCE_LENGTH_MULTIPLE
