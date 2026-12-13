"""ローカルのファイルから読むデータセットを、ID のハッシュで訓練と検証に振り分ける。

公開のデータセットと違い、ローカルのファイルには訓練と検証の区別が無い。
ID の CRC-32 で振り分けるため、実行やプロセスをまたいでも、同じ ID は同じ側に入る。
"""

import zlib

HELD_OUT_PERCENT: int = 20
"""検証 (と test) に回す割合 (百分率)。"""

HELD_OUT_SPLITS: tuple[str, ...] = ("validation", "test")
"""検証の側として扱うスプリットの名前。"""


def keep_in_split(key: str, split: str) -> bool:
    """ID のハッシュから、指定のスプリットにそのサンプルを入れるかを決める。

    `zlib.crc32` の値を 100 で割った余りが `HELD_OUT_PERCENT` 未満なら検証の側、それ以外は訓練の側とする。
    validation と test は同じ側になる。

    Args:
        key (str): 振り分けに使う ID。UTF-8 で符号化してハッシュを取る。
        split (str): 指定のスプリット。`HELD_OUT_SPLITS` に含まれなければ訓練の側とする。

    Returns:
        bool: 指定のスプリットに入れるなら True。
    """
    is_held_out = zlib.crc32(key.encode("utf-8")) % 100 < HELD_OUT_PERCENT
    return is_held_out if split in HELD_OUT_SPLITS else not is_held_out
