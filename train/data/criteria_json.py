"""`criteria` のオブジェクトと配列を、推論側と同じ JSON 文字列に直すモジュール。

推論サーバーは、`criteria` の説明文や段階に指定されたオブジェクトと配列を、
`serde_json` の出力形式の文字列にしてからモデルへ入力する。
学習データや評価のプロンプトを Python で作る場合は、このモジュールで同じ文字列を作る。

出力形式は次のとおりである。

    - 区切り (`,` と `:`) の前後に空白を入れない。
    - オブジェクトのキーは、入れ子も含めてコードポイント順に並べる。配列の順序は変えない。
    - 非 ASCII 文字はエスケープしない。`"`、`\\`、U+0000〜U+001F だけをエスケープする。

小数と、64 ビットの範囲を超える整数は受け付けない。
Python と `serde_json` で書き方が異なるためである
(`1e-05` は `0.00001` になり、範囲を超える整数は小数に変わる)。

入力と期待値の対応表は `criteria_json_cases.json` にあり、
推論側の `crates/sokuto-core/src/schema.rs` の読み込みと同じ表で照合する。
"""

import json
from typing import Any

_INTEGER_MIN = -(2**63)
"""推論側が整数のまま扱える最小値 (符号付き 64 ビットの下限)。"""

_INTEGER_MAX = 2**64 - 1
"""推論側が整数のまま扱える最大値 (符号無し 64 ビットの上限)。"""


def _check_json_value(value: Any) -> None:
    """値が、推論側と同じ文字列にできる型と範囲だけで構成されるか確かめる。"""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        if not _INTEGER_MIN <= value <= _INTEGER_MAX:
            raise ValueError(
                f"整数は {_INTEGER_MIN} 以上 {_INTEGER_MAX} 以下にしてください: {value}。"
            )
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"オブジェクトのキーは str にしてください: {type(key).__name__}。"
                )
            _check_json_value(item)
        return
    raise TypeError(f"受け付けない型の値です: {type(value).__name__}。")


def serialize_criteria_json(value: dict[str, Any] | list[Any]) -> str:
    """オブジェクトまたは配列を、推論側と同じ JSON 文字列に直す。

    Args:
        value (dict[str, Any] | list[Any]): `criteria` の説明文または段階に指定する
            オブジェクトか配列。内部には、`dict` (キーは `str`)、`list`、`str`、
            `bool`、`None`、`-2**63` 以上 `2**64 - 1` 以下の `int` を指定できる。

    Returns:
        str: 空白を含まず、キーをコードポイント順に並べた JSON 文字列。

    Raises:
        TypeError: 最上位がオブジェクトでも配列でもない場合、`str` 以外のキーがある場合、
            または小数やタプルなどの受け付けない型の値がある場合。
        ValueError: 整数が範囲外の場合、または文字列に単独のサロゲートがある場合。
    """
    if not isinstance(value, (dict, list)):
        raise TypeError(
            f"最上位はオブジェクトか配列にしてください: {type(value).__name__}。"
        )
    _check_json_value(value)
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("文字列に単独のサロゲートが含まれています。") from error
    return text
