"""説明文の無い Choice 候補の識別子を、語に区切るモジュール。

英語の識別子 (`activate_my_card`) を空白区切りの小文字の語の並びに直し、
説明文の代わりに `[OP]` の後へ置く文字列を決める。
入力と期待値の対応表は `identifier_split_cases.json` にあり、
同じ規則を別の言語で実装するときの照合にも使える。

対象になるのは、次の条件をすべて満たす候補である。

    - 説明文が無いか、空白のみ。
    - 識別子が ASCII だけからなる。
    - 識別子が記号的でない (`is_symbolic_identifier` が偽)。

区切る位置は次のとおりである。

    - `_`、`-`、`.`、空白 (区切りの文字は結果に残らない)。
    - 小文字から大文字への境目 (`lostOrStolen` → `lost or stolen`)。
    - 大文字の連続の終わり (`ATMCard` → `atm card`)。
      複数形の略語も同じ規則で区切る (`ATMs` → `at ms`)。
    - 英字と数字の境目 (`cat01` → `cat 01`、`3ds` → `3 ds`)。

空白は Unicode の White_Space 属性を持つ文字で、`RUST_WHITESPACE` に列挙する。
"""

import re

RUST_WHITESPACE: str = (
    "\t\n\x0b\x0c\r \x85\xa0"
    "\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
"""空白とみなす文字。Rust の `char::is_whitespace` と同じ範囲。

Python の `str.strip` は U+001C〜U+001F も空白とみなすため、引数無しでは使わない。
"""

_SYMBOLIC_MAX_LENGTH = 2
"""英字を含んでいても記号的とみなす、識別子の最大の文字数。"""

_SEPARATORS = re.compile(r"[_.\t\n\x0b\x0c\r -]+")
"""区切りの文字の連続。空白は ASCII の範囲の White_Space に限る。"""

_WORD_BOUNDARY = re.compile(
    r"(?<=[a-z])(?=[A-Z])"
    r"|(?<=[A-Z])(?=[A-Z][a-z])"
    r"|(?<=[A-Za-z])(?=[0-9])"
    r"|(?<=[0-9])(?=[A-Za-z])"
)
"""区切りの文字が無い語の境目 (幅の無い位置)。"""


def is_symbolic_identifier(identifier: str) -> bool:
    """候補の識別子が記号的で、意味を読み取れないかを判定する。

    前後の空白を除いた識別子が ASCII のみで、かつ 2 文字以下か英字を含まない場合に、
    記号的とみなす (`A`、`q1`、`10` など)。
    推論サーバーが警告を出すときの判定と同じ規則である。

    Args:
        identifier (str): 候補の識別子。

    Returns:
        bool: 記号的なら `True`。前後の空白を除いた後に ASCII 以外の文字が残る識別子は、
            `False`。
    """
    trimmed = identifier.strip(RUST_WHITESPACE)
    return trimmed.isascii() and (
        len(trimmed) <= _SYMBOLIC_MAX_LENGTH
        or not any(char.isalpha() for char in trimmed)
    )


def split_identifier(identifier: str) -> str:
    """ASCII の識別子を語に区切り、小文字にする。

    対象の条件 (説明文の有無、記号的かどうか) は調べない。

    Args:
        identifier (str): ASCII だけからなる識別子。

    Returns:
        str: 半角空白 1 つで区切った小文字の文字列。前後の空白は含まない。
            区切りの文字だけからなる識別子は空文字になる。
            モジュールの docstring に挙げた区切り以外の記号は、そのまま残す。

    Raises:
        ValueError: ASCII 以外の文字を含む場合。
    """
    if not identifier.isascii():
        raise ValueError(
            f"ASCII 以外の文字を含む識別子は区切れません: {identifier!r}。"
        )
    # 大文字と小文字で境目を判定するため、小文字化は区切った後に行う。
    spaced = _WORD_BOUNDARY.sub(" ", identifier)
    return _SEPARATORS.sub(" ", spaced).strip(" ").lower()


def resolve_choice_description(identifier: str, description: str | None) -> str:
    """Choice の候補について、`[OP]` の後に置く文字列を決める。

    Args:
        identifier (str): 候補の識別子。
        description (str | None): 候補の説明文。`None` は空文字と同じ扱い。

    Returns:
        str: 説明文が空白以外の文字を含めば、説明文をそのまま返す。
            空で、識別子が ASCII のみかつ記号的でなければ、区切った識別子を返す。
            それ以外は、識別子をそのまま返す。
    """
    if description is not None and description.strip(RUST_WHITESPACE):
        return description
    if identifier.isascii() and not is_symbolic_identifier(identifier):
        return split_identifier(identifier)
    return identifier
