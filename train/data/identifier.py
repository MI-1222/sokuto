"""説明文の無い Choice 候補の識別子を、語に区切るモジュール。

英語の識別子 (`activate_my_card`) を空白区切りの小文字の語の並びに直し、
説明文の代わりに `[OP]` の後へ置く文字列を決める。
入力と期待値の対応表は `identifier_split_cases.json` にあり、
同じ規則を別の言語で実装するときの照合にも使える。

区切るのは、次の条件をすべて満たす候補の識別子である。

    - 説明文が無いか、空白のみ。
    - 識別子が ASCII だけからなる。
    - 識別子が記号的でない (`is_symbolic_identifier` が偽)。

区切る位置は次のとおりである。

    - `_`、`-`、`.`、空白 (区切りの文字は結果に残らない)。
    - 小文字から大文字への境目 (`lostOrStolen` → `lost or stolen`)。
    - 大文字の連続の終わり (`ATMCard` → `atm card`)。
      複数形の略語も同じ規則で区切る (`ATMs` → `at ms`)。
    - 英字と数字の境目 (`cat01` → `cat 01`、`3ds` → `3 ds`)。

区切った結果が、同じ質問の別の候補の入力と完全に一致する場合は、区切らずに元の識別子を使う
(`resolve_choice_criteria`)。

空白は Unicode の White_Space 属性を持つ文字で、`RUST_WHITESPACE` に列挙する。
推論側の `crates/sokuto-core/src/identifier.rs` と同じ規則であり、変更する場合は両方を合わせる。
"""

import re
from collections import Counter
from collections.abc import Mapping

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


def _is_blank(description: str | None) -> bool:
    """説明文が省略されているか、空白のみかを判定する。"""
    return description is None or not description.strip(RUST_WHITESPACE)


def has_description(description: str | None) -> bool:
    """候補に説明文があるかを判定する。

    Choice 型で識別子を入力に使う条件 (`resolve_choice_description`) の否定と同じ規則である。
    説明文が `None`、空文字、または空白のみなら、説明文は無いとみなす。

    Args:
        description (str | None): 候補の説明文。

    Returns:
        bool: 空白以外の文字を含めば `True`。
    """
    return not _is_blank(description)


def _is_split_target(identifier: str, description: str | None) -> bool:
    """説明文の無い候補で、識別子を区切る対象かを判定する。

    ASCII かどうかは、前後の空白を除かずに調べる。
    """
    return (
        _is_blank(description)
        and identifier.isascii()
        and not is_symbolic_identifier(identifier)
    )


def resolve_choice_description(identifier: str, description: str | None) -> str:
    """候補を単独で見て、`[OP]` の後に置く文字列を決める。

    同じ質問の他の候補との衝突は調べないため、質問の入力を組み立てる場合は
    `resolve_choice_criteria` を使う。

    Args:
        identifier (str): 候補の識別子。
        description (str | None): 候補の説明文。`None` は空文字と同じ扱い。

    Returns:
        str: 説明文が空白以外の文字を含めば、説明文をそのまま返す。
            空で、識別子が ASCII のみかつ記号的でなければ、区切った識別子を返す。
            それ以外は、識別子をそのまま返す。
    """
    if _is_split_target(identifier, description):
        return split_identifier(identifier)
    if description is None or _is_blank(description):
        return identifier
    return description


def resolve_choice_criteria(criteria: Mapping[str, str | None]) -> dict[str, str]:
    """質問の全候補を見て、候補ごとに `[OP]` の後に置く文字列を決める。

    `resolve_choice_description` の結果を基にする。
    区切った識別子が、別の候補の入力 (区切った識別子、説明文、区切らない識別子) と
    完全に一致する場合は、区切られる側を元の識別子に戻す。
    区切りの対象でない候補の入力は変えないため、元から同じ入力の候補は重なったままになる。

    Args:
        criteria (Mapping[str, str | None]): 識別子から説明文への対応。変更しない。

    Returns:
        dict[str, str]: `criteria` と同じ順序の、識別子から入力文字列への対応。
    """
    inputs = {
        identifier: resolve_choice_description(identifier, description)
        for identifier, description in criteria.items()
    }
    occurrences = Counter(inputs.values())
    # 戻した識別子が、別の区切った結果と新たに衝突することは無い。
    # 一致する場合、その識別子は区切っても変わらない形であり、最初の集計で衝突に含まれる。
    return {
        identifier: identifier
        if _is_split_target(identifier, description)
        and occurrences[inputs[identifier]] > 1
        else inputs[identifier]
        for identifier, description in criteria.items()
    }
