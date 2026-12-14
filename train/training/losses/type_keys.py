"""損失と検証の指標で、質問の型を表す名前と、その正規化。"""

from data.schema import QuestionType

CHOICE_TYPE_KEY = QuestionType.CHOICE.value
"""Choice の型名。損失の型別の内訳 (`TypeLosses`) と、検証の指標のキーに使う。"""

SCORE_TYPE_KEY = QuestionType.SCORE.value
"""Score の型名。損失の型別の内訳 (`TypeLosses`) と、検証の指標のキーに使う。"""

NOUL_TYPE_KEY = QuestionType.NOUL.value
"""Noul の型名。損失の型別の内訳 (`TypeLosses`) と、検証の指標のキーに使う。"""


def resolve_question_type_key(question_type: "str | QuestionType | None") -> str:
    """質問種別を、損失の計算で使う型名 (choice, score, noul) に正規化する。

    `JevMultiTaskLoss` が、サンプルごとに損失の種類を選ぶ規則と同じである。
    大文字小文字は区別せず、未指定 (`None`) や未知の値は Choice として扱う。

    Args:
        question_type (str | QuestionType | None): 質問種別。

    Returns:
        str: `CHOICE_TYPE_KEY`、`SCORE_TYPE_KEY`、`NOUL_TYPE_KEY` のいずれか。
    """
    if question_type is None:
        return CHOICE_TYPE_KEY
    type_str = (
        question_type.value
        if isinstance(question_type, QuestionType)
        else str(question_type).lower()
    )
    if type_str == SCORE_TYPE_KEY:
        return SCORE_TYPE_KEY
    if type_str == NOUL_TYPE_KEY:
        return NOUL_TYPE_KEY
    return CHOICE_TYPE_KEY
