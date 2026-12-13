"""State と質問を分けた構成のモデルのテストで使う補助関数。"""

import torch

from models.decision_head import FiLMTypedDecisionHead
from models.dual_seq import SokutoQueryEvaluator


def randomize_type_film(query_evaluator: SokutoQueryEvaluator) -> None:
    """型の違いが出力に現れるように、0 で初期化された FiLM の重みを乱数にする。

    Args:
        query_evaluator (SokutoQueryEvaluator): 対象の質問評価エンジン。
    """
    head = query_evaluator.decision_head
    assert isinstance(head, FiLMTypedDecisionHead)
    torch.manual_seed(0)
    with torch.no_grad():
        head.type_film.weight.normal_(std=0.5)
