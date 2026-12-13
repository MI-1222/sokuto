"""文字 n-gram による重複排除モジュール。

State テキストの文字 n-gram (既定は 3) の出現数のベクトルを作る。
既存データセットとのコサイン類似度が閾値 (デフォルト: 0.92) 以上の重複事例を検出・棄却する。
埋め込みモデルは使わない。
"""

import math
from collections import Counter


class TextEmbeddingDeduplicator:
    """文字 n-gram の出現数のベクトルのコサイン類似度で重複を判定する重複排除エンジン。

    外部の埋め込みモデルを使わないため、決定論的かつ高速に動作する。
    文字の並びの重なりを測るため、言い換えた文 (意味だけが同じ文) は重複と判定しない。

    Attributes:
        threshold (float): 重複と判定するコサイン類似度閾値 (デフォルト: 0.92)。
        n_gram (int): 分割する n-gram 長 (デフォルト: 3)。
    """

    def __init__(self, threshold: float = 0.92, n_gram: int = 3) -> None:
        """重複排除器を初期化する。

        Args:
            threshold (float): コサイン類似度閾値。
            n_gram (int): n-gram サイズ。
        """
        self.threshold = threshold
        self.n_gram = n_gram
        self._index: list[tuple[str, Counter[str], float]] = []

    def _extract_vector(self, text: str) -> tuple[Counter[str], float]:
        """テキストから n-gram カウンタと L2 ノルムを計算する。

        Args:
            text (str): 入力テキスト。

        Returns:
            tuple[Counter[str], float]: n-gram 頻度カウンタと L2 ノルム。
        """
        cleaned = "".join(text.split())
        ngrams: list[str] = [
            cleaned[i : i + self.n_gram]
            for i in range(max(1, len(cleaned) - self.n_gram + 1))
        ]
        counter = Counter(ngrams)
        norm_sq = sum(v * v for v in counter.values())
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        return counter, norm

    def is_duplicate(
        self,
        sample_id: str,
        text: str,
        add_if_unique: bool = True,
    ) -> tuple[bool, float, str | None]:
        """テキストが既存インデックスと重複しているかを判定する。

        Args:
            sample_id (str): サンプル識別子。
            text (str): 判定対象テキスト。
            add_if_unique (bool): 重複していない場合にインデックスへ追加するか。

        Returns:
            tuple[bool, float, str | None]:
                - 重複フラグ (True なら重複)。
                - 最大コサイン類似度。
                - 最も類似していた既存サンプルの ID (存在しない場合は None)。
        """
        counter, norm = self._extract_vector(text)
        max_sim = 0.0
        most_similar_id: str | None = None

        for existing_id, existing_counter, existing_norm in self._index:
            dot = 0.0
            for k, val in counter.items():
                if k in existing_counter:
                    dot += val * existing_counter[k]
            sim = dot / (norm * existing_norm)
            if sim > max_sim:
                max_sim = sim
                most_similar_id = existing_id
                if max_sim >= self.threshold:
                    return True, max_sim, most_similar_id

        if add_if_unique:
            self._index.append((sample_id, counter, norm))

        return False, max_sim, most_similar_id
