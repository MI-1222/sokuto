"""評価セットと学習データの重なり (汚染) を検査する共通モジュール。

評価セットの文からブロックリストを作り、学習データの文がそれと重なっていないかを調べる。
合成データの汚染対策と、既存データの再構築後の検査が、同じ判定を使う。

重なりの判定は、正規化後の文に対する次の 3 つの基準で行う。

- 完全一致: 正規化した文が、ブロックリストの文と等しい。
- 部分一致: ブロックリストの文と、`min_match_chars` 文字以上の連続した部分列を共有する。
- 類似: 文字 n-gram 集合の Jaccard 係数が、閾値以上である。

Jaccard 係数は MinHash による近似ではなく、n-gram の転置索引で厳密に求める。
ブロックリストは評価セットの文だけで数千件に収まるため、厳密な計算でも十分に速い。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_NGRAM_SIZE: int = 5
"""Jaccard 係数を求める文字 n-gram の長さ。"""

DEFAULT_JACCARD_THRESHOLD: float = 0.35
"""類似と判定する Jaccard 係数の閾値。"""

DEFAULT_MIN_MATCH_CHARS: int = 15
"""部分一致と判定する連続した共通部分列の最小の文字数。"""

DEFAULT_MIN_BLOCK_CHARS: int = 10
"""JSON からブロックリストを作るとき、採用する文字列の正規化後の最小の文字数。"""

_KEPT_CATEGORIES: frozenset[str] = frozenset({"L", "M", "N"})
"""正規化後に残す Unicode の大分類 (文字、結合文字、数字)。"""

_IDENTIFIER_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9_.:/\-]+")
"""空白を含まない英数字と一部の記号だけの文字列 (識別子) を表す正規表現。"""

MatchKind = Literal["exact", "substring", "jaccard"]
"""重なりの種類。複数の基準に当てはまる場合は exact、substring、jaccard の順に優先する。"""


@dataclass(frozen=True)
class BlockEntry:
    """ブロックリストの 1 件。

    Attributes:
        source (str): 文の出所 (評価セットのファイル名など)。報告に使う。
        text (str): 正規化前の文。
    """

    source: str
    text: str


@dataclass(frozen=True)
class ContaminationMatch:
    """重なりの検出結果。

    Attributes:
        kind (MatchKind): 重なりの種類。
        entry (BlockEntry): 重なったブロックリストの文。
        jaccard (float): 文字 n-gram 集合の Jaccard 係数。種類によらず記録する。
    """

    kind: MatchKind
    entry: BlockEntry
    jaccard: float


@dataclass(frozen=True)
class FlaggedSample:
    """重なりが見つかった検査対象の 1 件。

    Attributes:
        sample_id (str): 検査対象の識別子。
        match (ContaminationMatch): 検出結果。
    """

    sample_id: str
    match: ContaminationMatch


@dataclass
class ContaminationReport:
    """複数の文を検査した結果。

    Attributes:
        total (int): 検査した件数。
        flagged (list[FlaggedSample]): 重なりが見つかった件。
    """

    total: int = 0
    flagged: list[FlaggedSample] = field(default_factory=list)

    @property
    def flagged_rate(self) -> float:
        """検査した件数に対する、重なりが見つかった件の割合。件数が 0 のときは 0.0 を返す。"""
        if self.total == 0:
            return 0.0
        return len(self.flagged) / self.total


def normalize_text(text: str) -> str:
    """重なりの判定用に文を正規化する。

    NFKC で正規化して小文字にそろえ、空白、句読点、記号をすべて取り除く。
    文字 (L)、結合文字 (M)、数字 (N) だけを残す。

    Args:
        text (str): 正規化前の文。

    Returns:
        str: 正規化後の文。残る文字が無い場合は空文字列。
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        char for char in folded if unicodedata.category(char)[0] in _KEPT_CATEGORIES
    )


def char_ngrams(text: str, size: int) -> set[str]:
    """文字 n-gram の集合を返す。

    Args:
        text (str): 正規化済みの文。
        size (int): n-gram の長さ (1 以上)。

    Returns:
        set[str]: n-gram の集合。文が `size` 文字に満たない場合は、文全体を唯一の要素とする。
            空文字列の場合は空集合。

    Raises:
        ValueError: `size` が 1 未満の場合。
    """
    if size < 1:
        raise ValueError(f"n-gram の長さは 1 以上が必要です: {size}")
    if not text:
        return set()
    if len(text) < size:
        return {text}
    return {text[start : start + size] for start in range(len(text) - size + 1)}


class ContaminationChecker:
    """ブロックリストに対する重なりの検査器。

    Attributes:
        ngram_size (int): Jaccard 係数を求める n-gram の長さ。
        jaccard_threshold (float): 類似と判定する Jaccard 係数の閾値 (0 より大きく 1 以下)。
        min_match_chars (int): 部分一致と判定する共通部分列の最小の文字数。
    """

    def __init__(
        self,
        blocklist: Iterable[BlockEntry],
        *,
        ngram_size: int = DEFAULT_NGRAM_SIZE,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
        min_match_chars: int = DEFAULT_MIN_MATCH_CHARS,
    ) -> None:
        """検査器を作り、ブロックリストの索引を構築する。

        正規化後に空になる文は、ブロックリストから除く。

        Args:
            blocklist (Iterable[BlockEntry]): ブロックリスト。
            ngram_size (int): n-gram の長さ (1 以上)。
            jaccard_threshold (float): Jaccard 係数の閾値 (0 より大きく 1 以下)。
            min_match_chars (int): 部分一致の最小の文字数 (1 以上)。

        Raises:
            ValueError: 引数が範囲外の場合。
        """
        if ngram_size < 1:
            raise ValueError(f"ngram_size は 1 以上が必要です: {ngram_size}")
        if not 0.0 < jaccard_threshold <= 1.0:
            raise ValueError(
                f"jaccard_threshold は 0 より大きく 1 以下が必要です: {jaccard_threshold}"
            )
        if min_match_chars < 1:
            raise ValueError(f"min_match_chars は 1 以上が必要です: {min_match_chars}")
        self.ngram_size = ngram_size
        self.jaccard_threshold = jaccard_threshold
        self.min_match_chars = min_match_chars

        self._entries: list[BlockEntry] = []
        self._normalized: list[str] = []
        self._ngram_counts: list[int] = []
        self._ngram_index: dict[str, list[int]] = {}
        self._substring_index: dict[str, list[int]] = {}
        self._exact_index: dict[str, list[int]] = {}
        for entry in blocklist:
            self._add(entry)

    def _add(self, entry: BlockEntry) -> None:
        """ブロックリストの 1 件を、各索引に登録する。正規化後に空の文は登録しない。"""
        normalized = normalize_text(entry.text)
        if not normalized:
            return
        entry_id = len(self._entries)
        self._entries.append(entry)
        self._normalized.append(normalized)
        self._exact_index.setdefault(normalized, []).append(entry_id)

        ngrams = char_ngrams(normalized, self.ngram_size)
        self._ngram_counts.append(len(ngrams))
        for ngram in ngrams:
            self._ngram_index.setdefault(ngram, []).append(entry_id)

        if len(normalized) >= self.min_match_chars:
            for ngram in char_ngrams(normalized, self.min_match_chars):
                self._substring_index.setdefault(ngram, []).append(entry_id)

    @property
    def size(self) -> int:
        """索引に載せたブロックリストの件数。正規化後に空の文を除いた数。"""
        return len(self._entries)

    def check(self, text: str) -> ContaminationMatch | None:
        """文がブロックリストと重なっているかを調べる。

        Args:
            text (str): 検査する文。

        Returns:
            ContaminationMatch | None: 重なりがあれば検出結果。無ければ None。
                正規化後に空の文は、常に None。
                同じ種類に複数の文が当てはまる場合は、Jaccard 係数が最大の文を返す。
        """
        normalized = normalize_text(text)
        if not normalized or not self._entries:
            return None

        shared_counts: Counter[int] = Counter()
        ngrams = char_ngrams(normalized, self.ngram_size)
        for ngram in ngrams:
            shared_counts.update(self._ngram_index.get(ngram, ()))

        def jaccard(entry_id: int) -> float:
            shared = shared_counts.get(entry_id, 0)
            union = len(ngrams) + self._ngram_counts[entry_id] - shared
            return shared / union

        exact_ids = self._exact_index.get(normalized)
        if exact_ids:
            return self._build_match("exact", exact_ids, jaccard)

        if len(normalized) >= self.min_match_chars:
            substring_ids: set[int] = set()
            for ngram in char_ngrams(normalized, self.min_match_chars):
                substring_ids.update(self._substring_index.get(ngram, ()))
            if substring_ids:
                return self._build_match("substring", substring_ids, jaccard)

        similar_ids = [
            entry_id
            for entry_id in shared_counts
            if jaccard(entry_id) >= self.jaccard_threshold
        ]
        if similar_ids:
            return self._build_match("jaccard", similar_ids, jaccard)
        return None

    def _build_match(
        self,
        kind: MatchKind,
        entry_ids: Iterable[int],
        jaccard: Callable[[int], float],
    ) -> ContaminationMatch:
        """候補のうち Jaccard 係数が最大の文を選び、検出結果を作る。同点なら登録順が早い方を選ぶ。"""
        best_id = max(sorted(entry_ids), key=jaccard)
        return ContaminationMatch(
            kind=kind, entry=self._entries[best_id], jaccard=jaccard(best_id)
        )

    def scan(self, samples: Iterable[tuple[str, str]]) -> ContaminationReport:
        """複数の文を検査する。

        Args:
            samples (Iterable[tuple[str, str]]): `(識別子, 文)` の並び。

        Returns:
            ContaminationReport: 検査した件数と、重なりが見つかった件。
        """
        report = ContaminationReport()
        for sample_id, text in samples:
            report.total += 1
            match = self.check(text)
            if match is not None:
                report.flagged.append(FlaggedSample(sample_id=sample_id, match=match))
        return report


def collect_json_strings(value: Any) -> Iterator[str]:
    """JSON の値から、文字列の値を再帰的にすべて取り出す。

    辞書のキーは対象にしない。

    Args:
        value (Any): `json.load` が返す値。

    Yields:
        str: 見つけた文字列の値。
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from collect_json_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from collect_json_strings(child)


def build_blocklist_from_json_dir(
    directory: Path,
    *,
    min_chars: int = DEFAULT_MIN_BLOCK_CHARS,
) -> list[BlockEntry]:
    """ディレクトリ配下の JSON から、ブロックリストを作る。

    `directory` 以下の `*.json` を、パスの昇順にたどる。各ファイルの文字列の値のうち、
    正規化後の長さが `min_chars` 以上のものを採用する。ただし、前後の空白を除いた文字列が
    空白を含まない英数字と記号 (`_ . : / -`) だけの場合は、識別子とみなして採用しない。
    出所は `directory` からの相対パスとする。
    同じファイルの中で正規化後に等しい文は、先に見つけた 1 件だけを残す。
    正規化後に空になる文字列は、`min_chars` が 0 以下でも採用しない。

    Args:
        directory (Path): 評価セットの JSON を置いたディレクトリ。
        min_chars (int): 採用する文字列の正規化後の最小の文字数。

    Returns:
        list[BlockEntry]: ブロックリスト。

    Raises:
        FileNotFoundError: `directory` が存在しない場合。
        json.JSONDecodeError: JSON として不正なファイルがある場合。
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"ディレクトリが存在しません: {directory}")
    entries: list[BlockEntry] = []
    for path in sorted(directory.rglob("*.json")):
        if not path.is_file():
            continue
        source = path.relative_to(directory).as_posix()
        value = json.loads(path.read_text(encoding="utf-8"))
        seen: set[str] = set()
        for text in collect_json_strings(value):
            if _IDENTIFIER_PATTERN.fullmatch(text.strip()):
                continue
            normalized = normalize_text(text)
            if not normalized or len(normalized) < min_chars or normalized in seen:
                continue
            seen.add(normalized)
            entries.append(BlockEntry(source=source, text=text))
    return entries
