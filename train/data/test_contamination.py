"""`data.contamination` のテスト。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from data.contamination import (
    BlockEntry,
    ContaminationChecker,
    ContaminationMatch,
    ContaminationReport,
    FlaggedSample,
    build_blocklist_from_json_dir,
    char_ngrams,
    collect_json_strings,
    normalize_text,
)


def _cjk(start: int, count: int) -> str:
    """互いに異なる漢字を `count` 文字並べた文字列を返す。n-gram の重なりを厳密に組み立てるために使う。"""
    return "".join(chr(0x4E00 + start + i) for i in range(count))


def _entry(text: str, source: str = "eval.json") -> BlockEntry:
    return BlockEntry(source=source, text=text)


# ---------------------------------------------------------------------------
# normalize_text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", "", id="empty"),
        pytest.param("  \n\t ", "", id="whitespace_only"),
        pytest.param("。、！？「」", "", id="punctuation_only"),
        pytest.param("😀", "", id="emoji_only"),
        pytest.param(
            "Ａｂｃ １２３", "abc123", id="fullwidth_alnum_to_lower_halfwidth"
        ),
        pytest.param("ｶｰﾄﾞ", "カード", id="halfwidth_kana_to_fullwidth"),
        pytest.param(
            "カード を、紛失！", "カードを紛失", id="drops_space_and_punctuation"
        ),
        pytest.param("が", "が", id="combining_voiced_mark_is_composed"),
        pytest.param(
            "価格は ¥1,000 です", "価格は1000です", id="drops_symbols_keeps_digits"
        ),
    ],
)
def test_normalize_text_returns_expected(text: str, expected: str) -> None:
    """NFKC・小文字化・空白と記号の除去を行った結果が期待どおりになる。"""
    assert normalize_text(text) == expected


# ---------------------------------------------------------------------------
# char_ngrams
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "size", "expected"),
    [
        pytest.param("abcdef", 5, {"abcde", "bcdef"}, id="longer_than_size"),
        pytest.param("abcde", 5, {"abcde"}, id="exactly_size"),
        pytest.param("abc", 5, {"abc"}, id="shorter_than_size_is_whole_text"),
        pytest.param("あいう", 1, {"あ", "い", "う"}, id="unigram"),
        pytest.param("ああああ", 2, {"ああ"}, id="duplicates_collapse"),
        pytest.param("", 5, set(), id="empty_text"),
    ],
)
def test_char_ngrams_returns_expected(text: str, size: int, expected: set[str]) -> None:
    """n-gram の集合が期待どおりになる。短い文は文全体を 1 要素とし、空文字列は空集合。"""
    assert char_ngrams(text, size) == expected


@pytest.mark.parametrize("size", [0, -1])
def test_char_ngrams_rejects_non_positive_size(size: int) -> None:
    """size が 1 未満の場合は ValueError になる。"""
    with pytest.raises(ValueError):
        char_ngrams("abc", size)


# ---------------------------------------------------------------------------
# ContaminationChecker の構築
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"ngram_size": 0}, id="ngram_size_zero"),
        pytest.param({"jaccard_threshold": 0.0}, id="threshold_zero"),
        pytest.param({"jaccard_threshold": -0.1}, id="threshold_negative"),
        pytest.param({"jaccard_threshold": 1.01}, id="threshold_over_one"),
        pytest.param({"min_match_chars": 0}, id="min_match_chars_zero"),
    ],
)
def test_checker_rejects_invalid_parameters(kwargs: dict[str, Any]) -> None:
    """範囲外の引数では ValueError になる。"""
    with pytest.raises(ValueError):
        ContaminationChecker([_entry("テスト")], **kwargs)


def test_checker_accepts_threshold_of_one() -> None:
    """Jaccard の閾値 1.0 は許容される。"""
    checker = ContaminationChecker([_entry("テストの文章です")], jaccard_threshold=1.0)
    assert checker.size == 1


def test_checker_size_excludes_entries_empty_after_normalization() -> None:
    """正規化後に空になる文は、ブロックリストの件数に数えない。"""
    checker = ContaminationChecker(
        [_entry("。。。"), _entry("   "), _entry("有効な文です")]
    )
    assert checker.size == 1


# ---------------------------------------------------------------------------
# ContaminationChecker.check
# ---------------------------------------------------------------------------


def test_check_returns_none_for_empty_blocklist() -> None:
    """ブロックリストが空なら、どの文も重ならない。"""
    assert ContaminationChecker([]).check("カードを紛失しました") is None


@pytest.mark.parametrize("text", ["", "   ", "。、！", "😀"])
def test_check_returns_none_for_text_empty_after_normalization(text: str) -> None:
    """正規化後に空になる文は、重ならないものとして扱う。"""
    checker = ContaminationChecker([_entry("カードを紛失しました")])
    assert checker.check(text) is None


def test_check_detects_exact_match_ignoring_formatting() -> None:
    """空白・句読点・全角半角の違いだけの文は、完全一致として検出する。"""
    checker = ContaminationChecker([_entry("カードを紛失しました", source="a.json")])
    match = checker.check("カード を、紛失しました！")
    assert match is not None
    assert match.kind == "exact"
    assert match.jaccard == pytest.approx(1.0)
    assert match.entry == BlockEntry(source="a.json", text="カードを紛失しました")


def test_check_detects_exact_match_for_text_shorter_than_ngram() -> None:
    """n-gram の長さに満たない短い文も、完全一致なら検出する。"""
    checker = ContaminationChecker([_entry("はい")])
    match = checker.check("はい。")
    assert match is not None
    assert match.kind == "exact"


def test_check_ignores_short_entry_that_is_only_partially_shared() -> None:
    """短いブロックリストの文は、一部が共通するだけでは検出しない。"""
    checker = ContaminationChecker([_entry("はい")])
    assert checker.check("はいそうです") is None


def test_check_detects_substring_of_min_match_chars() -> None:
    """15 文字以上の共通部分列を持つ文は、Jaccard が低くても部分一致として検出する。"""
    blocked = _cjk(0, 30)
    candidate = _cjk(100, 40) + _cjk(0, 15) + _cjk(200, 40)
    match = ContaminationChecker([_entry(blocked)]).check(candidate)
    assert match is not None
    assert match.kind == "substring"
    assert match.jaccard < 0.35


def test_check_ignores_common_run_shorter_than_min_match_chars() -> None:
    """共通部分列が 14 文字までなら、Jaccard が低い限り検出しない。"""
    blocked = _cjk(0, 30)
    candidate = _cjk(100, 40) + _cjk(0, 14) + _cjk(200, 40)
    assert ContaminationChecker([_entry(blocked)]).check(candidate) is None


def test_check_respects_custom_min_match_chars() -> None:
    """min_match_chars を小さくすると、14 文字の共通部分列も部分一致になる。"""
    blocked = _cjk(0, 30)
    candidate = _cjk(100, 40) + _cjk(0, 14) + _cjk(200, 40)
    checker = ContaminationChecker([_entry(blocked)], min_match_chars=10)
    match = checker.check(candidate)
    assert match is not None
    assert match.kind == "substring"


def test_check_detects_jaccard_similarity_above_threshold() -> None:
    """共通の連続部分列は短いが、n-gram 集合が似ている文を類似として検出する。"""
    blocked = _cjk(0, 30)
    candidate = _cjk(0, 20) + _cjk(300, 10)
    checker = ContaminationChecker([_entry(blocked)], min_match_chars=30)
    match = checker.check(candidate)
    assert match is not None
    assert match.kind == "jaccard"
    assert match.jaccard == pytest.approx(16 / 36)


def test_check_jaccard_threshold_is_inclusive() -> None:
    """Jaccard が閾値とちょうど等しい場合は検出し、閾値をわずかに超えると検出しない。"""
    blocked = _cjk(0, 10)
    candidate = _cjk(0, 8) + _cjk(500, 2)
    at_threshold = ContaminationChecker([_entry(blocked)], jaccard_threshold=0.5)
    above_threshold = ContaminationChecker([_entry(blocked)], jaccard_threshold=0.51)
    match = at_threshold.check(candidate)
    assert match is not None
    assert match.kind == "jaccard"
    assert match.jaccard == pytest.approx(0.5)
    assert above_threshold.check(candidate) is None


def test_check_returns_none_for_unrelated_text() -> None:
    """共通部分のない文は検出しない。"""
    checker = ContaminationChecker([_entry(_cjk(0, 30))])
    assert checker.check(_cjk(1000, 30)) is None


def test_check_prefers_exact_over_substring() -> None:
    """完全一致は部分一致の条件も満たすが、種類は exact を返す。"""
    text = _cjk(0, 30)
    match = ContaminationChecker([_entry(text)]).check(text)
    assert match is not None
    assert match.kind == "exact"


def test_check_returns_entry_with_highest_jaccard() -> None:
    """同じ種類に複数の文が当てはまる場合は、Jaccard が最大の文を返す。"""
    near = _cjk(0, 30)
    far = _cjk(0, 20) + _cjk(600, 10)
    candidate = _cjk(0, 25) + _cjk(700, 5)
    checker = ContaminationChecker(
        [_entry(far, source="far.json"), _entry(near, source="near.json")],
        min_match_chars=40,
        jaccard_threshold=0.3,
    )
    match = checker.check(candidate)
    assert match is not None
    assert match.kind == "jaccard"
    assert match.entry.source == "near.json"


def test_check_breaks_jaccard_ties_by_registration_order() -> None:
    """Jaccard が同点の文が複数ある場合は、先に登録した文を返す。"""
    entry_text = _cjk(0, 10)
    candidate = _cjk(0, 8) + _cjk(500, 2)
    checker = ContaminationChecker(
        [
            _entry(entry_text, source="first.json"),
            _entry(entry_text, source="second.json"),
        ],
        jaccard_threshold=0.5,
    )
    match = checker.check(candidate)
    assert match is not None
    assert match.entry.source == "first.json"


def test_check_works_when_min_match_chars_is_smaller_than_ngram_size() -> None:
    """min_match_chars が ngram_size より小さい設定でも、部分一致と類似の両方が動く。"""
    checker = ContaminationChecker(
        [_entry(_cjk(0, 10))], ngram_size=5, min_match_chars=3
    )
    substring = checker.check(_cjk(100, 20) + _cjk(0, 3) + _cjk(200, 20))
    assert substring is not None
    assert substring.kind == "substring"
    assert checker.check(_cjk(100, 20) + _cjk(0, 2) + _cjk(200, 20)) is None


def test_check_returns_substring_entry_with_highest_jaccard() -> None:
    """部分一致する文が複数ある場合は、Jaccard が最大の文を返す。"""
    candidate = _cjk(0, 30)
    weaker = _cjk(0, 15) + _cjk(2000, 40)
    stronger = _cjk(0, 25) + _cjk(3000, 5)
    checker = ContaminationChecker(
        [_entry(weaker, source="weaker.json"), _entry(stronger, source="stronger.json")]
    )
    match = checker.check(candidate)
    assert match is not None
    assert match.kind == "substring"
    assert match.entry.source == "stronger.json"


def test_check_ignores_candidate_shorter_than_ngram_that_is_part_of_entry() -> None:
    """n-gram の長さに満たない短い文は、長いブロックリストの文の一部でも、完全一致でなければ検出しない。"""
    checker = ContaminationChecker([_entry("カードを紛失しました")])
    assert checker.check("カード") is None


def test_check_prefers_substring_entry_over_higher_jaccard_entry() -> None:
    """部分一致する文と、Jaccard がより高い類似の文が別にある場合は、優先度の高い部分一致を返す。"""
    candidate = _cjk(0, 27)
    similar_entry = _cjk(0, 12) + _cjk(900, 1) + _cjk(13, 14)
    substring_entry = _cjk(0, 15) + _cjk(2000, 40)
    checker = ContaminationChecker(
        [
            _entry(similar_entry, source="similar.json"),
            _entry(substring_entry, source="long.json"),
        ],
    )
    match = checker.check(candidate)
    assert match is not None
    assert match.kind == "substring"
    assert match.entry.source == "long.json"
    assert match.jaccard < 0.35


# ---------------------------------------------------------------------------
# ContaminationChecker.scan / ContaminationReport
# ---------------------------------------------------------------------------


def test_scan_counts_total_and_collects_flagged_samples() -> None:
    """検査した件数と、重なりが見つかった件の識別子を記録する。"""
    checker = ContaminationChecker([_entry("カードを紛失しました")])
    report = checker.scan(
        [
            ("s1", "カードを紛失しました。"),
            ("s2", "全く関係のない別の文章がここに入ります"),
            ("s3", "カード を 紛失しました"),
        ]
    )
    assert report.total == 3
    assert [flagged.sample_id for flagged in report.flagged] == ["s1", "s3"]
    assert all(isinstance(flagged, FlaggedSample) for flagged in report.flagged)
    assert all(
        isinstance(flagged.match, ContaminationMatch) for flagged in report.flagged
    )
    assert report.flagged_rate == pytest.approx(2 / 3)


def test_scan_of_empty_samples_has_zero_rate() -> None:
    """検査対象が 0 件でも、割合は 0.0 を返す。"""
    report = ContaminationChecker([_entry("カードを紛失しました")]).scan([])
    assert report.total == 0
    assert report.flagged == []
    assert report.flagged_rate == 0.0


def test_report_flagged_rate_of_default_report_is_zero() -> None:
    """既定値のレポートの割合は 0.0 である。"""
    assert ContaminationReport().flagged_rate == 0.0


# ---------------------------------------------------------------------------
# collect_json_strings
# ---------------------------------------------------------------------------


def test_collect_json_strings_walks_nested_values_in_document_order() -> None:
    """入れ子の辞書と配列から、文字列の値を文書の順に取り出す。"""
    value = {"a": "one", "b": ["two", {"c": "three"}], "d": {"e": ["four"]}}
    assert list(collect_json_strings(value)) == ["one", "two", "three", "four"]


def test_collect_json_strings_skips_keys_and_non_string_values() -> None:
    """辞書のキーと、文字列以外の値は取り出さない。"""
    value = {"キー": 1, "flag": True, "none": None, "ratio": 0.5, "text": "値"}
    assert list(collect_json_strings(value)) == ["値"]


@pytest.mark.parametrize("value", [None, 3, True, [], {}], ids=repr)
def test_collect_json_strings_returns_nothing_without_strings(value: object) -> None:
    """文字列を含まない値からは、何も取り出さない。"""
    assert list(collect_json_strings(value)) == []


def test_collect_json_strings_accepts_top_level_string() -> None:
    """トップレベルが文字列の場合は、その文字列を取り出す。"""
    assert list(collect_json_strings("単独の文字列")) == ["単独の文字列"]


# ---------------------------------------------------------------------------
# build_blocklist_from_json_dir
# ---------------------------------------------------------------------------


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_build_blocklist_collects_strings_with_relative_posix_source(
    tmp_path: Path,
) -> None:
    """サブディレクトリを含めて JSON をたどり、出所は相対パスで記録する。"""
    _write_json(tmp_path / "a.json", {"state": "注文した商品が届きません"})
    _write_json(tmp_path / "sub" / "b.json", ["荷物の到着が遅れています"])
    entries = build_blocklist_from_json_dir(tmp_path)
    assert entries == [
        BlockEntry(source="a.json", text="注文した商品が届きません"),
        BlockEntry(source="sub/b.json", text="荷物の到着が遅れています"),
    ]


def test_build_blocklist_skips_non_json_files(tmp_path: Path) -> None:
    """拡張子が .json でないファイルは読まない。"""
    (tmp_path / "memo.txt").write_text("注文した商品が届きません", encoding="utf-8")
    assert build_blocklist_from_json_dir(tmp_path) == []


@pytest.mark.parametrize(
    ("min_chars", "expected_texts"),
    [
        pytest.param(5, ["短い文です", "これは少し長い文章です"], id="min_5"),
        pytest.param(6, ["これは少し長い文章です"], id="min_6_excludes_5_chars"),
        pytest.param(12, [], id="min_12_excludes_all"),
    ],
)
def test_build_blocklist_filters_by_normalized_length(
    tmp_path: Path, min_chars: int, expected_texts: list[str]
) -> None:
    """正規化後の長さが min_chars 未満の文字列は採用しない。"""
    _write_json(tmp_path / "a.json", ["短い文です", "これは少し長い文章です"])
    entries = build_blocklist_from_json_dir(tmp_path, min_chars=min_chars)
    assert [entry.text for entry in entries] == expected_texts


def test_build_blocklist_measures_length_after_normalization(tmp_path: Path) -> None:
    """長さは空白と記号を除いた後の文字数で数える。"""
    _write_json(tmp_path / "a.json", ["あ。い、う！え？お"])
    assert build_blocklist_from_json_dir(tmp_path, min_chars=5) != []
    assert build_blocklist_from_json_dir(tmp_path, min_chars=6) == []


def test_build_blocklist_deduplicates_within_a_file_only(tmp_path: Path) -> None:
    """同じファイル内で正規化後に等しい文は 1 件にし、別のファイルの文は残す。"""
    _write_json(
        tmp_path / "a.json",
        ["注文した商品が届きません", "注文した商品が、届きません。"],
    )
    _write_json(tmp_path / "b.json", ["注文した商品が届きません"])
    entries = build_blocklist_from_json_dir(tmp_path)
    assert [(entry.source, entry.text) for entry in entries] == [
        ("a.json", "注文した商品が届きません"),
        ("b.json", "注文した商品が届きません"),
    ]


def test_build_blocklist_orders_files_by_path(tmp_path: Path) -> None:
    """ファイルはパスの昇順にたどる。"""
    _write_json(tmp_path / "b.json", ["二番目のファイルの文章です"])
    _write_json(tmp_path / "a.json", ["一番目のファイルの文章です"])
    entries = build_blocklist_from_json_dir(tmp_path)
    assert [entry.source for entry in entries] == ["a.json", "b.json"]


@pytest.mark.parametrize(
    "identifier",
    [
        pytest.param("check_overseas_campaign", id="snake_case"),
        pytest.param("clinc150_oos_test_4515", id="snake_case_with_digits"),
        pytest.param("banking_fee_evaluation_dag", id="dag_id"),
        pytest.param("v1.0.0-release", id="dotted_and_hyphenated"),
        pytest.param("  node_with_padding  ", id="surrounding_whitespace"),
    ],
)
def test_build_blocklist_skips_identifier_like_strings(
    tmp_path: Path, identifier: str
) -> None:
    """空白を含まない英数字と記号だけの文字列 (識別子) は、十分な長さがあっても採用しない。"""
    _write_json(
        tmp_path / "a.json", {"id": identifier, "state": "注文した商品が届きません"}
    )
    entries = build_blocklist_from_json_dir(tmp_path)
    assert [entry.text for entry in entries] == ["注文した商品が届きません"]


def test_build_blocklist_keeps_english_sentences(tmp_path: Path) -> None:
    """空白を含む英文は、識別子ではないため採用する。"""
    _write_json(tmp_path / "a.json", ["how many steps have i taken today"])
    entries = build_blocklist_from_json_dir(tmp_path)
    assert [entry.text for entry in entries] == ["how many steps have i taken today"]


def test_build_blocklist_ignores_directory_named_like_json(tmp_path: Path) -> None:
    """名前が .json で終わるディレクトリは読まず、中のファイルだけを対象にする。"""
    _write_json(tmp_path / "dir.json" / "inner.json", ["ディレクトリの中の文章です"])
    entries = build_blocklist_from_json_dir(tmp_path)
    assert entries == [
        BlockEntry(source="dir.json/inner.json", text="ディレクトリの中の文章です")
    ]


@pytest.mark.parametrize("min_chars", [0, -1])
def test_build_blocklist_never_includes_text_empty_after_normalization(
    tmp_path: Path, min_chars: int
) -> None:
    """min_chars が 0 以下でも、正規化後に空になる文字列は採用しない。"""
    _write_json(tmp_path / "a.json", ["", "。。。", "  ", "有効な文です"])
    entries = build_blocklist_from_json_dir(tmp_path, min_chars=min_chars)
    assert [entry.text for entry in entries] == ["有効な文です"]
    assert ContaminationChecker(entries).size == len(entries)


def test_build_blocklist_raises_for_invalid_json(tmp_path: Path) -> None:
    """JSON として不正なファイルがある場合は、握りつぶさず JSONDecodeError にする。"""
    (tmp_path / "broken.json").write_text("{不正な JSON", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        build_blocklist_from_json_dir(tmp_path)


def test_build_blocklist_raises_for_missing_directory(tmp_path: Path) -> None:
    """存在しないディレクトリでは FileNotFoundError になる。"""
    with pytest.raises(FileNotFoundError):
        build_blocklist_from_json_dir(tmp_path / "missing")


# ---------------------------------------------------------------------------
# 同梱の評価セットとの結合
# ---------------------------------------------------------------------------


def test_bundled_eval_sets_flag_their_own_sentences_and_pass_unrelated_text() -> None:
    """同梱の評価セットから作ったブロックリストが、評価セットの文を検出し、無関係な文を通す。"""
    eval_dir = Path(__file__).resolve().parents[1] / "eval"
    checker = ContaminationChecker(build_blocklist_from_json_dir(eval_dir))
    assert checker.size > 0
    leaked = checker.check(
        "お世話になっております。注文した商品が届かないので、今週中に返金してください。"
    )
    assert leaked is not None
    assert leaked.entry.source.startswith("noul/noul_sets/")
    assert checker.check("check_overseas_campaign") is None
    assert (
        checker.check(
            "量子コンピュータの誤り訂正符号について、基本的な考え方を解説します。"
        )
        is None
    )
