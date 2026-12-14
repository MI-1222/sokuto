"""Far-OOD の評価モジュールのユニットテスト。

サーバーと実データを使わず、評価項目の組み立てと、小さな疑似データを通した読み込みを検証する。
"""

import json
from pathlib import Path
from typing import Any

import pytest

from eval.ood import ood_far
from eval.ood.ood_far import (
    MAX_SENTENCE_LENGTH,
    MIN_SENTENCE_LENGTH,
    SCENARIOS,
    SYMBOLS,
    build_far_ood_items,
    load_clinc_sentences,
    load_jsquad_sentences,
    main,
    parse_args,
    run_far_ood,
)

MASSIVE_DESCRIPTIONS = {f"m_{i}": f"MASSIVE 説明 {i}。" for i in range(12)}
MASSIVE_SAMPLES = [
    {"sample_id": f"m{i}-{j}", "state": f"依頼 {i}-{j}。", "target": f"m_{i}"}
    for i in range(12)
    for j in range(2)
]
BANKING_DESCRIPTIONS = {f"b_{i}": f"Banking 説明 {i}。" for i in range(12)}
BANKING_SAMPLES = [
    {"sample_id": f"b{i}-{j}", "state": f"問い合わせ {i}-{j}。", "target": f"b_{i}"}
    for i in range(12)
    for j in range(2)
]
JSQUAD_SAMPLES = [
    {"sample_id": f"jsquad_{i}", "state": f"文 {i}。", "target": "jsquad"}
    for i in range(7)
]


CLINC_SAMPLES = [
    {"sample_id": f"clinc_{i}", "state": f"翻訳 {i}。", "target": "clinc150"}
    for i in range(5)
]


def build(scenario: str, **kwargs: Any) -> list[Any]:
    """疑似データで評価項目を組み立てる。"""
    options: dict[str, Any] = {
        "seeds": [0],
        "num_candidates": 5,
        "clinc_samples": CLINC_SAMPLES,
    }
    options.update(kwargs)
    return build_far_ood_items(
        JSQUAD_SAMPLES,
        MASSIVE_SAMPLES,
        MASSIVE_DESCRIPTIONS,
        BANKING_SAMPLES,
        BANKING_DESCRIPTIONS,
        scenario,
        **options,
    )


def write_jsquad(path: Path, contexts: list[str]) -> None:
    """JSQuAD と同じ構造の JSON を書き出す。"""
    data = {
        "data": [
            {"title": "題", "paragraphs": [{"context": context, "qas": []}]}
            for context in contexts
        ]
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def make_sentence(index: int) -> str:
    """長さの条件を満たす、互いに異なる文を作る。"""
    return f"これは{index}番目の評価に使うための十分な長さを持つ日本語の文である。"


def test_sentence_length_bounds_are_consistent() -> None:
    """文の長さの下限が上限より小さいことの確認。"""
    assert 0 < MIN_SENTENCE_LENGTH < MAX_SENTENCE_LENGTH


@pytest.mark.parametrize(
    ("scenario", "pool", "id_domain"),
    [
        ("jsquad_in_banking", BANKING_DESCRIPTIONS, "banking77"),
        ("jsquad_in_massive", MASSIVE_DESCRIPTIONS, "massive"),
    ],
)
def test_jsquad_sentences_become_ood_in_business_candidates(
    scenario: str, pool: dict[str, str], id_domain: str
) -> None:
    """JSQuAD の文が OOD に、候補群と同じドメインの発話が ID になることの確認。"""
    items = build(scenario)
    ids = [i for i in items if not i.meta["is_ood"]]
    oods = [i for i in items if i.meta["is_ood"]]
    assert len(oods) == len(JSQUAD_SAMPLES)
    assert ids
    for item in ids:
        assert item.meta["utterance_domain"] == id_domain
        assert item.label == item.meta["target"]
        assert item.label in item.question["criteria"]
    for item in oods:
        assert item.meta["utterance_domain"] == "jsquad"
        assert item.label is None
    for item in items:
        assert set(item.question["criteria"]) <= set(pool)
        assert len(item.question["criteria"]) == 5
        assert item.meta["domain"] == id_domain


def test_symbol_scenario_uses_only_symbol_identifiers_with_descriptions() -> None:
    """記号のシナリオで、識別子が記号だけになり、説明文が付き、正解の記号が説明文で特定できることの確認。"""
    items = build("jsquad_in_symbols", num_candidates=8, with_descriptions=False)
    assert items
    for item in items:
        criteria = item.question["criteria"]
        assert list(criteria) == list(SYMBOLS)
        assert all(description for description in criteria.values())
        if item.meta["is_ood"]:
            assert item.label is None
        else:
            assert item.label in criteria
            assert criteria[item.label] == BANKING_DESCRIPTIONS[item.meta["target"]]


def test_symbol_scenario_rejects_too_many_candidates() -> None:
    """記号の数を超える候補数で ValueError になることの確認。"""
    with pytest.raises(ValueError, match="記号"):
        build("jsquad_in_symbols", num_candidates=len(SYMBOLS) + 1)


def test_without_descriptions_clears_descriptions_for_business_scenarios() -> None:
    """`with_descriptions=False` で、記号以外のシナリオの説明文が空になることの確認。"""
    for item in build("jsquad_in_banking", with_descriptions=False):
        assert all(d is None for d in item.question["criteria"].values())


def test_item_ids_are_unique_and_seeds_change_candidates() -> None:
    """項目の識別子が一意で、シードで候補の選び方が変わることの確認。"""
    items = build("jsquad_in_banking", seeds=[0, 1])
    assert len({i.item_id for i in items}) == len(items)
    first = [list(i.question["criteria"]) for i in items if i.meta["seed"] == 0]
    second = [list(i.question["criteria"]) for i in items if i.meta["seed"] == 1]
    assert first != second


def test_build_rejects_invalid_arguments() -> None:
    """不正な引数で ValueError になることの確認。"""
    with pytest.raises(ValueError, match="未知のシナリオ"):
        build("unknown")
    with pytest.raises(ValueError, match="seeds"):
        build("jsquad_in_banking", seeds=[0, 0])
    with pytest.raises(ValueError, match="num_candidates"):
        build("jsquad_in_banking", num_candidates=1)
    with pytest.raises(ValueError, match="足りません"):
        build("jsquad_in_banking", num_candidates=13)


def test_load_jsquad_sentences_strips_title_and_filters_length(
    tmp_path: Path,
) -> None:
    """表題が除かれ、短すぎる文、長すぎる文、重複する文、「。」で終わらない末尾が採られないことの確認。"""
    path = tmp_path / "jsquad.json"
    good = make_sentence(1)
    long_sentence = "長" * (MAX_SENTENCE_LENGTH + 1) + "。"
    write_jsquad(
        path,
        [f"表題 [SEP] {good}短い。{long_sentence}{good}終わりの無い文", "表題 [SEP] "],
    )
    samples = load_jsquad_sentences(path, count=1)
    assert [s["state"] for s in samples] == [good]
    assert samples[0]["target"] == "jsquad"
    assert "表題" not in samples[0]["state"]


def test_load_jsquad_sentences_is_deterministic_per_seed(tmp_path: Path) -> None:
    """同じシードで同じ文が選ばれ、件数が指定どおりになることの確認。"""
    path = tmp_path / "jsquad.json"
    write_jsquad(path, [f"題 [SEP] {make_sentence(i)}" for i in range(30)])
    first = load_jsquad_sentences(path, count=10, seed=1)
    assert first == load_jsquad_sentences(path, count=10, seed=1)
    assert len(first) == 10
    assert len({s["sample_id"] for s in first}) == 10
    assert first != load_jsquad_sentences(path, count=10, seed=2)


def test_load_jsquad_sentences_rejects_invalid_requests(tmp_path: Path) -> None:
    """件数が 1 未満、または条件に合う文が足りない場合に ValueError になることの確認。"""
    path = tmp_path / "jsquad.json"
    write_jsquad(path, [f"題 [SEP] {make_sentence(0)}"])
    with pytest.raises(ValueError, match="count"):
        load_jsquad_sentences(path, count=0)
    with pytest.raises(ValueError, match="足りません"):
        load_jsquad_sentences(path, count=2)


def fake_query(body: dict[str, Any]) -> tuple[int, Any]:
    """疑似の推論呼び出し。JSQuAD の文には高いエネルギー、それ以外には低いエネルギーを返す。"""
    answers: dict[str, Any] = {}
    is_ood = str(body["state"]).startswith(("文", "翻訳"))
    for question_id, question in body["questions"].items():
        candidates = list(question["criteria"])
        answers[question_id] = {
            "type": "choice",
            "choice": candidates[0],
            "probabilities": {c: 1 / len(candidates) for c in candidates},
            "gating": {
                "route": "auto_execute",
                "is_ood": is_ood,
                "energy": 1.0 if is_ood else -1.0,
            },
        }
    return 200, {"answers": answers}


def test_run_far_ood_summarizes_each_scenario_separately() -> None:
    """複数のシナリオを同時に実行しても、シナリオごとに分けて集計されることの確認。"""
    items, records, summaries = run_far_ood(
        fake_query,
        JSQUAD_SAMPLES,
        MASSIVE_SAMPLES,
        MASSIVE_DESCRIPTIONS,
        BANKING_SAMPLES,
        BANKING_DESCRIPTIONS,
        seeds=[0],
        num_candidates=5,
        clinc_samples=CLINC_SAMPLES,
    )
    assert list(summaries) == list(SCENARIOS)
    assert len(items) == len(records)
    for summary in summaries.values():
        assert summary.auroc_energy == 1.0
        assert summary.ood_recall == 1.0
    for name, summary in summaries.items():
        expected = (
            len(CLINC_SAMPLES) if name.startswith("clinc_") else len(JSQUAD_SAMPLES)
        )
        assert summary.count_ood == expected
    assert summaries["jsquad_in_massive"].count_id == len(MASSIVE_SAMPLES)
    assert summaries["jsquad_in_banking"].count_id == len(BANKING_SAMPLES)
    assert summaries["jsquad_in_symbols"].count_id == len(BANKING_SAMPLES)
    assert summaries["clinc_in_massive"].count_id == len(MASSIVE_SAMPLES)
    assert summaries["clinc_in_banking"].count_id == len(BANKING_SAMPLES)


def test_run_far_ood_rejects_duplicate_scenarios() -> None:
    """シナリオに重複がある場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="scenarios"):
        run_far_ood(
            fake_query,
            JSQUAD_SAMPLES,
            MASSIVE_SAMPLES,
            MASSIVE_DESCRIPTIONS,
            BANKING_SAMPLES,
            BANKING_DESCRIPTIONS,
            scenarios=("jsquad_in_banking", "jsquad_in_banking"),
        )


def test_parse_args_defaults() -> None:
    """既定値が定数と一致することの確認。"""
    args = parse_args(["--jsquad", "valid.json"])
    assert args.scenarios == list(SCENARIOS)
    assert args.massive is None
    assert args.output_dir is None


def test_clinc_sentences_become_ood_in_business_candidates() -> None:
    """CLINC150 の日本語訳が OOD に、候補群と同じドメインの発話が ID になることの確認。"""
    for scenario, id_domain in (
        ("clinc_in_banking", "banking77"),
        ("clinc_in_massive", "massive"),
    ):
        items = build(scenario)
        oods = [i for i in items if i.meta["is_ood"]]
        assert len(oods) == len(CLINC_SAMPLES)
        assert all(i.meta["utterance_domain"] == "clinc150" for i in oods)
        assert all(i.label is None for i in oods)
        pool = (
            BANKING_DESCRIPTIONS
            if scenario.endswith("banking")
            else MASSIVE_DESCRIPTIONS
        )
        for item in items:
            assert set(item.question["criteria"]) <= set(pool)
            if not item.meta["is_ood"]:
                assert item.label in item.question["criteria"]
        assert all(
            i.meta["utterance_domain"] == id_domain
            for i in items
            if not i.meta["is_ood"]
        )


def test_clinc_scenario_requires_clinc_samples() -> None:
    """CLINC150 の発話が無いまま CLINC150 のシナリオを組むと ValueError になることの確認。"""
    with pytest.raises(ValueError, match="OOD の発話がありません"):
        build("clinc_in_banking", clinc_samples=[])


def test_bundled_clinc_translation_is_well_formed() -> None:
    """同梱の CLINC150 の日本語訳が、100 件で、識別子が一意で、原文と訳が空でないことの確認。"""
    path = Path(__file__).parent / "ood_sets" / "clinc150_oos_ja.json"
    samples = load_clinc_sentences(path)
    assert len(samples) == 100
    raw = json.loads(path.read_text(encoding="utf-8"))["items"]
    assert all(item["english"].strip() and item["utterance"].strip() for item in raw)
    assert all(s["state"].endswith(("。", ".")) for s in samples)


def test_load_clinc_sentences_rejects_empty_and_duplicate(tmp_path: Path) -> None:
    """発話が無い場合と識別子が重複する場合に ValueError になることの確認。"""
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"items": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="発話がありません"):
        load_clinc_sentences(empty)
    dup = tmp_path / "dup.json"
    items = [{"id": "x", "utterance": "文。"}] * 2
    dup.write_text(json.dumps({"items": items}), encoding="utf-8")
    with pytest.raises(ValueError, match="重複"):
        load_clinc_sentences(dup)


def test_load_jsquad_sentences_respects_length_boundaries(tmp_path: Path) -> None:
    """文字数の下限と上限ちょうどの文が採られ、1 文字外れた文が除かれることの確認。"""
    path = tmp_path / "jsquad.json"
    sentences = {
        length: "あ" * (length - 1) + "。"
        for length in (
            MIN_SENTENCE_LENGTH - 1,
            MIN_SENTENCE_LENGTH,
            MAX_SENTENCE_LENGTH,
            MAX_SENTENCE_LENGTH + 1,
        )
    }
    # 同一の文は重複として除かれるため、文字を変えて区別する。
    body = "".join(
        sentence.replace("あ", chr(ord("あ") + index))
        for index, sentence in enumerate(sentences.values())
    )
    write_jsquad(path, [f"題 [SEP] {body}"])
    samples = load_jsquad_sentences(path, count=2)
    lengths = sorted(len(s["state"]) for s in samples)
    assert lengths == [MIN_SENTENCE_LENGTH, MAX_SENTENCE_LENGTH]


def test_build_rejects_unknown_target_in_id_samples() -> None:
    """ID の発話の意図が説明文の一覧に無い場合に ValueError になることの確認。"""
    bad = [{"sample_id": "x", "state": "文。", "target": "unknown"}]
    with pytest.raises(ValueError, match="説明文の一覧"):
        build_far_ood_items(
            JSQUAD_SAMPLES,
            [],
            {},
            bad,
            BANKING_DESCRIPTIONS,
            "jsquad_in_banking",
            seeds=[0],
            num_candidates=5,
        )


def test_load_clinc_sentences_rejects_blank_utterance(tmp_path: Path) -> None:
    """空白だけの発話がある場合に ValueError になることの確認。"""
    path = tmp_path / "blank.json"
    items = [{"id": "x", "utterance": "文。"}, {"id": "y", "utterance": "  "}]
    path.write_text(json.dumps({"items": items}), encoding="utf-8")
    with pytest.raises(ValueError, match="空"):
        load_clinc_sentences(path)


def test_main_requires_only_inputs_used_by_scenarios(tmp_path: Path) -> None:
    """CLINC150 のシナリオだけなら `--jsquad` を省略でき、JSQuAD のシナリオでは必須になることの確認。"""
    args = parse_args(["--scenarios", "clinc_in_banking"])
    assert args.jsquad is None
    with pytest.raises(SystemExit, match="--jsquad") as raised:
        main(["--scenarios", "jsquad_in_banking"])
    assert raised.value.code == 2
    with pytest.raises(SystemExit, match="--massive") as raised:
        main(["--scenarios", "clinc_in_massive"])
    assert raised.value.code == 2


def test_main_writes_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` の指定で、項目、記録、シナリオごとの集計が保存されることの確認。"""
    jsquad_path = tmp_path / "jsquad.json"
    write_jsquad(
        jsquad_path, ["表題 [SEP] " + "".join(make_sentence(i) for i in range(3))]
    )
    clinc_path = tmp_path / "clinc.json"
    clinc_path.write_text(
        json.dumps(
            {
                "items": [
                    {"id": s["sample_id"], "utterance": s["state"]}
                    for s in CLINC_SAMPLES
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    banking_path = tmp_path / "banking.jsonl"
    banking_path.write_text(
        "".join(
            json.dumps(
                {
                    **sample,
                    "intent_description": BANKING_DESCRIPTIONS[sample["target"]],
                },
                ensure_ascii=False,
            )
            + "\n"
            for sample in BANKING_SAMPLES
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ood_far, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    scenarios = ["jsquad_in_banking", "jsquad_in_symbols", "clinc_in_banking"]
    assert main(
        [
            "--scenarios",
            *scenarios,
            "--jsquad",
            str(jsquad_path),
            "--num-sentences",
            "3",
            "--clinc",
            str(clinc_path),
            "--banking-samples",
            str(banking_path),
            "--seeds",
            "0",
            "--num-candidates",
            "5",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    items = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    records = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    jsquad_count = len(BANKING_SAMPLES) + 3
    clinc_count = len(BANKING_SAMPLES) + len(CLINC_SAMPLES)
    assert len(items) == len(records) == jsquad_count * 2 + clinc_count
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == scenarios
    assert payload["jsquad_in_banking"]["count_id"] == len(BANKING_SAMPLES)
    assert payload["jsquad_in_banking"]["count_ood"] == 3


def test_instructions_follow_candidate_domain() -> None:
    """質問文が、候補群のドメインに従うことの確認。"""
    banking = {i.question["instructions"] for i in build("jsquad_in_banking")}
    clinc_banking = {i.question["instructions"] for i in build("clinc_in_banking")}
    symbols = {i.question["instructions"] for i in build("jsquad_in_symbols")}
    massive = {i.question["instructions"] for i in build("jsquad_in_massive")}
    assert len(banking) == len(massive) == 1
    assert banking == clinc_banking == symbols
    assert banking != massive


@pytest.mark.parametrize(
    ("options", "expected"), [([], False), (["--include-catch-all"], True)]
)
def test_main_includes_catch_all_intent_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool,
) -> None:
    """`--include-catch-all` の指定がある場合だけ、受け皿の意図の発話と候補が加わることの確認。"""
    descriptions = {**BANKING_DESCRIPTIONS, "other_or_unsupported": "その他。"}
    samples = [
        *BANKING_SAMPLES,
        {"sample_id": "other", "state": "その他。", "target": "other_or_unsupported"},
    ]
    banking_path = tmp_path / "banking.jsonl"
    banking_path.write_text(
        "".join(
            json.dumps(
                {**sample, "intent_description": descriptions[sample["target"]]},
                ensure_ascii=False,
            )
            + "\n"
            for sample in samples
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ood_far, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    assert ood_far.main(
        [
            "--scenarios",
            "clinc_in_banking",
            "--seeds",
            "0",
            "--banking-samples",
            str(banking_path),
            "--num-candidates",
            "5",
            "--output-dir",
            str(output_dir),
            *options,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    candidates = [set(item["question"]["criteria"]) for item in items]
    assert any("other_or_unsupported" in c for c in candidates) is expected
    # ID の項目は、Banking77-ja の発話 1 件につき 1 件になる。
    in_dist = sum(not item["meta"]["is_ood"] for item in items)
    assert in_dist == len(BANKING_SAMPLES) + int(expected)


def test_bundled_banking77_far_ood_items_exclude_catch_all_intent() -> None:
    """同梱の Banking77-ja を使う Far-OOD の候補と本来の意図に、受け皿の意図が入らないことの確認。

    記号の識別子を使うシナリオは識別子に意図名が現れないため、説明文でも確かめる。
    """
    from eval.choice.choice_items import DEFAULT_SAMPLES_PATH, load_samples

    _, all_descriptions = load_samples(DEFAULT_SAMPLES_PATH, include_catch_all=True)
    catch_all_description = all_descriptions["other_or_unsupported"]
    banking_samples, banking = load_samples(DEFAULT_SAMPLES_PATH)
    for scenario in ("jsquad_in_banking", "jsquad_in_symbols", "clinc_in_banking"):
        for item in build_far_ood_items(
            JSQUAD_SAMPLES,
            [],
            {},
            banking_samples,
            banking,
            scenario,
            clinc_samples=CLINC_SAMPLES,
        ):
            criteria = item.question["criteria"]
            assert "other_or_unsupported" not in criteria, item.item_id
            assert catch_all_description not in criteria.values(), item.item_id
            assert item.meta["target"] != "other_or_unsupported", item.item_id


def test_main_exits_with_usage_error_when_output_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """保存先が既にある場合は、推論せずに終了コード 2 で止まる。"""

    def refuse(*_args: object) -> object:
        raise AssertionError("推論を始めてはいけません。")

    monkeypatch.setattr(ood_far, "http_query_fn", refuse)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(SystemExit, match="保存先が既に存在します") as raised:
        ood_far.main(
            ["--scenarios", "clinc_in_banking", "--output-dir", str(output_dir)]
        )

    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("scenario", "options", "message"),
    [
        (
            "jsquad_in_banking",
            ["--jsquad", "jsquad.json"],
            "JSQuAD の JSON が見つかりません",
        ),
        (
            "clinc_in_banking",
            ["--clinc", "clinc.json"],
            "CLINC150 の JSON が見つかりません",
        ),
        (
            "clinc_in_massive",
            ["--massive", "massive.parquet"],
            "MASSIVE の parquet が見つかりません",
        ),
    ],
)
def test_main_exits_with_usage_error_when_input_is_missing(
    tmp_path: Path, scenario: str, options: list[str], message: str
) -> None:
    """シナリオが読む入力のファイルが無い場合は、推論せずに終了コード 2 で止まる。"""
    resolved = [
        str(tmp_path / value) if not value.startswith("--") else value
        for value in options
    ]

    with pytest.raises(SystemExit, match=message) as raised:
        ood_far.main(["--scenarios", scenario, *resolved])

    assert raised.value.code == 2


def test_main_exits_with_usage_error_when_banking_samples_are_missing(
    tmp_path: Path,
) -> None:
    """発話の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""
    clinc = tmp_path / "clinc.json"
    clinc.write_text(
        '{"items": [{"id": "c1", "utterance": "天気は？"}]}', encoding="utf-8"
    )

    with pytest.raises(SystemExit, match="発話の JSONL が見つかりません") as raised:
        ood_far.main(
            [
                "--scenarios",
                "clinc_in_banking",
                "--clinc",
                str(clinc),
                "--banking-samples",
                str(tmp_path / "missing.jsonl"),
            ]
        )

    assert raised.value.code == 2


def test_default_clinc_path_does_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """既定の CLINC150 の日本語訳のファイルは、実行したディレクトリによらず、見つかる。"""
    monkeypatch.chdir(tmp_path)

    assert ood_far.DEFAULT_CLINC_PATH.is_absolute()
    assert ood_far.DEFAULT_CLINC_PATH.is_file()
