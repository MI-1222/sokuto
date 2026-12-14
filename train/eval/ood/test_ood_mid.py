"""Mid-OOD の評価モジュールのユニットテスト。

サーバーと実データを使わず、評価項目の組み立てと、小さな疑似データを通した読み込みを検証する。
"""

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.ood import ood_mid
from eval.ood.ood_mid import (
    DEFAULT_NUM_KNOWN_INTENTS,
    SCENARIOS,
    build_mid_ood_items,
    load_massive_samples,
    parse_args,
    run_mid_ood,
)
from eval.ood.ood_near import split_intents

MASSIVE_DESCRIPTIONS = {f"m_{i}": f"MASSIVE 説明 {i}。" for i in range(12)}
MASSIVE_SAMPLES = [
    {"sample_id": f"m{i}-{j}", "state": f"依頼 {i}-{j}。", "target": f"m_{i}"}
    for i in range(12)
    for j in range(2)
]
BANKING_DESCRIPTIONS = {f"b_{i}": f"Banking 説明 {i}。" for i in range(10)}
BANKING_SAMPLES = [
    {"sample_id": f"b{i}-{j}", "state": f"問い合わせ {i}-{j}。", "target": f"b_{i}"}
    for i in range(10)
    for j in range(2)
]


def build(scenario: str, **kwargs: Any) -> list[Any]:
    """疑似データで評価項目を組み立てる。"""
    options: dict[str, Any] = {"seeds": [0], "num_candidates": 5, "num_known": 8}
    options.update(kwargs)
    return build_mid_ood_items(
        MASSIVE_SAMPLES,
        MASSIVE_DESCRIPTIONS,
        BANKING_SAMPLES,
        BANKING_DESCRIPTIONS,
        scenario,
        **options,
    )


def candidates_of(item: Any) -> set[str]:
    """評価項目の候補の識別子を取り出す。"""
    return set(item.question["criteria"])


def write_massive_parquet(path: Path, rows: list[tuple[str, int]]) -> None:
    """HF の parquet 変換と同じ形式 (ClassLabel の名前をスキーマのメタデータに持つ) で書き出す。"""
    names = ["alarm_set", "weather_query", "not_defined_intent"]
    features = {"intent": {"_type": "ClassLabel", "names": names}}
    metadata = {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    table = pa.table(
        {
            "id": [row_id for row_id, _ in rows],
            "utt": [f"発話 {row_id}" for row_id, _ in rows],
            "intent": [label for _, label in rows],
        }
    ).replace_schema_metadata(metadata)
    pq.write_table(table, path)


def test_default_known_count_matches_massive_split() -> None:
    """既知の既定が 45 であることの確認 (MASSIVE の 60 意図を 45 と 15 に分ける)。"""
    assert DEFAULT_NUM_KNOWN_INTENTS == 45


def test_split_scenario_uses_only_known_massive_intents() -> None:
    """`split` で、候補が既知の意図だけから選ばれ、未知の意図の発話が OOD になることの確認。"""
    items = build("split")
    known, unknown = split_intents(list(MASSIVE_DESCRIPTIONS), seed=0, num_known=8)
    assert len(items) == len(MASSIVE_SAMPLES)
    for item in items:
        assert candidates_of(item) <= set(known)
        assert len(candidates_of(item)) == 5
        assert item.meta["domain"] == "massive"
        if item.meta["is_ood"]:
            assert item.meta["target"] in unknown
            assert item.label is None
        else:
            assert item.label == item.meta["target"]
            assert item.label in candidates_of(item)


def test_split_scenario_counts_follow_intent_split() -> None:
    """`split` の ID と OOD の件数が、既知と未知の意図の発話数と一致することの確認。"""
    items = build("split")
    assert sum(1 for i in items if not i.meta["is_ood"]) == 8 * 2
    assert sum(1 for i in items if i.meta["is_ood"]) == 4 * 2


@pytest.mark.parametrize(
    ("scenario", "id_domain", "ood_domain", "pool"),
    [
        ("banking_in_massive", "massive", "banking77", MASSIVE_DESCRIPTIONS),
        ("massive_in_banking", "banking77", "massive", BANKING_DESCRIPTIONS),
    ],
)
def test_cross_scenarios_put_foreign_utterances_into_candidate_pool(
    scenario: str, id_domain: str, ood_domain: str, pool: dict[str, str]
) -> None:
    """ドメイン違いの発話が、正解の無い候補群に入り、同ドメインの発話が ID になることの確認。"""
    items = build(scenario)
    ids = [i for i in items if not i.meta["is_ood"]]
    oods = [i for i in items if i.meta["is_ood"]]
    assert ids and oods
    for item in ids:
        assert item.meta["utterance_domain"] == id_domain
        assert item.label == item.meta["target"]
        assert item.label in candidates_of(item)
    for item in oods:
        assert item.meta["utterance_domain"] == ood_domain
        assert item.label is None
        assert item.meta["target"] not in pool
    for item in items:
        assert candidates_of(item) <= set(pool)
        assert len(candidates_of(item)) == 5
        assert item.meta["domain"] == id_domain


def test_cross_scenarios_item_counts_match_sample_counts() -> None:
    """交差のシナリオの ID と OOD の件数が、それぞれの発話数と一致することの確認。"""
    items = build("banking_in_massive")
    assert sum(1 for i in items if not i.meta["is_ood"]) == len(MASSIVE_SAMPLES)
    assert sum(1 for i in items if i.meta["is_ood"]) == len(BANKING_SAMPLES)


def test_instructions_follow_candidate_domain() -> None:
    """質問文が、発話の出所ではなく候補群のドメインに従うことの確認。"""
    massive_pool = build("banking_in_massive")
    banking_pool = build("massive_in_banking")
    assert {i.question["instructions"] for i in massive_pool} != {
        i.question["instructions"] for i in banking_pool
    }
    assert len({i.question["instructions"] for i in massive_pool}) == 1
    assert len({i.question["instructions"] for i in banking_pool}) == 1


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_build_is_deterministic_and_seed_dependent(scenario: str) -> None:
    """同じシードで同じ項目になり、シードを変えると候補が変わることの確認。"""
    first = build(scenario)
    assert first == build(scenario)
    other = build(scenario, seeds=[1])
    assert len(first) == len(other)
    assert [i.question["criteria"] for i in first] != [
        i.question["criteria"] for i in other
    ]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_build_item_ids_are_unique(scenario: str) -> None:
    """複数シードでも、項目の識別子が重複しないことの確認。"""
    items = build(scenario, seeds=[0, 1, 2])
    ids = [i.item_id for i in items]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_build_attaches_descriptions_of_candidate_domain(scenario: str) -> None:
    """説明文が、各候補の所属ドメインの定義と一致することの確認。"""
    pool = {**MASSIVE_DESCRIPTIONS, **BANKING_DESCRIPTIONS}
    items = build(scenario)
    assert items
    for item in items:
        for name, text in item.question["criteria"].items():
            assert text == pool[name]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_build_without_descriptions_nulls_all_descriptions(scenario: str) -> None:
    """`with_descriptions=False` で説明文がすべて None になることの確認。"""
    items = build(scenario, with_descriptions=False)
    assert all(v is None for i in items for v in i.question["criteria"].values())


@pytest.mark.parametrize(
    ("scenario", "kwargs", "message"),
    [
        ("unknown", {}, "未知のシナリオ"),
        ("split", {"seeds": [0, 0]}, "重複"),
        ("split", {"num_candidates": 1}, "num_candidates"),
        ("split", {"num_candidates": 9}, "既知の意図"),
        ("banking_in_massive", {"num_candidates": 13}, "候補"),
        ("massive_in_banking", {"num_candidates": 11}, "候補"),
    ],
)
def test_build_rejects_invalid_arguments(
    scenario: str, kwargs: dict[str, Any], message: str
) -> None:
    """不正な引数が ValueError になることの確認。"""
    with pytest.raises(ValueError, match=message):
        build(scenario, **kwargs)


def test_build_rejects_intent_names_shared_between_domains() -> None:
    """両ドメインに同名の意図がある場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="same_name"):
        build_mid_ood_items(
            MASSIVE_SAMPLES,
            {**MASSIVE_DESCRIPTIONS, "same_name": "説明。"},
            BANKING_SAMPLES,
            {**BANKING_DESCRIPTIONS, "same_name": "説明。"},
            "split",
            seeds=[0],
            num_candidates=5,
            num_known=8,
        )


def test_bundled_definitions_split_into_45_and_15_without_name_overlap() -> None:
    """同梱の MASSIVE の定義 (60 意図) が 45 と 15 に分かれ、Banking77-ja と同名の意図が無いことの確認。"""
    from data.hierarchical import HierarchicalMapping
    from eval.choice.choice_items import DEFAULT_SAMPLES_PATH, load_samples

    massive = dict(HierarchicalMapping.massive().fine_criteria)
    _, banking = load_samples(DEFAULT_SAMPLES_PATH)
    assert len(massive) == 60
    assert set(massive).isdisjoint(banking)
    known, unknown = split_intents(
        list(massive), seed=0, num_known=DEFAULT_NUM_KNOWN_INTENTS
    )
    assert (len(known), len(unknown)) == (45, 15)


def test_build_rejects_sample_intent_without_description() -> None:
    """発話の意図が説明文の一覧に無い場合に ValueError になることの確認。"""
    samples = [*MASSIVE_SAMPLES, {"sample_id": "x", "state": "x。", "target": "zzz"}]
    with pytest.raises(ValueError, match="zzz"):
        build_mid_ood_items(
            samples,
            MASSIVE_DESCRIPTIONS,
            BANKING_SAMPLES,
            BANKING_DESCRIPTIONS,
            "split",
            seeds=[0],
            num_candidates=5,
            num_known=8,
        )


def test_load_massive_samples_takes_first_samples_per_intent(tmp_path: Path) -> None:
    """意図ごとに、識別子の数値順で先頭から指定件数だけ採ることの確認。"""
    path = tmp_path / "test.parquet"
    write_massive_parquet(path, [("10", 0), ("2", 0), ("3", 0), ("5", 1), ("4", 1)])
    samples, descriptions = load_massive_samples(path, per_intent=2)
    assert [s["sample_id"] for s in samples] == [
        "massive_ja_test_2",
        "massive_ja_test_3",
        "massive_ja_test_4",
        "massive_ja_test_5",
    ]
    assert [s["target"] for s in samples] == [
        "alarm_set",
        "alarm_set",
        "weather_query",
        "weather_query",
    ]
    assert samples[0]["state"] == "発話 2"
    assert set(descriptions) >= {"alarm_set", "weather_query"}
    assert all(isinstance(text, str) and text for text in descriptions.values())


def test_load_massive_samples_rejects_nonpositive_count(tmp_path: Path) -> None:
    """`per_intent` が 1 未満の場合に ValueError になることの確認。"""
    path = tmp_path / "test.parquet"
    write_massive_parquet(path, [("1", 0)])
    with pytest.raises(ValueError, match="per_intent"):
        load_massive_samples(path, per_intent=0)


def test_load_massive_samples_rejects_missing_label_names(tmp_path: Path) -> None:
    """意図の名前がメタデータに無い parquet が ValueError になることの確認。"""
    path = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"id": ["1"], "utt": ["a"], "intent": [0]}), path)
    with pytest.raises(ValueError, match="意図の名前"):
        load_massive_samples(path)


@pytest.mark.parametrize("names", [None, 5, "abc"])
def test_load_massive_samples_rejects_non_list_label_names(
    tmp_path: Path, names: Any
) -> None:
    """意図の名前が一覧でないメタデータが、TypeError ではなく ValueError になることの確認。"""
    path = tmp_path / "bad.parquet"
    features = {"intent": {"_type": "ClassLabel", "names": names}}
    metadata = {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    table = pa.table(
        {"id": ["1"], "utt": ["a"], "intent": [0]}
    ).replace_schema_metadata(metadata)
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="意図の名前"):
        load_massive_samples(path)


@pytest.mark.parametrize("label", [-1, 3, 99])
def test_load_massive_samples_rejects_out_of_range_intent_index(
    tmp_path: Path, label: int
) -> None:
    """意図の番号が名前の一覧の範囲外の場合に、IndexError ではなく ValueError になることの確認。"""
    path = tmp_path / "test.parquet"
    write_massive_parquet(path, [("1", label)])
    with pytest.raises(ValueError, match="範囲外"):
        load_massive_samples(path)


def test_load_massive_samples_rejects_intent_without_description(
    tmp_path: Path,
) -> None:
    """説明文の定義に無い意図を含む場合に ValueError になることの確認。"""
    path = tmp_path / "test.parquet"
    write_massive_parquet(path, [("1", 2)])
    with pytest.raises(ValueError, match="not_defined_intent"):
        load_massive_samples(path)


def fake_query(body: dict[str, Any]) -> tuple[int, Any]:
    """疑似の推論呼び出し。候補に `m_0` か `b_0` が有れば低いエネルギー、無ければ高いエネルギーを返す。"""
    answers: dict[str, Any] = {}
    for question_id, question in body["questions"].items():
        candidates = list(question["criteria"])
        in_dist = "m_0" in candidates or "b_0" in candidates
        answers[question_id] = {
            "type": "choice",
            "choice": candidates[0],
            "probabilities": {c: 1 / len(candidates) for c in candidates},
            "gating": {
                "route": "auto_execute",
                "is_ood": not in_dist,
                "energy": -1.0 if in_dist else 1.0,
            },
        }
    return 200, {"answers": answers}


def test_run_mid_ood_summarizes_each_scenario_separately() -> None:
    """複数のシナリオを同時に実行しても、シナリオごとに分けて集計されることの確認。"""
    items, records, summaries = run_mid_ood(
        fake_query,
        MASSIVE_SAMPLES,
        MASSIVE_DESCRIPTIONS,
        BANKING_SAMPLES,
        BANKING_DESCRIPTIONS,
        seeds=[0],
        num_candidates=5,
        num_known=8,
    )
    assert list(summaries) == list(SCENARIOS)
    assert len(items) == len(records)
    known, _ = split_intents(list(MASSIVE_DESCRIPTIONS), seed=0, num_known=8)
    known_count = sum(1 for s in MASSIVE_SAMPLES if s["target"] in known)
    assert summaries["split"].count_id == known_count
    assert summaries["split"].count_ood == len(MASSIVE_SAMPLES) - known_count
    assert summaries["massive_in_banking"].count_ood == len(MASSIVE_SAMPLES)
    assert summaries["banking_in_massive"].count_id == len(MASSIVE_SAMPLES)
    assert summaries["banking_in_massive"].count_ood == len(BANKING_SAMPLES)
    assert summaries["massive_in_banking"].count_id == len(BANKING_SAMPLES)
    assert sum(s.count_id + s.count_ood + s.failed for s in summaries.values()) == len(
        records
    )


def test_run_mid_ood_rejects_duplicate_scenarios() -> None:
    """シナリオに重複がある場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="scenarios"):
        run_mid_ood(
            fake_query,
            MASSIVE_SAMPLES,
            MASSIVE_DESCRIPTIONS,
            BANKING_SAMPLES,
            BANKING_DESCRIPTIONS,
            scenarios=("split", "split"),
            num_known=8,
        )


def test_parse_args_requires_massive_path() -> None:
    """MASSIVE の parquet の指定が必須で、既定値が定数と一致することの確認。"""
    with pytest.raises(SystemExit) as raised:
        parse_args([])
    assert raised.value.code == 2
    args = parse_args(["--massive", "test.parquet"])
    assert args.scenarios == list(SCENARIOS)
    assert args.num_known == DEFAULT_NUM_KNOWN_INTENTS
    assert args.output_dir is None


def test_main_writes_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` の指定で、項目、記録、シナリオごとの集計が保存されることの確認。"""
    massive_path = tmp_path / "test.parquet"
    write_massive_parquet(massive_path, [("1", 0), ("2", 1)])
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
    monkeypatch.setattr(ood_mid, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    assert ood_mid.main(
        [
            "--massive",
            str(massive_path),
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
    # `split` は MASSIVE の 2 件、交差の 2 シナリオは両ドメインの全発話。
    cross_count = len(BANKING_SAMPLES) + 2
    assert len(items) == len(records) == 2 + cross_count * 2
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == list(SCENARIOS)
    assert payload["banking_in_massive"]["count_id"] == 2
    assert payload["banking_in_massive"]["count_ood"] == len(BANKING_SAMPLES)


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
    massive_path = tmp_path / "test.parquet"
    write_massive_parquet(massive_path, [("1", 0), ("2", 1)])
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
    monkeypatch.setattr(ood_mid, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    assert ood_mid.main(
        [
            "--massive",
            str(massive_path),
            "--scenarios",
            "massive_in_banking",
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


def test_bundled_banking77_mid_ood_items_exclude_catch_all_intent() -> None:
    """同梱の Banking77-ja を使う Mid-OOD の候補と本来の意図に、受け皿の意図が入らないことの確認。"""
    from data.hierarchical import HierarchicalMapping
    from eval.choice.choice_items import DEFAULT_SAMPLES_PATH, load_samples

    massive = dict(HierarchicalMapping.massive().fine_criteria)
    massive_samples = [
        {"sample_id": name, "state": f"{name}。", "target": name} for name in massive
    ]
    banking_samples, banking = load_samples(DEFAULT_SAMPLES_PATH)
    for scenario in ("banking_in_massive", "massive_in_banking"):
        for item in build_mid_ood_items(
            massive_samples, massive, banking_samples, banking, scenario
        ):
            assert "other_or_unsupported" not in candidates_of(item), item.item_id
            assert item.meta["target"] != "other_or_unsupported", item.item_id


def test_main_exits_with_usage_error_when_output_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """保存先が既にある場合は、推論せずに終了コード 2 で止まる。"""

    def refuse(*_args: object) -> object:
        raise AssertionError("推論を始めてはいけません。")

    monkeypatch.setattr(ood_mid, "http_query_fn", refuse)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(SystemExit, match="保存先が既に存在します") as raised:
        ood_mid.main(
            [
                "--massive",
                str(tmp_path / "massive.parquet"),
                "--output-dir",
                str(output_dir),
            ]
        )

    assert raised.value.code == 2


def test_main_exits_with_usage_error_when_massive_is_missing(tmp_path: Path) -> None:
    """MASSIVE の parquet が無い場合は、推論せずに終了コード 2 で止まる。"""
    from eval.ood import ood_mid

    with pytest.raises(
        SystemExit, match="MASSIVE の parquet が見つかりません"
    ) as raised:
        ood_mid.main(["--massive", str(tmp_path / "missing.parquet")])

    assert raised.value.code == 2


def test_main_exits_with_usage_error_when_banking_samples_are_missing(
    tmp_path: Path,
) -> None:
    """発話の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""
    from eval.ood import ood_mid

    massive = tmp_path / "massive.parquet"
    massive.write_bytes(b"")

    with pytest.raises(SystemExit, match="発話の JSONL が見つかりません") as raised:
        ood_mid.main(
            [
                "--massive",
                str(massive),
                "--banking-samples",
                str(tmp_path / "missing.jsonl"),
            ]
        )

    assert raised.value.code == 2
