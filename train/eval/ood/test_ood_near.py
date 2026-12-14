"""Near-OOD の評価モジュールのユニットテスト。

サーバーを起動せず、評価項目の組み立てと、疑似の記録を通した集計を検証する。
"""

import json
from pathlib import Path
from typing import Any

import pytest

from eval.ood import ood_near
from eval.ood.ood_near import (
    DEFAULT_NUM_KNOWN_INTENTS,
    SCENARIOS,
    build_near_ood_items,
    format_summary,
    parse_args,
    recall_at_false_positive_rate,
    run_near_ood,
    split_intents,
    summarize_near_ood,
)

DESCRIPTIONS = {f"intent_{i}": f"説明文 {i}。" for i in range(20)}
SAMPLES = [
    {"sample_id": f"s{i}-{j}", "state": f"発話 {i}-{j}。", "target": f"intent_{i}"}
    for i in range(20)
    for j in range(2)
]


def criteria_of(item: Any) -> dict[str, str | None]:
    """評価項目の質問から、識別子と説明文の対応を取り出す。"""
    return item.question["criteria"]


def test_split_intents_partitions_all_intents() -> None:
    """既知と未知が重複せず、合わせて全意図になることの確認。"""
    known, unknown = split_intents(list(DESCRIPTIONS), seed=0, num_known=12)
    assert len(known) == 12
    assert len(unknown) == 8
    assert set(known).isdisjoint(unknown)
    assert set(known) | set(unknown) == set(DESCRIPTIONS)


def test_split_intents_is_deterministic_and_seed_dependent() -> None:
    """同じシードで同じ分割になり、シードを変えると分割が変わることの確認。"""
    first = split_intents(list(DESCRIPTIONS), seed=0, num_known=12)
    assert first == split_intents(list(DESCRIPTIONS), seed=0, num_known=12)
    assert first != split_intents(list(DESCRIPTIONS), seed=1, num_known=12)


@pytest.mark.parametrize("num_known", [0, 20, 21, -1])
def test_split_intents_rejects_out_of_range_known_count(num_known: int) -> None:
    """既知の数が 1 以上、全意図の数未満でない場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="num_known"):
        split_intents(list(DESCRIPTIONS), seed=0, num_known=num_known)


def test_default_known_count_matches_banking77_split() -> None:
    """既知の既定が 50 であることの確認 (受け皿を除く Banking77 の 76 意図を 50 と 26 に分ける)。"""
    assert DEFAULT_NUM_KNOWN_INTENTS == 50


def test_split_scenario_uses_only_known_intents_as_candidates() -> None:
    """`split` で、すべての候補が既知の意図だけから選ばれることの確認。"""
    items = build_near_ood_items(
        SAMPLES, DESCRIPTIONS, "split", seeds=[0], num_candidates=8, num_known=12
    )
    known, unknown = split_intents(list(DESCRIPTIONS), seed=0, num_known=12)
    assert len(items) == len(SAMPLES)
    for item in items:
        assert set(criteria_of(item)) <= set(known)
        assert len(criteria_of(item)) == 8
        target = item.meta["target"]
        if item.meta["is_ood"]:
            assert target in unknown
            assert item.label is None
        else:
            assert target in known
            assert item.label == target
            assert target in criteria_of(item)


def test_split_scenario_counts_follow_intent_split() -> None:
    """`split` の ID と OOD の件数が、既知と未知の意図の発話数と一致することの確認。"""
    items = build_near_ood_items(
        SAMPLES, DESCRIPTIONS, "split", seeds=[0], num_candidates=8, num_known=12
    )
    assert sum(1 for i in items if not i.meta["is_ood"]) == 12 * 2
    assert sum(1 for i in items if i.meta["is_ood"]) == 8 * 2


def test_drop_gold_scenario_pairs_id_and_ood_with_shared_distractors() -> None:
    """`drop_gold` で、同じ発話の ID と OOD が不正解の候補 7 件を共有し、OOD に正解が無いことの確認。"""
    items = build_near_ood_items(
        SAMPLES, DESCRIPTIONS, "drop_gold", seeds=[0], num_candidates=8
    )
    assert len(items) == len(SAMPLES) * 2
    by_sample: dict[str, dict[bool, Any]] = {}
    for item in items:
        by_sample.setdefault(item.meta["sample_id"], {})[item.meta["is_ood"]] = item
    for pair in by_sample.values():
        in_dist, out_dist = pair[False], pair[True]
        target = in_dist.meta["target"]
        assert target in criteria_of(in_dist)
        assert in_dist.label == target
        assert target not in criteria_of(out_dist)
        assert len(criteria_of(in_dist)) == len(criteria_of(out_dist)) == 8
        assert set(criteria_of(in_dist)) - {target} <= set(criteria_of(out_dist))
        assert in_dist.state == out_dist.state
        assert out_dist.label is None


def test_build_items_keeps_ids_unique_and_is_deterministic() -> None:
    """項目 ID が一意で、同じ入力から同じ項目が作られることの確認。"""
    for scenario in SCENARIOS:
        first = build_near_ood_items(
            SAMPLES, DESCRIPTIONS, scenario, seeds=[0, 1], num_known=12
        )
        second = build_near_ood_items(
            SAMPLES, DESCRIPTIONS, scenario, seeds=[0, 1], num_known=12
        )
        ids = [item.item_id for item in first]
        assert len(ids) == len(set(ids)), scenario
        assert first == second, scenario


def test_build_items_with_descriptions_maps_each_candidate_to_its_description() -> None:
    """既定で、各候補に対応する説明文が入ることの確認。"""
    items = build_near_ood_items(
        SAMPLES, DESCRIPTIONS, "drop_gold", seeds=[0], num_candidates=8
    )
    for item in items:
        for name, description in criteria_of(item).items():
            assert description == DESCRIPTIONS[name]


def test_build_items_without_descriptions_empties_every_description() -> None:
    """説明文を使わない条件で、識別子はそのまま、説明文がすべて `None` になることの確認。"""
    items = build_near_ood_items(
        SAMPLES, DESCRIPTIONS, "drop_gold", seeds=[0], with_descriptions=False
    )
    assert all(
        all(value is None for value in criteria_of(item).values()) for item in items
    )
    assert all(key in DESCRIPTIONS for key in criteria_of(items[0]))


def test_build_items_records_scenario_metadata() -> None:
    """`meta` に、層別と突き合わせに使う項目が入ることの確認。"""
    item = build_near_ood_items(SAMPLES, DESCRIPTIONS, "drop_gold", seeds=[3])[0]
    assert item.meta["scenario"] == "drop_gold"
    assert item.meta["seed"] == 3
    assert item.meta["domain"] == "banking77"
    assert item.meta["num_candidates"] == 8
    assert item.question["type"] == "choice"


@pytest.mark.parametrize(
    ("scenario", "num_candidates", "expected"),
    [
        pytest.param("unknown", 8, "シナリオ", id="unknown_scenario"),
        pytest.param("drop_gold", 1, "num_candidates", id="too_few_candidates"),
        pytest.param("drop_gold", 20, "不正解", id="not_enough_distractors"),
        pytest.param("split", 13, "既知", id="more_candidates_than_known"),
    ],
)
def test_build_items_rejects_invalid_input(
    scenario: str, num_candidates: int, expected: str
) -> None:
    """不正な入力で ValueError になることの確認。"""
    with pytest.raises(ValueError, match=expected):
        build_near_ood_items(
            SAMPLES,
            DESCRIPTIONS,
            scenario,
            seeds=[0],
            num_candidates=num_candidates,
            num_known=12,
        )


def test_build_items_rejects_duplicate_seeds() -> None:
    """シードに重複がある場合に、項目 ID が衝突する前に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="seeds"):
        build_near_ood_items(SAMPLES, DESCRIPTIONS, "drop_gold", seeds=[0, 0])


def test_build_items_rejects_target_without_description() -> None:
    """発話の意図が説明文の一覧に無い場合に ValueError になることの確認。"""
    samples = [{"sample_id": "x", "state": "発話。", "target": "missing_intent"}]
    with pytest.raises(ValueError, match="説明文の一覧"):
        build_near_ood_items(samples, DESCRIPTIONS, "drop_gold", seeds=[0])


@pytest.mark.parametrize(
    ("id_scores", "ood_scores", "target", "expected"),
    [
        pytest.param(
            [1.0, 2.0, 3.0, 4.0], [5.0, 6.0], 0.0, 1.0, id="perfectly_separated"
        ),
        pytest.param([1.0, 2.0, 3.0, 4.0], [0.0, 0.5], 0.0, 0.0, id="fully_overlapped"),
        pytest.param(
            [float(i) for i in range(20)],
            [10.5, 30.0],
            0.05,
            0.5,
            id="one_false_positive",
        ),
        pytest.param([1.0, 2.0], [], 0.05, None, id="no_ood"),
        pytest.param([], [1.0], 0.05, None, id="no_id"),
    ],
)
def test_recall_at_false_positive_rate(
    id_scores: list[float],
    ood_scores: list[float],
    target: float,
    expected: float | None,
) -> None:
    """ID の誤検知率が目標以下になる閾値での、OOD の再現率の確認。"""
    assert recall_at_false_positive_rate(id_scores, ood_scores, target) == expected


def test_recall_at_false_positive_rate_never_exceeds_target_with_ties() -> None:
    """同じスコアが並ぶ場合も、ID の誤検知率が目標を超えない閾値になることの確認。"""
    id_scores = [1.0] * 10
    ood_scores = [1.0, 2.0]
    assert recall_at_false_positive_rate(id_scores, ood_scores, 0.05) == 0.5


def test_recall_at_false_positive_rate_rejects_invalid_target() -> None:
    """目標の誤検知率が 0 以上 1 未満でない場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="target"):
        recall_at_false_positive_rate([1.0], [2.0], 1.0)


def make_record(
    *,
    is_ood: bool,
    energy: float | None,
    top_prob: float = 0.9,
    correct: bool = True,
    flagged: bool = False,
    status: str = "ok",
) -> dict[str, Any]:
    """集計のテスト用に、収集済みの記録を作る。"""
    if status != "ok":
        return {"status": status, "meta": {"is_ood": is_ood, "scenario": "split"}}
    rest = (1.0 - top_prob) / 3
    return {
        "status": "ok",
        "type": "choice",
        "candidates": ["a", "b", "c", "d"],
        "probabilities": [top_prob, rest, rest, rest],
        "selected": "a" if correct else "b",
        "label": None if is_ood else "a",
        "gating": None if energy is None else {"energy": energy, "is_ood": flagged},
        "is_ood": None if energy is None else flagged,
        "meta": {"is_ood": is_ood, "scenario": "split"},
    }


def test_summarize_near_ood_computes_detection_metrics() -> None:
    """AUROC、サーバー判定の再現率と誤検知率、ID の正解率が期待どおり出ることの確認。"""
    records = [
        make_record(is_ood=False, energy=-3.0, correct=True),
        make_record(is_ood=False, energy=-2.0, correct=True),
        make_record(is_ood=False, energy=-1.0, correct=False, flagged=True),
        make_record(is_ood=False, energy=-0.5, correct=True),
        make_record(is_ood=True, energy=-0.8, flagged=True),
        make_record(is_ood=True, energy=1.0, flagged=True),
        make_record(is_ood=True, energy=-2.5, flagged=False),
        make_record(is_ood=True, energy=2.0, flagged=True),
    ]
    summary = summarize_near_ood("split", records)
    assert summary.count_id == 4
    assert summary.count_ood == 4
    assert summary.failed == 0
    assert summary.id_accuracy == pytest.approx(0.75)
    # ID の 4 件 (-3, -2, -1, -0.5) と OOD の 4 件 (-0.8, 1, -2.5, 2) の組 16 のうち、
    # OOD が高い組は 12 (OOD -0.8 は 3 つ、1 と 2 は 4 つずつ、-2.5 は 1 つに勝つ)。
    assert summary.auroc_energy == pytest.approx(12 / 16)
    # 確率の最大値がすべて同じなので、順位が付かず 0.5 になる。
    assert summary.auroc_max_probability == pytest.approx(0.5)
    # 誤検知を 0 件にする閾値は ID の最大値 -0.5 で、これを超える OOD は 1 と 2 の 2 件。
    assert summary.recall_at_target_fpr == pytest.approx(0.5)
    assert summary.ood_recall == pytest.approx(0.75)
    assert summary.id_false_positive_rate == pytest.approx(0.25)


def test_summarize_near_ood_counts_failed_records_separately() -> None:
    """推論に失敗した記録が、件数にも指標にも入らず、`failed` に数えられることの確認。"""
    records = [
        make_record(is_ood=False, energy=-2.0),
        make_record(is_ood=True, energy=1.0, flagged=True),
        make_record(is_ood=True, energy=None, status="error"),
        make_record(is_ood=False, energy=None, status="blocked"),
    ]
    summary = summarize_near_ood("split", records)
    assert summary.count_id == 1
    assert summary.count_ood == 1
    assert summary.failed == 2


def test_summarize_near_ood_uses_confidence_when_energy_is_missing() -> None:
    """自由エネルギーが無い記録でも、確率の最大値による AUROC は出ることの確認。"""
    records = [
        make_record(is_ood=False, energy=None, top_prob=0.95),
        make_record(is_ood=False, energy=None, top_prob=0.9),
        make_record(is_ood=True, energy=None, top_prob=0.4),
        make_record(is_ood=True, energy=None, top_prob=0.5),
    ]
    summary = summarize_near_ood("split", records)
    assert summary.auroc_energy is None
    assert summary.auroc_max_probability == pytest.approx(1.0)
    assert summary.ood_recall is None
    assert summary.id_false_positive_rate is None


def test_summarize_near_ood_returns_none_metrics_without_ood_records() -> None:
    """OOD の記録が無い場合に、検出の指標が None になることの確認。"""
    records = [make_record(is_ood=False, energy=-2.0)]
    summary = summarize_near_ood("split", records)
    assert summary.count_ood == 0
    assert summary.auroc_energy is None
    assert summary.recall_at_target_fpr is None


def test_summarize_near_ood_rejects_empty_records() -> None:
    """記録が空の場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="記録"):
        summarize_near_ood("split", [])


def test_format_summary_lists_key_metrics() -> None:
    """整形した文字列に、シナリオ名と主要な指標が含まれることの確認。"""
    records = [
        make_record(is_ood=False, energy=-2.0),
        make_record(is_ood=True, energy=1.0, flagged=True),
    ]
    text = format_summary(summarize_near_ood("split", records))
    assert "split" in text
    assert "AUROC" in text
    assert "100.0%" in text


def fake_query(body: dict[str, Any]) -> tuple[int, Any]:
    """疑似の推論呼び出し。先頭の候補を選び、候補に `intent_0` が無ければ高いエネルギーを返す。"""
    answers: dict[str, Any] = {}
    for question_id, question in body["questions"].items():
        candidates = list(question["criteria"])
        has_gold_like = "intent_0" in candidates
        answers[question_id] = {
            "type": "choice",
            "choice": candidates[0],
            "probabilities": {c: 1 / len(candidates) for c in candidates},
            "gating": {
                "route": "auto_execute",
                "is_ood": not has_gold_like,
                "energy": -1.0 if has_gold_like else 1.0,
            },
        }
    return 200, {"answers": answers}


def test_run_near_ood_collects_through_query_and_summarizes_each_scenario() -> None:
    """疑似の推論呼び出しを通して、シナリオごとに集計できることの確認。"""
    items, records, summaries = run_near_ood(
        fake_query,
        SAMPLES,
        DESCRIPTIONS,
        scenarios=("drop_gold",),
        seeds=[0],
        num_candidates=8,
    )
    assert len(items) == len(records) == len(SAMPLES) * 2
    assert set(summaries) == {"drop_gold"}
    assert summaries["drop_gold"].count_id == len(SAMPLES)
    assert summaries["drop_gold"].count_ood == len(SAMPLES)


def test_run_near_ood_summarizes_multiple_scenarios_separately() -> None:
    """複数のシナリオを同時に実行しても、シナリオごとに分けて集計されることの確認。"""
    _, records, summaries = run_near_ood(
        fake_query, SAMPLES, DESCRIPTIONS, seeds=[0], num_known=12
    )
    assert list(summaries) == list(SCENARIOS)
    assert summaries["split"].count_id + summaries["split"].count_ood == len(SAMPLES)
    assert summaries["drop_gold"].count_id == len(SAMPLES)
    assert sum(s.count_id + s.count_ood + s.failed for s in summaries.values()) == len(
        records
    )


def test_run_near_ood_rejects_duplicate_scenarios() -> None:
    """シナリオに重複がある場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="scenarios"):
        run_near_ood(
            fake_query,
            SAMPLES,
            DESCRIPTIONS,
            scenarios=("split", "split"),
            num_known=12,
        )


def test_parse_args_defaults() -> None:
    """引数の既定値の確認。"""
    args = parse_args([])
    assert args.scenarios == list(SCENARIOS)
    assert args.num_known == DEFAULT_NUM_KNOWN_INTENTS
    assert args.output_dir is None


def test_main_writes_items_records_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` の指定で、項目、記録、シナリオごとの集計が保存されることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        "".join(
            json.dumps(
                {**sample, "intent_description": DESCRIPTIONS[sample["target"]]},
                ensure_ascii=False,
            )
            + "\n"
            for sample in SAMPLES
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ood_near, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    assert ood_near.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--num-known",
            "12",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    items = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    records = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    # `split` は 1 発話に 1 件、`drop_gold` は ID と OOD の 2 件。
    assert len(items) == len(records) == len(SAMPLES) * 3
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == list(SCENARIOS)
    assert payload["drop_gold"]["count_id"] == len(SAMPLES)
    assert payload["drop_gold"]["count_ood"] == len(SAMPLES)


def test_bundled_banking77_ood_items_exclude_catch_all_intent() -> None:
    """同梱の Banking77-ja で作る Near-OOD の候補と本来の意図に、受け皿の意図が入らないことの確認。"""
    from eval.choice.choice_items import DEFAULT_SAMPLES_PATH, load_samples

    samples, descriptions = load_samples(DEFAULT_SAMPLES_PATH)
    for scenario in SCENARIOS:
        for item in build_near_ood_items(samples, descriptions, scenario):
            assert "other_or_unsupported" not in criteria_of(item), item.item_id
            assert item.meta["target"] != "other_or_unsupported", item.item_id


def test_bundled_banking77_samples_cover_76_intents() -> None:
    """同梱の Banking77-ja で、既定の分割が 50 と 26 の意図になることの確認。"""
    from eval.choice.choice_items import DEFAULT_SAMPLES_PATH, load_samples

    samples, descriptions = load_samples(DEFAULT_SAMPLES_PATH)
    assert len(descriptions) == 76
    known, unknown = split_intents(list(descriptions), seed=0)
    assert (len(known), len(unknown)) == (50, 26)
    items = build_near_ood_items(samples, descriptions, "split", seeds=[0])
    assert len(items) == len(samples)


@pytest.mark.parametrize(
    ("options", "expected"), [([], False), (["--include-catch-all"], True)]
)
def test_main_includes_catch_all_intent_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool,
) -> None:
    """`--include-catch-all` の指定がある場合だけ、受け皿の意図が候補に入ることの確認。"""
    descriptions = {**DESCRIPTIONS, "other_or_unsupported": "その他。"}
    samples = [
        *SAMPLES,
        {"sample_id": "other", "state": "その他。", "target": "other_or_unsupported"},
    ]
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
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
    monkeypatch.setattr(ood_near, "http_query_fn", lambda *_: fake_query)
    output_dir = tmp_path / "out"
    assert ood_near.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--num-known",
            "12",
            "--output-dir",
            str(output_dir),
            *options,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    assert (
        any("other_or_unsupported" in item["question"]["criteria"] for item in items)
        is expected
    )
    assert len(items) == (len(SAMPLES) + int(expected)) * 3


def test_main_exits_with_usage_error_when_output_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """保存先が既にある場合は、推論せずに終了コード 2 で止まる。"""

    def refuse(*_args: object) -> object:
        raise AssertionError("推論を始めてはいけません。")

    monkeypatch.setattr(ood_near, "http_query_fn", refuse)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(SystemExit, match="保存先が既に存在します") as raised:
        ood_near.main(["--output-dir", str(output_dir)])

    assert raised.value.code == 2


def test_main_exits_with_usage_error_when_samples_are_missing(tmp_path: Path) -> None:
    """発話の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""
    from eval.ood import ood_near

    with pytest.raises(SystemExit, match="発話の JSONL が見つかりません") as raised:
        ood_near.main(["--samples", str(tmp_path / "missing.jsonl")])

    assert raised.value.code == 2
