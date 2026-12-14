"""Choice の診断用評価モジュールのユニットテスト。

サーバーを起動せず、疑似の推論呼び出し関数を通した集計、順序の入れ替えの診断、コマンドを検証する。
質問の組み立ては `test_choice_items.py` で検証する。
"""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from eval.choice import choice_diagnostic
from eval.choice.choice_diagnostic import (
    SWEEP_CANDIDATE_COUNTS,
    PermutationSummary,
    build_permutation_items,
    format_key_style_summaries,
    format_permutation_summary,
    format_summaries,
    group_by_candidate_count,
    parse_args,
    run_permutation_diagnostic,
    summarize_by_key_style,
    summarize_condition,
    summarize_permutation,
    summarize_records,
)
from eval.choice.choice_items import (
    CONDITIONS,
    build_diagnostic_items,
    load_samples,
)
from eval.choice.choice_keysets import BANKING77_INTENTS, KEY_STYLES
from eval.harness.collect_model_outputs import collect_outputs

DESCRIPTIONS = {f"intent_{i}": f"説明文 {i}。" for i in range(12)}
SAMPLES = [
    {"sample_id": f"s{i}", "state": f"発話 {i}。", "target": f"intent_{i}"}
    for i in range(6)
]


def make_record(
    condition: str,
    correct: bool,
    confidence: float = 0.8,
    route: str = "fallback",
    gold_empty: bool | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    """集計の入力に使う、疑似の記録を作る。"""
    meta: dict[str, Any] = {"condition": condition}
    if gold_empty is not None:
        meta["gold_empty"] = gold_empty
    if status != "ok":
        return {"status": status, "label": "a", "meta": meta}
    return {
        "status": "ok",
        "label": "a",
        "selected": "a" if correct else "b",
        "probabilities": [confidence, 1.0 - confidence],
        "route": route,
        "meta": meta,
    }


def test_summarize_condition_computes_accuracy_confidence_and_routes() -> None:
    """正解率、平均確率、route の件数の確認。"""
    records = [
        make_record("full", True, 0.9, "auto_execute"),
        make_record("full", True, 0.7),
        make_record("full", False, 0.6),
        make_record("full", True, 0.8),
    ]
    summary = summarize_condition("full", records)
    assert summary.count == 4
    assert summary.failed == 0
    assert summary.accuracy == pytest.approx(0.75)
    assert summary.mean_confidence == pytest.approx(0.75)
    assert summary.routes == {"auto_execute": 1, "fallback": 3}
    assert summary.count_gold_empty is None


def test_summarize_condition_ece_is_zero_when_calibrated() -> None:
    """確信度が正解率と一致するとき ECE が 0 になることの確認。"""
    # 同じ確信度は入力順でビンに分かれるため、正解と不正解を交互に並べて各ビンを 0.5 にする。
    records = [make_record("full", i % 2 == 0, 0.5) for i in range(20)]
    assert summarize_condition("full", records).ece == pytest.approx(0.0)


def test_summarize_condition_ece_equals_gap_when_overconfident() -> None:
    """確信度 1.0 で正解率 0.5 のとき、ECE が差の 0.5 になることの確認。"""
    records = [make_record("full", True, 1.0), make_record("full", False, 1.0)]
    assert summarize_condition("full", records).ece == pytest.approx(0.5)


def test_summarize_condition_counts_failures_separately() -> None:
    """失敗した記録が `failed` に数えられ、他の集計から外れることの確認。"""
    records = [
        make_record("full", True),
        make_record("full", False),
        make_record("full", False, status="error"),
    ]
    summary = summarize_condition("full", records)
    assert (summary.count, summary.failed) == (2, 1)
    assert summary.accuracy == pytest.approx(0.5)


def test_summarize_condition_rejects_all_failed() -> None:
    """成功した記録が無い場合に、失敗例を含む ValueError になることの確認。"""
    failed = {
        **make_record("full", True, status="error"),
        "detail": "応答の解析に失敗: KeyError('type')",
    }
    with pytest.raises(ValueError, match="KeyError"):
        summarize_condition("full", [failed])


def test_summarize_half_splits_by_gold_empty() -> None:
    """`half` で、正解の説明文が空欄かどうかで正解率が分かれることの確認。"""
    records = [
        make_record("half", False, gold_empty=True),
        make_record("half", False, gold_empty=True),
        make_record("half", True, gold_empty=True),
        make_record("half", True, gold_empty=False),
        make_record("half", True, gold_empty=False),
    ]
    summary = summarize_condition("half", records)
    assert summary.count_gold_empty == 3
    assert summary.accuracy_gold_empty == pytest.approx(1 / 3)
    assert summary.count_gold_filled == 2
    assert summary.accuracy_gold_filled == pytest.approx(1.0)


def test_format_summaries_shows_half_rows_split_by_gold_empty() -> None:
    """`half` の表示に、正解の説明文が空の行と有る行が、件数と正解率つきで出ることの確認。"""
    records = [
        make_record("half", False, gold_empty=True),
        make_record("half", True, gold_empty=True),
        make_record("half", True, gold_empty=False),
    ]
    lines = format_summaries(summarize_records(records)).splitlines()

    empty = next(line for line in lines if "正解の説明文が空" in line)
    filled = next(line for line in lines if "正解の説明文が有る" in line)
    assert empty.split()[1:] == ["2", "50.0%"]
    assert filled.split()[1:] == ["1", "100.0%"]


def test_summarize_half_without_empty_gold_gives_none_accuracy() -> None:
    """`half` で該当する記録が無い側の正解率が `None` になることの確認。"""
    summary = summarize_condition("half", [make_record("half", True, gold_empty=False)])
    assert summary.count_gold_empty == 0
    assert summary.accuracy_gold_empty is None


def test_summarize_records_orders_by_condition_and_skips_missing() -> None:
    """条件の定義順に並び、記録の無い条件が含まれないことの確認。"""
    records = [make_record("symbol_none", True), make_record("full", True)]
    assert list(summarize_records(records)) == ["full", "symbol_none"]


def make_server(
    pick: str = "gold",
) -> Any:
    """候補の先頭か、正解のどちらかを選ぶ疑似の推論呼び出し関数を作る。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = list(question["criteria"])
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {name: 1.0 / len(names) for name in names},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_summarize_records_rejects_mixed_key_styles() -> None:
    """複数の `key_style` が混ざった記録を `summarize_records` に渡すと ValueError になることの確認。"""
    records = [
        {
            **make_record("none", True),
            "meta": {"condition": "none", "key_style": "snake_case"},
        },
        {
            **make_record("none", False),
            "meta": {"condition": "none", "key_style": "camel_case"},
        },
    ]
    with pytest.raises(ValueError, match="key_style"):
        summarize_records(records)


def test_summarize_by_key_style_orders_styles_and_formats_output() -> None:
    """`summarize_by_key_style` が形式順に集計し、見出し付きで表を整形できることの確認。"""
    records = [
        {
            **make_record("none", False),
            "meta": {"condition": "none", "key_style": "ja_short"},
        },
        {
            **make_record("none", True),
            "meta": {"condition": "none", "key_style": "snake_case"},
        },
        {
            **make_record("half", True, gold_empty=False),
            "meta": {
                "condition": "half",
                "key_style": "snake_case",
                "gold_empty": False,
            },
        },
    ]
    summaries = summarize_by_key_style(records)
    assert list(summaries) == ["snake_case", "ja_short"]
    assert summaries["snake_case"]["none"].accuracy == pytest.approx(1.0)
    assert summaries["ja_short"]["none"].accuracy == pytest.approx(0.0)
    formatted = format_key_style_summaries(summaries)
    assert "[snake_case]" in formatted
    assert "[ja_short]" in formatted


def test_parse_args_accepts_key_styles() -> None:
    """CLI 引数 `--key-styles` が解析できることの確認。"""
    default_args = parse_args([])
    assert default_args.key_styles is None
    custom_args = parse_args(
        ["--key-styles", *KEY_STYLES, "--conditions", "none", "half"]
    )
    assert custom_args.key_styles == list(KEY_STYLES)
    assert custom_args.conditions == ["none", "half"]


def test_group_by_candidate_count_sorts_and_summarize_rejects_mixed() -> None:
    """記録が候補数ごとに昇順で分かれ、混在のまま集計すると失敗することの確認。"""

    def record(k: int) -> dict[str, Any]:
        return {
            "status": "ok",
            "selected": "a",
            "label": "a",
            "probabilities": [0.9, 0.1],
            "route": "accept",
            "meta": {"condition": "full", "num_candidates": k},
        }

    records = [record(16), record(8), record(16)]
    grouped = group_by_candidate_count(records)
    assert list(grouped) == [8, 16]
    assert [len(v) for v in grouped.values()] == [1, 2]
    with pytest.raises(ValueError, match="候補数"):
        summarize_records(records)
    assert summarize_records(grouped[16])["full"].count == 2


def test_group_by_candidate_count_rejects_record_without_count() -> None:
    """候補数の無い記録があると失敗することの確認。"""
    with pytest.raises(ValueError, match="num_candidates"):
        group_by_candidate_count([{"meta": {}}])


def test_parse_args_accepts_candidate_counts() -> None:
    """`--candidate-counts` が整数の並びとして読まれることの確認。"""
    args = parse_args(["--candidate-counts", "8", "16", "32"])
    assert args.candidate_counts == [8, 16, 32]
    assert parse_args([]).candidate_counts is None


def test_group_by_candidate_count_returns_empty_for_no_records() -> None:
    """記録が無いとき、空の対応が返ることの確認。"""
    assert group_by_candidate_count([]) == {}


def test_summarize_records_rejects_mixed_presence_of_candidate_count() -> None:
    """候補数を持つ記録と持たない記録が混在すると失敗することの確認。"""
    base = {
        "status": "ok",
        "selected": "a",
        "label": "a",
        "probabilities": [0.9, 0.1],
        "route": "accept",
    }
    records = [
        {**base, "meta": {"condition": "full", "num_candidates": 8}},
        {**base, "meta": {"condition": "full"}},
    ]
    with pytest.raises(ValueError, match="混在"):
        summarize_records(records)


def test_summarize_by_key_style_rejects_mixed_candidate_counts() -> None:
    """K が混在した記録を識別子形式別に集計すると失敗することの確認。"""
    items = build_diagnostic_items(
        SAMPLES[:1],
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=[4, 8],
        key_styles=["snake_case"],
    )
    assert [item.item_id for item in items] == [
        "k4-snake_case-none-0-0",
        "k8-snake_case-none-0-0",
    ]
    records = list(collect_outputs(make_server(), items, batch_size=1))
    with pytest.raises(ValueError, match="候補数"):
        summarize_by_key_style(records)


def _write_samples(path: Path) -> None:
    """Banking77 の意図 12 件を 1 発話ずつ持つ疑似の発話の JSONL を書き出す。"""
    rows = [
        {
            "sample_id": f"s{i}",
            "state": f"発話 {i}。",
            "target": intent,
            "intent_description": f"説明文 {i}。",
        }
        for i, intent in enumerate(list(BANKING77_INTENTS)[:12])
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_main_with_candidate_counts_prints_sections_and_writes_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--candidate-counts` 指定で K ごとの節が表示され、`summary.json` が K 別になることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "half",
            "--candidate-counts",
            "4",
            "8",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "[K=4]" in out
    assert "[K=8]" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["K=4", "K=8"]
    assert list(payload["K=4"]) == ["none", "half"]
    assert payload["K=8"]["none"]["count"] == 12
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12 * 2 * 2


def test_main_with_candidate_counts_and_key_styles_nests_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--candidate-counts` と `--key-styles` の併用で、K、識別子形式、条件の順に入れ子になることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--candidate-counts",
            "4",
            "8",
            "--key-styles",
            "snake_case",
            "camel_case",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "[K=4]" in out
    assert "[camel_case]" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["K=4", "K=8"]
    assert list(payload["K=8"]) == ["snake_case", "camel_case"]
    assert list(payload["K=8"]["camel_case"]) == ["none"]
    ids = [
        json.loads(line)["id"]
        for line in (output_dir / "items.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "k4-snake_case-none-0-0" in ids
    assert len(set(ids)) == len(ids) == 2 * 2 * 12


def test_main_without_candidate_counts_keeps_flat_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--candidate-counts` を省略したとき、`summary.json` が従来どおり条件別の平坦な形であることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(payload) == ["none"]


def test_banking77_benchmark_builds_all_conditions_for_sweep_candidate_counts() -> None:
    """実データの Banking77-ja から、全条件で K=8、16、32 の質問が重複なく作れることの確認。"""
    benchmark_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "benchmarks"
        / "banking77_ja_test.jsonl"
    )
    samples, descriptions = load_samples(benchmark_path)
    items = build_diagnostic_items(
        samples,
        descriptions,
        seeds=[0],
        conditions=CONDITIONS,
        num_candidates=SWEEP_CANDIDATE_COUNTS,
    )
    assert len(items) == len(SWEEP_CANDIDATE_COUNTS) * len(samples) * len(CONDITIONS)
    assert len({item.item_id for item in items}) == len(items)
    for item in items:
        assert len(item.question["criteria"]) == item.meta["num_candidates"]
        assert item.label in item.question["criteria"]


# --- 候補の順序を入れ替えたときの確率の変動 ---


def make_permutation_record(
    base_id: str,
    permutation_index: int,
    probabilities: dict[str, float],
    *,
    label: str = "a",
    selected: str | None = None,
) -> dict[str, Any]:
    """順序入れ替えの集計用に、並びを保った記録を作る。"""
    names = list(probabilities)
    return {
        "id": f"perm{permutation_index}-{base_id}",
        "status": "ok",
        "candidates": names,
        "probabilities": [probabilities[n] for n in names],
        "selected": selected or max(probabilities, key=lambda n: probabilities[n]),
        "label": label,
        "meta": {"base_id": base_id, "permutation_index": permutation_index},
    }


def test_build_permutation_items_keeps_candidates_and_label() -> None:
    """並べ替えても、候補の集合、説明文の対応、正解が変わらないことの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["half"])
    items = build_permutation_items(base, num_permutations=3)
    assert len(items) == len(base) * 3
    by_id = {item.item_id: item for item in base}
    for item in items:
        origin = by_id[item.meta["base_id"]]
        assert item.question["criteria"] == origin.question["criteria"]
        assert set(item.question["criteria"]) == set(origin.question["criteria"])
        assert item.label == origin.label
        assert item.state == origin.state
        assert item.meta["condition"] == "half"


def test_build_permutation_items_gives_distinct_orders_per_base() -> None:
    """同じ元の質問から作る並びが、互いに異なり、元の並びとも異なることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    items = build_permutation_items(base, num_permutations=3)
    for origin in base:
        orders = [
            tuple(item.question["criteria"])
            for item in items
            if item.meta["base_id"] == origin.item_id
        ]
        assert len(set(orders)) == 3, origin.item_id
        assert tuple(origin.question["criteria"]) not in orders, origin.item_id


def test_build_permutation_items_is_deterministic() -> None:
    """同じ入力から同じ並びが作られ、`item_id` が一意であることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    first = build_permutation_items(base, num_permutations=2)
    second = build_permutation_items(base, num_permutations=2)
    assert [list(i.question["criteria"]) for i in first] == [
        list(i.question["criteria"]) for i in second
    ]
    assert len({i.item_id for i in first}) == len(first)


@pytest.mark.parametrize(
    ("num_permutations", "num_candidates", "expected"),
    [
        pytest.param(0, 8, "num_permutations", id="permutations_zero"),
        pytest.param(1, 1, "候補", id="single_candidate"),
        pytest.param(3, 2, "並べ", id="more_than_possible_orders"),
    ],
)
def test_build_permutation_items_rejects_invalid(
    num_permutations: int, num_candidates: int, expected: str
) -> None:
    """並べ替えの数が不正、または作れる並びの数を超える場合に ValueError になることの確認。"""
    base = build_diagnostic_items(
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=max(num_candidates, 2),
    )
    if num_candidates < 2:
        base = [
            replace(base[0], question={**base[0].question, "criteria": {"a": None}})
        ]
    with pytest.raises(ValueError, match=expected):
        build_permutation_items(base, num_permutations=num_permutations)


def test_summarize_permutation_invariant_probabilities() -> None:
    """順序が違っても確率が候補に追従する場合に、変動が 0 になることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.7, "b": 0.2, "c": 0.1}),
        make_permutation_record("q", 1, {"c": 0.1, "a": 0.7, "b": 0.2}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.mean_delta == pytest.approx(0.0)
    assert summary.max_delta == pytest.approx(0.0)
    assert summary.argmax_flip_rate == 0.0
    assert summary.within_threshold_rate == 1.0
    assert summary.passed is True


def test_summarize_permutation_averages_over_all_candidates() -> None:
    """平均が、全質問・全候補の差の平均であり、最大が質問内の最大差の最大であることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.70, "b": 0.20, "c": 0.10}),
        make_permutation_record("q", 1, {"c": 0.12, "a": 0.64, "b": 0.24}),
        make_permutation_record("r", 0, {"a": 0.5, "b": 0.5}),
        make_permutation_record("r", 1, {"b": 0.5, "a": 0.5}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 2
    assert summary.mean_delta == pytest.approx((0.06 + 0.04 + 0.02) / 5)
    assert summary.max_delta == pytest.approx(0.06)
    assert summary.within_threshold_rate == 0.5
    assert summary.passed is False


def test_summarize_permutation_compares_each_permutation_with_original() -> None:
    """入れ替えた並びが複数あるとき、それぞれを元の並びと比べることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.6, "b": 0.4}),
        make_permutation_record("q", 1, {"b": 0.4, "a": 0.6}),
        make_permutation_record("q", 2, {"b": 0.3, "a": 0.7}),
    ]
    summary = summarize_permutation(records)
    # 差は、並び 1 が (0, 0)、並び 2 が (0.1, 0.1)。入れ替えた並び同士は比べない。
    assert summary.mean_delta == pytest.approx(0.2 / 4)
    assert summary.max_delta == pytest.approx(0.1)


def test_summarize_permutation_passes_on_mean_even_if_max_is_large() -> None:
    """一部の候補だけ大きく動いても、平均が許容値以下なら合格になることの確認。"""
    names = [f"c{i}" for i in range(20)]
    base = {n: 0.05 for n in names}
    moved = {**base, "c0": 0.10, "c1": 0.0}
    records = [
        make_permutation_record("q", 0, base),
        make_permutation_record("q", 1, moved),
    ]
    summary = summarize_permutation(records)
    assert summary.max_delta == pytest.approx(0.05)
    assert summary.mean_delta == pytest.approx(0.10 / 20)
    assert summary.passed is True


def test_summarize_permutation_uses_given_tolerance() -> None:
    """許容値の引数が、合否の判定に使われることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.6, "b": 0.4}),
        make_permutation_record("q", 1, {"b": 0.38, "a": 0.62}),
    ]
    assert summarize_permutation(records, tolerance=0.01).passed is False
    assert summarize_permutation(records, tolerance=0.05).passed is True


def test_summarize_permutation_counts_argmax_flip() -> None:
    """並びによって選んだ候補が変わる質問が、反転として数えられることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.55, "b": 0.45}),
        make_permutation_record("q", 1, {"b": 0.56, "a": 0.44}),
    ]
    summary = summarize_permutation(records)
    assert summary.argmax_flip_rate == 1.0
    assert summary.accuracy_range == pytest.approx(1.0)


def test_summarize_permutation_skips_incomplete_groups_and_failures() -> None:
    """失敗した記録を含む質問は集計から外し、`failed` に数えることの確認。"""
    failed = {
        **make_permutation_record("q", 1, {"a": 0.5, "b": 0.5}),
        "status": "error",
    }
    records = [
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
        failed,
        make_permutation_record("r", 0, {"a": 0.9, "b": 0.1}),
        make_permutation_record("r", 1, {"b": 0.1, "a": 0.9}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.failed_questions == 1


def test_summarize_permutation_skips_group_without_original() -> None:
    """元の並びの記録が無い質問を、集計から外すことの確認。"""
    records = [
        make_permutation_record("q", 1, {"a": 0.5, "b": 0.5}),
        make_permutation_record("q", 2, {"b": 0.5, "a": 0.5}),
        make_permutation_record("r", 0, {"a": 0.9, "b": 0.1}),
        make_permutation_record("r", 1, {"b": 0.1, "a": 0.9}),
    ]
    summary = summarize_permutation(records)
    assert summary.count_questions == 1
    assert summary.failed_questions == 1


def test_summarize_permutation_raises_without_usable_groups() -> None:
    """集計できる質問が無い場合に ValueError になることの確認。"""
    with pytest.raises(ValueError, match="並べ替え"):
        summarize_permutation([make_permutation_record("q", 0, {"a": 1.0})])


def test_run_permutation_diagnostic_with_fake_server() -> None:
    """順序に依らない疑似サーバーで、変動 0 と合格が出ることの確認。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = sorted(question["criteria"])
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {n: 1.0 / len(names) for n in names},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    _, records, summary = run_permutation_diagnostic(
        query, SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"], num_permutations=2
    )
    assert len(records) == len(SAMPLES) * 3
    assert summary.max_delta == pytest.approx(0.0)
    assert summary.passed is True


def test_parse_args_accepts_permutations() -> None:
    """`--permutations` が整数として解析され、省略時は `None` になることの確認。"""
    assert parse_args(["--permutations", "4"]).permutations == 4
    assert parse_args([]).permutations is None


# --- 順序入れ替えの診断: 異常入力、結合、表示、CLI ---


def make_position_biased_server(failing_marker: str | None = None) -> Any:
    """先頭の候補に確率を寄せる疑似サーバーを作る。`failing_marker` を含む発話は 500 を返す。"""

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        if failing_marker is not None and failing_marker in json.dumps(
            payload, ensure_ascii=False
        ):
            return 500, {"error": {"code": "internal", "message": "失敗"}}
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            names = list(question["criteria"])
            rest = 0.4 / (len(names) - 1)
            answers[key] = {
                "type": "choice",
                "choice": names[0],
                "probabilities": {
                    name: (0.6 if index == 0 else rest)
                    for index, name in enumerate(names)
                },
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_summarize_permutation_raises_for_records_without_permutation_meta() -> None:
    """並べ替えの情報を持たない記録を渡したときに、専用の ValueError になることの確認。"""
    record = make_record("full", True)
    with pytest.raises(ValueError, match="base_id"):
        summarize_permutation([record])


def test_summarize_permutation_raises_for_duplicated_original() -> None:
    """同じ質問に元の並びの記録が複数ある場合に ValueError になることの確認。"""
    records = [
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
        make_permutation_record("q", 0, {"a": 0.5, "b": 0.5}),
    ]
    with pytest.raises(ValueError, match="元の並び"):
        summarize_permutation(records)


def test_build_permutation_items_rejects_duplicated_item_id() -> None:
    """元の質問の `item_id` が重複している場合に ValueError になることの確認。"""
    base = build_diagnostic_items(SAMPLES, DESCRIPTIONS, seeds=[0], conditions=["full"])
    with pytest.raises(ValueError, match="重複"):
        build_permutation_items([base[0], base[0]], num_permutations=1)


def test_run_permutation_diagnostic_detects_position_bias() -> None:
    """位置に依存するサーバーで、不合格、変動の大きさ、選択の反転が出ることの確認。"""
    _, _, summary = run_permutation_diagnostic(
        make_position_biased_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["full"],
        num_candidates=4,
        num_permutations=2,
    )
    assert summary.passed is False
    assert summary.mean_delta > summary.tolerance
    assert summary.argmax_flip_rate > 0.0
    assert summary.within_threshold_rate < 1.0


def test_run_permutation_diagnostic_passes_tolerance_through() -> None:
    """`tolerance` を大きくすると、同じ記録でも合格になることの確認。"""
    kwargs: dict[str, Any] = {
        "seeds": [0],
        "conditions": ["full"],
        "num_candidates": 4,
        "num_permutations": 2,
    }
    strict = run_permutation_diagnostic(
        make_position_biased_server(), SAMPLES, DESCRIPTIONS, **kwargs
    )[2]
    loose = run_permutation_diagnostic(
        make_position_biased_server(), SAMPLES, DESCRIPTIONS, tolerance=1.0, **kwargs
    )[2]
    assert strict.passed is False
    assert loose.passed is True
    assert loose.tolerance == 1.0


def test_run_permutation_diagnostic_counts_failed_questions() -> None:
    """推論に失敗した質問が、集計から外れて `failed_questions` に数えられることの確認。"""
    _, _, summary = run_permutation_diagnostic(
        make_position_biased_server(failing_marker="発話 0。"),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["full"],
        num_candidates=4,
        num_permutations=1,
    )
    assert summary.failed_questions == 1
    assert summary.count_questions == len(SAMPLES) - 1


def test_run_permutation_diagnostic_with_candidate_counts_and_key_styles() -> None:
    """候補数の並びと識別子形式を渡しても、質問が衝突せず全件が集計されることの確認。"""
    items, records, summary = run_permutation_diagnostic(
        make_position_biased_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=[4, 6],
        num_permutations=1,
        key_styles=["snake_case"],
    )
    assert len({item.item_id for item in items}) == len(items) == len(SAMPLES) * 2 * 2
    assert len(records) == len(items)
    assert summary.count_questions == len(SAMPLES) * 2


@pytest.mark.parametrize(
    ("passed", "expected", "unexpected"),
    [
        pytest.param(True, "合格", "不合格", id="passed"),
        pytest.param(False, "不合格", None, id="failed"),
    ],
)
def test_format_permutation_summary_shows_verdict(
    passed: bool, expected: str, unexpected: str | None
) -> None:
    """合否の表示が切り替わり、平均と最大が百分率で出ることの確認。"""
    summary = PermutationSummary(
        count_questions=10,
        failed_questions=2,
        tolerance=0.0065,
        mean_delta=0.0042,
        max_delta=0.05,
        within_threshold_rate=0.9,
        argmax_flip_rate=0.1,
        accuracy_range=0.02,
        passed=passed,
    )
    text = format_permutation_summary(summary)
    assert expected in text
    if unexpected is not None:
        assert unexpected not in text
    assert "0.420%" in text
    assert "5.000%" in text
    assert "質問数 10" in text
    assert "90.0%" in text


def test_main_with_permutations_prints_summary_and_saves_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--permutations` 指定で集計が表示され、3 種類の保存物が作られることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    monkeypatch.setattr(
        choice_diagnostic, "http_query_fn", lambda *_: make_position_biased_server()
    )
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--permutations",
            "2",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "不合格" in out
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["count_questions"] == 12
    assert payload["passed"] is False
    items = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    records = (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(items) == len(records) == 12 * 3
    first_meta = json.loads(items[0])["meta"]
    assert first_meta["base_id"] == "none-0-0"
    assert first_meta["permutation_index"] == 0


def test_main_with_permutations_refuses_existing_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """保存先が既に存在する場合に、推論せず終了することの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    with pytest.raises(SystemExit) as raised:
        choice_diagnostic.main(
            ["--samples", str(samples_path), "--permutations", "1",
             "--output-dir", str(output_dir)]
        )  # fmt: skip
    assert raised.value.code == 2


# --- 空欄の候補の書き方 ---


def test_run_permutation_diagnostic_applies_blank_style_to_all_orders() -> None:
    """元の並びと入れ替えた並びの両方に、指定した書き方が適用されることの確認。"""
    items, _, _ = run_permutation_diagnostic(
        make_server(),
        SAMPLES,
        DESCRIPTIONS,
        seeds=[0],
        conditions=["none"],
        num_candidates=4,
        num_permutations=2,
        blank_style="split",
    )
    assert len(items) == len(SAMPLES) * 3
    for item in items:
        assert item.meta["blank_style"] == "split"
        assert all(
            value == key.replace("_", " ")
            for key, value in item.question["criteria"].items()
        )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param([], "identifier", id="default"),
        pytest.param(["--blank-style", "identifier"], "identifier", id="identifier"),
        pytest.param(["--blank-style", "split"], "split", id="split"),
        pytest.param(["--blank-style", "placeholder"], "placeholder", id="placeholder"),
    ],
)
def test_parse_args_accepts_blank_style(argv: list[str], expected: str) -> None:
    """`--blank-style` の既定値と指定値の確認。"""
    assert parse_args(argv).blank_style == expected


def test_parse_args_rejects_unknown_blank_style(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """未知の書き方を指定した場合に、選択肢の誤りとして終了することの確認。"""
    with pytest.raises(SystemExit) as raised:
        parse_args(["--blank-style", "mystery"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("style_args", "recorded_style", "render"),
    [
        pytest.param([], None, lambda _key: None, id="default"),
        pytest.param(
            ["--blank-style", "split"],
            "split",
            lambda key: key.replace("_", " "),
            id="split",
        ),
        pytest.param(
            ["--blank-style", "placeholder"],
            "placeholder",
            lambda key: f"{key} (説明なし)",
            id="placeholder",
        ),
    ],
)
@pytest.mark.parametrize(
    "extra_args",
    [
        pytest.param([], id="single"),
        pytest.param(["--permutations", "2"], id="permutations"),
    ],
)
def test_main_applies_blank_style_to_saved_and_sent_questions(
    extra_args: list[str],
    style_args: list[str],
    recorded_style: str | None,
    render: Callable[[str], str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--blank-style` の指定と省略が、送る質問と保存する質問の両方に反映されることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples(samples_path)
    server = make_server()
    sent: list[dict[str, str | None]] = []

    def recording_query(payload: dict[str, Any]) -> tuple[int, Any]:
        sent.extend(question["criteria"] for question in payload["questions"].values())
        return server(payload)

    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: recording_query)
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "none",
            "--num-candidates",
            "4",
            "--output-dir",
            str(output_dir),
            *style_args,
            *extra_args,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert rows
    assert sent == [row["question"]["criteria"] for row in rows]
    for row in rows:
        assert row["meta"].get("blank_style") == recorded_style
        criteria = row["question"]["criteria"]
        assert criteria == {key: render(key) for key in criteria}


# --- 受け皿の意図の除外 ---


def _write_samples_with_catch_all(path: Path) -> None:
    """通常の意図 12 件と受け皿の意図を、1 発話ずつ持つ疑似の発話の JSONL を書き出す。"""
    intents = [*list(BANKING77_INTENTS)[:12], "other_or_unsupported"]
    rows = [
        {
            "sample_id": f"s{i}",
            "state": f"発話 {i}。",
            "target": intent,
            "intent_description": f"説明文 {i}。",
        }
        for i, intent in enumerate(intents)
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("options", "expected"), [([], False), (["--include-catch-all"], True)]
)
@pytest.mark.parametrize("mode", [[], ["--permutations", "1"]])
def test_main_includes_catch_all_intent_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool,
    mode: list[str],
) -> None:
    """`--include-catch-all` の指定がある場合だけ、受け皿の意図の発話と候補が加わることの確認。"""
    samples_path = tmp_path / "samples.jsonl"
    _write_samples_with_catch_all(samples_path)
    monkeypatch.setattr(choice_diagnostic, "http_query_fn", lambda *_: make_server())
    output_dir = tmp_path / "out"
    assert choice_diagnostic.main(
        [
            "--samples",
            str(samples_path),
            "--seeds",
            "0",
            "--conditions",
            "full",
            "--output-dir",
            str(output_dir),
            *mode,
            *options,
        ]
    ) == 0  # fmt: skip
    lines = (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines]
    candidates = [set(item["question"]["criteria"]) for item in items]
    assert any("other_or_unsupported" in c for c in candidates) is expected
    # 順序の入れ替えを測る場合は、1 発話につき元の並びと入れ替えた並びの 2 件になる。
    assert len(items) == (12 + int(expected)) * (2 if mode else 1)
    assert any(item["meta"]["sample_id"] == "s12" for item in items) is expected


def test_main_exits_with_usage_error_when_samples_are_missing(tmp_path: Path) -> None:
    """発話の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""
    from eval.choice import choice_diagnostic

    with pytest.raises(SystemExit, match="発話の JSONL が見つかりません") as raised:
        choice_diagnostic.main(["--samples", str(tmp_path / "missing.jsonl")])

    assert raised.value.code == 2
