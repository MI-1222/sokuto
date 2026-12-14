"""Score の診断用評価モジュール (JSTS dev) のユニットテスト。

サーバーを起動せず、質問の組み立てと、疑似の推論呼び出し関数を通した集計を検証する。
"""

import json
from pathlib import Path
from typing import Any

import pytest

from data.converters.jglue_jsts import JSTS_CRITERIA
from eval.score import score_diagnostic
from eval.score.score_diagnostic import (
    JSTS_DOMAIN,
    build_jsts_items,
    build_jsts_question,
    discretize_label,
    format_jsts_summary,
    load_jsts_dev_rows,
    run_jsts_diagnostic,
)

ROWS = [
    {
        "sentence_pair_id": f"p{i}",
        "sentence1": f"文 {i}。",
        "sentence2": f"別の文 {i}。",
        "label": label,
    }
    for i, label in enumerate([0.0, 1.4, 2.6, 3.2, 4.8, 5.0, 0.4, 2.0])
]


def test_build_jsts_question_orders_criteria_by_level() -> None:
    """段階の説明が、段階の昇順で 6 件並ぶことの確認。"""
    question = build_jsts_question()
    assert question["type"] == "score"
    assert question["criteria"] == [JSTS_CRITERIA[str(level)] for level in range(6)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.0, 0), (1.4, 1), (2.6, 3), (4.8, 5), (5.0, 5), (-0.2, 0), (5.4, 5)],
)
def test_discretize_label_rounds_and_clips(raw: float, expected: int) -> None:
    """四捨五入と、範囲外の端への丸めの確認。"""
    assert discretize_label(raw) == expected


def test_build_jsts_items_sets_state_label_and_meta() -> None:
    """State の書式、正解の段階、層別用のドメインが入ることの確認。"""
    items = build_jsts_items(ROWS)
    assert len(items) == len(ROWS)
    assert items[1].state == "文1: 文 1。\n文2: 別の文 1。"
    assert items[1].label == 1
    assert items[2].label == 3
    assert items[1].meta["domain"] == JSTS_DOMAIN
    assert items[1].meta["original_score"] == pytest.approx(1.4)


def test_build_jsts_items_rejects_duplicate_ids() -> None:
    """識別子が重複する行を拒否することの確認。"""
    with pytest.raises(ValueError, match="重複"):
        build_jsts_items([ROWS[0], ROWS[0]])


def test_build_jsts_items_falls_back_to_index_without_pair_id() -> None:
    """`sentence_pair_id` が無い行で、行の添字から識別子が作られることの確認。"""
    row = {"sentence1": "あ。", "sentence2": "い。", "label": 3.0}
    assert build_jsts_items([row])[0].item_id == "jsts-dev-0"


def test_load_jsts_dev_rows_reads_jglue_validation_from_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """パスを省略すると、JGLUE の JSTS の validation を Parquet の版から読むことの確認。"""
    import datasets

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_load_dataset(*args: Any, **kwargs: Any) -> datasets.Dataset:
        calls.append((args, kwargs))
        return datasets.Dataset.from_list(ROWS[:2])

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    rows = load_jsts_dev_rows()

    assert calls == [
        (
            ("shunk031/JGLUE",),
            {
                "data_dir": "JSTS",
                "revision": "refs/convert/parquet",
                "split": "validation",
            },
        )
    ]
    assert [row["sentence_pair_id"] for row in rows] == ["p0", "p1"]


def test_load_jsts_dev_rows_reads_jsonl(tmp_path: Path) -> None:
    """JSONL から空行を除いて行を読み込めることの確認。"""
    path = tmp_path / "jsts.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in ROWS[:2]) + "\n\n",
        encoding="utf-8",
    )
    assert load_jsts_dev_rows(path) == ROWS[:2]


def make_oracle_server() -> Any:
    """質問の State から正解を引き、その段階に確率を集中させる疑似の推論呼び出し関数を作る。"""
    labels = {item.state: item.label for item in build_jsts_items(ROWS)}

    def query(payload: dict[str, Any]) -> tuple[int, Any]:
        answers: dict[str, Any] = {}
        for key, question in payload["questions"].items():
            levels = len(question["criteria"])
            gold = labels[payload["state"]]
            probabilities = {
                str(level): 0.9 if level == gold else 0.1 / (levels - 1)
                for level in range(levels)
            }
            answers[key] = {
                "type": "score",
                "score": float(gold),
                "probabilities": probabilities,
                "legend": {str(level): f"段階 {level}" for level in range(levels)},
                "gating": {"route": "fallback", "is_ood": False},
            }
        return 200, {"answers": answers}

    return query


def test_run_jsts_diagnostic_end_to_end_with_fake_server() -> None:
    """疑似のサーバーを通して、全項目が集計され、完全に当たる場合の QWK が 1 になることの確認。"""
    items, records, metrics = run_jsts_diagnostic(make_oracle_server(), ROWS)
    assert len(items) == len(records) == len(ROWS)
    assert metrics.count == len(ROWS)
    assert metrics.num_stages == 6
    assert metrics.qwk == pytest.approx(1.0)
    assert metrics.mae < 0.3
    assert "QWK" in format_jsts_summary(metrics)


def test_build_jsts_items_treats_none_pair_id_as_missing() -> None:
    """`sentence_pair_id` が `None` の行で、行の添字から識別子が作られ、重複しないことの確認。"""
    rows = [
        {**ROWS[0], "sentence_pair_id": None},
        {**ROWS[1], "sentence_pair_id": None},
    ]
    assert [item.item_id for item in build_jsts_items(rows)] == [
        "jsts-dev-0",
        "jsts-dev-1",
    ]


def test_discretize_label_rounds_half_to_even_like_training_converter() -> None:
    """`.5` の境界が、学習用コンバータと同じ偶数丸めになることの確認。"""
    assert [discretize_label(v) for v in (0.5, 1.5, 2.5, 3.5, 4.5)] == [0, 2, 2, 4, 4]


def test_run_jsts_diagnostic_counts_failed_records_as_skipped() -> None:
    """推論に失敗した質問が、指標から除外され `skipped` に数えられることの確認。"""
    oracle = make_oracle_server()
    calls = {"count": 0}

    def flaky(payload: dict[str, Any]) -> tuple[int, Any]:
        calls["count"] += 1
        if calls["count"] == 1:
            return 500, {"error": {"code": "internal", "message": "失敗"}}
        return oracle(payload)

    _, records, metrics = run_jsts_diagnostic(flaky, ROWS)
    assert records[0]["status"] == "error"
    assert metrics.count == len(ROWS) - 1
    assert metrics.skipped == 1


def test_main_rejects_existing_output_dir_before_inference(tmp_path: Path) -> None:
    """保存先が既に存在する場合に、推論の前に終了することの確認。"""
    with pytest.raises(SystemExit, match="既に存在") as raised:
        score_diagnostic.main(["--output-dir", str(tmp_path)])
    assert raised.value.code == 2


def test_main_saves_three_output_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--output-dir` に items.jsonl、records.jsonl、summary.json が保存されることの確認。"""
    samples = tmp_path / "jsts.jsonl"
    samples.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in ROWS) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        score_diagnostic, "http_query_fn", lambda *_: make_oracle_server()
    )
    output_dir = tmp_path / "out"
    assert (
        score_diagnostic.main(
            ["--samples", str(samples), "--output-dir", str(output_dir)]
        )
        == 0
    )
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "items.jsonl",
        "records.jsonl",
        "summary.json",
    ]
    items = [
        json.loads(line)
        for line in (output_dir / "items.jsonl").read_text("utf-8").splitlines()
    ]
    records = [
        json.loads(line)
        for line in (output_dir / "records.jsonl").read_text("utf-8").splitlines()
    ]
    assert items[0]["id"] == "jsts-dev-p0"
    assert len(items) == len(ROWS)
    assert [record["id"] for record in records] == [item["id"] for item in items]
    summary = json.loads((output_dir / "summary.json").read_text("utf-8"))
    assert summary["count"] == len(ROWS)


def test_main_exits_with_usage_error_when_samples_are_missing(tmp_path: Path) -> None:
    """指定した JSTS dev の JSONL が無い場合は、推論せずに終了コード 2 で止まる。"""

    with pytest.raises(
        SystemExit, match="JSTS dev の JSONL が見つかりません"
    ) as raised:
        score_diagnostic.main(["--samples", str(tmp_path / "missing.jsonl")])

    assert raised.value.code == 2
