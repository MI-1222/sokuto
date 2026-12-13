"""`eval.suite.diagnostic_suite` のテスト。

推論とサーバーの起動は行わない。評価の実行は、代わりの関数 (`runner`) で置き換える。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import signal
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest

from common.exit_codes import exit_usage_error
from eval.suite import diagnostic_suite
from eval.suite.diagnostic_suite import (
    COUNTERFACTUAL_STEP,
    ReferenceTimeSettings,
    StepResult,
    SuiteInputs,
    SuiteStep,
    build_derived_report,
    build_drift_report,
    build_steps,
    is_step_complete,
    main,
    missing_inputs,
    resolve_reference_time_settings,
    run_module_main,
    run_steps,
    select_steps,
    server_command,
    step_argv,
    write_derived,
)

EXPECTED_ORDER = [
    "choice_conditions",
    "choice_key_styles",
    "choice_k",
    "choice_k_single",
    "perm_full_k8",
    "perm_full_k16",
    "perm_full_k32",
    "perm_none_k8",
    "perm_none_k16",
    "perm_none_k32",
    "perm_half_k8",
    "perm_half_k16",
    "perm_half_k32",
    "score_jsts",
    "score_business",
    "noul_question",
    "noul_state",
    "noul_partial",
    "noul_checklist",
    "ood_near",
    "ood_mid",
    "ood_far",
    "counterfactual",
]


def steps_by_name(inputs: SuiteInputs) -> dict[str, SuiteStep]:
    """評価の名前から評価への対応を作る。"""
    return {step.name: step for step in build_steps(inputs)}


# --- build_steps ---


def test_build_steps_order_and_names() -> None:
    """評価の名前と順序が仕様どおりで、対照セットが最後であることを確かめる。"""
    names = [step.name for step in build_steps(SuiteInputs())]
    assert names == EXPECTED_ORDER
    assert names[-1] == COUNTERFACTUAL_STEP


def test_build_steps_module_arguments() -> None:
    """各評価のモジュールと固有の引数が、ログの実行手順と一致することを確かめる。"""
    massive, jsquad = Path("massive.parquet"), Path("jsquad.json")
    steps = steps_by_name(SuiteInputs(massive=massive, jsquad=jsquad))
    expected: dict[str, tuple[str | None, tuple[str, ...]]] = {
        "choice_conditions": ("eval.choice.choice_diagnostic", ()),
        "choice_key_styles": (
            "eval.choice.choice_diagnostic",
            (
                "--key-styles",
                "snake_case",
                "camel_case",
                "ja_short",
                "abbrev",
                "sequential",
                "--conditions",
                "none",
                "half",
            ),
        ),
        "choice_k": (
            "eval.choice.choice_diagnostic",
            (
                "--conditions",
                "full",
                "none",
                "half",
                "--candidate-counts",
                "8",
                "16",
                "32",
            ),
        ),
        "choice_k_single": (
            "eval.choice.choice_diagnostic",
            ("--conditions", "full", "none", "half", "--candidate-counts", "24", "30"),
        ),
        "perm_none_k16": (
            "eval.choice.choice_diagnostic",
            ("--conditions", "none", "--num-candidates", "16", "--permutations", "3"),
        ),
        "score_jsts": ("eval.score.score_diagnostic", ()),
        "score_business": ("eval.score.score_business", ("--reversal",)),
        "noul_question": ("eval.noul.noul_diagnostic", ("--target", "question")),
        "noul_state": ("eval.noul.noul_diagnostic", ("--target", "state")),
        "noul_partial": ("eval.noul.noul_diagnostic", ("--target", "partial")),
        "noul_checklist": ("eval.noul.noul_checklist", ()),
        "ood_near": ("eval.ood.ood_near", ()),
        "ood_mid": ("eval.ood.ood_mid", ("--massive", "massive.parquet")),
        "ood_far": (
            "eval.ood.ood_far",
            ("--massive", "massive.parquet", "--jsquad", "jsquad.json"),
        ),
        "counterfactual": (None, ()),
    }
    for name, (module, args) in expected.items():
        assert (steps[name].module, steps[name].args) == (module, args), name


def test_build_steps_required_inputs() -> None:
    """外部データが必須の評価と、その種類を確かめる。"""
    steps = steps_by_name(SuiteInputs())
    required = {
        name: step.required_inputs
        for name, step in steps.items()
        if step.required_inputs
    }
    assert required == {"ood_mid": ("massive",), "ood_far": ("massive", "jsquad")}


def test_build_steps_jsts_samples_only_when_given() -> None:
    """JSTS のファイルを指定した場合だけ `--samples` を渡すことを確かめる。"""
    assert steps_by_name(SuiteInputs())["score_jsts"].args == ()
    with_jsts = steps_by_name(SuiteInputs(jsts=Path("jsts.jsonl")))["score_jsts"]
    assert with_jsts.args == ("--samples", "jsts.jsonl")
    assert with_jsts.required_inputs == ()


# --- select_steps ---


def test_select_steps_only_keeps_original_order() -> None:
    """`only` の指定順によらず、元の順序で残すことを確かめる。"""
    steps = build_steps(SuiteInputs())
    selected = select_steps(steps, only=["counterfactual", "score_jsts"])
    assert [step.name for step in selected] == ["score_jsts", "counterfactual"]


def test_select_steps_skip() -> None:
    """`skip` の評価を除くことを確かめる。"""
    steps = build_steps(SuiteInputs())
    selected = select_steps(steps, skip=["ood_mid", "ood_far"])
    assert [step.name for step in selected] == [
        name for name in EXPECTED_ORDER if name not in ("ood_mid", "ood_far")
    ]


def test_select_steps_only_and_skip() -> None:
    """`only` と `skip` を併用した場合、両方を適用することを確かめる。"""
    steps = build_steps(SuiteInputs())
    selected = select_steps(
        steps, only=["score_jsts", "noul_state"], skip=["noul_state"]
    )
    assert [step.name for step in selected] == ["score_jsts"]


def test_select_steps_none_keeps_all() -> None:
    """指定が無い場合は全件を残すことを確かめる。"""
    steps = build_steps(SuiteInputs())
    assert select_steps(steps) == steps


@pytest.mark.parametrize(
    ("only", "skip"),
    [
        (["unknown"], None),
        (None, ["unknown"]),
        (["score_jsts"], ["score_jsts"]),
    ],
    ids=["unknown_only", "unknown_skip", "empty_result"],
)
def test_select_steps_invalid_raises(
    only: list[str] | None, skip: list[str] | None
) -> None:
    """存在しない名前と、空の結果で ValueError を送出することを確かめる。"""
    with pytest.raises(ValueError):
        select_steps(build_steps(SuiteInputs()), only=only, skip=skip)


# --- missing_inputs ---


def test_missing_inputs_reports_each_kind_once(tmp_path: Path) -> None:
    """未指定のデータを種類ごとに 1 件だけ報告することを確かめる。"""
    steps = build_steps(SuiteInputs())
    problems = missing_inputs(steps, SuiteInputs())
    assert len(problems) == 2
    assert any("--massive" in problem for problem in problems)
    assert any("--jsquad" in problem for problem in problems)


def test_missing_inputs_nonexistent_path(tmp_path: Path) -> None:
    """指定したパスが存在しない場合に報告することを確かめる。"""
    massive = tmp_path / "massive.parquet"
    massive.write_bytes(b"")
    absent = tmp_path / "absent.json"
    inputs = SuiteInputs(massive=massive, jsquad=absent)
    problems = missing_inputs(build_steps(inputs), inputs)
    assert len(problems) == 1
    assert str(absent) in problems[0]


def test_missing_inputs_ok_when_given(tmp_path: Path) -> None:
    """必要なデータがそろっていれば空を返すことを確かめる。"""
    massive, jsquad = tmp_path / "m.parquet", tmp_path / "j.json"
    massive.write_bytes(b"")
    jsquad.write_text("{}", encoding="utf-8")
    inputs = SuiteInputs(massive=massive, jsquad=jsquad)
    assert missing_inputs(build_steps(inputs), inputs) == []


def test_missing_inputs_ignores_unselected_steps() -> None:
    """OOD の評価を選ばなければ、データが無くても空を返すことを確かめる。"""
    steps = select_steps(build_steps(SuiteInputs()), skip=["ood_mid", "ood_far"])
    assert missing_inputs(steps, SuiteInputs()) == []


def test_missing_inputs_optional_jsts_not_checked_when_absent() -> None:
    """JSTS は省略できるため、未指定でも報告しないことを確かめる。"""
    steps = select_steps(build_steps(SuiteInputs()), only=["score_jsts"])
    assert missing_inputs(steps, SuiteInputs()) == []


def test_missing_inputs_given_jsts_must_exist(tmp_path: Path) -> None:
    """JSTS を指定した場合は、存在しないパスを報告することを確かめる。"""
    inputs = SuiteInputs(jsts=tmp_path / "absent.jsonl")
    steps = select_steps(build_steps(inputs), only=["score_jsts"])
    problems = missing_inputs(steps, inputs)
    assert len(problems) == 1
    assert "absent.jsonl" in problems[0]


# --- step_argv ---


def test_step_argv_prepends_common_arguments() -> None:
    """共通の引数を固有の引数の前に置くことを確かめる。"""
    step = SuiteStep("noul_state", "eval.noul.noul_diagnostic", ("--target", "state"))
    assert step_argv(step, "http://127.0.0.1:18080", Path("runs/eval/x")) == [
        "--base-url",
        "http://127.0.0.1:18080",
        "--output-dir",
        str(Path("runs/eval/x/noul_state")),
        "--target",
        "state",
    ]


# --- is_step_complete ---


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ([], False),
        (["items.jsonl", "records.jsonl"], False),
        (["items.jsonl", "records.jsonl", "summary.json"], True),
        (["result.json"], True),
    ],
    ids=["no_dir_contents", "partial", "summary", "result"],
)
def test_is_step_complete(tmp_path: Path, files: list[str], expected: bool) -> None:
    """完了の印のファイルの有無で判定することを確かめる。"""
    step = SuiteStep("score_jsts", "eval.score.score_diagnostic")
    step_dir = tmp_path / step.name
    step_dir.mkdir()
    for name in files:
        (step_dir / name).write_text("{}", encoding="utf-8")
    assert is_step_complete(step, tmp_path) is expected


def test_is_step_complete_missing_dir(tmp_path: Path) -> None:
    """出力ディレクトリが無ければ未完了と見なすことを確かめる。"""
    assert (
        is_step_complete(
            SuiteStep("score_jsts", "eval.score.score_diagnostic"), tmp_path
        )
        is False
    )


# --- run_steps ---


def test_run_steps_continues_after_failure(tmp_path: Path) -> None:
    """失敗した評価を記録し、残りの評価を続けることを確かめる。"""
    steps = [SuiteStep(name, "m") for name in ("a", "b", "c", "d")]
    called: list[str] = []

    def runner(step: SuiteStep, output_dir: Path) -> None:
        called.append(step.name)
        if step.name == "b":
            raise RuntimeError("通信に失敗")
        if step.name == "c":
            exit_usage_error("保存先が既に存在します")

    results = run_steps(steps, tmp_path, runner)
    assert called == ["a", "b", "c", "d"]
    assert [result.status for result in results] == ["ok", "failed", "failed", "ok"]
    assert "通信に失敗" in results[1].message
    assert "保存先が既に存在します" in results[2].message
    assert results[0].message == ""


@pytest.mark.parametrize(("code", "status"), [(0, "ok"), (None, "ok"), (2, "failed")])
def test_run_steps_system_exit_codes(
    tmp_path: Path, code: int | None, status: str
) -> None:
    """終了コード 0 と None の `SystemExit` を成功と見なすことを確かめる。"""

    def runner(step: SuiteStep, output_dir: Path) -> None:
        raise SystemExit(code)

    results = run_steps([SuiteStep("a", "m")], tmp_path, runner)
    assert results[0].status == status


def test_run_steps_resume_skips_completed(tmp_path: Path) -> None:
    """`resume` のとき、完了済みの評価を実行せずに飛ばすことを確かめる。"""
    steps = [SuiteStep("done", "m"), SuiteStep("todo", "m")]
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / "summary.json").write_text("{}", encoding="utf-8")
    called: list[str] = []

    def runner(step: SuiteStep, output_dir: Path) -> None:
        called.append(step.name)

    results = run_steps(steps, tmp_path, runner, resume=True)
    assert called == ["todo"]
    assert [(r.name, r.status) for r in results] == [
        ("done", "skipped"),
        ("todo", "ok"),
    ]
    assert results[0].seconds == 0.0


def test_run_steps_without_resume_runs_completed(tmp_path: Path) -> None:
    """`resume` でなければ、完了済みに見える評価も実行することを確かめる。"""
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / "summary.json").write_text("{}", encoding="utf-8")
    called: list[str] = []

    def runner(step: SuiteStep, output_dir: Path) -> None:
        called.append(step.name)

    run_steps([SuiteStep("done", "m")], tmp_path, runner)
    assert called == ["done"]


def test_run_steps_reports_each_result(tmp_path: Path) -> None:
    """評価ごとに `on_result` を呼ぶことを確かめる。"""
    received: list[StepResult] = []

    def runner(step: SuiteStep, output_dir: Path) -> None:
        return None

    steps = [SuiteStep("a", "m"), SuiteStep("b", "m")]
    results = run_steps(steps, tmp_path, runner, on_result=received.append)
    assert received == results
    assert all(result.seconds >= 0.0 for result in results)


def test_run_steps_empty(tmp_path: Path) -> None:
    """評価が無い場合は空を返すことを確かめる。"""

    def runner(step: SuiteStep, output_dir: Path) -> None:
        raise AssertionError("呼ばれないはず")

    assert run_steps([], tmp_path, runner) == []


# --- I/O を伴う部分 ---


def write_records(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """記録を JSONL として書く。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def choice_records(condition: str, count: int = 8) -> list[dict[str, object]]:
    """条件 1 つの Choice の記録を 4 件作る (3 件正解)。"""
    records: list[dict[str, object]] = []
    for index, (top, label) in enumerate(
        [(0.9, "a"), (0.7, "b"), (0.6, "a"), (0.4, "b")]
    ):
        records.append(
            {
                "id": f"{condition}-{count}-{index}",
                "status": "ok",
                "type": "choice",
                "candidates": ["a", "b"],
                "probabilities": [top, 1.0 - top],
                "label": label,
                "route": "fallback",
                "meta": {"num_candidates": count, "condition": condition},
            }
        )
    return records


def noul_records() -> list[dict[str, object]]:
    """Noul の記録を 2 件作る。"""
    return [
        {"id": "n1", "status": "ok", "type": "noul", "probability": 0.8, "label": True},
        {
            "id": "n2",
            "status": "ok",
            "type": "noul",
            "probability": 0.3,
            "label": False,
        },
    ]


def test_server_command() -> None:
    """サーバーの起動コマンドが、ログと同じ設定になることを確かめる。"""
    assert server_command(Path("bin/sokuto"), Path("models/x"), 18081) == [
        str(Path("bin/sokuto")),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "18081",
        "--model-dir",
        str(Path("models/x")),
        "--provider",
        "cpu",
    ]


def test_run_module_main_captures_stdout(tmp_path: Path) -> None:
    """`main` の標準出力をファイルに書き、引数をそのまま渡すことを確かめる。"""
    received: list[list[str]] = []

    def fake_main(argv: list[str]) -> int:
        received.append(argv)
        print("QWK: 0.5")
        return 0

    log_path = tmp_path / "score_jsts.txt"
    run_module_main(fake_main, ["--base-url", "u"], log_path)
    assert received == [["--base-url", "u"]]
    assert log_path.read_text(encoding="utf-8") == "QWK: 0.5\n"


def test_run_module_main_records_traceback_and_reraises(tmp_path: Path) -> None:
    """例外のトレースバックをファイルに書き、例外を送出し直すことを確かめる。"""

    def fake_main(argv: list[str]) -> int:
        print("途中まで")
        raise RuntimeError("通信に失敗")

    log_path = tmp_path / "x.txt"
    with pytest.raises(RuntimeError):
        run_module_main(fake_main, [], log_path)
    text = log_path.read_text(encoding="utf-8")
    assert text.startswith("途中まで\n")
    assert "RuntimeError: 通信に失敗" in text


def test_run_module_main_raises_system_exit_on_nonzero_code(tmp_path: Path) -> None:
    """`main` が 0 以外の終了コードを返すと、その値の `SystemExit` を送出し、出力は残す。"""

    def fake_main(argv: list[str]) -> int:
        print("不合格")
        return 1

    log_path = tmp_path / "x.txt"
    with pytest.raises(SystemExit) as raised:
        run_module_main(fake_main, [], log_path)
    assert raised.value.code == 1
    assert log_path.read_text(encoding="utf-8") == "不合格\n"


def test_build_derived_report_sections(tmp_path: Path) -> None:
    """記録のある評価の行と、記録の無い評価の行を並べることを確かめる。"""
    write_records(
        tmp_path / "choice_conditions" / "records.jsonl",
        choice_records("full") + choice_records("symbol_none"),
    )
    write_records(
        tmp_path / "choice_k" / "records.jsonl",
        choice_records("none", 16) + choice_records("full", 8),
    )
    write_records(tmp_path / "noul_question" / "records.jsonl", noul_records())
    report = build_derived_report(tmp_path).splitlines()

    assert report[0] == "[Choice の条件別: 主指標と選択的分類 (choice_conditions)]"
    assert report[1].startswith("full         acc=0.750 ")
    assert report[2].startswith("symbol_none  acc=0.750 ")
    assert report[3] == "[Choice の候補数 K ごとの主指標 (choice_k、choice_k_single)]"
    assert report[4].startswith("K= 8 full  acc=0.750 ")
    assert report[5].startswith("K=16 none  acc=0.750 ")
    assert report[6] == "(記録なし: choice_k_single)"
    assert report[7] == "[Noul の較正]"
    assert report[8].startswith("noul_question   n=2 acc=1.000 ")
    assert report[9:11] == ["(記録なし: noul_state)", "(記録なし: noul_checklist)"]
    assert report[11] == "[確信度 (最大確率) の 4 分位ごとの正解率 (choice_conditions)]"
    assert report[12].startswith("full [")
    assert len(report) == 13


def test_build_derived_report_without_records(tmp_path: Path) -> None:
    """記録が 1 つも無くても、例外にせず各節に記録なしの行を出すことを確かめる。"""
    report = build_derived_report(tmp_path)
    assert "(記録なし: choice_conditions)" in report
    assert "(記録なし: noul_checklist)" in report


def test_build_derived_report_unusable_group(tmp_path: Path) -> None:
    """指標を求められない組は、算出不能の行にすることを確かめる。"""
    records = choice_records("full")
    for record in records:
        record["status"] = "error"
    write_records(tmp_path / "choice_conditions" / "records.jsonl", records)
    report = build_derived_report(tmp_path)
    assert "full: 算出不能" in report


def test_write_derived_writes_business_base_only_with_records(tmp_path: Path) -> None:
    """業務 Score の記録がある場合だけ、元の並びの指標を書くことを確かめる。"""
    assert [path.name for path in write_derived(tmp_path)] == ["derived_metrics.txt"]
    business = [
        {
            "id": f"biz-{index}",
            "status": "ok",
            "type": "score",
            "candidates": ["0", "1", "2"],
            "probabilities": probabilities,
            "label": label,
            "meta": {"num_levels": 3, "form": "short"},
        }
        for index, (probabilities, label) in enumerate(
            [([0.7, 0.2, 0.1], 0), ([0.1, 0.2, 0.7], 2), ([0.2, 0.6, 0.2], 1)]
        )
    ]
    write_records(tmp_path / "score_business" / "records.jsonl", business)
    written = write_derived(tmp_path)
    assert [path.name for path in written] == [
        "derived_metrics.txt",
        "score_business_base.txt",
    ]
    assert "M=3/short\t3\t" in (tmp_path / "score_business_base.txt").read_text(
        encoding="utf-8"
    )


def test_build_drift_report(tmp_path: Path) -> None:
    """記録のある評価を突き合わせ、無い評価と入力の不一致を表に出すことを確かめる。"""
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    for directory, probability in ((dir_a, 0.8), (dir_b, 0.6)):
        records = noul_records()
        records[0]["probability"] = probability
        write_records(directory / "noul_question" / "records.jsonl", records)
        (directory / "noul_question" / "items.jsonl").write_text(
            "same\n", encoding="utf-8"
        )
        write_records(directory / "noul_state" / "records.jsonl", noul_records())
    (dir_b / "noul_state" / "items.jsonl").write_text("only b\n", encoding="utf-8")
    write_records(dir_a / "noul_checklist" / "records.jsonl", noul_records())

    lines = build_drift_report(
        dir_a, dir_b, ["noul_question", "noul_state", "noul_checklist"]
    ).splitlines()
    assert lines[1].split("\t")[:5] == ["noul_question", "2", "0/0", "yes", "1.000"]
    assert lines[1].split("\t")[5] == "0.1000"
    assert lines[2].split("\t")[:4] == ["noul_state", "2", "0/0", "NO"]
    assert lines[3] == "noul_checklist\t(記録なし)"


def test_build_drift_report_default_names_exclude_counterfactual(
    tmp_path: Path,
) -> None:
    """評価を指定しない場合、対照セットを除く全評価を並べることを確かめる。"""
    lines = build_drift_report(tmp_path / "a", tmp_path / "b").splitlines()
    names = [line.split("\t")[0] for line in lines[1:]]
    assert names == [name for name in EXPECTED_ORDER if name != COUNTERFACTUAL_STEP]


def test_main_list_prints_step_names(capsys: pytest.CaptureFixture[str]) -> None:
    """`list` が評価の名前を実行順に表示することを確かめる。"""
    assert main(["list"]) == 0
    assert capsys.readouterr().out.splitlines() == EXPECTED_ORDER


def test_main_run_rejects_missing_inputs(tmp_path: Path) -> None:
    """必須のデータが無い場合、何も書かずに終了することを確かめる。"""
    output_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        main(
            ["run", "--base-url", "http://127.0.0.1:1", "--output-dir", str(output_dir)]
        )
    assert error.value.code == 2
    assert "--massive" in str(error.value)
    assert not output_dir.exists()


def test_main_run_rejects_existing_output_without_resume(tmp_path: Path) -> None:
    """既存の出力先は、`--resume` が無ければ受け付けないことを確かめる。"""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "score_jsts",
            ]
        )
    assert error.value.code == 2
    assert "--resume" in str(error.value)


def test_main_run_rejects_missing_model(tmp_path: Path) -> None:
    """起動するモデルや実行ファイルが無い場合に終了することを確かめる。"""
    with pytest.raises(SystemExit) as error:
        main(
            [
                "run",
                "--model-dir",
                str(tmp_path / "no-model"),
                "--sokuto-bin",
                str(tmp_path / "no-bin"),
                "--output-dir",
                str(tmp_path / "out"),
                "--steps",
                "score_jsts",
            ]
        )
    assert error.value.code == 2
    message = str(error.value)
    assert "model.onnx" in message
    assert "no-bin" in message


def test_main_run_flow_with_fake_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """評価の実行、実行の記録、派生指標の書き出し、失敗時の終了コードを確かめる。"""
    called: list[str] = []

    def fake_make_runner(base_url: str, timeout_sec: float):
        assert base_url == "http://127.0.0.1:1"
        assert timeout_sec == 5.0

        def runner(step: SuiteStep, output_dir: Path) -> None:
            called.append(step.name)
            if step.name == "noul_state":
                raise RuntimeError("通信に失敗")
            write_records(output_dir / step.name / "records.jsonl", noul_records())
            (output_dir / step.name / "summary.json").write_text("{}", encoding="utf-8")

        return runner

    monkeypatch.setattr(diagnostic_suite, "make_step_runner", fake_make_runner)
    output_dir = tmp_path / "out"
    argv = [
        "run",
        "--base-url",
        "http://127.0.0.1:1",
        "--output-dir",
        str(output_dir),
        "--steps",
        "noul_question",
        "noul_state",
        "--timeout",
        "5",
    ]
    exit_code = main(argv)
    assert exit_code == 1
    assert called == ["noul_question", "noul_state"]
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["base_url"] == "http://127.0.0.1:1"
    assert manifest["argv"] == argv
    assert [(s["name"], s["status"]) for s in manifest["steps"]] == [
        ("noul_question", "ok"),
        ("noul_state", "failed"),
    ]
    assert manifest["finished_at"] is not None
    assert manifest["derived"] == "ok: derived_metrics.txt"
    assert manifest["model_dir"] is None
    assert "noul_question   n=2" in (output_dir / "derived_metrics.txt").read_text(
        encoding="utf-8"
    )

    # 続きからの実行: 完了した評価を飛ばし、失敗した評価だけを実行する。
    called.clear()
    monkeypatch.setattr(
        diagnostic_suite,
        "make_step_runner",
        lambda base_url, timeout_sec: lambda step, out: called.append(step.name),
    )
    assert main([*argv, "--resume"]) == 0
    assert called == ["noul_state"]
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert [(s["name"], s["status"]) for s in manifest["steps"]] == [
        ("noul_question", "skipped"),
        ("noul_state", "ok"),
    ]
    # 前回の実行の記録 (失敗の内容を含む) は previous_runs に残る。
    (previous,) = manifest["previous_runs"]
    assert previous["argv"] == argv
    assert [(s["name"], s["status"]) for s in previous["steps"]] == [
        ("noul_question", "ok"),
        ("noul_state", "failed"),
    ]
    assert "通信に失敗" in previous["steps"][1]["message"]
    assert "previous_runs" not in previous

    # 2 回目の続きからの実行では、それまでの実行が古い順に並ぶ。
    assert main([*argv, "--resume"]) == 0
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert [run["argv"] for run in manifest["previous_runs"]] == [
        argv,
        [*argv, "--resume"],
    ]


def test_main_run_with_model_dir_records_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--model-dir` のとき、起動したサーバーの URL で評価し、モデルと起動コマンドを記録することを確かめる。"""
    clear_reference_time_env(monkeypatch)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    sokuto_bin = tmp_path / "sokuto"
    sokuto_bin.write_text("", encoding="utf-8")
    started: list[tuple[object, ...]] = []

    @contextlib.contextmanager
    def fake_server(*args: object, **kwargs: object) -> Iterator[str]:
        started.append(args)
        yield "http://127.0.0.1:18077"

    urls: list[str] = []

    def fake_make_runner(base_url: str, timeout_sec: float):
        urls.append(base_url)
        return lambda step, out: None

    monkeypatch.setattr(diagnostic_suite, "managed_server", fake_server)
    monkeypatch.setattr(diagnostic_suite, "make_step_runner", fake_make_runner)
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--model-dir",
                str(model_dir),
                "--sokuto-bin",
                str(sokuto_bin),
                "--port",
                "18077",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
            ]
        )
        == 0
    )
    assert started == [(sokuto_bin, model_dir, 18077, output_dir / "server.log")]
    assert urls == ["http://127.0.0.1:18077"]
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["base_url"] == "http://127.0.0.1:18077"
    assert manifest["model_dir"] == str(model_dir)
    assert manifest["model_sha256"] == hashlib.sha256(b"onnx").hexdigest()
    assert manifest["server_command"] == server_command(sokuto_bin, model_dir, 18077)


# --- 評価の実行とサーバーの起動 ---


class FakeCounterfactualResult:
    """`evaluate_directory` の結果の代わり。"""

    def to_dict(self) -> dict[str, object]:
        return {"pair_count": 150}


class FakeCounterfactualEvaluator:
    """`CounterfactualEvaluator` の代わり。呼び出しの引数を記録する。"""

    calls: ClassVar[list[dict[str, object]]] = []
    error: ClassVar[Exception | None] = None

    def evaluate_directory(self, **kwargs: object) -> FakeCounterfactualResult:
        type(self).calls.append(kwargs)
        print("対照セットの表示")
        error = type(self).error
        if error is not None:
            raise error
        return FakeCounterfactualResult()


@pytest.fixture
def fake_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> type[FakeCounterfactualEvaluator]:
    """対照セットの評価を代わりのクラスで置き換える。"""
    from eval.system import bench_counterfactual

    FakeCounterfactualEvaluator.calls = []
    FakeCounterfactualEvaluator.error = None
    monkeypatch.setattr(
        bench_counterfactual, "CounterfactualEvaluator", FakeCounterfactualEvaluator
    )
    return FakeCounterfactualEvaluator


def test_run_counterfactual_writes_result(
    tmp_path: Path, fake_evaluator: type[FakeCounterfactualEvaluator]
) -> None:
    """同梱の対照セットをサーバーの DAG 実行で評価し、結果と表示を書くことを確かめる。"""
    from eval.system.bench_counterfactual import SokutoDagExecutor

    step_dir, log_path = tmp_path / "counterfactual", tmp_path / "counterfactual.txt"
    diagnostic_suite.run_counterfactual("http://127.0.0.1:1", step_dir, log_path, 5.0)

    (call,) = fake_evaluator.calls
    assert call["contrast_dir"] == diagnostic_suite.CONTRAST_DIR
    assert call["simulated"] is False
    assert isinstance(call["dag_executor"], SokutoDagExecutor)
    assert json.loads((step_dir / "result.json").read_text(encoding="utf-8")) == {
        "pair_count": 150
    }
    log = log_path.read_text(encoding="utf-8")
    assert log.startswith("対照セットの表示\n")
    assert '"pair_count": 150' in log


def test_run_counterfactual_failure_can_be_resumed(
    tmp_path: Path, fake_evaluator: type[FakeCounterfactualEvaluator]
) -> None:
    """評価が失敗しても出力ディレクトリを残さず、トレースバックを表示に書き、再実行できることを確かめる。"""
    step_dir, log_path = tmp_path / "counterfactual", tmp_path / "counterfactual.txt"
    fake_evaluator.error = RuntimeError("通信に失敗")
    with pytest.raises(RuntimeError):
        diagnostic_suite.run_counterfactual(
            "http://127.0.0.1:1", step_dir, log_path, 5.0
        )
    assert not step_dir.exists()
    assert "RuntimeError: 通信に失敗" in log_path.read_text(encoding="utf-8")

    fake_evaluator.error = None
    diagnostic_suite.run_counterfactual("http://127.0.0.1:1", step_dir, log_path, 5.0)
    assert (step_dir / "result.json").is_file()


def test_make_step_runner_calls_module_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """評価モジュールの `main` に共通の引数とタイムアウトを渡し、表示を保存することを確かめる。"""
    received: list[list[str]] = []
    imported: list[str] = []

    def fake_main(argv: list[str]) -> int:
        received.append(argv)
        print("完了")
        return 0

    def fake_import(name: str) -> object:
        imported.append(name)
        return type("FakeModule", (), {"main": staticmethod(fake_main)})

    monkeypatch.setattr(diagnostic_suite.importlib, "import_module", fake_import)
    runner = diagnostic_suite.make_step_runner("http://127.0.0.1:1", 5.0)
    runner(SuiteStep("x", "eval.fake", ("--flag",), ()), tmp_path)

    assert imported == ["eval.fake"]
    assert received == [
        [
            "--base-url",
            "http://127.0.0.1:1",
            "--output-dir",
            str(tmp_path / "x"),
            "--flag",
            "--timeout",
            "5.0",
        ]
    ]
    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "完了\n"


def test_make_step_runner_dispatches_counterfactual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """モジュールを持たない評価 (対照セット) を `run_counterfactual` で実行することを確かめる。"""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        diagnostic_suite, "run_counterfactual", lambda *args: calls.append(args)
    )
    runner = diagnostic_suite.make_step_runner("http://127.0.0.1:1", 5.0)
    (step,) = select_steps(build_steps(SuiteInputs()), [COUNTERFACTUAL_STEP], [])
    runner(step, tmp_path)
    assert calls == [
        (
            "http://127.0.0.1:1",
            tmp_path / COUNTERFACTUAL_STEP,
            tmp_path / f"{COUNTERFACTUAL_STEP}.txt",
            5.0,
        )
    ]


def test_step_argv_accepted_by_module_parsers(tmp_path: Path) -> None:
    """全評価の引数が、各評価モジュールの `parse_args` で解釈でき、出力先と URL が渡ることを確かめる。"""
    import importlib

    inputs = SuiteInputs(
        massive=Path("massive.parquet"),
        jsquad=Path("jsquad.json"),
        jsts=Path("jsts.jsonl"),
    )
    checked: list[str] = []
    for step in build_steps(inputs):
        if step.module is None:
            continue
        argv = [*step_argv(step, "http://127.0.0.1:1", tmp_path), "--timeout", "5"]
        args = importlib.import_module(step.module).parse_args(argv)
        assert args.output_dir == tmp_path / step.name, step.name
        assert args.base_url == "http://127.0.0.1:1", step.name
        assert args.timeout == pytest.approx(5.0), step.name
        checked.append(step.name)
    assert checked == [name for name in EXPECTED_ORDER if name != COUNTERFACTUAL_STEP]


def test_managed_server_refuses_port_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同じポートで応答するサーバーがある場合、起動せずに RuntimeError を送出することを確かめる。"""

    def fail_popen(*args: object, **kwargs: object) -> None:
        raise AssertionError("サーバーを起動してはならない。")

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: True)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", fail_popen)
    with (
        pytest.raises(RuntimeError, match="既に"),
        diagnostic_suite.managed_server(
            Path("sokuto"), Path("model"), 18099, tmp_path / "server.log"
        ),
    ):
        pass


def test_managed_server_reports_early_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """サーバーが準備完了の前に終了した場合、RuntimeError を送出することを確かめる。

    `sokuto` の代わりに Python を起動する。`serve` という名前のスクリプトは無いため、すぐに終了する。
    """
    import sys

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: False)
    monkeypatch.chdir(tmp_path)
    with (
        pytest.raises(RuntimeError, match="起動前に終了"),
        diagnostic_suite.managed_server(
            Path(sys.executable), Path("model"), 18099, tmp_path / "server.log"
        ),
    ):
        pass


def test_managed_server_yields_url_and_stops_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """準備完了の後に URL を渡し、終了時にサーバーのプロセスを止めることを確かめる。"""
    fake_bin = tmp_path / "fake-sokuto"
    fake_bin.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    processes: list[subprocess.Popen[Any]] = []
    original_popen = diagnostic_suite.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", recording_popen)
    with diagnostic_suite.managed_server(
        fake_bin, Path("model"), 18099, tmp_path / "server.log"
    ) as base_url:
        assert base_url == "http://127.0.0.1:18099"
        (process,) = processes
        assert process.poll() is None
    assert process.poll() is not None


def test_main_derive_writes_files(tmp_path: Path) -> None:
    """`derive` が既存の出力先に派生指標を書くことを確かめる。"""
    write_records(tmp_path / "noul_question" / "records.jsonl", noul_records())
    assert main(["derive", str(tmp_path)]) == 0
    assert "noul_question   n=2" in (tmp_path / "derived_metrics.txt").read_text(
        encoding="utf-8"
    )


def test_main_compare_writes_output(tmp_path: Path) -> None:
    """`compare` が、指定した評価の突き合わせの表を保存先に書くことを確かめる。"""
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    for directory in (dir_a, dir_b):
        write_records(directory / "noul_question" / "records.jsonl", noul_records())
    output = tmp_path / "drift.txt"
    assert (
        main(
            [
                "compare",
                str(dir_a),
                str(dir_b),
                "--steps",
                "noul_question",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_text(encoding="utf-8").rstrip("\n") == build_drift_report(
        dir_a, dir_b, ["noul_question"]
    )


def test_build_derived_report_multiple_candidate_counts(tmp_path: Path) -> None:
    """`choice_conditions` に複数の K がある場合、行の名前に K を付け、4 分位は `full`、`none`、`half` だけを出すことを確かめる。"""
    write_records(
        tmp_path / "choice_conditions" / "records.jsonl",
        choice_records("full", 8)
        + choice_records("none", 8)
        + choice_records("half", 16)
        + choice_records("symbol_none", 16),
    )
    report = build_derived_report(tmp_path).splitlines()
    assert [line.split(" acc=")[0].rstrip() for line in report[1:5]] == [
        "K=8 full",
        "K=8 none",
        "K=16 half",
        "K=16 symbol_none",
    ]
    quartile_start = report.index(
        "[確信度 (最大確率) の 4 分位ごとの正解率 (choice_conditions)]"
    )
    quartile_names = [line.split(" [")[0] for line in report[quartile_start + 1 :]]
    assert quartile_names == ["K=8 full", "K=8 none", "K=16 half"]


def test_build_drift_report_marks_unmatchable_step(tmp_path: Path) -> None:
    """突き合わせられない評価 (対応する記録が無い) を、理由を添えた行にすることを確かめる。"""
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    write_records(dir_a / "noul_question" / "records.jsonl", noul_records())
    records_b = noul_records()
    for index, record in enumerate(records_b):
        record["id"] = f"other-{index}"
    write_records(dir_b / "noul_question" / "records.jsonl", records_b)
    lines = build_drift_report(dir_a, dir_b, ["noul_question"]).splitlines()
    assert lines[1].startswith("noul_question\t(突き合わせ不能: ")
    assert "対応の取れた記録がありません" in lines[1]


def write_fake_server(path: Path, body: str) -> Path:
    """`sokuto` の代わりに起動する、シェルスクリプトを書く。"""
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_managed_server_waits_until_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/ready` が 200 を返すまで、確認を繰り返して待つことを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    answers = iter([False, False, True])
    checks: list[str] = []

    def fake_is_ready(base_url: str) -> bool:
        checks.append(base_url)
        return next(answers)

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", fake_is_ready)
    monkeypatch.setattr(diagnostic_suite.time, "sleep", lambda seconds: None)
    with diagnostic_suite.managed_server(
        fake_bin, Path("model"), 18099, tmp_path / "server.log"
    ) as base_url:
        assert base_url == "http://127.0.0.1:18099"
    assert checks == ["http://127.0.0.1:18099"] * 3


def test_managed_server_times_out_and_stops_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """起動の待機が上限を超えた場合、RuntimeError を送出し、サーバーのプロセスを止めることを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    processes: list[subprocess.Popen[Any]] = []
    original_popen = diagnostic_suite.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", recording_popen)
    with (
        pytest.raises(RuntimeError, match="応答しませんでした"),
        diagnostic_suite.managed_server(
            fake_bin,
            Path("model"),
            18099,
            tmp_path / "server.log",
            startup_timeout_sec=0.0,
        ),
    ):
        pass
    (process,) = processes
    assert process.poll() is not None


def test_managed_server_kills_process_ignoring_terminate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """終了の要求 (SIGTERM) に応じないサーバーを、待機の上限の後に強制終了することを確かめる。"""
    fake_bin = write_fake_server(
        tmp_path / "fake-sokuto", "trap '' TERM\nwhile :; do sleep 0.1; done"
    )
    processes: list[subprocess.Popen[Any]] = []
    original_popen = diagnostic_suite.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(diagnostic_suite, "SERVER_SHUTDOWN_TIMEOUT_SEC", 0.5)
    with diagnostic_suite.managed_server(
        fake_bin, Path("model"), 18099, tmp_path / "server.log"
    ):
        # trap を設定し終えるまで待つ (設定前の SIGTERM では終了してしまうため)。
        time.sleep(0.3)
    (process,) = processes
    assert process.returncode == -signal.SIGKILL


# --- 派生指標の失敗、評価の名前の検査、サーバーの確認 ---


def business_only_reversed_records() -> list[dict[str, object]]:
    """元の並びの記録が無い (反転の記録だけの) 業務 Score の記録を作る。"""
    return [
        {
            "id": "biz-1-reversed",
            "status": "ok",
            "type": "score",
            "candidates": ["0", "1", "2"],
            "probabilities": [0.2, 0.3, 0.5],
            "label": 0,
            "meta": {"num_levels": 3, "form": "short"},
        }
    ]


def test_main_run_exits_with_error_when_derived_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """評価がすべて成功しても、派生指標の書き出しに失敗した場合は終了コード 1 にすることを確かめる。"""

    def fake_make_runner(base_url: str, timeout_sec: float):
        def runner(step: SuiteStep, output_dir: Path) -> None:
            write_records(
                output_dir / step.name / "records.jsonl",
                business_only_reversed_records(),
            )

        return runner

    monkeypatch.setattr(diagnostic_suite, "make_step_runner", fake_make_runner)
    output_dir = tmp_path / "out"
    exit_code = main(
        [
            "run",
            "--base-url",
            "http://127.0.0.1:1",
            "--output-dir",
            str(output_dir),
            "--steps",
            "score_business",
        ]
    )
    assert exit_code == 1
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["steps"][0]["status"] == "ok"
    assert manifest["derived"].startswith("failed: ValueError")


def test_main_derive_reports_failure_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`derive` が派生指標を作れない場合、理由を添えて終了コード 1 を返すことを確かめる。"""
    write_records(
        tmp_path / "score_business" / "records.jsonl", business_only_reversed_records()
    )
    assert main(["derive", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "派生指標の書き出しに失敗" in error
    assert "元の並びの記録がありません" in error
    assert "Traceback" not in error


@pytest.mark.parametrize(
    "steps",
    [["noul_questoin"], [COUNTERFACTUAL_STEP]],
    ids=["unknown_name", "counterfactual"],
)
def test_main_compare_rejects_invalid_step_names(
    tmp_path: Path, steps: list[str]
) -> None:
    """`compare --steps` が、存在しない評価と突き合わせの対象外の評価を拒否することを確かめる。"""
    output = tmp_path / "drift.txt"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "compare",
                str(tmp_path / "a"),
                str(tmp_path / "b"),
                "--steps",
                *steps,
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert steps[0] in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [(200, True), (503, False)],
    ids=["ok", "not_ready"],
)
def test_get_ok_checks_status_code(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: bool
) -> None:
    """`_responds` は `/health`、`_is_ready` は `/ready` を GET し、200 だけを真とすることを確かめる。"""
    import httpx

    requested: list[str] = []

    def fake_get(url: str, timeout: float) -> httpx.Response:
        requested.append(url)
        return httpx.Response(status_code)

    monkeypatch.setattr(httpx, "get", fake_get)
    assert diagnostic_suite._responds("http://127.0.0.1:1") is expected
    assert diagnostic_suite._is_ready("http://127.0.0.1:1") is expected
    assert requested == ["http://127.0.0.1:1/health", "http://127.0.0.1:1/ready"]


def test_get_ok_treats_connection_error_as_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """接続できない場合に、例外を送出せず偽を返すことを確かめる。"""
    import httpx

    def fake_get(url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("接続に失敗", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    assert diagnostic_suite._responds("http://127.0.0.1:1") is False
    assert diagnostic_suite._is_ready("http://127.0.0.1:1") is False


def test_run_counterfactual_with_real_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """実際の評価器と同梱の対照セットで、DAG 実行と単一パスの推論がクライアントを通ることを確かめる。

    クライアントの通信だけを置き換える。DAG は判定なし (エスカレーション) を返し、
    単一パスは常に誤答とする。
    """
    from sokuto.schema.client import SokutoClient

    dag_calls: list[str] = []
    predict_calls: list[str] = []
    clients: set[tuple[str, float]] = set()

    def fake_execute_dag(
        self: SokutoClient, dag_definition: dict[str, object], state: str
    ) -> dict[str, object]:
        dag_calls.append(state)
        clients.add((self.base_url, self.timeout))
        return {
            "dag_id": "fake",
            "status": "escalated",
            "execution_path": [],
            "steps": {},
            "usage": {
                "total_duration_ms": 1.0,
                "steps_executed": 1,
                "completion_tokens": 0,
            },
        }

    def fake_predict(self: SokutoClient, model_cls: object, state: str) -> object:
        predict_calls.append(state)
        return type("Decision", (), {"decision": None})()

    monkeypatch.setattr(SokutoClient, "execute_dag", fake_execute_dag)
    monkeypatch.setattr(SokutoClient, "predict", fake_predict)
    step_dir, log_path = tmp_path / "counterfactual", tmp_path / "counterfactual.txt"
    diagnostic_suite.run_counterfactual("http://127.0.0.1:1", step_dir, log_path, 5.0)

    result = json.loads((step_dir / "result.json").read_text(encoding="utf-8"))
    assert clients == {("http://127.0.0.1:1", 5.0)}
    pairs = result["overall_total_pairs"]
    assert pairs >= 150
    assert len(dag_calls) == 2 * pairs
    assert len(predict_calls) == 2 * pairs
    assert result["overall_dag_misapplication_rate"] == pytest.approx(1.0)
    assert result["overall_monolithic_misapplication_rate"] == pytest.approx(1.0)
    assert "反事実対照テスト" in log_path.read_text(encoding="utf-8")


def test_main_run_calls_module_main_through_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run` が実際の `make_step_runner` を通して、評価モジュールの `main` に引数を渡すことを確かめる。"""
    received: list[list[str]] = []

    def fake_main(argv: list[str]) -> None:
        received.append(argv)
        output = Path(argv[argv.index("--output-dir") + 1])
        output.mkdir(parents=True)
        write_records(output / "records.jsonl", noul_records())
        (output / "summary.json").write_text("{}", encoding="utf-8")
        print("集計")

    original_import = diagnostic_suite.importlib.import_module

    def fake_import(name: str) -> object:
        if name == "eval.noul.noul_diagnostic":
            return type("FakeModule", (), {"main": staticmethod(fake_main)})
        return original_import(name)

    monkeypatch.setattr(diagnostic_suite.importlib, "import_module", fake_import)
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
                "--timeout",
                "7",
            ]
        )
        == 0
    )
    (step,) = select_steps(build_steps(SuiteInputs()), ["noul_question"], [])
    assert received == [
        [*step_argv(step, "http://127.0.0.1:1", output_dir), "--timeout", "7.0"]
    ]
    assert (output_dir / "noul_question.txt").read_text(encoding="utf-8") == "集計\n"
    assert "noul_question   n=2" in (output_dir / "derived_metrics.txt").read_text(
        encoding="utf-8"
    )


def test_managed_server_appends_server_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """続きからの実行でサーバーを起動し直しても、前回のサーバーの出力を残すことを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "echo started; sleep 30")
    log_path = tmp_path / "server.log"
    log_path.write_text("前回の出力\n", encoding="utf-8")
    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: True)
    with diagnostic_suite.managed_server(fake_bin, Path("model"), 18099, log_path):
        time.sleep(0.3)
    text = log_path.read_text(encoding="utf-8")
    assert text.startswith("前回の出力\n")
    assert "サーバーを起動" in text
    assert text.rstrip().endswith("started")


# --- 基準時刻の設定 ---

REFERENCE_TIME = "2026-01-01T00:00:00Z"
OTHER_REFERENCE_TIME = "2025-06-30T09:00:00+09:00"
TIME_ENV = "SOKUTO_REFERENCE_TIME"
NO_ATTACH_ENV = "SOKUTO_NO_ATTACH_REFERENCE_TIME"


def clear_reference_time_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """基準時刻の環境変数を、テストの間だけ未設定にする。"""
    monkeypatch.delenv(TIME_ENV, raising=False)
    monkeypatch.delenv(NO_ATTACH_ENV, raising=False)


@pytest.mark.parametrize(
    ("reference_time", "no_attach", "environ", "expected"),
    [
        (None, False, {}, (None, True)),
        (REFERENCE_TIME, False, {}, (REFERENCE_TIME, True)),
        (None, True, {}, (None, False)),
        (REFERENCE_TIME, True, {}, (REFERENCE_TIME, False)),
        (f"  {REFERENCE_TIME} ", False, {}, (REFERENCE_TIME, True)),
        (None, False, {TIME_ENV: REFERENCE_TIME}, (REFERENCE_TIME, True)),
        (None, False, {TIME_ENV: f" {REFERENCE_TIME}\n"}, (REFERENCE_TIME, True)),
        (
            REFERENCE_TIME,
            False,
            {TIME_ENV: OTHER_REFERENCE_TIME},
            (REFERENCE_TIME, True),
        ),
        (None, False, {TIME_ENV: ""}, (None, True)),
        (None, False, {TIME_ENV: "   "}, (None, True)),
        (None, True, {NO_ATTACH_ENV: "0"}, (None, False)),
    ],
    ids=[
        "default",
        "arg_time",
        "arg_no_attach",
        "arg_both",
        "arg_time_trimmed",
        "env_time",
        "env_time_trimmed",
        "arg_time_over_env",
        "env_time_empty",
        "env_time_blank",
        "flag_over_env_false",
    ],
)
def test_resolve_reference_time_settings(
    reference_time: str | None,
    no_attach: bool,
    environ: dict[str, str],
    expected: tuple[str | None, bool],
) -> None:
    """引数を環境変数より優先し、空白のみの環境変数を未指定と扱うことを確かめる。"""
    assert resolve_reference_time_settings(
        reference_time, no_attach, environ
    ) == ReferenceTimeSettings(*expected)


@pytest.mark.parametrize(
    ("value", "attach"),
    [
        ("1", False),
        ("true", False),
        ("TRUE", False),
        ("Yes", False),
        ("on", False),
        ("0", True),
        ("false", True),
        ("no", True),
        ("OFF", True),
        ("", True),
        ("maybe", True),
        (" 1", True),
        ("y", True),
    ],
)
def test_resolve_reference_time_settings_no_attach_env(
    value: str, attach: bool
) -> None:
    """付加を止める環境変数を、サーバーと同じ規則で解釈することを確かめる。"""
    settings = resolve_reference_time_settings(None, False, {NO_ATTACH_ENV: value})
    assert settings.attach_reference_time is attach


@pytest.mark.parametrize("value", ["", "  "], ids=["empty", "blank"])
def test_resolve_reference_time_settings_rejects_blank_argument(value: str) -> None:
    """空の引数は、未指定や環境変数の値に置き換えず、ValueError にすることを確かめる。"""
    with pytest.raises(ValueError, match="--reference-time"):
        resolve_reference_time_settings(value, False, {TIME_ENV: REFERENCE_TIME})


@pytest.mark.parametrize(
    ("settings", "extra"),
    [
        (None, []),
        (ReferenceTimeSettings(), []),
        (
            ReferenceTimeSettings(reference_time=REFERENCE_TIME),
            ["--reference-time", REFERENCE_TIME],
        ),
        (
            ReferenceTimeSettings(attach_reference_time=False),
            ["--no-attach-reference-time"],
        ),
        (
            ReferenceTimeSettings(REFERENCE_TIME, False),
            ["--reference-time", REFERENCE_TIME, "--no-attach-reference-time"],
        ),
    ],
    ids=["none", "default", "time", "no_attach", "both"],
)
def test_server_command_reference_time_settings(
    settings: ReferenceTimeSettings | None, extra: list[str]
) -> None:
    """指定した設定だけを、起動コマンドの末尾に足すことを確かめる。"""
    base = server_command(Path("bin/sokuto"), Path("models/x"), 18081)
    assert server_command(Path("bin/sokuto"), Path("models/x"), 18081, settings) == [
        *base,
        *extra,
    ]


def run_with_model_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: Sequence[str]
) -> tuple[list[object], dict[str, Any]]:
    """サーバーと評価を代わりの関数にして `run --model-dir` を実行する。

    サーバーの起動に渡った基準時刻の設定の並びと、`suite.json` の内容を返す。
    """
    calls, manifest = run_with_fake_server(tmp_path, monkeypatch, extra)
    return [call.get("settings") for call in calls], manifest


def run_with_fake_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: Sequence[str]
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    """サーバーと評価を代わりの関数にして `run --model-dir` を実行する。

    サーバーの起動に名前付きで渡った引数の並びと、`suite.json` の内容を返す。
    """
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"onnx")
    sokuto_bin = tmp_path / "sokuto"
    sokuto_bin.write_text("", encoding="utf-8")
    passed: list[dict[str, object]] = []

    @contextlib.contextmanager
    def fake_server(*args: object, **kwargs: object) -> Iterator[str]:
        passed.append(dict(kwargs))
        yield "http://127.0.0.1:18077"

    monkeypatch.setattr(diagnostic_suite, "managed_server", fake_server)
    monkeypatch.setattr(
        diagnostic_suite,
        "make_step_runner",
        lambda base_url, timeout_sec: lambda step, out: None,
    )
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--model-dir",
                str(model_dir),
                "--sokuto-bin",
                str(sokuto_bin),
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
                *extra,
            ]
        )
        == 0
    )
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    return passed, manifest


@pytest.mark.parametrize(
    ("extra", "environ", "expected"),
    [
        ([], {}, ReferenceTimeSettings()),
        (
            ["--reference-time", REFERENCE_TIME],
            {},
            ReferenceTimeSettings(REFERENCE_TIME, True),
        ),
        (
            ["--no-attach-reference-time"],
            {},
            ReferenceTimeSettings(None, False),
        ),
        (
            ["--reference-time", REFERENCE_TIME, "--no-attach-reference-time"],
            {},
            ReferenceTimeSettings(REFERENCE_TIME, False),
        ),
        (
            [],
            {TIME_ENV: OTHER_REFERENCE_TIME, NO_ATTACH_ENV: "1"},
            ReferenceTimeSettings(OTHER_REFERENCE_TIME, False),
        ),
    ],
    ids=["default", "time", "no_attach", "both", "env"],
)
def test_main_run_passes_and_records_reference_time_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    environ: dict[str, str],
    expected: ReferenceTimeSettings,
) -> None:
    """設定をサーバーの起動に渡し、同じ値と起動コマンドを `suite.json` に記録することを確かめる。"""
    clear_reference_time_env(monkeypatch)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    passed, manifest = run_with_model_dir(tmp_path, monkeypatch, extra)
    assert passed == [expected]
    assert manifest["reference_time_settings"] == {
        "reference_time": expected.reference_time,
        "attach_reference_time": expected.attach_reference_time,
    }
    assert manifest["server_command"] == server_command(
        tmp_path / "sokuto", tmp_path / "model", 18080, expected
    )


def test_main_run_with_base_url_records_unknown_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """起動済みのサーバーの設定は分からないため、環境変数があっても記録を None にすることを確かめる。"""
    monkeypatch.setenv(TIME_ENV, REFERENCE_TIME)
    monkeypatch.setattr(
        diagnostic_suite,
        "make_step_runner",
        lambda base_url, timeout_sec: lambda step, out: None,
    )
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
            ]
        )
        == 0
    )
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["reference_time_settings"] is None


@pytest.mark.parametrize(
    "extra",
    [["--reference-time", REFERENCE_TIME], ["--no-attach-reference-time"]],
    ids=["time", "no_attach"],
)
def test_main_run_rejects_reference_time_settings_with_base_url(
    tmp_path: Path, extra: list[str]
) -> None:
    """起動済みのサーバーには設定を渡せないため、何も書かずに終了することを確かめる。"""
    output_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
                *extra,
            ]
        )
    assert error.value.code == 2
    assert "--model-dir" in str(error.value)
    assert extra[0] in str(error.value)
    assert not output_dir.exists()


def test_main_run_rejects_blank_reference_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空の基準時刻を指定した場合、サーバーを起動せず、何も書かずに終了することを確かめる。"""
    clear_reference_time_env(monkeypatch)
    with pytest.raises(SystemExit) as error:
        run_with_model_dir(tmp_path, monkeypatch, ["--reference-time", " "])
    assert error.value.code == 2
    assert "--reference-time" in str(error.value)
    assert not (tmp_path / "out").exists()


def test_managed_server_passes_settings_to_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """設定の引数を付けて、サーバーのプロセスを起動することを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    commands: list[list[str]] = []
    original_popen = diagnostic_suite.subprocess.Popen

    def recording_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        commands.append(command)
        return original_popen(command, **kwargs)

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", recording_popen)
    settings = ReferenceTimeSettings(REFERENCE_TIME, False)
    with diagnostic_suite.managed_server(
        fake_bin,
        Path("model"),
        18099,
        tmp_path / "server.log",
        settings=settings,
    ):
        pass
    (command,) = commands
    assert command[-3:] == [
        "--reference-time",
        REFERENCE_TIME,
        "--no-attach-reference-time",
    ]


# --- 旧構成 (契約 v1) のモデルの互換フラグ ---

ALLOW_V1_ENV = "SOKUTO_ALLOW_CONTRACT_V1"


@pytest.mark.parametrize(
    ("extra", "environ", "expected"),
    [
        ([], {}, False),
        (["--allow-contract-v1"], {}, True),
        ([], {ALLOW_V1_ENV: "1"}, True),
        ([], {ALLOW_V1_ENV: "TRUE"}, True),
        ([], {ALLOW_V1_ENV: "0"}, False),
        ([], {ALLOW_V1_ENV: "maybe"}, False),
        (["--allow-contract-v1"], {ALLOW_V1_ENV: "0"}, True),
    ],
    ids=["default", "flag", "env_1", "env_true", "env_0", "env_other", "flag_over_env"],
)
def test_main_run_passes_and_records_allow_contract_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
    environ: dict[str, str],
    expected: bool,
) -> None:
    """互換フラグの設定をサーバーの起動に渡し、同じ値と起動コマンドを `suite.json` に記録することを確かめる。

    起動するサーバーは環境変数を引き継ぐため、引数が無くても環境変数が真なら有効として扱う。
    """
    clear_reference_time_env(monkeypatch)
    monkeypatch.delenv(ALLOW_V1_ENV, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)

    calls, manifest = run_with_fake_server(tmp_path, monkeypatch, extra)

    assert [call.get("allow_contract_v1") for call in calls] == [expected]
    assert manifest["allow_contract_v1"] is expected
    assert manifest["server_command"] == server_command(
        tmp_path / "sokuto",
        tmp_path / "model",
        18080,
        ReferenceTimeSettings(),
        allow_contract_v1=expected,
    )
    assert ("--allow-contract-v1" in manifest["server_command"]) is expected


def test_main_run_with_base_url_records_unknown_allow_contract_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """起動済みのサーバーの設定は分からないため、環境変数があっても記録を None にすることを確かめる。"""
    monkeypatch.setenv(ALLOW_V1_ENV, "1")
    monkeypatch.setattr(
        diagnostic_suite,
        "make_step_runner",
        lambda base_url, timeout_sec: lambda step, out: None,
    )
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
            ]
        )
        == 0
    )
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["allow_contract_v1"] is None


def test_main_run_rejects_allow_contract_v1_with_base_url(tmp_path: Path) -> None:
    """起動済みのサーバーには互換フラグを渡せないため、何も書かずに終了することを確かめる。"""
    output_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "noul_question",
                "--allow-contract-v1",
            ]
        )
    assert error.value.code == 2
    assert "--model-dir" in str(error.value)
    assert "--allow-contract-v1" in str(error.value)
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("settings", "allow_contract_v1", "extra"),
    [
        (None, True, ["--allow-contract-v1"]),
        (
            ReferenceTimeSettings(REFERENCE_TIME, False),
            True,
            [
                "--reference-time",
                REFERENCE_TIME,
                "--no-attach-reference-time",
                "--allow-contract-v1",
            ],
        ),
        (
            ReferenceTimeSettings(REFERENCE_TIME),
            False,
            ["--reference-time", REFERENCE_TIME],
        ),
    ],
    ids=["flag_only", "with_reference_time", "without_flag"],
)
def test_server_command_allow_contract_v1(
    settings: ReferenceTimeSettings | None,
    allow_contract_v1: bool,
    extra: list[str],
) -> None:
    """互換フラグを指定した場合だけ、起動コマンドの末尾に足すことを確かめる。"""
    base = server_command(Path("bin/sokuto"), Path("models/x"), 18081)
    assert server_command(
        Path("bin/sokuto"),
        Path("models/x"),
        18081,
        settings,
        allow_contract_v1=allow_contract_v1,
    ) == [*base, *extra]


def test_managed_server_passes_allow_contract_v1_to_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """互換フラグを付けて、サーバーのプロセスを起動することを確かめる。"""
    fake_bin = write_fake_server(tmp_path / "fake-sokuto", "sleep 30")
    commands: list[list[str]] = []
    original_popen = diagnostic_suite.subprocess.Popen

    def recording_popen(command: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        commands.append(command)
        return original_popen(command, **kwargs)

    monkeypatch.setattr(diagnostic_suite, "_responds", lambda base_url: False)
    monkeypatch.setattr(diagnostic_suite, "_is_ready", lambda base_url: True)
    monkeypatch.setattr(diagnostic_suite.subprocess, "Popen", recording_popen)
    with diagnostic_suite.managed_server(
        fake_bin,
        Path("model"),
        18099,
        tmp_path / "server.log",
        allow_contract_v1=True,
    ):
        pass
    (command,) = commands
    assert command[-1] == "--allow-contract-v1"


# --- 受け皿の意図の指定 ---

CATCH_ALL_MODULES = {
    "eval.choice.choice_diagnostic",
    "eval.ood.ood_near",
    "eval.ood.ood_mid",
    "eval.ood.ood_far",
}


def test_build_steps_adds_catch_all_option_only_to_banking77_modules() -> None:
    """指定がある場合、Banking77-ja の候補を使う評価の引数だけに `--include-catch-all` が加わることの確認。"""
    inputs = SuiteInputs(massive=Path("m.parquet"), jsquad=Path("j.json"))
    default = build_steps(inputs)
    included = build_steps(inputs, include_catch_all=True)
    assert [step.name for step in included] == [step.name for step in default]
    for before, after in zip(default, included, strict=True):
        assert "--include-catch-all" not in before.args
        extra = ("--include-catch-all",) if before.module in CATCH_ALL_MODULES else ()
        assert after.args == (*before.args, *extra), before.name


@pytest.mark.parametrize(
    ("options", "expected"), [([], False), (["--include-catch-all"], True)]
)
def test_main_run_passes_and_records_catch_all_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    expected: bool,
) -> None:
    """指定の有無が評価の引数に渡り、`suite.json` に記録されることの確認。"""
    received: list[SuiteStep] = []
    monkeypatch.setattr(
        diagnostic_suite,
        "make_step_runner",
        lambda base_url, timeout_sec: lambda step, out: received.append(step),
    )
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--base-url",
                "http://127.0.0.1:1",
                "--output-dir",
                str(output_dir),
                "--steps",
                "choice_conditions",
                "noul_question",
                *options,
            ]
        )
        == 0
    )
    assert [("--include-catch-all" in step.args) for step in received] == [
        expected,
        False,
    ]
    manifest = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert manifest["include_catch_all"] is expected


def test_git_state_reads_repository_of_this_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """実行したディレクトリによらず、このモジュールのあるリポジトリの状態を読む。"""
    seen: list[Path | None] = []

    def fake_read_git_state(cwd: Path | None = None) -> tuple[str, bool]:
        seen.append(cwd)
        return "abc123", False

    monkeypatch.setattr(diagnostic_suite, "read_git_state", fake_read_git_state)

    assert diagnostic_suite._git_state() == ("abc123", False)
    assert seen == [Path(diagnostic_suite.__file__).resolve().parent]
