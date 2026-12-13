"""契約 v2 の結合テストに使う、小さなモデルのフィクスチャ作成のテスト。"""

import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch

from contract import CalibrationConfig
from export import contract_fixtures
from export.bundle import create_artifact_bundle
from export.contract_fixtures import (
    FIXTURE_FILE_NAME,
    FIXTURE_MODEL_NAMES,
    MAX_PROBABILITY,
    MIN_TYPE_LOGIT_DIFF,
    TYPE_SWITCH_CASE_ID,
    build_contract_calibration,
    build_contract_scenarios,
    check_temperature_sensitivity,
    check_type_discrimination,
    create_contract_fixtures,
)
from export.exporter import export_onnx_model
from export.generate_parity_fixtures import (
    SERVER_CHUNK_SIZE,
    matches_bucket,
    resolve_temperature,
    server_chunk_limit,
)
from export.quantize import quantize_onnx_model
from export.type_switch_task import (
    build_tiny_decision_model,
    build_type_switch_samples,
    build_type_switch_tokenizer,
)
from models.decision_head import FILM_PARAMETER_NAME

COARSE_TO_FINE_THRESHOLD = 30
"""サーバーが粗密探索で候補を絞り始める、Choice の候補数の閾値。この数までは絞らない。"""

TYPE_IDS = {"choice": 0, "score": 1, "noul": 2}
"""質問の型の番号。"""


def scenario_questions() -> list[tuple[str, str, dict[str, Any]]]:
    """全ケースの (ケース ID, 質問 ID, 質問) を返す。"""
    return [
        (scenario["id"], question_id, question)
        for scenario in build_contract_scenarios()
        for question_id, question in scenario["questions"].items()
    ]


def option_count(question: dict[str, Any]) -> int:
    """質問の候補数を返す。"""
    return 2 if question["type"] == "noul" else len(question["criteria"])


# ---------------------------------------------------------------------------
# ケース (build_contract_scenarios)
# ---------------------------------------------------------------------------


def test_scenarios_have_unique_ids_and_server_safe_sizes() -> None:
    """ケースの ID は重複せず、サーバーが候補を絞る大きさの Choice は無い。"""
    scenarios = build_contract_scenarios()

    ids = [scenario["id"] for scenario in scenarios]
    assert len(ids) == len(set(ids))
    for case_id, question_id, question in scenario_questions():
        assert question["type"] in TYPE_IDS, (case_id, question_id)
        assert option_count(question) <= COARSE_TO_FINE_THRESHOLD, (
            case_id,
            question_id,
        )
        if question["type"] == "noul":
            assert "criteria" not in question, (case_id, question_id)
            # サーバーは、この形でない指示文を書き換える。
            assert question["instructions"].startswith("言明「"), (case_id, question_id)
        else:
            texts = (
                list(question["criteria"].values())
                if question["type"] == "choice"
                else question["criteria"]
            )
            assert len(set(texts)) == len(texts) and all(texts), (case_id, question_id)


def test_scenarios_use_only_vocabulary_of_the_tiny_tokenizer() -> None:
    """全ての入力は、小さなモデルの語彙で未知語にならない。"""
    tokenizer = build_type_switch_tokenizer(build_type_switch_samples())
    texts: list[str] = []
    for scenario in build_contract_scenarios():
        texts.append(scenario["state"])
        for question in scenario["questions"].values():
            texts.append(question["instructions"])
            criteria = question.get("criteria")
            if isinstance(criteria, dict):
                texts += list(criteria.values())
            elif criteria is not None:
                texts += criteria

    unknown = {
        text
        for text in texts
        if tokenizer.unk_token_id in tokenizer.encode(text, add_special_tokens=False)
    }

    assert unknown == set()


def test_type_switch_case_differs_only_in_question_type() -> None:
    """型の切り替えのケースは、3 問の指示文と候補の文が同じで、どの型も型の番号と違う行にある。"""
    (case,) = [s for s in build_contract_scenarios() if s["id"] == TYPE_SWITCH_CASE_ID]
    # 期待値の生成と照合は、質問 ID の順に行を並べる。
    questions = [question for _, question in sorted(case["questions"].items())]

    types = [question["type"] for question in questions]
    assert sorted(types) == ["choice", "noul", "score"]
    assert all(TYPE_IDS[t] != row for row, t in enumerate(types))
    assert len({question["instructions"] for question in questions}) == 1
    by_type = {question["type"]: question for question in questions}
    choice_texts = [text for _, text in sorted(by_type["choice"]["criteria"].items())]
    assert choice_texts == by_type["score"]["criteria"] == ["真 (True)", "偽 (False)"]


@pytest.mark.parametrize(
    ("question_type", "bucket"),
    [
        ("choice", "2"),
        ("choice", "3-5"),
        ("choice", "6-10"),
        ("choice", "11+"),
        ("score", "2-5"),
        ("score", "6-10"),
    ],
)
def test_scenarios_cover_every_temperature_bucket(
    question_type: str, bucket: str
) -> None:
    """温度の区間は、どれも 1 問以上が使う。"""
    counts = [
        option_count(question)
        for _, _, question in scenario_questions()
        if question["type"] == question_type
    ]

    assert any(matches_bucket(bucket, count) for count in counts)


def test_scenarios_include_a_mixed_batch_with_different_lengths() -> None:
    """3 つの型、違う候補数、違う長さの指示文が混ざるケースがある。"""
    assert any(
        {q["type"] for q in s["questions"].values()} == set(TYPE_IDS)
        and len({option_count(q) for q in s["questions"].values()}) >= 3
        and len({len(q["instructions"]) for q in s["questions"].values()}) >= 3
        for s in build_contract_scenarios()
    )


def test_scenarios_include_requests_split_into_batches() -> None:
    """質問数の上限を超えるケースと、長い State で上限が下がるケースがある。"""
    tokenizer = build_type_switch_tokenizer(build_type_switch_samples())
    over_default_limit = False
    over_long_state_limit = False
    for scenario in build_contract_scenarios():
        num_tokens = len(tokenizer.encode(scenario["state"], add_special_tokens=False))
        limit = server_chunk_limit(num_tokens)
        num_questions = len(scenario["questions"])
        if limit == SERVER_CHUNK_SIZE:
            over_default_limit = over_default_limit or num_questions > limit
        else:
            over_long_state_limit = over_long_state_limit or num_questions > limit

    assert over_default_limit
    assert over_long_state_limit


# ---------------------------------------------------------------------------
# 較正設定 (build_contract_calibration)
# ---------------------------------------------------------------------------


def test_calibration_has_distinct_temperature_per_type_and_bucket() -> None:
    """温度は型と区間ごとに違い、取り違えると確率が変わる。"""
    source = CalibrationConfig().to_dict()
    original = copy.deepcopy(source)

    calibration = build_contract_calibration(source)

    temperature_map = calibration["temperature_map"]
    temperatures = [
        *temperature_map["choice"].values(),
        *temperature_map["score"].values(),
        temperature_map["noul"],
        calibration["default_temperature"],
    ]
    assert len(set(temperatures)) == len(temperatures)
    # 小さなモデルのロジットは数十になるため、確率が飽和しない大きさの温度にする。
    assert min(temperature_map["choice"].values()) >= 4.0
    assert list(temperature_map["choice"]) == ["2", "3-5", "6-10", "11+"]
    assert list(temperature_map["score"]) == ["2-5", "6-10"]
    assert temperature_map.get("noul_bias", 0.0) == 0.0
    assert calibration["gating_thresholds"] == original["gating_thresholds"]
    assert source == original


# ---------------------------------------------------------------------------
# 型の取り違えを検出できるかの確認 (check_type_discrimination)
# ---------------------------------------------------------------------------


def fixtures_with_logits(rows: dict[str, list[float]]) -> dict[str, Any]:
    """型ごとの生ロジットを持つ、型の切り替えのケースだけのフィクスチャを作る。"""
    return {
        "cases": [
            {
                "id": TYPE_SWITCH_CASE_ID,
                "questions": {f"q_{t}": {"type": t} for t in rows},
                "expected": {
                    "answers": {f"q_{t}": {"logits": v} for t, v in rows.items()}
                },
            }
        ]
    }


def test_discrimination_accepts_logits_that_depend_on_type() -> None:
    """どの 2 つの型もロジットが違えば合格する。1 候補だけの差でもよい。"""
    step = MIN_TYPE_LOGIT_DIFF * 2
    check_type_discrimination(
        fixtures_with_logits(
            {
                "choice": [1.0, 2.0],
                "score": [1.0, 2.0 + step],
                "noul": [1.0, 2.0 - step],
            }
        )
    )


@pytest.mark.parametrize(
    "same_pair",
    [("choice", "score"), ("choice", "noul"), ("score", "noul")],
    ids=["choice-score", "choice-noul", "score-noul"],
)
def test_discrimination_rejects_types_with_close_logits(
    same_pair: tuple[str, str],
) -> None:
    """2 つの型のロジットの差が下限以下なら拒否する。"""
    rows = {"choice": [1.0, 2.0], "score": [3.0, 4.0], "noul": [5.0, 6.0]}
    first, second = same_pair
    rows[second] = [value + MIN_TYPE_LOGIT_DIFF / 2 for value in rows[first]]

    with pytest.raises(ValueError, match="型の取り違えを検出できません"):
        check_type_discrimination(fixtures_with_logits(rows))


def test_discrimination_rejects_missing_type() -> None:
    """3 つの型が揃わないケースは拒否する。"""
    with pytest.raises(ValueError, match="3 つの型"):
        check_type_discrimination(
            fixtures_with_logits({"choice": [1.0], "score": [2.0]})
        )


def test_discrimination_rejects_missing_case() -> None:
    """型の切り替えのケースが無ければ拒否する。"""
    with pytest.raises(ValueError, match=TYPE_SWITCH_CASE_ID):
        check_type_discrimination({"cases": []})


def fixtures_with_answers(answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """質問 ID ごとの回答を持つ、1 ケースだけのフィクスチャを作る。"""
    return {"cases": [{"id": "case", "expected": {"answers": answers}}]}


def test_temperature_sensitivity_accepts_unsaturated_probabilities() -> None:
    """全ての確率が上限の内側なら合格する。確率が上限にほぼ達する場合も、上限未満なら合格する。"""
    edge = MAX_PROBABILITY - 1.0e-9
    check_temperature_sensitivity(
        fixtures_with_answers(
            {
                "choice": {"probabilities": {"a": edge, "b": 1.0 - edge}, "noul": None},
                "score": {"probabilities": {"0": 0.2, "1": 0.8}, "noul": None},
                "noul": {"probabilities": None, "noul": 1.0 - edge},
                "noul_high": {"probabilities": None, "noul": edge},
            }
        )
    )


@pytest.mark.parametrize(
    "answer",
    [
        {
            "probabilities": {"a": MAX_PROBABILITY, "b": 1.0 - MAX_PROBABILITY},
            "noul": None,
        },
        {"probabilities": {"a": 1.0, "b": 0.0}, "noul": None},
        {"probabilities": None, "noul": MAX_PROBABILITY},
        {"probabilities": None, "noul": 1.0 - MAX_PROBABILITY},
        {"probabilities": None, "noul": 0.0},
    ],
    ids=[
        "choice-at-limit",
        "choice-one",
        "noul-at-high-limit",
        "noul-at-low-limit",
        "noul-zero",
    ],
)
def test_temperature_sensitivity_rejects_saturated_probability(
    answer: dict[str, Any],
) -> None:
    """上限以上の確率と、Noul の両端の値は、場所を示して拒否する。"""
    with pytest.raises(ValueError, match="温度の取り違えを検出できません.*case/q"):
        check_temperature_sensitivity(fixtures_with_answers({"q": answer}))


def test_temperature_sensitivity_checks_every_answer() -> None:
    """飽和した回答が 1 つでも後ろにあれば拒否する。"""
    with pytest.raises(ValueError, match="case/late"):
        check_temperature_sensitivity(
            fixtures_with_answers(
                {
                    "early": {"probabilities": {"a": 0.5, "b": 0.5}, "noul": None},
                    "late": {"probabilities": {"a": 0.999, "b": 0.001}, "noul": None},
                }
            )
        )


def test_temperature_sensitivity_checks_every_case() -> None:
    """飽和した回答が後のケースにあっても拒否する。"""
    fixtures = fixtures_with_answers(
        {"q": {"probabilities": {"a": 0.5, "b": 0.5}, "noul": None}}
    )
    fixtures["cases"].append(
        {
            "id": "later",
            "expected": {
                "answers": {"q": {"probabilities": {"a": 1.0, "b": 0.0}, "noul": None}}
            },
        }
    )

    with pytest.raises(ValueError, match="later/q"):
        check_temperature_sensitivity(fixtures)


def test_generated_fixtures_do_not_saturate(gate_dir: Path, tmp_path: Path) -> None:
    """未学習の小さなモデルから作ったフィクスチャは、温度の取り違えを検出できる。"""
    (path, _) = create_contract_fixtures(gate_dir, tmp_path / "out")
    check_temperature_sensitivity(json.loads(path.read_text("utf-8")))


def test_create_writes_no_fixtures_when_probabilities_saturate(
    gate_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """確率が飽和したフィクスチャは、書き出さずに拒否する。"""
    monkeypatch.setattr(
        contract_fixtures,
        "check_temperature_sensitivity",
        lambda fixtures: (_ for _ in ()).throw(ValueError("飽和した確率があります。")),
    )

    with pytest.raises(ValueError, match="飽和した確率"):
        create_contract_fixtures(gate_dir, tmp_path / "out")

    assert not list((tmp_path / "out").rglob(FIXTURE_FILE_NAME))


# ---------------------------------------------------------------------------
# バンドルとフィクスチャの作成 (create_contract_fixtures)
# ---------------------------------------------------------------------------


def write_gate_output(gate_dir: Path, type_dependent: bool = True) -> None:
    """`behavior_gate` の出力と同じ配置で、未学習の小さなモデルのバンドルを書き出す。"""
    tokenizer = build_type_switch_tokenizer(build_type_switch_samples())
    model = build_tiny_decision_model(vocab_size=len(tokenizer))
    if type_dependent:
        # FiLM は 0 で初期化されるため、型で出力が変わるように乱数を入れる。
        generator = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if FILM_PARAMETER_NAME in name:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator))
    fp32 = export_onnx_model(model, gate_dir / "bundle" / "model.onnx")
    create_artifact_bundle(gate_dir / "bundle", fp32, tokenizer, model.backbone)
    int8 = quantize_onnx_model(fp32, gate_dir / "int8" / "model.onnx").output_path
    create_artifact_bundle(int8.parent, int8, tokenizer, model.backbone)


@pytest.fixture(scope="module")
def gate_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """型で出力が変わる小さなモデルの、`behavior_gate` の出力。"""
    path = tmp_path_factory.mktemp("gate")
    write_gate_output(path)
    return path


def digest_tree(root: Path) -> dict[str, str]:
    """ディレクトリの全ファイルの、相対パスと SHA-256 を返す。"""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_create_writes_bundle_and_fixtures_per_model(
    gate_dir: Path, tmp_path: Path
) -> None:
    """FP32 と量子化後のモデルごとに、対応するモデルのバンドルとフィクスチャを作る。"""
    before = digest_tree(gate_dir)

    paths = create_contract_fixtures(gate_dir, tmp_path / "out")

    assert paths == [
        tmp_path / "out" / name / FIXTURE_FILE_NAME for name in FIXTURE_MODEL_NAMES
    ]
    assert digest_tree(gate_dir) == before
    logits_by_model = []
    for path, source in zip(paths, ("bundle", "int8"), strict=True):
        model_dir = path.parent
        model_bytes = (model_dir / "model.onnx").read_bytes()
        assert model_bytes == (gate_dir / source / "model.onnx").read_bytes()
        assert (model_dir / "tokenizer.json").is_file()

        calibration = json.loads((model_dir / "calibration.json").read_text("utf-8"))
        assert calibration["contract_version"] == "2.0"
        assert calibration["model_sha256"] == hashlib.sha256(model_bytes).hexdigest()
        expected = build_contract_calibration(CalibrationConfig().to_dict())
        assert calibration["temperature_map"] == expected["temperature_map"]

        fixtures = json.loads(path.read_text("utf-8"))
        assert [case["id"] for case in fixtures["cases"]] == [
            scenario["id"] for scenario in build_contract_scenarios()
        ]
        # 期待値の温度は、組にした較正設定の区間の値になる。
        config = CalibrationConfig.load(model_dir / "calibration.json")
        for case in fixtures["cases"]:
            for question_id, answer in case["expected"]["answers"].items():
                question = case["questions"][question_id]
                assert answer["temperature"] == resolve_temperature(
                    config, question["type"], option_count(question)
                )
                assert len(answer["logits"]) == option_count(question)
        logits_by_model.append(
            [
                answer["logits"]
                for case in fixtures["cases"]
                for answer in case["expected"]["answers"].values()
            ]
        )
    # 量子化後の期待値は、量子化後のモデルで計算した値になる。
    assert logits_by_model[0] != logits_by_model[1]


def test_create_accepts_existing_empty_output(gate_dir: Path, tmp_path: Path) -> None:
    """出力先が空のディレクトリなら作成できる。"""
    output = tmp_path / "out"
    output.mkdir()

    assert all(path.is_file() for path in create_contract_fixtures(gate_dir, output))


@pytest.mark.parametrize("kind", ["directory", "file"])
def test_create_rejects_used_output(gate_dir: Path, tmp_path: Path, kind: str) -> None:
    """空でないディレクトリやファイルは上書きしない。"""
    output = tmp_path / "out"
    if kind == "directory":
        output.mkdir()
        (output / "keep.txt").write_text("keep", encoding="utf-8")
    else:
        output.write_text("keep", encoding="utf-8")
    before = digest_tree(tmp_path)

    with pytest.raises(FileExistsError):
        create_contract_fixtures(gate_dir, output)

    assert digest_tree(tmp_path) == before


@pytest.mark.parametrize(
    "missing",
    [
        "bundle/model.onnx",
        "bundle/tokenizer.json",
        "bundle/calibration.json",
        "bundle/tokenizer_config.json",
        "bundle/config.json",
        "int8/model.onnx",
        "int8/config.json",
    ],
)
def test_create_rejects_incomplete_gate_output(
    gate_dir: Path, tmp_path: Path, missing: str
) -> None:
    """バンドルのファイルが欠けていれば、何も書き出さずに拒否する。"""
    incomplete = tmp_path / "gate"
    shutil.copytree(gate_dir, incomplete)
    (incomplete / missing).rename(tmp_path / "removed")

    with pytest.raises(FileNotFoundError, match=Path(missing).name):
        create_contract_fixtures(incomplete, tmp_path / "out")

    assert not (tmp_path / "out").exists()


def test_create_rejects_model_that_ignores_question_type(tmp_path: Path) -> None:
    """型で出力が変わらないモデルは、型の取り違えを検出できないため拒否する。"""
    write_gate_output(tmp_path / "gate", type_dependent=False)

    with pytest.raises(ValueError, match="型の取り違えを検出できません"):
        create_contract_fixtures(tmp_path / "gate", tmp_path / "out")

    assert not list((tmp_path / "out").rglob(FIXTURE_FILE_NAME))


def test_create_writes_no_fixtures_when_later_model_fails(
    gate_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """量子化後のモデルの確認で失敗した場合は、FP32 のフィクスチャも残さない。"""
    checked: list[dict[str, Any]] = []

    def fail_second(fixtures: dict[str, Any]) -> None:
        checked.append(fixtures)
        if len(checked) == len(FIXTURE_MODEL_NAMES):
            raise ValueError("2 つ目のモデルの確認に失敗。")

    monkeypatch.setattr(contract_fixtures, "check_type_discrimination", fail_second)

    with pytest.raises(ValueError, match="2 つ目のモデル"):
        create_contract_fixtures(gate_dir, tmp_path / "out")

    assert len(checked) == len(FIXTURE_MODEL_NAMES)
    assert not list((tmp_path / "out").rglob(FIXTURE_FILE_NAME))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_passes_arguments_and_prints_paths(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """引数のディレクトリで作成し、作ったフィクスチャのパスを表示する。"""
    calls: list[tuple[Path, Path]] = []

    def fake_create(gate: Path, output: Path) -> list[Path]:
        calls.append((gate, output))
        return [output / "fp32" / FIXTURE_FILE_NAME]

    monkeypatch.setattr(contract_fixtures, "create_contract_fixtures", fake_create)

    assert (
        contract_fixtures.main(
            ["--gate-dir", str(tmp_path / "g"), "--output-dir", str(tmp_path / "o")]
        )
        == 0
    )

    assert calls == [(tmp_path / "g", tmp_path / "o")]
    assert str(tmp_path / "o" / "fp32" / FIXTURE_FILE_NAME) in capsys.readouterr().out


@pytest.mark.parametrize("error", [FileNotFoundError, FileExistsError])
def test_main_exits_with_reason_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: type[Exception]
) -> None:
    """入力が足りず作成できない場合は、理由を示して終了コード 2 で終わる。"""

    def fail(gate: Path, output: Path) -> list[Path]:
        raise error("理由の本文")

    monkeypatch.setattr(contract_fixtures, "create_contract_fixtures", fail)

    with pytest.raises(SystemExit, match="理由の本文") as raised:
        contract_fixtures.main(
            ["--gate-dir", str(tmp_path), "--output-dir", str(tmp_path / "o")]
        )
    assert raised.value.code == 2


def test_main_returns_failure_when_generated_model_fails_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """作ったモデルが検査に不合格 (`ValueError`) の場合は、理由を示して終了コード 1 を返す。"""

    def fail(gate: Path, output: Path) -> list[Path]:
        raise ValueError("型で出力が変わりません")

    monkeypatch.setattr(contract_fixtures, "create_contract_fixtures", fail)

    code = contract_fixtures.main(
        ["--gate-dir", str(tmp_path), "--output-dir", str(tmp_path / "o")]
    )

    assert code == 1
    assert "型で出力が変わりません" in capsys.readouterr().err
