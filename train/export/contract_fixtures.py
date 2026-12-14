"""Rust の契約 v2 の結合テストに使う、小さなモデルのバンドルとフィクスチャを作るモジュール。

`export.behavior_gate` が書き出した小さなモデル (FP32 と量子化後) を複製し、
温度を区間ごとに変えた `calibration.json` を組にして、期待値の `fixtures.json` を作る。
照合は `crates/sokuto-server/tests/contract_v2_parity.rs` が行う。

小さなモデルの語彙は人工タスクの文字だけである。
このため、`export.generate_parity_fixtures` の標準のケースはほとんどが未知語になる。
ここでは、語彙の中の文字で作ったケースを使う。
INT8 の計算は CPU の命令セットで変わるため、フィクスチャは照合する機械で作る。

使い方 (`train/` で実行する。出力先は、空か存在しないディレクトリを指定する) は次のとおり。
    ```bash
    ORT_DISABLE_TELEMETRY=1 uv run python -m export.contract_fixtures \\
        --gate-dir <behavior_gate の出力先> --output-dir <出力先>
    ```
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from common.exit_codes import EXIT_FAILURE, EXIT_SUCCESS, exit_usage_error
from export.behavior_gate import FP32_BUNDLE_DIR_NAME, INT8_BUNDLE_DIR_NAME
from export.generate_parity_fixtures import generate_all_fixtures
from export.type_switch_task import (
    TYPE_SWITCH_INSTRUCTIONS,
    TYPE_SWITCH_OPTION_TEXTS,
    TYPE_SWITCH_QUESTION_TYPES,
    TYPE_SWITCH_SERIALS,
    build_type_switch_samples,
)

FIXTURE_FILE_NAME: str = "fixtures.json"
"""モデルのディレクトリに置くフィクスチャのファイル名。"""

FIXTURE_MODEL_NAMES: tuple[str, str] = ("fp32", "int8")
"""出力するモデルのディレクトリ名。FP32 と量子化後の順に並べる。"""

TYPE_SWITCH_CASE_ID: str = "type_switch_same_input"
"""入力が同じで、型だけが違う 3 問を持つケースの ID。"""

MIN_TYPE_LOGIT_DIFF: float = 1.0e-3
"""型の違いによる生ロジットの差の下限。FP32 の照合の許容差 (1e-4) の 10 倍で、動的 INT8 の許容差 (1e-3) と同じ大きさ。"""

MAX_PROBABILITY: float = 0.99
"""確率の上限。これ以上の確率 (Noul は 1 から引いた値が下限以下) は、温度を変えても値が動かないとみなす。"""

CONTRACT_DEFAULT_TEMPERATURE: float = 19.0
"""区間に当てはまらない場合の温度。"""

CONTRACT_TEMPERATURE_MAP: dict[str, Any] = {
    "choice": {"2": 8.0, "3-5": 11.0, "6-10": 14.0, "11+": 17.0},
    "score": {"2-5": 9.0, "6-10": 13.0},
    "noul": 15.0,
}
"""型と候補数の区間ごとの温度。

取り違えを検出できるように全て違う値にする。小さなモデルのロジットは数十になるため、
確率が 0 か 1 に飽和しない大きさにする。
"""

BUNDLE_FILE_NAMES: tuple[str, ...] = (
    "model.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "calibration.json",
)
"""バンドルから複製するファイル。"""


def build_contract_scenarios() -> list[dict[str, Any]]:
    """小さなモデルの語彙で作る、フィクスチャのケースを返す。

    Returns:
        list[dict[str, Any]]: ケース (`id`、`state`、`questions`、`gating`)。
            `generate_all_fixtures` の `scenarios` に渡す。
    """
    option_a, option_b = TYPE_SWITCH_OPTION_TEXTS
    type_switch = {
        # 質問 ID の順に Noul、Choice、Score が並び、型の番号はどの行の位置とも違う。
        "id": TYPE_SWITCH_CASE_ID,
        "state": "番号は甲。色は赤。形は角。大きさは大。",
        "questions": {
            "q1_noul": _noul(TYPE_SWITCH_INSTRUCTIONS),
            "q2_choice": _choice(TYPE_SWITCH_INSTRUCTIONS, [option_a, option_b]),
            "q3_score": _score(TYPE_SWITCH_INSTRUCTIONS, [option_a, option_b]),
        },
    }
    # 指示文の長さと候補数が違い、候補と系列の両方にパディングが付く。
    mixed_lengths = {
        "id": "mixed_lengths_and_candidates",
        "state": "番号は乙。色は青。形は丸。大きさは小。",
        "questions": {
            "q_a_score": _score(
                "大きさを判定せよ。", ["小", "さは小", "条件", "大きさ", "大きさは大"]
            ),
            "q_b_noul": _noul("言明「色は赤」の真偽を判定せよ。"),
            "q_c_choice": _choice(
                "条件を満たす色の形を判定せよ。番号は甲。",
                ["色は赤", "色は青", "形は丸", "形は角"],
            ),
            "q_d_noul": _noul("言明「形は丸」の真偽を判定せよ。"),
            "q_e_score": _score("条件の大きさ。", ["小", "大", "大きさは大"]),
        },
    }
    combinations = [
        f"{serial}は{color}の{shape}{size}"
        for serial, color, shape, size in itertools.product(
            "甲乙", "赤青", "丸角", "大小"
        )
    ]
    # 温度の区間をすべて使う。
    temperature_buckets = {
        "id": "temperature_buckets",
        "state": "番号は丙。色は赤。形は丸。大きさは小。",
        "questions": {
            "choice_k02": _choice("色を判定せよ。", ["赤", "青"]),
            "choice_k03": _choice("形を判定せよ。", ["丸", "角", "大きさ"]),
            "choice_k07": _choice("条件を判定せよ。", combinations[:7]),
            "choice_k16": _choice("番号の条件を判定せよ。", combinations),
            "score_m02": _score("大きさを判定せよ。", ["小", "大"]),
            "score_m07": _score("条件を判定せよ。", combinations[:7]),
        },
    }
    # 質問数がサーバーの 1 回の上限を超え、2 回の推論に分かれる。
    chunk_over_limit = {
        "id": "chunk_over_default_limit",
        "state": "番号は丁。色は青。形は角。大きさは大。",
        "questions": _cycled_questions(17),
    }
    # State が長く、1 回にまとめる質問数の上限が下がる。
    long_state = {
        "id": "long_state_split",
        "state": "".join(
            sample.state
            for sample in build_type_switch_samples()[
                :: len(TYPE_SWITCH_QUESTION_TYPES)
            ][:32]
        ),
        "questions": _cycled_questions(5),
    }
    return [
        {**case, "gating": None}
        for case in (
            type_switch,
            mixed_lengths,
            temperature_buckets,
            chunk_over_limit,
            long_state,
        )
    ]


def _noul(instructions: str) -> dict[str, Any]:
    """Noul の質問を作る。"""
    return {"type": "noul", "instructions": instructions}


def _choice(instructions: str, texts: Sequence[str]) -> dict[str, Any]:
    """候補キーを `c00`、`c01`、… とする Choice の質問を作る。"""
    criteria = {f"c{index:02d}": text for index, text in enumerate(texts)}
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _score(instructions: str, levels: Sequence[str]) -> dict[str, Any]:
    """Score の質問を作る。"""
    return {"type": "score", "instructions": instructions, "criteria": list(levels)}


def _cycled_questions(count: int) -> dict[str, dict[str, Any]]:
    """Noul、Choice、Score を順に繰り返す質問を作る。指示文は番号を変えて区別する。"""
    questions: dict[str, dict[str, Any]] = {}
    for index in range(count):
        serial = TYPE_SWITCH_SERIALS[index % len(TYPE_SWITCH_SERIALS)]
        instructions = f"番号は{serial}の条件を判定せよ。"
        question = (
            _noul(f"言明「番号は{serial}」の真偽を判定せよ。"),
            _choice(instructions, ["色は赤", "色は青", "形は丸"]),
            _score(instructions, ["小", "大"]),
        )[index % 3]
        questions[f"q{index:02d}"] = question
    return questions


def build_contract_calibration(source: Mapping[str, Any]) -> dict[str, Any]:
    """型と候補数の区間ごとに違う温度を持つ較正設定を作る。

    Args:
        source (Mapping[str, Any]): 元にする `calibration.json` の内容。変更しない。

    Returns:
        dict[str, Any]: 温度の設定を置き換えた較正設定。ほかの項目は元のままにする。
    """
    calibration = copy.deepcopy(dict(source))
    calibration["default_temperature"] = CONTRACT_DEFAULT_TEMPERATURE
    calibration["temperature_map"] = copy.deepcopy(CONTRACT_TEMPERATURE_MAP)
    return calibration


def check_type_discrimination(fixtures: Mapping[str, Any]) -> None:
    """フィクスチャが、質問の型の取り違えを検出できることを確かめる。

    入力が同じで型だけが違うケース (`TYPE_SWITCH_CASE_ID`) の生ロジットが、
    どの 2 つの型の間でも `MIN_TYPE_LOGIT_DIFF` より大きく違うことを求める。

    Args:
        fixtures (Mapping[str, Any]): `generate_all_fixtures` の戻り値。

    Raises:
        ValueError: ケースが無い場合、3 つの型が揃わない場合、ロジットの差が下限以下の場合。
    """
    case = next(
        (case for case in fixtures["cases"] if case["id"] == TYPE_SWITCH_CASE_ID), None
    )
    if case is None:
        raise ValueError(f"ケース {TYPE_SWITCH_CASE_ID} がありません。")
    answers = case["expected"]["answers"]
    logits = {
        question["type"]: answers[question_id]["logits"]
        for question_id, question in case["questions"].items()
    }
    expected_types = sorted(kind.value for kind in TYPE_SWITCH_QUESTION_TYPES)
    if sorted(logits) != expected_types:
        raise ValueError(
            f"{TYPE_SWITCH_CASE_ID} に 3 つの型が揃っていません: {sorted(logits)}。"
        )
    for first, second in itertools.combinations(expected_types, 2):
        diff = max(
            abs(a - b) for a, b in zip(logits[first], logits[second], strict=True)
        )
        if not diff > MIN_TYPE_LOGIT_DIFF:
            raise ValueError(
                f"型の取り違えを検出できません: {first} と {second} の生ロジットの差が {diff:.3e} で、"
                f"下限 {MIN_TYPE_LOGIT_DIFF:.1e} 以下です。"
            )


def check_temperature_sensitivity(fixtures: Mapping[str, Any]) -> None:
    """フィクスチャの確率が飽和せず、温度の取り違えを検出できることを確かめる。

    Choice と Score の全ての確率が `MAX_PROBABILITY` 未満で、
    Noul の確率が `1 - MAX_PROBABILITY` より大きく `MAX_PROBABILITY` 未満であることを求める。

    Args:
        fixtures (Mapping[str, Any]): `generate_all_fixtures` の戻り値。

    Raises:
        ValueError: 飽和した確率がある場合。
    """
    saturated: list[str] = []
    for case in fixtures["cases"]:
        for question_id, answer in case["expected"]["answers"].items():
            values = list((answer.get("probabilities") or {}).values())
            noul = answer.get("noul")
            if noul is not None:
                values.append(noul)
                # Noul は真と偽の確率の和が 1 のため、小さい側も飽和とみなす。
                values.append(1.0 - noul)
            if any(not value < MAX_PROBABILITY for value in values):
                saturated.append(f"{case['id']}/{question_id}")
    if saturated:
        raise ValueError(
            f"温度の取り違えを検出できません: 確率が {MAX_PROBABILITY} 以上の回答があります: "
            f"{'、'.join(saturated)}。"
        )


def create_contract_fixtures(gate_dir: Path, output_dir: Path) -> list[Path]:
    """小さなモデルのバンドルを複製し、モデルごとのフィクスチャを作る。

    `output_dir` の下に、`FIXTURE_MODEL_NAMES` の名前でモデルのディレクトリを作る。
    `gate_dir` の中は変更しない。

    Args:
        gate_dir (Path): `export.behavior_gate` の出力先。
        output_dir (Path): 出力先。空か、存在しないディレクトリ。

    Returns:
        list[Path]: 作った `fixtures.json` のパス。`FIXTURE_MODEL_NAMES` の順に並ぶ。

    Raises:
        FileNotFoundError: バンドルのファイルが無い場合。
        FileExistsError: 出力先が空でないディレクトリか、ファイルの場合。
        ValueError: フィクスチャが型の取り違えを検出できない場合。
    """
    sources = [gate_dir / name for name in (FP32_BUNDLE_DIR_NAME, INT8_BUNDLE_DIR_NAME)]
    missing = [
        str(source / name)
        for source in sources
        for name in BUNDLE_FILE_NAMES
        if not (source / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"バンドルのファイルがありません: {'、'.join(missing)}。"
        )
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"出力先が空ではありません: {output_dir}。")

    generated: list[tuple[Path, dict[str, Any]]] = []
    for source, model_name in zip(sources, FIXTURE_MODEL_NAMES, strict=True):
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True)
        for name in BUNDLE_FILE_NAMES:
            shutil.copyfile(source / name, model_dir / name)
        # モデルは複製のままのため、契約の版と SHA-256 の記録は書き直さない。
        calibration_path = model_dir / "calibration.json"
        calibration = build_contract_calibration(
            json.loads(calibration_path.read_text(encoding="utf-8"))
        )
        _write_json(calibration_path, calibration)
        fixtures = generate_all_fixtures(model_dir, build_contract_scenarios())
        check_type_discrimination(fixtures)
        check_temperature_sensitivity(fixtures)
        generated.append((model_dir / FIXTURE_FILE_NAME, fixtures))

    # 途中で失敗した出力が照合に使えないように、全モデルを確かめてから書き出す。
    for path, fixtures in generated:
        _write_json(path, fixtures)
    return [path for path, _ in generated]


def _write_json(path: Path, value: Any) -> None:
    """値を、日本語をそのまま残した JSON で保存する。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """フィクスチャを作る。入力が足りない場合は終了コード 2、作ったモデルが検査に不合格の場合は 1 で終わる。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    parser = argparse.ArgumentParser(
        description="behavior_gate の出力から、Rust の契約 v2 の結合テストに使うフィクスチャを作る。"
    )
    parser.add_argument(
        "--gate-dir",
        type=Path,
        required=True,
        help="export.behavior_gate の出力先。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="モデルとフィクスチャの出力先。空でないディレクトリは指定できない。",
    )
    args = parser.parse_args(argv)
    try:
        paths = create_contract_fixtures(args.gate_dir, args.output_dir)
    except (FileNotFoundError, FileExistsError) as error:
        exit_usage_error(f"フィクスチャの作成に失敗しました: {error}")
    except ValueError as error:
        # 作ったモデルの検査の不合格は、引数の誤りではなく失敗として扱う。
        print(f"エラー: フィクスチャの作成に失敗しました: {error}", file=sys.stderr)
        return EXIT_FAILURE
    for path in paths:
        print(f"フィクスチャを保存しました: {path}")
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
