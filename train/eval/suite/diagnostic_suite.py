"""配布モデルの診断用評価の一式を、1 つのコマンドで実行するモジュール。

Choice、Score、Noul、OOD の各評価モジュールを順に呼び、最後に対照セット (前提可変ルール) を DAG 実行で測る。
各評価の出力は `<出力先>/<評価名>/` (`items.jsonl`、`records.jsonl`、`summary.json`) に、
表示は `<出力先>/<評価名>.txt` に保存する。対照セットは `counterfactual/result.json` に保存する。
全評価の後に、保存した記録から派生指標 (`derived_metrics.txt`) と、
業務 Score の元の並びの指標 (`score_business_base.txt`) を書き、実行の記録を `suite.json` に残す。

使い方は次のとおり (`train/` で実行する)。
    ```bash
    # サーバーを起動して実行し、終了時に止める
    uv run python -m eval.suite.diagnostic_suite run --model-dir ../models/modernbert-310m-int8 \\
        --massive <MASSIVE ja-JP test の parquet> --jsquad <JGLUE の jsquad-v1.3/valid-v1.3.json> \\
        --output-dir runs/eval/<名前>
    # 起動するサーバーの基準時刻を固定する (付加を止める場合は --no-attach-reference-time)
    uv run python -m eval.suite.diagnostic_suite run --model-dir ../models/modernbert-310m-int8 \\
        --reference-time 2026-01-01T00:00:00Z ... --output-dir ...
    # 起動済みのサーバーに対して実行する
    uv run python -m eval.suite.diagnostic_suite run --base-url http://127.0.0.1:18080 ... --output-dir ...
    # 保存済みの記録から派生指標だけを作り直す
    uv run python -m eval.suite.diagnostic_suite derive runs/eval/<名前>
    # 同じ一式を 2 つのモデルで実行した記録を突き合わせる (INT8 と fp32 など)
    uv run python -m eval.suite.diagnostic_suite compare runs/eval/<A> runs/eval/<B>
    ```

- 推論はすべて batch_size=1 である (各評価モジュールの既定)。
- 1 つの評価が失敗しても、残りの評価は続ける。失敗した評価は `suite.json` に記録し、終了コードを 1 にする。
- `--resume` を付けると、既存の出力先を受け付け、完了した評価 (`summary.json` または `result.json` がある評価) を飛ばす。
- 対照セットは遅延も測るため、同じサーバーにほかの評価を並行して流さない。
- サーバーは既定で、State の末尾にリクエストごとの現在日時を基準時刻として付ける。ここで測る値は、
  この付加を含むサーバーの経路の値である。
- 基準時刻の設定 (`--reference-time`、`--no-attach-reference-time`、同じ内容の環境変数) は、`--model-dir` で
  起動するサーバーに引数として渡し、`suite.json` の `reference_time_settings` に記録する。
  `--base-url` のサーバーの設定は分からないため、記録は null となる。
- 旧構成 (契約 v1) のモデルを測る場合は、`--allow-contract-v1` (または環境変数 `SOKUTO_ALLOW_CONTRACT_V1`) を
  指定する。サーバーは既定で旧構成のモデルを拒否する。`--model-dir` で起動するサーバーに引数として渡し、
  `suite.json` の `allow_contract_v1` に記録する。`--base-url` のサーバーの設定は分からないため、記録は null となる。
- Banking77-ja の受け皿の意図は、既定で除く。`--include-catch-all` を指定すると、
  Choice と OOD の評価に同じ引数を渡して含め、`suite.json` の `include_catch_all` に記録する。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from common.exit_codes import (
    EXIT_FAILURE,
    EXIT_SUCCESS,
    exit_usage_error,
)
from common.git_state import read_git_state
from eval.choice.choice_diagnostic import (
    CONDITIONS,
    INCLUDE_CATCH_ALL_OPTION,
    add_include_catch_all_argument,
)
from eval.harness.metrics import load_records
from eval.suite.suite_metrics import (
    DriftRow,
    compare_records,
    confidence_quartiles,
    format_business_base,
    format_choice_condition_line,
    format_choice_k_line,
    format_drift_table,
    format_noul_line,
    format_quartile_line,
    group_by_condition,
)
from eval.system.prompt_recipe import CONTRAST_SETS_DIR

CHOICE_MODULE = "eval.choice.choice_diagnostic"
"""Choice の診断用評価のモジュール名。"""

BANKING77_MODULES: tuple[str, ...] = (
    CHOICE_MODULE,
    "eval.ood.ood_near",
    "eval.ood.ood_mid",
    "eval.ood.ood_far",
)
"""Banking77-ja の発話と候補を使う評価モジュール。受け皿の意図の指定を渡す対象。"""

COUNTERFACTUAL_STEP = "counterfactual"
"""対照セットの評価の名前。"""

CANDIDATE_COUNT_CONDITIONS: tuple[str, ...] = ("full", "none", "half")
"""候補数 K の評価で測る条件。"""

PERMUTATION_CONDITIONS: tuple[str, ...] = ("full", "none", "half")
"""候補の順序の入れ替えを測る条件。条件ごとに別の評価として実行する。"""

PERMUTATION_CANDIDATE_COUNTS: tuple[int, ...] = (8, 16, 32)
"""候補の順序の入れ替えを測る候補数。候補数ごとに別の評価として実行する。"""

NUM_PERMUTATIONS = 3
"""候補の順序の入れ替えの並びの数。"""

CANDIDATE_COUNTS: tuple[int, ...] = (8, 16, 32)
"""候補数 K の評価で測る K。K=32 はサーバーの候補の絞り込み (30 超) を含む経路の値になる。"""

SINGLE_PASS_CANDIDATE_COUNTS: tuple[int, ...] = (24, 30)
"""候補の絞り込みを経ない単一パスの、17〜30 の区間の値として測る K。"""

KEY_STYLE_NAMES: tuple[str, ...] = (
    "snake_case",
    "camel_case",
    "ja_short",
    "abbrev",
    "sequential",
)
"""識別子の書き方の評価で測る形式。"""

KEY_STYLE_CONDITIONS: tuple[str, ...] = ("none", "half")
"""識別子の書き方の評価で測る条件 (説明文の無い候補を含む条件)。"""

DERIVED_METRICS_FILE = "derived_metrics.txt"
"""派生指標の出力ファイル名。"""

BUSINESS_BASE_FILE = "score_business_base.txt"
"""業務 Score の元の並びの指標の出力ファイル名。"""

MANIFEST_FILE = "suite.json"
"""実行の記録の出力ファイル名。"""

CONTRAST_DIR = CONTRAST_SETS_DIR
"""対照セットの JSON の置き場。"""

NOUL_STEPS: tuple[str, ...] = ("noul_question", "noul_state", "noul_checklist")
"""派生指標で Noul の較正を求める評価。部分入力のプローブは正解の意味が異なるため含めない。"""

QUARTILE_CONDITIONS: tuple[str, ...] = ("full", "none", "half")
"""派生指標で最大確率の 4 分位を求める Choice の条件。

説明文と識別子の有無を変えた 3 条件に限る。識別子を記号に置き換えた条件 (`symbol_full`、`symbol_none`) は、
記号への偏りを見るための条件で、確信度とゲーティングの基準値には使わないため除く。
"""

DRIFT_STEPS_EXCLUDED: tuple[str, ...] = (COUNTERFACTUAL_STEP,)
"""モデル間のずれの突き合わせから除く評価 (記録が `records.jsonl` でない評価)。"""

DEFAULT_PORT = 18080
"""サーバーを起動するときの既定のポート。"""

DEFAULT_SOKUTO_BIN = Path("../target/release/sokuto")
"""サーバーの実行ファイルの既定のパス (`train/` からの相対パス)。"""

DEFAULT_TIMEOUT_SEC = 60.0
"""推論 1 回のタイムアウト秒数の既定値。"""

SERVER_STARTUP_TIMEOUT_SEC = 180.0
"""サーバーの起動 (モデルの読み込み) を待つ秒数の上限。"""

SERVER_SHUTDOWN_TIMEOUT_SEC = 10.0
"""サーバーの終了を待つ秒数の上限。超えた場合は強制終了する。"""

REFERENCE_TIME_ENV = "SOKUTO_REFERENCE_TIME"
"""基準時刻を固定するサーバーの環境変数。"""

NO_ATTACH_REFERENCE_TIME_ENV = "SOKUTO_NO_ATTACH_REFERENCE_TIME"
"""State の末尾への基準時刻の付加を止めるサーバーの環境変数。"""

ALLOW_CONTRACT_V1_ENV = "SOKUTO_ALLOW_CONTRACT_V1"
"""旧構成 (契約 v1) のモデルの読み込みを許すサーバーの環境変数。"""

ENV_TRUE_VALUES: tuple[str, ...] = ("1", "true", "yes", "on")
"""サーバーが環境変数の真と解釈する値 (大文字小文字は区別しない)。サーバーの解釈と揃える。"""

COMPLETION_MARKERS: tuple[str, ...] = ("summary.json", "result.json")
"""評価の出力ディレクトリにあれば、その評価を完了と見なすファイル名。"""

InputName = Literal["massive", "jsquad", "jsts"]
"""評価に渡すデータのファイルの種類。"""

StepStatus = Literal["ok", "failed", "skipped"]
"""評価 1 つの実行結果の状態。"""


@dataclass(frozen=True)
class ReferenceTimeSettings:
    """起動するサーバーの、基準時刻の設定。

    Attributes:
        reference_time (str | None): 固定する基準時刻 (RFC 3339)。None ならサーバーはリクエストごとの現在日時を使う。
        attach_reference_time (bool): State の末尾に基準時刻を付けるか。
    """

    reference_time: str | None = None
    attach_reference_time: bool = True


@dataclass(frozen=True)
class SuiteInputs:
    """リポジトリに含まれず、外から渡す評価データのパス。

    Attributes:
        massive (Path | None): MASSIVE ja-JP の test の parquet。`ood_mid` と `ood_far` に要る。
        jsquad (Path | None): JGLUE の JSQuAD の JSON。`ood_far` に要る。
        jsts (Path | None): JSTS dev の行の JSONL。省略すると `score_diagnostic` が Hugging Face から取得する。
    """

    massive: Path | None = None
    jsquad: Path | None = None
    jsts: Path | None = None


@dataclass(frozen=True)
class SuiteStep:
    """一式の中の評価 1 つ。

    Attributes:
        name (str): 評価の名前。出力ディレクトリ名と表示のファイル名に使う。
        module (str | None): 呼ぶ評価モジュール (`main(argv)` を持つ)。対照セットは None である。
        args (tuple[str, ...]): `--base-url` と `--output-dir` を除いた引数。
        required_inputs (tuple[InputName, ...]): 実行に必須の外部データ。
    """

    name: str
    module: str | None
    args: tuple[str, ...] = ()
    required_inputs: tuple[InputName, ...] = ()


@dataclass(frozen=True)
class StepResult:
    """評価 1 つの実行結果。

    Attributes:
        name (str): 評価の名前。
        status (StepStatus): `ok`、`failed`、`skipped` (`--resume` で完了済みとして飛ばした) のいずれか。
        seconds (float): 実行にかかった秒数。飛ばした場合は 0。
        message (str): 失敗の理由など。無ければ空文字列。
    """

    name: str
    status: StepStatus
    seconds: float
    message: str = ""


StepRunner = Callable[[SuiteStep, Path], None]
"""評価 1 つを実行する関数。出力先のディレクトリ (一式の出力先) を受け取り、失敗時は例外を送出する。"""


def build_steps(
    inputs: SuiteInputs, *, include_catch_all: bool = False
) -> list[SuiteStep]:
    """一式の評価を、実行する順に並べる。

    順序は Choice (条件、識別子の書き方、候補数、順序の入れ替え)、Score、Noul、OOD、対照セットである。
    対照セットは遅延を測るため最後に置く。`inputs.jsts` がある場合だけ、`score_jsts` に `--samples` を渡す。
    `inputs` の他のパスが None でも評価は並べる (欠けの検査は `missing_inputs` が行う)。

    Args:
        inputs (SuiteInputs): 外部データのパス。
        include_catch_all (bool): 受け皿の意図を含めて測るかどうか。`True` の場合、
            `BANKING77_MODULES` の評価の引数に `INCLUDE_CATCH_ALL_OPTION` を足す。

    Returns:
        list[SuiteStep]: 評価の並び。
    """
    choice = [
        SuiteStep("choice_conditions", CHOICE_MODULE),
        SuiteStep(
            "choice_key_styles",
            CHOICE_MODULE,
            ("--key-styles", *KEY_STYLE_NAMES, "--conditions", *KEY_STYLE_CONDITIONS),
        ),
        SuiteStep(
            "choice_k",
            CHOICE_MODULE,
            (
                "--conditions",
                *CANDIDATE_COUNT_CONDITIONS,
                "--candidate-counts",
                *map(str, CANDIDATE_COUNTS),
            ),
        ),
        SuiteStep(
            "choice_k_single",
            CHOICE_MODULE,
            (
                "--conditions",
                *CANDIDATE_COUNT_CONDITIONS,
                "--candidate-counts",
                *map(str, SINGLE_PASS_CANDIDATE_COUNTS),
            ),
        ),
    ]
    permutations = [
        SuiteStep(
            f"perm_{condition}_k{count}",
            CHOICE_MODULE,
            (
                "--conditions",
                condition,
                "--num-candidates",
                str(count),
                "--permutations",
                str(NUM_PERMUTATIONS),
            ),
        )
        for condition in PERMUTATION_CONDITIONS
        for count in PERMUTATION_CANDIDATE_COUNTS
    ]
    jsts_args: tuple[str, ...] = (
        ("--samples", str(inputs.jsts)) if inputs.jsts is not None else ()
    )
    score = [
        SuiteStep("score_jsts", "eval.score.score_diagnostic", jsts_args),
        SuiteStep("score_business", "eval.score.score_business", ("--reversal",)),
    ]
    noul = [
        SuiteStep(
            "noul_question", "eval.noul.noul_diagnostic", ("--target", "question")
        ),
        SuiteStep("noul_state", "eval.noul.noul_diagnostic", ("--target", "state")),
        SuiteStep("noul_partial", "eval.noul.noul_diagnostic", ("--target", "partial")),
        SuiteStep("noul_checklist", "eval.noul.noul_checklist"),
    ]
    ood = [
        SuiteStep("ood_near", "eval.ood.ood_near"),
        SuiteStep(
            "ood_mid",
            "eval.ood.ood_mid",
            ("--massive", _path_text(inputs.massive)),
            required_inputs=("massive",),
        ),
        SuiteStep(
            "ood_far",
            "eval.ood.ood_far",
            (
                "--massive",
                _path_text(inputs.massive),
                "--jsquad",
                _path_text(inputs.jsquad),
            ),
            required_inputs=("massive", "jsquad"),
        ),
    ]
    steps = [
        *choice,
        *permutations,
        *score,
        *noul,
        *ood,
        SuiteStep(COUNTERFACTUAL_STEP, None),
    ]
    if not include_catch_all:
        return steps
    return [
        replace(step, args=(*step.args, INCLUDE_CATCH_ALL_OPTION))
        if step.module in BANKING77_MODULES
        else step
        for step in steps
    ]


def select_steps(
    steps: Sequence[SuiteStep],
    only: Sequence[str] | None = None,
    skip: Sequence[str] | None = None,
) -> list[SuiteStep]:
    """評価の並びを、名前の指定で絞り込む。

    `only` を指定すると、その名前の評価だけを残す。`skip` の名前の評価は除く。どちらも元の順序を保つ。

    Args:
        steps (Sequence[SuiteStep]): `build_steps` の戻り値。
        only (Sequence[str] | None): 残す評価の名前。None なら全件を残す。
        skip (Sequence[str] | None): 除く評価の名前。

    Returns:
        list[SuiteStep]: 絞り込んだ評価の並び。

    Raises:
        ValueError: 存在しない名前を指定した場合、または絞り込みの結果が空の場合。
    """
    known = {step.name for step in steps}
    unknown = [name for name in [*(only or []), *(skip or [])] if name not in known]
    if unknown:
        raise ValueError(f"存在しない評価の名前です: {', '.join(unknown)}。")
    selected = [
        step
        for step in steps
        if (only is None or step.name in only) and step.name not in (skip or [])
    ]
    if not selected:
        raise ValueError("実行する評価がありません。")
    return selected


def missing_inputs(steps: Sequence[SuiteStep], inputs: SuiteInputs) -> list[str]:
    """選んだ評価に必須の外部データが、指定されていないか、存在しないものを列挙する。

    Args:
        steps (Sequence[SuiteStep]): 実行する評価。
        inputs (SuiteInputs): 外部データのパス。

    Returns:
        list[str]: 問題ごとの説明文。データの種類ごとに 1 件で、問題が無ければ空である。
    """
    problems: list[str] = []
    required: list[InputName] = []
    for step in steps:
        for name in step.required_inputs:
            if name not in required:
                required.append(name)
    if inputs.jsts is not None and any(step.name == "score_jsts" for step in steps):
        required.append("jsts")
    for name in required:
        path: Path | None = getattr(inputs, name)
        users = [step.name for step in steps if name in step.required_inputs] or [
            "score_jsts"
        ]
        if path is None:
            problems.append(
                f"--{name} が指定されていません ({', '.join(users)} に必要です)。"
            )
        elif not path.exists():
            problems.append(f"--{name} のファイルが存在しません: {path}。")
    return problems


def step_argv(step: SuiteStep, base_url: str, output_dir: Path) -> list[str]:
    """評価モジュールの `main` に渡す引数を作る。

    `--base-url` と `--output-dir <出力先>/<評価名>` を、評価固有の引数の前に置く。

    Args:
        step (SuiteStep): 評価。
        base_url (str): サーバーのベース URL。
        output_dir (Path): 一式の出力先。

    Returns:
        list[str]: 引数の並び。
    """
    return [
        "--base-url",
        base_url,
        "--output-dir",
        str(output_dir / step.name),
        *step.args,
    ]


def is_step_complete(step: SuiteStep, output_dir: Path) -> bool:
    """評価の出力が完了しているかを返す。

    `<出力先>/<評価名>/` に `summary.json` または `result.json` があれば完了と見なす。
    各評価モジュールは、全件の推論の後にまとめて書き出すため、途中で止まった評価は完了と見なされない。

    Args:
        step (SuiteStep): 評価。
        output_dir (Path): 一式の出力先。

    Returns:
        bool: 完了していれば True。
    """
    step_dir = output_dir / step.name
    return any((step_dir / marker).is_file() for marker in COMPLETION_MARKERS)


def run_steps(
    steps: Sequence[SuiteStep],
    output_dir: Path,
    runner: StepRunner,
    *,
    resume: bool = False,
    on_result: Callable[[StepResult], None] | None = None,
) -> list[StepResult]:
    """評価を順に実行する。1 つが失敗しても残りを続ける。

    `runner` が例外 (`SystemExit` を含む) を送出した評価は `failed` とし、例外の文字列を `message` に入れる。
    `SystemExit` の終了コードが 0 または None の場合は成功と見なす。
    `resume` が真の場合、`is_step_complete` が真の評価は実行せずに `skipped` とする。

    Args:
        steps (Sequence[SuiteStep]): 実行する評価。
        output_dir (Path): 一式の出力先。
        runner (StepRunner): 評価 1 つを実行する関数。
        resume (bool): 完了済みの評価を飛ばすか。
        on_result (Callable[[StepResult], None] | None): 評価ごとの結果を受け取る関数 (途中経過の保存用)。

    Returns:
        list[StepResult]: 評価ごとの結果。`steps` と同じ順である。
    """
    results: list[StepResult] = []
    for step in steps:
        if resume and is_step_complete(step, output_dir):
            result = StepResult(
                step.name, "skipped", 0.0, "完了済みのため実行しませんでした。"
            )
        else:
            started = time.perf_counter()
            status: StepStatus = "ok"
            message = ""
            try:
                runner(step, output_dir)
            except SystemExit as error:
                if error.code not in (0, None):
                    # 理由の文を持つ終了 (`CommandExit`) は文を、数値だけの終了はコードを残す。
                    status, message = "failed", str(error)
            except Exception as error:  # noqa: BLE001 - 1 つの評価の失敗で一式を止めないため。
                status, message = "failed", f"{type(error).__name__}: {error}"
            result = StepResult(
                step.name, status, time.perf_counter() - started, message
            )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


def resolve_reference_time_settings(
    reference_time: str | None, no_attach: bool, environ: Mapping[str, str]
) -> ReferenceTimeSettings:
    """引数と環境変数から、起動するサーバーに適用する基準時刻の設定を決める。

    起動するサーバーは環境変数を引き継ぐため、引数が無い項目は環境変数の値を設定とする。
    解釈はサーバーに合わせる。基準時刻は前後の空白を除き、空白のみの環境変数は未指定と扱う。
    付加を止める環境変数は `ENV_TRUE_VALUES` の場合だけ有効で、それ以外は付加する。
    基準時刻の書式は検査しない (解釈できない値では、サーバーが起動に失敗する)。

    Args:
        reference_time (str | None): `--reference-time` の値。未指定は None。
        no_attach (bool): `--no-attach-reference-time` を指定したか。
        environ (Mapping[str, str]): 起動するサーバーに引き継ぐ環境変数。

    Returns:
        ReferenceTimeSettings: 適用する設定。

    Raises:
        ValueError: `reference_time` が空または空白のみの場合。固定したつもりの時刻が使われないのを防ぐ。
    """
    if reference_time is None:
        fixed = environ.get(REFERENCE_TIME_ENV, "").strip() or None
    else:
        fixed = reference_time.strip()
        if not fixed:
            raise ValueError("--reference-time が空です。")
    env_no_attach = environ.get(NO_ATTACH_REFERENCE_TIME_ENV, "").lower()
    return ReferenceTimeSettings(
        reference_time=fixed,
        attach_reference_time=not (no_attach or env_no_attach in ENV_TRUE_VALUES),
    )


def resolve_allow_contract_v1(flag: bool, environ: Mapping[str, str]) -> bool:
    """引数と環境変数から、起動するサーバーで旧構成 (契約 v1) のモデルの読み込みを許すかを決める。

    起動するサーバーは環境変数を引き継ぐため、引数が無くても、環境変数が真ならサーバーは読み込みを許す。
    環境変数は `ENV_TRUE_VALUES` の場合 (大文字小文字は区別しない) だけ真とし、サーバーの解釈と揃える。

    Args:
        flag (bool): `--allow-contract-v1` を指定したか。
        environ (Mapping[str, str]): 起動するサーバーに引き継ぐ環境変数。

    Returns:
        bool: 読み込みを許す場合は True。
    """
    return flag or environ.get(ALLOW_CONTRACT_V1_ENV, "").lower() in ENV_TRUE_VALUES


def server_command(
    sokuto_bin: Path,
    model_dir: Path,
    port: int,
    settings: ReferenceTimeSettings | None = None,
    allow_contract_v1: bool = False,
) -> list[str]:
    """評価用のサーバーを起動するコマンドを作る。

    外部から接続されないよう `127.0.0.1` で待ち受け、実行環境による差が出ないよう CPU の実行プロバイダを使う。

    Args:
        sokuto_bin (Path): `sokuto` の実行ファイル。
        model_dir (Path): モデルのバンドルのディレクトリ。
        port (int): 待ち受けるポート。
        settings (ReferenceTimeSettings | None): 基準時刻の設定。None または既定値なら引数を足さない。
        allow_contract_v1 (bool): 旧構成 (契約 v1) のモデルの読み込みを許すか。True なら互換フラグを足す。

    Returns:
        list[str]: コマンドの並び。
    """
    command = [
        str(sokuto_bin),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-dir",
        str(model_dir),
        "--provider",
        "cpu",
    ]
    if settings is not None:
        if settings.reference_time is not None:
            command += ["--reference-time", settings.reference_time]
        if not settings.attach_reference_time:
            command.append("--no-attach-reference-time")
    if allow_contract_v1:
        command.append("--allow-contract-v1")
    return command


def make_step_runner(base_url: str, timeout_sec: float) -> StepRunner:
    """サーバーに推論を送って評価 1 つを実行する関数を作る。

    評価モジュールの評価は、モジュールの `main` を呼び、標準出力を `<出力先>/<評価名>.txt` に保存する。
    対照セットは `run_counterfactual` で実行する。

    Args:
        base_url (str): サーバーのベース URL。
        timeout_sec (float): 推論 1 回のタイムアウト秒数。

    Returns:
        StepRunner: 評価 1 つを実行する関数。
    """

    def runner(step: SuiteStep, output_dir: Path) -> None:
        log_path = output_dir / f"{step.name}.txt"
        if step.module is None:
            run_counterfactual(base_url, output_dir / step.name, log_path, timeout_sec)
            return
        main = importlib.import_module(step.module).main
        argv = [*step_argv(step, base_url, output_dir), "--timeout", str(timeout_sec)]
        run_module_main(main, argv, log_path)

    return runner


def run_module_main(
    main: Callable[[list[str]], int], argv: list[str], log_path: Path
) -> None:
    """評価モジュールの `main` を呼び、標準出力をファイルに書く。

    例外が起きた場合は、トレースバックをファイルの末尾に書いてから、例外をそのまま送出する。
    `main` が 0 以外の終了コードを返した場合は、その値で `SystemExit` を送出し、評価の失敗として扱わせる。
    進捗の表示 (標準エラー出力) はファイルに書かず、端末に流す。

    Args:
        main (Callable[[list[str]], int]): 評価モジュールの `main`。終了コードを返す。
        argv (list[str]): `main` に渡す引数。
        log_path (Path): 標準出力の保存先。

    Raises:
        SystemExit: `main` が 0 以外の終了コードを返した場合。
        BaseException: `main` が送出した例外 (`SystemExit` を含む)。
    """
    with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        try:
            code = main(argv)
        except BaseException:
            log.write("\n" + traceback.format_exc())
            raise
    if code != EXIT_SUCCESS:
        raise SystemExit(code)


def run_counterfactual(
    base_url: str, step_dir: Path, log_path: Path, timeout_sec: float
) -> None:
    """対照セットを、サーバーの DAG 実行で評価する。

    `bench_counterfactual.CounterfactualEvaluator.evaluate_directory` に `SokutoDagExecutor` を渡す
    (`simulated=False`)。結果は `<step_dir>/result.json` に、表示と結果の JSON は `log_path` に書く。
    `step_dir` は評価が終わってから作る。評価が例外で止まった場合はディレクトリを残さず、
    トレースバックを `log_path` の末尾に書いて例外を送出し直す (`--resume` で再実行できるようにするため)。

    Args:
        base_url (str): サーバーのベース URL。
        step_dir (Path): 対照セットの出力ディレクトリ。
        log_path (Path): 表示の保存先。
        timeout_sec (float): 推論 1 回のタイムアウト秒数。

    Raises:
        Exception: 評価が送出した例外 (通信の失敗など)。
    """
    from sokuto.schema.client import SokutoClient

    from eval.system.bench_counterfactual import (
        CounterfactualEvaluator,
        SokutoDagExecutor,
    )

    with (
        SokutoClient(base_url=base_url, timeout=timeout_sec) as client,
        log_path.open("w", encoding="utf-8") as log,
        contextlib.redirect_stdout(log),
    ):
        try:
            result = CounterfactualEvaluator().evaluate_directory(
                contrast_dir=CONTRAST_DIR,
                simulated=False,
                dag_executor=SokutoDagExecutor(client),
            )
        except BaseException:
            log.write("\n" + traceback.format_exc())
            raise
        payload = result.to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def build_derived_report(output_dir: Path) -> str:
    """保存済みの記録から、派生指標の表示を作る。

    Choice の条件別の主指標と選択的分類 (`choice_conditions`)、候補数 K ごとの主指標
    (`choice_k`、`choice_k_single`)、Noul の較正 (`noul_question`、`noul_state`、`noul_checklist`)、
    最大確率の 4 分位ごとの正解率 (`choice_conditions` の `full`、`none`、`half`) を並べる。
    記録の無い評価と、指標を求められない組は、その旨の行にする。

    Args:
        output_dir (Path): 一式の出力先。

    Returns:
        str: 派生指標の表示。
    """
    lines: list[str] = []
    conditions = _load_step_records(output_dir, "choice_conditions")
    lines.append("[Choice の条件別: 主指標と選択的分類 (choice_conditions)]")
    if conditions is None:
        lines.append("(記録なし: choice_conditions)")
    else:
        groups = group_by_condition(conditions)
        counts = {count for count, _ in groups}
        for count, condition in sorted(groups, key=_group_sort_key):
            name = str(condition) if len(counts) == 1 else f"K={count} {condition}"
            lines.append(
                _safe_line(
                    name,
                    lambda r=groups[(count, condition)], n=name: (
                        format_choice_condition_line(n, r)
                    ),
                )
            )
    lines.append("[Choice の候補数 K ごとの主指標 (choice_k、choice_k_single)]")
    for step_name in ("choice_k", "choice_k_single"):
        records = _load_step_records(output_dir, step_name)
        if records is None:
            lines.append(f"(記録なし: {step_name})")
            continue
        groups = group_by_condition(records)
        for count, condition in sorted(groups, key=_group_sort_key):
            lines.append(
                _safe_line(
                    f"K={count} {condition}",
                    lambda r=groups[(count, condition)], k=count, c=condition: (
                        format_choice_k_line(k, c, r)
                    ),
                )
            )
    lines.append("[Noul の較正]")
    for step_name in NOUL_STEPS:
        records = _load_step_records(output_dir, step_name)
        if records is None:
            lines.append(f"(記録なし: {step_name})")
            continue
        lines.append(
            _safe_line(step_name, lambda r=records, n=step_name: format_noul_line(n, r))
        )
    lines.append("[確信度 (最大確率) の 4 分位ごとの正解率 (choice_conditions)]")
    if conditions is None:
        lines.append("(記録なし: choice_conditions)")
    else:
        groups = group_by_condition(conditions)
        counts = {count for count, _ in groups}
        for count, condition in sorted(groups, key=_group_sort_key):
            if condition not in QUARTILE_CONDITIONS:
                continue
            name = str(condition) if len(counts) == 1 else f"K={count} {condition}"
            lines.append(
                _safe_line(
                    name,
                    lambda r=groups[(count, condition)], n=name: format_quartile_line(
                        n, confidence_quartiles(r)
                    ),
                )
            )
    return "\n".join(lines)


def write_derived(output_dir: Path) -> list[Path]:
    """派生指標と、業務 Score の元の並びの指標を書き出す。

    業務 Score の記録 (`score_business/records.jsonl`) が無い場合、`score_business_base.txt` は書かない。

    Args:
        output_dir (Path): 一式の出力先。

    Returns:
        list[Path]: 書き出したファイル。
    """
    written: list[Path] = []
    derived_path = output_dir / DERIVED_METRICS_FILE
    derived_path.write_text(build_derived_report(output_dir) + "\n", encoding="utf-8")
    written.append(derived_path)
    business = _load_step_records(output_dir, "score_business")
    if business is not None:
        business_path = output_dir / BUSINESS_BASE_FILE
        business_path.write_text(
            format_business_base(business) + "\n", encoding="utf-8"
        )
        written.append(business_path)
    return written


def build_drift_report(
    dir_a: Path, dir_b: Path, names: Sequence[str] | None = None
) -> str:
    """同じ一式を 2 つのモデルで実行した出力を、評価ごとに突き合わせる。

    Args:
        dir_a (Path): 1 つ目のモデルの一式の出力先 (表の「A」)。
        dir_b (Path): 2 つ目のモデルの一式の出力先 (表の「B」)。
        names (Sequence[str] | None): 突き合わせる評価。None なら対照セットを除く全評価である。

    Returns:
        str: `suite_metrics.format_drift_table` の表。
    """
    if names is None:
        names = [
            step.name
            for step in build_steps(SuiteInputs())
            if step.name not in DRIFT_STEPS_EXCLUDED
        ]
    rows: list[DriftRow | tuple[str, str]] = []
    for name in names:
        records_a = _load_step_records(dir_a, name)
        records_b = _load_step_records(dir_b, name)
        if records_a is None or records_b is None:
            rows.append((name, "記録なし"))
            continue
        items_a, items_b = dir_a / name / "items.jsonl", dir_b / name / "items.jsonl"
        same_items = (
            items_a.is_file()
            and items_b.is_file()
            and items_a.read_bytes() == items_b.read_bytes()
        )
        try:
            rows.append(
                compare_records(name, records_a, records_b, same_items=same_items)
            )
        except ValueError as error:
            rows.append((name, f"突き合わせ不能: {error}"))
    return format_drift_table(rows)


@contextlib.contextmanager
def managed_server(
    sokuto_bin: Path,
    model_dir: Path,
    port: int,
    log_path: Path,
    startup_timeout_sec: float = SERVER_STARTUP_TIMEOUT_SEC,
    settings: ReferenceTimeSettings | None = None,
    allow_contract_v1: bool = False,
) -> Iterator[str]:
    """評価用のサーバーを起動し、推論の準備が済む (`GET /ready` が 200) まで待ってからベース URL を渡す。終了時にサーバーを止める。

    起動前に同じポートで応答する (`GET /health` が 200) サーバーがある場合は、
    別のモデルを測るのを避けるため、起動せずにエラーにする。
    サーバーの出力は `log_path` の末尾に追記する (続きからの実行で、前回の出力を残すため)。

    Args:
        sokuto_bin (Path): `sokuto` の実行ファイル。
        model_dir (Path): モデルのバンドルのディレクトリ。
        port (int): 待ち受けるポート。
        log_path (Path): サーバーの出力の保存先 (追記する)。
        startup_timeout_sec (float): 起動を待つ秒数の上限。
        settings (ReferenceTimeSettings | None): 起動コマンドに足す基準時刻の設定。
        allow_contract_v1 (bool): 旧構成 (契約 v1) のモデルの読み込みを許す互換フラグを足すか。

    Yields:
        str: サーバーのベース URL。

    Raises:
        RuntimeError: ポートが使われている場合、起動前にサーバーが終了した場合、または起動を待ちきれない場合。
    """
    base_url = f"http://127.0.0.1:{port}"
    if _responds(base_url):
        raise RuntimeError(f"ポート {port} で既に別のサーバーが応答しています。")
    command = server_command(
        sokuto_bin, model_dir, port, settings, allow_contract_v1=allow_contract_v1
    )
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"=== [{_now()}] サーバーを起動: {' '.join(command)} ===\n")
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + startup_timeout_sec
            while not _is_ready(base_url):
                if process.poll() is not None:
                    raise RuntimeError(
                        f"サーバーが起動前に終了しました (終了コード {process.returncode})。"
                        f"ポート {port} を sokuto 以外のプロセスが使っている場合も、ここで終了します。"
                        f"ログ: {log_path}。"
                    )
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"サーバーが {startup_timeout_sec:.0f} 秒以内に応答しませんでした。"
                        f"ログ: {log_path}。"
                    )
                time.sleep(1.0)
            yield base_url
        finally:
            process.terminate()
            try:
                process.wait(timeout=SERVER_SHUTDOWN_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@dataclass
class SuiteManifest:
    """一式の実行の記録 (`suite.json`)。

    Attributes:
        started_at (str): 開始時刻 (UTC、ISO 8601)。
        finished_at (str | None): 終了時刻。実行中は None。
        argv (list[str]): コマンドの引数。
        git_commit (str | None): リポジトリの HEAD。取得できなければ None。
        git_dirty (bool | None): 作業ツリーに変更があるか。取得できなければ None。
        base_url (str): 推論を送ったサーバー。
        model_dir (str | None): 起動したモデルのディレクトリ。起動済みのサーバーを使った場合は None。
        model_sha256 (str | None): `model.onnx` の SHA-256。モデルを起動した場合だけ求める。
        server_command (list[str] | None): サーバーの起動コマンド。
        reference_time_settings (ReferenceTimeSettings | None): 起動したサーバーの基準時刻の設定。
            起動済みのサーバーを使った場合は、設定が分からないため None。
        allow_contract_v1 (bool | None): 起動したサーバーで、旧構成 (契約 v1) のモデルの読み込みを許したか。
            起動済みのサーバーを使った場合は、設定が分からないため None。
        inputs (dict[str, str | None]): 外部データのパス。
        include_catch_all (bool): Banking77-ja の受け皿の意図を含めて測ったか。
        steps (list[dict[str, Any]]): 評価ごとの結果 (`StepResult`)。
        derived (str | None): 派生指標の書き出しの結果。
        previous_runs (list[dict[str, Any]]): `--resume` より前の実行の記録 (古い順)。
            各要素は、その実行の `suite.json` から `previous_runs` を除いたものである。
    """

    started_at: str
    argv: list[str]
    base_url: str
    inputs: dict[str, str | None]
    finished_at: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    model_dir: str | None = None
    model_sha256: str | None = None
    server_command: list[str] | None = None
    reference_time_settings: ReferenceTimeSettings | None = None
    allow_contract_v1: bool | None = None
    include_catch_all: bool = False
    steps: list[dict[str, Any]] = field(default_factory=list)
    derived: str | None = None
    previous_runs: list[dict[str, Any]] = field(default_factory=list)

    def write(self, output_dir: Path) -> None:
        """`suite.json` を書き出す (上書きする)。"""
        (output_dir / MANIFEST_FILE).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def file_sha256(path: Path) -> str:
    """ファイルの SHA-256 を 16 進数の文字列で返す。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="配布モデルの診断用評価の一式 (Choice、Score、Noul、OOD、対照セット) を実行する。"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="一式を実行する。")
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--base-url", help="起動済みのサーバーのベース URL。")
    target.add_argument(
        "--model-dir",
        type=Path,
        help="このモデルでサーバーを起動して測り、終了時に止める。",
    )
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--sokuto-bin", type=Path, default=DEFAULT_SOKUTO_BIN)
    run.add_argument(
        "--reference-time",
        default=None,
        help="起動するサーバーの基準時刻を固定する (RFC 3339)。--model-dir と併用する。",
    )
    run.add_argument(
        "--no-attach-reference-time",
        action="store_true",
        help="起動するサーバーで、State の末尾への基準時刻の付加を止める。--model-dir と併用する。",
    )
    run.add_argument(
        "--allow-contract-v1",
        action="store_true",
        help="起動するサーバーで、旧構成 (契約 v1) のモデルの読み込みを許す。--model-dir と併用する。",
    )
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument(
        "--massive", type=Path, default=None, help="MASSIVE ja-JP の test の parquet。"
    )
    run.add_argument(
        "--jsquad",
        type=Path,
        default=None,
        help="JGLUE の JSQuAD の JSON (`jsquad-v1.3/valid-v1.3.json`)。",
    )
    run.add_argument(
        "--jsts",
        type=Path,
        default=None,
        help="JSTS dev の行の JSONL。省略すると Hugging Face から取得する。",
    )
    add_include_catch_all_argument(run)
    run.add_argument("--steps", nargs="+", default=None, help="実行する評価の名前。")
    run.add_argument("--skip-steps", nargs="+", default=None, help="除く評価の名前。")
    run.add_argument(
        "--resume",
        action="store_true",
        help="既存の出力先を受け付け、完了済みの評価を飛ばす。",
    )
    run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)

    derive = commands.add_parser(
        "derive", help="保存済みの記録から派生指標を作り直す。"
    )
    derive.add_argument("output_dir", type=Path)

    compare = commands.add_parser("compare", help="2 つの一式の出力を突き合わせる。")
    compare.add_argument("dir_a", type=Path)
    compare.add_argument("dir_b", type=Path)
    compare.add_argument(
        "--steps", nargs="+", default=None, help="突き合わせる評価の名前。"
    )
    compare.add_argument("--output", type=Path, default=None, help="表の保存先。")

    commands.add_parser("list", help="評価の名前を実行順に表示する。")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """サブコマンドを実行する。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    if args.command == "list":
        for step in build_steps(SuiteInputs()):
            print(step.name)
        return EXIT_SUCCESS
    if args.command == "derive":
        try:
            written = write_derived(args.output_dir)
        except Exception as error:  # noqa: BLE001 - 失敗の種類によらず、内容を表示して終了コード 1 で終わるため。
            print(
                f"エラー: 派生指標の書き出しに失敗しました: {type(error).__name__}: {error}",
                file=sys.stderr,
            )
            return EXIT_FAILURE
        for path in written:
            print(f"書き出し: {path}")
        return EXIT_SUCCESS
    if args.command == "compare":
        if args.steps is not None:
            _check_drift_step_names(args.steps)
        table = build_drift_report(args.dir_a, args.dir_b, args.steps)
        print(table)
        if args.output is not None:
            args.output.write_text(table + "\n", encoding="utf-8")
        return EXIT_SUCCESS
    return _run_suite(args, list(sys.argv[1:] if argv is None else argv))


def _run_suite(args: argparse.Namespace, argv: list[str]) -> int:
    """`run` サブコマンドの本体。

    Returns:
        int: 終了コード。失敗した評価があるか、派生指標を作れなかった場合は `EXIT_FAILURE`。
    """
    inputs = SuiteInputs(massive=args.massive, jsquad=args.jsquad, jsts=args.jsts)
    try:
        steps = select_steps(
            build_steps(inputs, include_catch_all=args.include_catch_all),
            args.steps,
            args.skip_steps,
        )
    except ValueError as error:
        exit_usage_error(str(error))
    problems = missing_inputs(steps, inputs)
    settings: ReferenceTimeSettings | None = None
    allow_contract_v1: bool | None = None
    if args.model_dir is not None:
        try:
            settings = resolve_reference_time_settings(
                args.reference_time, args.no_attach_reference_time, os.environ
            )
        except ValueError as error:
            problems.append(str(error))
        allow_contract_v1 = resolve_allow_contract_v1(
            args.allow_contract_v1, os.environ
        )
        if not (args.model_dir / "model.onnx").is_file():
            problems.append(f"モデルがありません: {args.model_dir / 'model.onnx'}。")
        if not args.sokuto_bin.is_file():
            problems.append(f"サーバーの実行ファイルがありません: {args.sokuto_bin}。")
    else:
        given = [
            option
            for option, is_given in (
                ("--reference-time", args.reference_time is not None),
                ("--no-attach-reference-time", args.no_attach_reference_time),
                ("--allow-contract-v1", args.allow_contract_v1),
            )
            if is_given
        ]
        if given:
            problems.append(
                f"{', '.join(given)} は --model-dir と併用してください (起動済みのサーバーには設定を渡せません)。"
            )
    if problems:
        exit_usage_error("\n".join(problems))
    output_dir: Path = args.output_dir
    if output_dir.exists() and not args.resume:
        exit_usage_error(
            f"保存先が既に存在します: {output_dir}。続きから実行する場合は --resume を付けてください。"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model_dir is not None:
        server: contextlib.AbstractContextManager[str] = managed_server(
            args.sokuto_bin,
            args.model_dir,
            args.port,
            output_dir / "server.log",
            settings=settings,
            allow_contract_v1=bool(allow_contract_v1),
        )
    else:
        server = contextlib.nullcontext(args.base_url)
    with server as base_url:
        manifest = SuiteManifest(
            started_at=_now(),
            argv=argv,
            base_url=base_url,
            inputs={
                "massive": _optional_path(inputs.massive),
                "jsquad": _optional_path(inputs.jsquad),
                "jsts": _optional_path(inputs.jsts),
            },
            include_catch_all=args.include_catch_all,
        )
        manifest.previous_runs = _previous_runs(output_dir) if args.resume else []
        manifest.git_commit, manifest.git_dirty = _git_state()
        if args.model_dir is not None:
            manifest.model_dir = str(args.model_dir)
            manifest.model_sha256 = file_sha256(args.model_dir / "model.onnx")
            manifest.server_command = server_command(
                args.sokuto_bin,
                args.model_dir,
                args.port,
                settings,
                allow_contract_v1=bool(allow_contract_v1),
            )
            manifest.reference_time_settings = settings
            manifest.allow_contract_v1 = allow_contract_v1
        manifest.write(output_dir)

        def on_result(result: StepResult) -> None:
            manifest.steps.append(asdict(result))
            manifest.write(output_dir)
            print(
                f"[{_now()}] {result.name}: {result.status} ({result.seconds:.0f} 秒)"
                + (f" {result.message}" if result.message else ""),
                file=sys.stderr,
                flush=True,
            )

        results = run_steps(
            steps,
            output_dir,
            make_step_runner(base_url, args.timeout),
            resume=args.resume,
            on_result=on_result,
        )

    derived_failed = False
    try:
        written = write_derived(output_dir)
        manifest.derived = "ok: " + ", ".join(path.name for path in written)
    except Exception as error:  # noqa: BLE001 - 推論の結果は残っており、派生指標は derive で作り直せるため。
        manifest.derived = f"failed: {type(error).__name__}: {error}"
        derived_failed = True
    manifest.finished_at = _now()
    manifest.write(output_dir)
    failed = [result for result in results if result.status == "failed"]
    for result in results:
        print(f"{result.name}\t{result.status}\t{result.seconds:.0f}\t{result.message}")
    print(f"派生指標: {manifest.derived}")
    if failed or derived_failed:
        return EXIT_FAILURE
    return EXIT_SUCCESS


def _check_drift_step_names(names: Sequence[str]) -> None:
    """突き合わせる評価の名前を検査する。

    Raises:
        SystemExit: 存在しない評価か、突き合わせの対象外の評価 (対照セット) の名前がある場合。
    """
    known = {step.name for step in build_steps(SuiteInputs())}
    unknown = [name for name in names if name not in known]
    if unknown:
        exit_usage_error(f"存在しない評価の名前です: {', '.join(unknown)}。")
    excluded = [name for name in names if name in DRIFT_STEPS_EXCLUDED]
    if excluded:
        exit_usage_error(f"突き合わせの対象外の評価です: {', '.join(excluded)}。")


def _previous_runs(output_dir: Path) -> list[dict[str, Any]]:
    """既存の `suite.json` から、それまでの実行の記録を古い順に返す。無ければ空とする。

    続きからの実行で `suite.json` を書き直しても、前回のコミット、モデル、評価ごとの結果
    (失敗の内容を含む) が失われないようにするため。
    """
    path = output_dir / MANIFEST_FILE
    if not path.is_file():
        return []
    previous = json.loads(path.read_text(encoding="utf-8"))
    earlier = previous.pop("previous_runs", [])
    return [*earlier, previous]


def _path_text(path: Path | None) -> str:
    """引数に渡すパスの文字列。未指定は空文字列とする (実行前に `missing_inputs` で検出する)。"""
    return "" if path is None else str(path)


def _optional_path(path: Path | None) -> str | None:
    """記録に残すパスの文字列。未指定は None とする。"""
    return None if path is None else str(path)


def _group_sort_key(key: tuple[int | None, str | None]) -> tuple[int, int, str]:
    """`(候補数, 条件)` の組を、候補数、`CONDITIONS` の順に並べるためのキー。"""
    count, condition = key
    order = CONDITIONS.index(condition) if condition in CONDITIONS else len(CONDITIONS)
    return (count if count is not None else -1, order, str(condition))


def _safe_line(name: str, build: Callable[[], str]) -> str:
    """1 行を作る。指標を求められない場合は、その理由の行にする。"""
    try:
        return build()
    except ValueError as error:
        return f"{name}: 算出不能 ({error})"


def _load_step_records(output_dir: Path, name: str) -> list[dict[str, Any]] | None:
    """評価の `records.jsonl` を読む。無ければ None を返す。"""
    path = output_dir / name / "records.jsonl"
    if not path.is_file():
        return None
    return load_records(path)


def _responds(base_url: str) -> bool:
    """サーバーの `GET /health` (稼働の確認) が 200 を返すかを確かめる。接続できなければ偽とする。

    推論の準備が済んでいるかは問わない。ポートが使われているかの確認に使う。
    """
    return _get_ok(f"{base_url}/health")


def _is_ready(base_url: str) -> bool:
    """サーバーの `GET /ready` (推論の準備の確認) が 200 を返すかを確かめる。接続できなければ偽とする。"""
    return _get_ok(f"{base_url}/ready")


def _get_ok(url: str) -> bool:
    """`GET` が 200 を返すかを確かめる。接続できなければ偽とする。"""
    import httpx

    try:
        return httpx.get(url, timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def _git_state() -> tuple[str | None, bool | None]:
    """リポジトリの HEAD と、作業ツリーの変更の有無を返す。どちらかを取得できなければ、両方 None とする。"""
    return read_git_state(Path(__file__).resolve().parent)


def _now() -> str:
    """現在時刻 (UTC) を ISO 8601 で返す。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


if __name__ == "__main__":
    sys.exit(main())
