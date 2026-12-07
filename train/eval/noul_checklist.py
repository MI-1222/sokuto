"""Noul の CheckList 形式の診断用評価モジュール。

Noul が、言語現象ごとの能力 (切り口) を備えているかを、切り口別の正解率で測る。
全体の正解率に埋もれる弱点を、切り口ごとに見つけるための評価である。

切り口は次の 6 つである。
    - `negation`: 否定。「届いていない」「誤りはない」「ないとは言えない」など、否定と二重否定を読む。
    - `numeric`: 数値の比較。State 内の 2 つの数値の大小から、条件を満たすかを判断する。
    - `exception`: 例外。「原則 X、ただし Y の場合は Z」で、入力がどちらに当たるかを判断する。
    - `missing_info`: 情報の欠落。同じ State に、次の 3 種類の質問を投げる (各 5 件)。
        - 書かれた事実を問う質問: 正解は真。
        - 書かれた事実と矛盾する質問: 正解は偽。
        - 書かれていない事実を問う質問: 真偽が決まらない。真とも偽とも言い切らず、
          確率が 0.5 付近に収まる (`UNCERTAIN_BAND` の帯の中) ことを正解とする。
          学習データは、前提だけでは真偽が決まらない例 (NLI の中立) を除いているため、
          この判定は学習した範囲外の入力で、判断を保留できるかを測る。
          常に 0.5 を返すモデルが満点にならないよう、矛盾する質問を含める。
    - `sentiment_reversal`: 感情と結論の逆転。前半の感情と、結論の向きが食い違う State で、
      質問が感情を問うか、結論を問うかを読み分ける。
    - `regression`: 回帰。過去に誤答が確認された実際の入力を、そのまま入れる。
      現在は、クイックスタートの解約リスクの例 (State に解約の意思がある件が真、
      解約の意思の文だけを除いた State への同じ質問の対照が偽) である。
      配布モデルは、前者に 0.249 を返した。
      State はクイックスタートと同じで、質問は誤答を確認した当時の文面のまま残す。
      入力は実際の例の文面のままにするため、他の切り口と違い、相対日時の語「先週」を含む。
      サーバーの日付の注記は、現状は日単位の語だけが対象で「先週」は含まれないが、
      注記が増えても、解約の意思の有無で決まる正解は変わらない。

評価セットは `eval/noul_sets/checklist.json` にある。各切り口に 10 件である。正解が真と偽は同数で、`missing_info` は 15 件 (下記)、`regression` は 2 件 (真と偽が 1 件ずつ) である。
質問は、State を読めば答えが定まる形にしてあり、State の末尾に付く現在時刻に正解が左右されない。

主な指標は、切り口ごとの正解率と、その Wilson 区間 (95%) である。
正解率は、通常の件は「確率が 0.5 以上かが正解の真偽と一致」、保留を期待する件 (`expect_uncertain`) は
「確率が 0.5 ± `UNCERTAIN_BAND` の帯の中」で判定する。
参考値として、全件を二値で判定した正解率 (`binary_accuracy`。保留を期待する件は、正解を偽として数える) と、
保留を期待する件のうち帯に入った割合を出す。
1 つの切り口は 10 件しかないため、区間は広い。切り口間の優劣の判定ではなく、
極端に低い切り口 (10 件中 1 件以下の正解で、区間の上限が偶然の 0.5 を下回るなど) を見つける用途に使う。
`regression` は 2 件のため、区間では判定できない。誤答の識別子で、個々の件の再発を見る。

使い方は次のとおり。
    ```bash
    target/release/sokuto serve --port 18080 --model-dir models/modernbert-310m-int8 --allow-contract-v1
    uv run python -m eval.noul_checklist --base-url http://127.0.0.1:18080 --output-dir runs/eval/noul_checklist
    ```
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from eval.bench_adversarial import QueryFn, http_query_fn
from eval.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    write_jsonl,
)
from eval.diagnostic_common import (
    check_noul_success_record,
    collect_with_progress,
    require_text,
)
from eval.noul_diagnostic import DECISION_THRESHOLD, PROGRESS_INTERVAL

DEFAULT_CHECKLIST_PATH = Path(__file__).parent / "noul_sets" / "checklist.json"
"""同梱の CheckList 形式の評価セットのパス。"""

CAPABILITY_NEGATION = "negation"
"""切り口: 否定。"""

CAPABILITY_NUMERIC = "numeric"
"""切り口: 数値の比較。"""

CAPABILITY_EXCEPTION = "exception"
"""切り口: 例外。"""

CAPABILITY_MISSING_INFO = "missing_info"
"""切り口: 情報の欠落。"""

CAPABILITY_SENTIMENT_REVERSAL = "sentiment_reversal"
"""切り口: 感情と結論の逆転。"""

CAPABILITY_REGRESSION = "regression"
"""切り口: 回帰。過去に誤答が確認された実際の入力。"""

CAPABILITIES: tuple[str, ...] = (
    CAPABILITY_NEGATION,
    CAPABILITY_NUMERIC,
    CAPABILITY_EXCEPTION,
    CAPABILITY_MISSING_INFO,
    CAPABILITY_SENTIMENT_REVERSAL,
    CAPABILITY_REGRESSION,
)
"""評価セットに含まれる切り口の一覧。"""

UNCERTAIN_BAND = 0.15
"""保留を期待する件の許容幅。確率が `DECISION_THRESHOLD ± UNCERTAIN_BAND` (両端を含む) なら、保留と見なす。暫定値である。"""

_EPSILON = 1e-9
"""帯の境界の浮動小数点誤差を吸収する許容幅。"""

CONFIDENCE_LEVEL = 0.95
"""正解率の Wilson 区間の信頼水準。"""


@dataclass(frozen=True)
class ChecklistCase:
    """CheckList 形式の評価セットの 1 件。

    Attributes:
        case_id (str): 件の識別子。評価セット内で一意。
        capability (str): 切り口。`CAPABILITIES` のいずれか。
        state (str): State の本文。
        question (str): 質問の指示文。
        label (bool): 正解。`expect_uncertain` が真の件は、二値で数える参考値のための正解で、偽である。
        expect_uncertain (bool): 真なら、State からは真偽が決まらない件である。
            確率が 0.5 付近 (`UNCERTAIN_BAND` の帯の中) に収まることを正解とする。
    """

    case_id: str
    capability: str
    state: str
    question: str
    label: bool
    expect_uncertain: bool = False


@dataclass(frozen=True)
class ChecklistSummary:
    """切り口ごとの集計結果。

    Attributes:
        count (int): 集計に使った件数。
        failed (int): 推論の失敗で、集計から外した件数。
        accuracy (float): 正解率。通常の件は真偽の一致、保留を期待する件は帯の中かで判定する。
        ci_low (float): 正解率の Wilson 区間 (`CONFIDENCE_LEVEL`) の下限。
        ci_high (float): 正解率の Wilson 区間の上限。
        binary_accuracy (float): 参考値。全件を、確率が 0.5 以上かと `label` の一致で判定した正解率。
            `accuracy` との差は、保留を期待する件だけに生じる。帯の中で 0.5 以上なら `accuracy` だけが正解、
            帯の外で 0.5 未満なら `binary_accuracy` だけが正解になる。
        uncertain_count (int): 保留を期待する件の数 (集計に使った件のうち)。
        uncertain_in_band_rate (float | None): 保留を期待する件のうち、帯の中に入った割合。該当する件が無ければ None。
        positive_rate (float): 正解が真の件の割合。
        predicted_true_rate (float): 確率が 0.5 以上で、真と答えた件の割合。
            1 か 0 に近ければ、入力によらず同じ側に答えている。
            保留を期待する件に 0.5 を返すと、真と数えるため、1 に近づくことがある。
        mean_probability (float): 真の確率の平均。
        wrong_ids (tuple[str, ...]): 誤答した件の識別子。保留を期待する件で帯の外に出た件も含む。
    """

    count: int
    failed: int
    accuracy: float
    ci_low: float
    ci_high: float
    binary_accuracy: float
    uncertain_count: int
    uncertain_in_band_rate: float | None
    positive_rate: float
    predicted_true_rate: float
    mean_probability: float
    wrong_ids: tuple[str, ...]


def _normalize_question(text: str) -> str:
    """質問の重複判定のため、前後の空白と文末の約物を、変化が無くなるまで除く。

    サーバーも、空白と文末の約物を繰り返し除いてからモデルへの入力を作る。
    """
    previous = None
    while previous != text:
        previous = text
        text = text.strip().rstrip("。？?！!")
    return text


def parse_checklist(raw: Mapping[str, Any]) -> list[ChecklistCase]:
    """評価セットの生データ (JSON を読み込んだ辞書) を検証して読み込む。

    Args:
        raw (Mapping[str, Any]): `cases` を持つ辞書。

    Returns:
        list[ChecklistCase]: 評価セットの件。

    Raises:
        ValueError: 件が無い場合、必須項目が空または文字列でない場合、切り口が未知の場合、
            `label` または `expect_uncertain` が真偽値でない場合、
            `expect_uncertain` の件の `label` が真の場合、識別子が重複する場合、
            質問が約物と空白だけの場合、または (State、質問) の組が重複する場合 (質問の前後の空白と文末の約物は無視して比べる)。
    """
    raw_cases = raw.get("cases") or []
    if not raw_cases:
        raise ValueError("cases が空です。")
    cases: list[ChecklistCase] = []
    for entry in raw_cases:
        case_id = require_text(entry.get("id"), "id")
        capability = require_text(entry.get("capability"), f"{case_id}: capability")
        if capability not in CAPABILITIES:
            raise ValueError(f"{case_id}: 未知の切り口です: {capability!r}。")
        label = entry.get("label")
        if not isinstance(label, bool):
            raise ValueError(  # noqa: TRY004 (評価セットの値の検証であり、型の誤用ではない)
                f"{case_id}: label は真偽値にしてください: {label!r}。"
            )
        expect_uncertain = entry.get("expect_uncertain", False)
        if not isinstance(expect_uncertain, bool):
            raise ValueError(  # noqa: TRY004 (評価セットの値の検証であり、型の誤用ではない)
                f"{case_id}: expect_uncertain は真偽値にしてください: {expect_uncertain!r}。"
            )
        if expect_uncertain and label:
            raise ValueError(
                f"{case_id}: expect_uncertain の件の label は、偽にしてください。"
            )
        cases.append(
            ChecklistCase(
                case_id=case_id,
                capability=capability,
                state=require_text(entry.get("state"), f"{case_id}: state"),
                question=require_text(entry.get("question"), f"{case_id}: question"),
                label=label,
                expect_uncertain=expect_uncertain,
            )
        )
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("件の識別子が重複しています。")
    for case in cases:
        if not _normalize_question(case.question):
            raise ValueError(f"{case.case_id}: question が約物と空白だけです。")
    inputs = [
        (case.state.strip(), _normalize_question(case.question)) for case in cases
    ]
    if len(set(inputs)) != len(inputs):
        raise ValueError("State と質問の組が重複しています。")
    return cases


def load_checklist(path: Path = DEFAULT_CHECKLIST_PATH) -> list[ChecklistCase]:
    """CheckList 形式の評価セットの JSON を読み込む。

    Args:
        path (Path): JSON のパス。省略すると同梱の評価セット。

    Returns:
        list[ChecklistCase]: 評価セットの件。
    """
    with path.open(encoding="utf-8") as handle:
        return parse_checklist(json.load(handle))


def build_checklist_items(cases: Sequence[ChecklistCase]) -> list[EvalItem]:
    """評価セットの件から、評価項目を作る。

    Args:
        cases (Sequence[ChecklistCase]): 評価セットの件。

    Returns:
        list[EvalItem]: 評価項目。識別子は `noul-checklist-<件の識別子>`。
            `meta` は `capability`、`case_id`、`expect_uncertain`。

    Raises:
        ValueError: 件の識別子が重複する場合。
    """
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("件の識別子が重複しています。")
    return [
        EvalItem(
            item_id=f"noul-checklist-{case.case_id}",
            state=case.state,
            question={"type": "noul", "instructions": case.question},
            label=case.label,
            meta={
                "capability": case.capability,
                "case_id": case.case_id,
                "expect_uncertain": case.expect_uncertain,
            },
        )
        for case in cases
    ]


def _summarize_group(
    records: Sequence[Mapping[str, Any]], failed: int
) -> ChecklistSummary:
    """成功した記録を集計する。"""
    probabilities = np.asarray([float(r["probability"]) for r in records])
    labels = np.asarray([r["label"] for r in records], dtype=np.bool_)
    predictions = probabilities >= DECISION_THRESHOLD
    uncertain = np.asarray(
        [r["meta"].get("expect_uncertain", False) for r in records], dtype=np.bool_
    )
    in_band = np.abs(probabilities - DECISION_THRESHOLD) <= UNCERTAIN_BAND + _EPSILON
    binary_hits = predictions == labels
    hits = np.where(uncertain, in_band, binary_hits)
    interval = stats.binomtest(int(hits.sum()), len(records)).proportion_ci(
        confidence_level=CONFIDENCE_LEVEL, method="wilson"
    )
    return ChecklistSummary(
        count=len(records),
        failed=failed,
        accuracy=float(hits.mean()),
        ci_low=float(interval.low),
        ci_high=float(interval.high),
        binary_accuracy=float(binary_hits.mean()),
        uncertain_count=int(uncertain.sum()),
        uncertain_in_band_rate=(
            float(in_band[uncertain].mean()) if uncertain.any() else None
        ),
        positive_rate=float(labels.mean()),
        predicted_true_rate=float(predictions.mean()),
        mean_probability=float(probabilities.mean()),
        wrong_ids=tuple(
            str(record["meta"]["case_id"])
            for record, hit in zip(records, hits, strict=True)
            if not hit
        ),
    )


def summarize_checklist(
    records: Sequence[dict[str, Any]],
) -> dict[str, ChecklistSummary]:
    """記録を切り口ごとに集計する。

    `all` (全体) と `capability=<切り口>` ごとに集計する。
    推論が失敗した件は `failed` に数え、正解率からは外す。
    成功した件が 1 つも無い集計名は、結果に含めない。

    Args:
        records (Sequence[dict[str, Any]]): `build_checklist_items` の項目を推論した記録。

    Returns:
        dict[str, ChecklistSummary]: 集計名から集計結果への対応。

    Raises:
        ValueError: `meta` に `capability`、`case_id` が無い記録がある場合、切り口が未知の場合、

            同じ件の記録が複数ある場合、または成功した記録の `probability` が
            [0, 1] の範囲外または欠けている場合。
        TypeError: `meta` の `expect_uncertain` が真偽値でない場合、または成功した記録の正解が真偽値でない場合。
    """
    successes: dict[str, list[Mapping[str, Any]]] = {}
    failed: dict[str, int] = {}
    seen: set[Any] = set()
    for record in records:
        meta = record.get("meta") or {}
        if any(key not in meta for key in ("capability", "case_id")):
            raise ValueError("記録に meta の capability、case_id がありません。")
        if meta["capability"] not in CAPABILITIES:
            raise ValueError(f"未知の切り口です: {meta['capability']!r}。")
        if meta["case_id"] in seen:
            raise ValueError(f"同じ件の記録が複数あります: {meta['case_id']}。")
        seen.add(meta["case_id"])
        if not isinstance(meta.get("expect_uncertain", False), bool):
            raise TypeError(
                f"{meta['case_id']}: meta の expect_uncertain は真偽値にしてください。"
            )
        ok = record.get("status", "ok") == "ok"
        if ok:
            check_noul_success_record(record)
        for name in ("all", f"capability={meta['capability']}"):
            successes.setdefault(name, [])
            failed.setdefault(name, 0)
            if ok:
                successes[name].append(record)
            else:
                failed[name] += 1
    return {
        name: _summarize_group(valid, failed[name])
        for name, valid in successes.items()
        if valid
    }


def run_checklist_diagnostic(
    query: QueryFn, cases: Sequence[ChecklistCase]
) -> tuple[list[EvalItem], list[dict[str, Any]], dict[str, ChecklistSummary]]:
    """評価セットを推論し、切り口ごとに集計する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        cases (Sequence[ChecklistCase]): 評価セットの件。

    Returns:
        tuple: 評価項目、記録、集計。
    """
    items = build_checklist_items(cases)
    records = collect_with_progress(query, items, PROGRESS_INTERVAL)
    return items, records, summarize_checklist(records)


def format_checklist_summary(summary: Mapping[str, ChecklistSummary]) -> str:
    """切り口ごとの集計を表示用の表にする。"""
    lines = [
        "集計名\t件数\t失敗\t正解率\t区間下限\t区間上限\t二値の正解率\t保留の件数\t保留の帯内率\t真と答えた率\t真の割合\t誤答"
    ]
    for name, result in summary.items():
        lines.append(
            "\t".join(
                [
                    name,
                    str(result.count),
                    str(result.failed),
                    f"{result.accuracy:.3f}",
                    f"{result.ci_low:.3f}",
                    f"{result.ci_high:.3f}",
                    f"{result.binary_accuracy:.3f}",
                    str(result.uncertain_count),
                    "-"
                    if result.uncertain_in_band_rate is None
                    else f"{result.uncertain_in_band_rate:.3f}",
                    f"{result.predicted_true_rate:.3f}",
                    f"{result.positive_rate:.3f}",
                    ",".join(result.wrong_ids),
                ]
            )
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Noul の CheckList 形式の診断用評価を実行する。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--checklist",
        type=Path,
        default=DEFAULT_CHECKLIST_PATH,
        help="CheckList 形式の評価セットの JSON。",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """評価を実行し、指標を表示する。"""
    args = parse_args(argv)
    if args.output_dir is not None and args.output_dir.exists():
        raise SystemExit(f"保存先が既に存在します: {args.output_dir}。")
    query = http_query_fn(args.base_url, args.timeout)
    items, records, summary = run_checklist_diagnostic(
        query, load_checklist(args.checklist)
    )
    print(format_checklist_summary(summary))
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True)
        write_jsonl(
            args.output_dir / "items.jsonl",
            (
                {
                    "id": item.item_id,
                    "state": item.state,
                    "question": item.question,
                    "label": item.label,
                    "meta": item.meta,
                }
                for item in items
            ),
        )
        write_jsonl(args.output_dir / "records.jsonl", records)
        (args.output_dir / "summary.json").write_text(
            json.dumps(
                {name: asdict(result) for name, result in summary.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
