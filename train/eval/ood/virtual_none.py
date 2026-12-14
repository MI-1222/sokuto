"""Choice の質問に仮想の「該当なし」候補を足して、クライアント側で P(none) を求めるモジュール。

推論側を変えずに、候補を 1 つ足した入力のロジットを集める。保存済みの評価項目 (`items.jsonl`) を
入力にするため、足さない場合の記録と、項目の識別子で 1 件ずつ対にできる。

足す候補の説明文は、学習の合成負例 (`data.negative_sampler.NEGATIVE_OPTION_POOL`) の 1 つを使う。
サーバーは、説明文のある候補を `[OP] <説明文>` にするため、候補の識別子はモデルの入力に入らない。

K 個の候補に 1 つ足して得た K+1 個のロジットから、次の値を求める。

    - P(none): K+1 個の softmax の、足した候補の値。温度 1 と、K の区間の較正温度の 2 通り。
    - K 個の確率: 足した候補を除いた K 個のロジットを、K の区間の較正温度で正規化した値。

対象は、候補を足しても単一パスで推論する質問に限る。サーバーは候補数が
`SINGLE_PASS_MAX_OPTIONS` を超える Choice を絞り込み、生ロジットを返さないため、送らずに除く。

入力の候補に、利用者が渡した「該当なし」系の候補があるかは調べない。
受け皿の意図を除いた評価項目 (`eval.choice.choice_items.load_samples` の既定) を入力にする。

使い方は次のとおり (cwd は `train/`)。
    ```bash
    uv run python -m eval.ood.virtual_none --input runs/eval/<比較元>/ood_near/items.jsonl \\
        --model-dir ../models/modernbert-310m-int8 --base-url http://127.0.0.1:18080 \\
        --output-dir runs/eval/<出力先>/ood_near
    ```

出力先には、送った項目 (`items.jsonl`)、記録 (`records.jsonl`)、実行の条件と件数 (`summary.json`)
を保存する。記録の `logits`、`candidates`、`probabilities`、`selected` は元の K 個の候補の値で、
足した候補の値は `virtual_none` に入る。サーバーが K+1 個の候補で求めた `gating` などは、
最上位では `None` にする。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from calibration.config import matches_bucket_expr
from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from contract import MAX_NUM_OPTIONS, MIN_NUM_OPTIONS
from data.identifier import RUST_WHITESPACE
from data.negative_sampler import NEGATIVE_OPTION_POOL
from eval.harness.collect_model_outputs import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SEC,
    EvalItem,
    load_items,
)
from eval.harness.diagnostic_common import collect_with_progress, save_outputs
from eval.harness.query import QueryFn, http_query_fn

VIRTUAL_NONE_KEY = "__virtual_none__"
"""足す候補の識別子の基準。元の候補と重なる場合は、末尾に番号を足す。"""

POSITIONS: tuple[str, ...] = ("end", "start")
"""足す位置。`end` は候補の末尾、`start` は先頭。"""

DEFAULT_WORDING = "none"
"""説明文の既定。`NEGATIVE_OPTION_POOL` の識別子で指定する。"""

DEFAULT_POSITION = "end"
"""足す位置の既定。"""

SINGLE_PASS_MAX_OPTIONS = 30
"""単一パスで推論する Choice の候補数の上限。

Rust の `crates/sokuto-runtime/src/engine/coarse.rs` の `DEFAULT_COARSE_THRESHOLD` と同じ値。
"""

MIN_TEMPERATURE = 1e-4
"""softmax に使う温度の下限。Rust の `sokuto-core` の `softmax_into` と同じ値。"""

_SERVER_KEYS: tuple[str, ...] = ("confidence", "gating", "route", "is_ood")
"""サーバーが K+1 個の候補で求める項目。値は `virtual_none["server"]` に移し、最上位は `None` にする。"""


@dataclass(frozen=True)
class AugmentedQuestion:
    """仮想の候補を足した質問。

    Attributes:
        question (dict[str, Any]): 候補を足した API の質問定義。
        virtual_key (str): 足した候補の識別子。
        virtual_index (int): 足した候補の位置 (0 始まり)。ロジットの添字に当たる。
        num_original (int): 元の候補数 K。
    """

    question: dict[str, Any]
    virtual_key: str
    virtual_index: int
    num_original: int


@dataclass(frozen=True)
class VirtualNoneScores:
    """K+1 個のロジットから求めた値。

    Attributes:
        logits (list[float]): 足した候補を除いた K 個のロジット。元の候補の順。
        virtual_logit (float): 足した候補のロジット。
        probabilities (list[float]): K 個のロジットを較正温度で正規化した確率。
        p_none (float): 温度 1 の K+1 個の softmax の、足した候補の値。
        p_none_calibrated (float): 較正温度の K+1 個の softmax の、足した候補の値。
        is_top (bool): 足した候補のロジットが、ほかのすべてより大きいか。同値は含まない。
    """

    logits: list[float]
    virtual_logit: float
    probabilities: list[float]
    p_none: float
    p_none_calibrated: float
    is_top: bool


@dataclass(frozen=True)
class VirtualNoneRun:
    """1 回の実行の結果。

    Attributes:
        items (list[EvalItem]): 送った項目 (候補を足した後)。
        records (list[dict[str, Any]]): 項目と同じ順の記録。推論に失敗した質問の記録も含む。
        excluded_ids (list[str]): 単一パスにならないため送らなかった項目の識別子。
    """

    items: list[EvalItem]
    records: list[dict[str, Any]]
    excluded_ids: list[str]


def negative_description(wording: str) -> str:
    """合成負例の文言の一覧から、指定した識別子の説明文を返す。

    Args:
        wording (str): `NEGATIVE_OPTION_POOL` の識別子。

    Returns:
        str: 説明文。

    Raises:
        ValueError: 一覧に無い識別子の場合。
    """
    pool = dict(NEGATIVE_OPTION_POOL)
    if wording not in pool:
        raise ValueError(
            f"wording は {list(pool)} のいずれかにする必要があります: {wording!r}。"
        )
    return pool[wording]


def unique_virtual_key(existing_keys: Iterable[str]) -> str:
    """元の候補と重ならない、足す候補の識別子を返す。

    サーバーは前後の空白を除いて識別子の重複を判定するため、Rust の `trim` と同じ空白を除いて比べる。

    Args:
        existing_keys (Iterable[str]): 元の候補の識別子。

    Returns:
        str: `VIRTUAL_NONE_KEY`。重なる場合は、重ならなくなるまで `_2` から番号を増やして足す。
    """
    used = {key.strip(RUST_WHITESPACE) for key in existing_keys}
    candidate = VIRTUAL_NONE_KEY
    suffix = 2
    while candidate in used:
        candidate = f"{VIRTUAL_NONE_KEY}_{suffix}"
        suffix += 1
    return candidate


def _check_position(position: str) -> None:
    """足す位置の指定が `POSITIONS` のいずれかであることを確かめる。"""
    if position not in POSITIONS:
        raise ValueError(
            f"position は {list(POSITIONS)} のいずれかにする必要があります: {position!r}。"
        )


def add_virtual_option(
    question: Mapping[str, Any],
    *,
    wording: str = DEFAULT_WORDING,
    position: str = DEFAULT_POSITION,
) -> AugmentedQuestion:
    """Choice の質問に、仮想の「該当なし」候補を 1 つ足す。元の質問は変えない。

    Args:
        question (Mapping[str, Any]): API の質問定義。`criteria` は識別子から説明文への対応。
        wording (str): 説明文を選ぶ `NEGATIVE_OPTION_POOL` の識別子。
        position (str): `POSITIONS` のいずれか。

    Returns:
        AugmentedQuestion: 候補を足した質問と、足した候補の位置。

    Raises:
        ValueError: Choice でない、候補数が `MIN_NUM_OPTIONS` 未満、足すと `MAX_NUM_OPTIONS`
            を超える、または `wording` か `position` が未知の場合。
        TypeError: `criteria` が対応でない場合。
    """
    _check_position(position)
    description = negative_description(wording)
    if question.get("type") != "choice":
        raise ValueError(
            f"仮想の候補を足せるのは Choice の質問だけです: {question.get('type')!r}。"
        )
    criteria = question.get("criteria")
    if not isinstance(criteria, Mapping):
        raise TypeError("criteria は識別子から説明文への対応にする必要があります。")
    count = len(criteria)
    if count < MIN_NUM_OPTIONS:
        raise ValueError(f"候補は {MIN_NUM_OPTIONS} 件以上必要です: {count} 件。")
    if count + 1 > MAX_NUM_OPTIONS:
        raise ValueError(
            f"足すと候補数の上限 ({MAX_NUM_OPTIONS}) を超えます: 元の候補 {count} 件。"
        )
    key = unique_virtual_key(criteria)
    index = 0 if position == "start" else count
    pairs = list(criteria.items())
    pairs.insert(index, (key, description))
    return AugmentedQuestion(
        question={**question, "criteria": dict(pairs)},
        virtual_key=key,
        virtual_index=index,
        num_original=count,
    )


def resolve_choice_temperature(
    calibration: Mapping[str, Any], num_candidates: int
) -> float:
    """`calibration.json` の内容から、候補数の区間の Choice の温度を返す。

    Rust の `CalibrationConfig::get_temperature` と同じく、記載順で最初に一致した区間を使い、
    一致が無ければ `default_temperature` (省略時 1.0) を返す。

    Args:
        calibration (Mapping[str, Any]): `calibration.json` を読み込んだ辞書。
        num_candidates (int): 候補数。

    Returns:
        float: 温度。

    Raises:
        ValueError: 選んだ温度が正の有限の数値でない場合。
        TypeError: `temperature_map` が無いか対応でない場合と、`temperature_map.choice` が
            対応でない場合。
    """
    temperature_map = calibration.get("temperature_map")
    if not isinstance(temperature_map, Mapping):
        raise TypeError(
            "calibration.json の temperature_map は対応にする必要があります。"
        )
    table = temperature_map.get("choice", {})
    if not isinstance(table, Mapping):
        raise TypeError(
            "calibration.json の temperature_map.choice は対応にする必要があります。"
        )
    temperature = next(
        (
            value
            for expr, value in table.items()
            if matches_bucket_expr(expr, num_candidates)
        ),
        calibration.get("default_temperature", 1.0),
    )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError(
            f"temperature は正の有限の数値にする必要があります (候補数 {num_candidates}): "
            f"{temperature!r}。"
        )
    return float(temperature)


def _softmax(values: NDArray[np.float64], temperature: float) -> NDArray[np.float64]:
    """最大値を引いてから指数を取る、温度つきの softmax。"""
    scaled = (values - values.max()) / max(temperature, MIN_TEMPERATURE)
    exponentials = np.exp(scaled)
    return exponentials / exponentials.sum()


def score_virtual_none(
    logits: Sequence[float], virtual_index: int, temperature: float
) -> VirtualNoneScores:
    """K+1 個のロジットから、P(none) と K 個の確率を求める。

    Args:
        logits (Sequence[float]): 送った候補の順の K+1 個のロジット。K は `MIN_NUM_OPTIONS` 以上。
        virtual_index (int): 足した候補の添字。
        temperature (float): K の区間の較正温度。正の有限の数値。

    Returns:
        VirtualNoneScores: 求めた値。

    Raises:
        ValueError: ロジットが `MIN_NUM_OPTIONS + 1` 個未満か非有限値を含む、
            `virtual_index` が範囲外、または温度が正の有限の数値でない場合。
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or len(values) < MIN_NUM_OPTIONS + 1:
        raise ValueError(
            f"ロジットは {MIN_NUM_OPTIONS + 1} 個以上の列にする必要があります: {len(values)} 個。"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"ロジットに非有限値が含まれています: {list(logits)}。")
    if not 0 <= virtual_index < len(values):
        raise ValueError(
            f"virtual_index は 0 以上 {len(values)} 未満にする必要があります: {virtual_index}。"
        )
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"温度は正の有限の数値にする必要があります: {temperature}。")
    original = np.delete(values, virtual_index)
    virtual_logit = float(values[virtual_index])
    return VirtualNoneScores(
        logits=original.tolist(),
        virtual_logit=virtual_logit,
        probabilities=_softmax(original, temperature).tolist(),
        p_none=float(_softmax(values, 1.0)[virtual_index]),
        p_none_calibrated=float(_softmax(values, temperature)[virtual_index]),
        is_top=bool(virtual_logit > original.max()),
    )


def build_virtual_none_items(
    items: Sequence[EvalItem],
    *,
    wording: str = DEFAULT_WORDING,
    position: str = DEFAULT_POSITION,
) -> tuple[list[tuple[EvalItem, AugmentedQuestion]], list[str]]:
    """評価項目の質問に仮想の候補を足し、単一パスにならない項目を除く。

    項目の識別子、State、正解、`meta` は変えない。

    Args:
        items (Sequence[EvalItem]): Choice の評価項目。
        wording (str): 説明文を選ぶ `NEGATIVE_OPTION_POOL` の識別子。
        position (str): `POSITIONS` のいずれか。

    Returns:
        tuple: 送る項目と候補の情報の組 (入力の順) と、除いた項目の識別子。
            足した後の候補数が `SINGLE_PASS_MAX_OPTIONS` を超える項目を除く。

    Raises:
        ValueError: `wording` か `position` が未知の場合 (送る項目が無くても送出する)。
            または、Choice でない項目など、`add_virtual_option` が受け付けない質問がある場合。
        TypeError: `criteria` が対応でない項目がある場合。
    """
    # すべての項目を除く場合は `add_virtual_option` を呼ばないため、指定を先に確かめる。
    negative_description(wording)
    _check_position(position)
    pairs: list[tuple[EvalItem, AugmentedQuestion]] = []
    excluded: list[str] = []
    for item in items:
        criteria = item.question.get("criteria")
        # モデルの上限を超える質問は `add_virtual_option` が受け付けないため、先に除く。
        if (
            item.question.get("type") == "choice"
            and isinstance(criteria, Mapping)
            and len(criteria) + 1 > SINGLE_PASS_MAX_OPTIONS
        ):
            excluded.append(item.item_id)
            continue
        augmented = add_virtual_option(
            item.question, wording=wording, position=position
        )
        pairs.append((replace(item, question=augmented.question), augmented))
    return pairs, excluded


def _unusable_record(record: Mapping[str, Any], detail: str) -> dict[str, Any]:
    """応答は成功したが値を使えない質問の、失敗の記録を作る。"""
    kept = ("id", "type", "batch_size", "group_index", "label", "meta")
    return {
        **{key: record.get(key) for key in kept},
        "status": "error",
        "detail": detail,
    }


def derive_record(
    record: Mapping[str, Any], augmented: AugmentedQuestion, temperature: float
) -> dict[str, Any]:
    """K+1 個の候補の記録から、元の K 個の候補の記録を作る。

    成功した記録は、`logits`、`candidates`、`probabilities`、`selected` を元の K 個の値にする。
    `confidence`、`gating`、`route`、`is_ood` は K+1 個の候補で求めた値のため、
    `virtual_none["server"]` に移し、最上位は `None` にする。キーは残すため、
    ゲーティングを無効にした記録と同じ形になり、記録を読む既存の集計に渡せる。

    Args:
        record (Mapping[str, Any]): `collect_outputs` の記録。
        augmented (AugmentedQuestion): 送った質問と、足した候補の情報。
        temperature (float): 元の候補数 K の区間の較正温度。

    Returns:
        dict[str, Any]: 変換した記録。推論に失敗した記録は内容を変えずに返す。
            生ロジットが無いか個数が違う場合と、候補の並びが送った順と違う場合は、
            `status` を `error` にした記録を返す。
    """
    if record.get("status") != "ok":
        return dict(record)
    sent = list(augmented.question["criteria"])
    logits = record.get("logits")
    if record.get("candidates") != sent:
        return _unusable_record(
            record, f"候補の並びが送った順と違います: {record.get('candidates')}。"
        )
    if not isinstance(logits, list) or len(logits) != len(sent):
        return _unusable_record(
            record, f"生ロジットが {len(sent)} 個ではありません: {logits}。"
        )
    try:
        scores = score_virtual_none(logits, augmented.virtual_index, temperature)
    except (TypeError, ValueError) as err:
        return _unusable_record(record, str(err))
    candidates = [key for key in sent if key != augmented.virtual_key]
    derived = {**record, **dict.fromkeys(_SERVER_KEYS)}
    derived.update(
        logits=scores.logits,
        candidates=candidates,
        probabilities=scores.probabilities,
        selected=candidates[int(np.argmax(scores.probabilities))],
        virtual_none={
            "key": augmented.virtual_key,
            "index": augmented.virtual_index,
            "logit": scores.virtual_logit,
            "temperature": temperature,
            "p_none": scores.p_none,
            "p_none_calibrated": scores.p_none_calibrated,
            "is_top": scores.is_top,
            "server": {
                "selected": record.get("selected"),
                "probabilities": record.get("probabilities"),
                **{key: record.get(key) for key in _SERVER_KEYS},
            },
        },
    )
    return derived


def run_virtual_none(
    query: QueryFn,
    items: Sequence[EvalItem],
    calibration: Mapping[str, Any],
    *,
    wording: str = DEFAULT_WORDING,
    position: str = DEFAULT_POSITION,
) -> VirtualNoneRun:
    """仮想の候補を足して 1 問ずつ推論し、元の候補の記録に変換する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): Choice の評価項目。
        calibration (Mapping[str, Any]): サーバーが使うモデルの `calibration.json` の内容。
        wording (str): 説明文を選ぶ `NEGATIVE_OPTION_POOL` の識別子。
        position (str): `POSITIONS` のいずれか。

    Returns:
        VirtualNoneRun: 送った項目、記録、除いた項目の識別子。

    Raises:
        ValueError: 質問か `calibration` の値が受け付けられない場合。推論の前に送出する。
        TypeError: 質問か `calibration` の型が受け付けられない場合。推論の前に送出する。
    """
    pairs, excluded = build_virtual_none_items(
        items, wording=wording, position=position
    )
    temperatures = [
        resolve_choice_temperature(calibration, augmented.num_original)
        for _, augmented in pairs
    ]
    sent = [item for item, _ in pairs]
    records = collect_with_progress(query, sent)
    return VirtualNoneRun(
        items=sent,
        records=[
            derive_record(record, augmented, temperature)
            for record, (_, augmented), temperature in zip(
                records, pairs, temperatures, strict=True
            )
        ],
        excluded_ids=excluded,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Choice の質問に仮想の「該当なし」候補を足して、P(none) を測る。"
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="足す前の評価項目の JSONL。"
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="サーバーが使うモデルのディレクトリ。calibration.json の温度を読む。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="送った項目 (items.jsonl)、記録 (records.jsonl)、条件 (summary.json) の保存先。",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--wording",
        choices=[key for key, _ in NEGATIVE_OPTION_POOL],
        default=DEFAULT_WORDING,
        help="足す候補の説明文を選ぶ、合成負例の文言の識別子。",
    )
    parser.add_argument("--position", choices=POSITIONS, default=DEFAULT_POSITION)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """評価項目を読み込み、仮想の候補を足して推論し、結果を保存する。

    Raises:
        SystemExit: 引数が不正、出力先が既にある、較正の設定が無い、または送れる項目が無い場合。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    if args.output_dir.exists():
        exit_usage_error(f"保存先が既に存在します: {args.output_dir}。")
    if not args.input.is_file():
        exit_usage_error(f"評価項目の JSONL が見つかりません: {args.input}。")
    items = load_items(args.input)
    calibration_path = args.model_dir / "calibration.json"
    if not calibration_path.is_file():
        exit_usage_error(f"較正の設定がありません: {calibration_path}。")
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    run = run_virtual_none(
        http_query_fn(args.base_url, args.timeout),
        items,
        calibration,
        wording=args.wording,
        position=args.position,
    )
    if not run.items:
        exit_usage_error(f"送れる項目がありません: 除外 {len(run.excluded_ids)} 件。")
    ok = sum(1 for record in run.records if record["status"] == "ok")
    failed = len(run.records) - ok
    save_outputs(
        args.output_dir,
        run.items,
        run.records,
        {
            "input": str(args.input),
            "calibration": str(calibration_path),
            "wording": args.wording,
            "position": args.position,
            "description": negative_description(args.wording),
            "count_input": len(items),
            "count_sent": len(run.items),
            "count_ok": ok,
            "count_failed": failed,
            "excluded_ids": run.excluded_ids,
        },
    )
    print(
        f"送信 {len(run.items)} 件、除外 {len(run.excluded_ids)} 件、失敗 {failed} 件。"
        f"`{args.output_dir}` へ保存。"
    )
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
