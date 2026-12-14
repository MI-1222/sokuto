"""配布モデルの出力を HTTP 経由で収集し、JSONL に保存するモジュール。

エクスポート済みの INT8 ONNX を Rust のサーバー (`sokuto serve`) から呼び、
質問ごとに次の値を 1 行の JSON として保存する。
指標の計算 (ECE、QWK、AUC など) はこのモジュールの対象外で、保存した JSONL を入力にして別に行う。

    - 温度適用前の生ロジット (`logits`)。
    - 温度適用後の確率 (`probabilities`、Noul は `probability`)。
    - ゲーティングの結果 (`route`、`gating`) と OOD 判定 (`is_ood`)。

入力は 1 行 1 質問の JSONL である。

    ```json
    {"id": "case-001", "state": "...", "question": {"type": "choice", "instructions": "...",
     "criteria": {"a": "...", "b": "..."}}, "label": "a", "meta": {"domain": "ec"}}
    ```

- `id`: 質問の識別子。出力と対応づけるキーで、入力全体で一意にする。
- `state`: 判断の材料。文字列のほか、JSON のオブジェクトや配列も指定できる。
- `question`: API の質問定義 (`type`、`instructions`、`criteria`) をそのまま書く。
- `label`、`meta`: 任意。値を加工せず、出力にそのまま引き継ぐ。

`--batch-size` を 2 以上にすると、連続し、かつ `state` が同一の質問を 1 回のリクエスト (1 回のフォワードパス) にまとめる。
`state` が異なる質問は、サーバーの仕様上、同じフォワードパスに載せられないため、分割する。
動的 INT8 のモデルは、系列長を 4 で割った余りの行に本物のトークンが入るかどうかで、ロジットが変わる。
ランタイムは系列長を 4 の倍数にそろえるため、Apple M4 Pro の CPU では、バッチの構成による差は 0 になる。
x86 では、そろえても差が残る (小さなモデルでの測定で、配布モデルでは測っていない)。
較正用のロジットは、既定の `--batch-size 1` で集める。

生ロジットは、粗密絞り込み (階層ルーティング) を経た回答と、State キャッシュを使う構成の回答には含まれない。
このモジュールは `auto_hierarchical: false` を送って階層ルーティングを避ける。
ただし、サーバーは Choice の候補数が 30 を超えると候補を絞り込むため、その回答の `logits` は `null` になる。

使い方は次のとおり。
    ```bash
    SOKUTO_ALLOW_CONTRACT_V1=1 sokuto serve --port 18080 --model-dir models/modernbert-310m-int8
    uv run python -m eval.harness.collect_model_outputs \\
        --input cases.jsonl --output runs/eval/outputs.jsonl --base-url http://127.0.0.1:18080
    ```
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from common.exit_codes import EXIT_SUCCESS, exit_usage_error
from eval.harness.query import QueryFn, http_query_fn

DEFAULT_BASE_URL = "http://127.0.0.1:18080"
"""サーバーのベース URL の既定値。"""

DEFAULT_TIMEOUT_SEC = 60.0
"""リクエストのタイムアウト秒数の既定値。"""

RecordStatus = Literal["ok", "blocked", "error"]
"""1 質問の収集結果の状態。遮断 (`guardrail_violation`) とその他の失敗を区別する。"""


@dataclass(frozen=True)
class EvalItem:
    """評価に使う 1 つの質問。

    Attributes:
        item_id (str): 質問の識別子。入力全体で一意とする。
        state (Any): 判断の材料。文字列、オブジェクト、配列のいずれか。
        question (dict[str, Any]): API の質問定義。
        label (Any): 正解などの付帯情報。出力へそのまま引き継ぐ。
        meta (dict[str, Any]): ドメインなどの層別用の情報。出力へそのまま引き継ぐ。
    """

    item_id: str
    state: Any
    question: dict[str, Any]
    label: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


def parse_item(raw: dict[str, Any], line_number: int) -> EvalItem:
    """JSONL の 1 行から評価項目を作る。

    Args:
        raw (dict[str, Any]): 1 行を JSON として読み込んだ辞書。
        line_number (int): 行番号 (1 始まり)。エラー文に使う。

    Returns:
        EvalItem: 評価項目。

    Raises:
        ValueError: 必須項目が無い、または question に type が無い場合。
        TypeError: meta がオブジェクトではない場合。
    """
    missing = [key for key in ("id", "state", "question") if key not in raw]
    if missing:
        raise ValueError(f"{line_number} 行目に必須項目がありません: {missing}。")
    question = raw["question"]
    if not isinstance(question, dict) or "type" not in question:
        raise ValueError(f"{line_number} 行目の question に type がありません。")
    meta = raw.get("meta") or {}
    if not isinstance(meta, dict):
        raise TypeError(f"{line_number} 行目の meta がオブジェクトではありません。")
    return EvalItem(
        item_id=str(raw["id"]),
        state=raw["state"],
        question=question,
        label=raw.get("label"),
        meta=meta,
    )


def load_items(path: Path) -> list[EvalItem]:
    """JSONL から評価項目を読み込む。空行は読み飛ばす。

    Args:
        path (Path): 入力 JSONL のパス。

    Returns:
        list[EvalItem]: ファイルの記載順の評価項目。

    Raises:
        ValueError: JSON として解析できない行、必須項目の欠落、`id` の重複がある場合。
        TypeError: 行または meta がオブジェクトではない場合。
    """
    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"{line_number} 行目を JSON として解析できません: {err}。"
                ) from err
            if not isinstance(raw, dict):
                raise TypeError(f"{line_number} 行目がオブジェクトではありません。")
            item = parse_item(raw, line_number)
            if item.item_id in seen_ids:
                raise ValueError(
                    f"{line_number} 行目の id が重複しています: {item.item_id}。"
                )
            seen_ids.add(item.item_id)
            items.append(item)
    return items


def group_items(items: Sequence[EvalItem], batch_size: int) -> list[list[EvalItem]]:
    """連続し、かつ `state` が同一の質問を、最大 `batch_size` 件ずつにまとめる。

    記載順を保つ。`state` が変わった時点、または件数が上限に達した時点で、新しい組を始める。

    Args:
        items (Sequence[EvalItem]): 評価項目。
        batch_size (int): 1 回のリクエストに載せる質問数の上限。1 以上。

    Returns:
        list[list[EvalItem]]: 1 回のリクエストに対応する組のリスト。

    Raises:
        ValueError: `batch_size` が 1 未満の場合。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size は 1 以上にする必要があります: {batch_size}。")
    groups: list[list[EvalItem]] = []
    for item in items:
        current = groups[-1] if groups else None
        if (
            current is not None
            and len(current) < batch_size
            and current[0].state == item.state
        ):
            current.append(item)
        else:
            groups.append([item])
    return groups


def build_request(group: Sequence[EvalItem], *, gating: bool) -> dict[str, Any]:
    """1 組の質問から、`POST /v1/systemone` のリクエストボディを作る。

    リクエスト内の質問識別子は `q0`、`q1`、... とする。
    評価項目の `id` は任意の文字列のため、サーバーの識別子の制約を避ける目的で付け替える。

    Args:
        group (Sequence[EvalItem]): `state` が同一の質問の組。
        gating (bool): ゲーティングを有効にするか。

    Returns:
        dict[str, Any]: リクエストボディ。生ロジットを要求し、階層ルーティングは無効にする。
    """
    body: dict[str, Any] = {
        "state": group[0].state,
        "questions": {f"q{index}": item.question for index, item in enumerate(group)},
        "include_logits": True,
        "auto_hierarchical": False,
    }
    if gating:
        body["gating"] = {}
    return body


def _ordered_probabilities(answer: dict[str, Any]) -> tuple[list[str], list[float]]:
    """Choice / Score の確率分布を、候補の出現順のラベルと確率に分けて返す。

    Score の `probabilities` は段階の添字 (`"0"`, `"1"`, ...) をキーとするため、
    添字の数値順に並べ、`legend` でラベルへ戻す。
    """
    probabilities: dict[str, float] = answer["probabilities"]
    legend: dict[str, str] | None = answer.get("legend")
    if legend is None:
        return list(probabilities), [float(value) for value in probabilities.values()]
    indices = sorted(probabilities, key=int)
    return [legend[index] for index in indices], [
        float(probabilities[index]) for index in indices
    ]


def build_record(
    item: EvalItem,
    answer: dict[str, Any],
    *,
    batch_size: int,
    group_index: int,
    latency_ms: float,
) -> dict[str, Any]:
    """1 質問の回答から、保存用の記録を作る。

    Args:
        item (EvalItem): 評価項目。
        answer (dict[str, Any]): 応答の `answers.<id>`。
        batch_size (int): この質問が載った組の質問数。
        group_index (int): 組の通し番号 (0 始まり)。
        latency_ms (float): 組のリクエスト全体の所要時間 (ミリ秒)。同じ組の質問で共通になる。

    Returns:
        dict[str, Any]: 保存用の記録。`logits` が応答に無い場合は `None` とする。
            `gating` からは `escalation` を除く。
    """
    raw_gating: dict[str, Any] | None = answer.get("gating")
    # `escalation` は System 2 向けの長いプロンプトを含み、評価には不要なため保存しない。
    gating = (
        {key: value for key, value in raw_gating.items() if key != "escalation"}
        if raw_gating
        else None
    )
    record: dict[str, Any] = {
        "id": item.item_id,
        "status": "ok",
        "type": answer["type"],
        "batch_size": batch_size,
        "group_index": group_index,
        "latency_ms": latency_ms,
        "logits": answer.get("logits"),
        "confidence": answer.get("confidence"),
        "gating": gating,
        "route": gating["route"] if gating else None,
        "is_ood": gating["is_ood"] if gating else None,
        "label": item.label,
        "meta": item.meta,
    }
    if answer["type"] == "noul":
        record["probability"] = float(answer["noul"])
    else:
        candidates, probabilities = _ordered_probabilities(answer)
        record["candidates"] = candidates
        record["probabilities"] = probabilities
        if answer["type"] == "choice":
            record["selected"] = answer["choice"]
        else:
            record["score"] = float(answer["score"])
    return record


def build_failure_record(
    item: EvalItem,
    status: RecordStatus,
    detail: str,
    *,
    batch_size: int,
    group_index: int,
) -> dict[str, Any]:
    """推論に失敗した質問の記録を作る。

    Args:
        item (EvalItem): 評価項目。
        status (RecordStatus): `blocked` (ガードレールによる遮断) または `error`。
        detail (str): HTTP ステータスとエラーの内容。
        batch_size (int): この質問が載った組の質問数。
        group_index (int): 組の通し番号 (0 始まり)。

    Returns:
        dict[str, Any]: 保存用の記録。
    """
    return {
        "id": item.item_id,
        "status": status,
        "detail": detail,
        "type": item.question.get("type"),
        "batch_size": batch_size,
        "group_index": group_index,
        "label": item.label,
        "meta": item.meta,
    }


def _describe_failure(status_code: int, body: Any) -> tuple[RecordStatus, str]:
    """失敗した応答から、状態と説明文を作る。"""
    error = body.get("error", {}) if isinstance(body, dict) else {}
    detail = f"{status_code} {error.get('code', '')}: {error.get('message', '')}"
    status: RecordStatus = (
        "blocked" if error.get("code") == "guardrail_violation" else "error"
    )
    return status, detail


def collect_group(
    query: QueryFn,
    group: Sequence[EvalItem],
    *,
    group_index: int,
    gating: bool,
) -> list[dict[str, Any]]:
    """1 組の質問を 1 回のリクエストで推論し、質問ごとの記録を返す。

    Args:
        query (QueryFn): 推論呼び出し関数。
        group (Sequence[EvalItem]): `state` が同一の質問の組。
        group_index (int): 組の通し番号 (0 始まり)。
        gating (bool): ゲーティングを有効にするか。

    Returns:
        list[dict[str, Any]]: `group` と同じ順序の記録。
            リクエストの失敗は組の全質問の失敗として記録し、例外は送出しない。
    """
    batch_size = len(group)
    started = time.perf_counter()
    status_code, body = query(build_request(group, gating=gating))
    latency_ms = (time.perf_counter() - started) * 1000.0

    if status_code != 200:
        status, detail = _describe_failure(status_code, body)
        return [
            build_failure_record(
                item, status, detail, batch_size=batch_size, group_index=group_index
            )
            for item in group
        ]

    records: list[dict[str, Any]] = []
    for index, item in enumerate(group):
        try:
            answer = body["answers"][f"q{index}"]
            records.append(
                build_record(
                    item,
                    answer,
                    batch_size=batch_size,
                    group_index=group_index,
                    latency_ms=latency_ms,
                )
            )
        except (KeyError, TypeError, ValueError) as err:
            records.append(
                build_failure_record(
                    item,
                    "error",
                    f"応答の解析に失敗: {err!r}",
                    batch_size=batch_size,
                    group_index=group_index,
                )
            )
    return records


def collect_outputs(
    query: QueryFn,
    items: Sequence[EvalItem],
    *,
    batch_size: int = 1,
    gating: bool = True,
) -> Iterator[dict[str, Any]]:
    """全質問を推論し、記録を入力と同じ順序で生成する。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): 評価項目。
        batch_size (int): 1 回のリクエストに載せる質問数の上限。既定は 1。
        gating (bool): ゲーティングを有効にするか。既定は有効。

    Yields:
        dict[str, Any]: 質問ごとの記録。
    """
    for group_index, group in enumerate(group_items(items, batch_size)):
        yield from collect_group(query, group, group_index=group_index, gating=gating)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """記録を JSONL として書き出す。1 件ずつ書くため、途中で中断しても書けた分は残る。

    Args:
        path (Path): 出力先。親ディレクトリが無い場合は作る。
        records (Iterable[dict[str, Any]]): 記録。

    Returns:
        int: 書き出した件数。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="配布モデルの出力を収集して JSONL に保存する。"
    )
    parser.add_argument("--input", type=Path, required=True, help="評価項目の JSONL。")
    parser.add_argument(
        "--output", type=Path, required=True, help="記録の出力先 JSONL。"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="1 回のフォワードパスに載せる質問数の上限。State が同一の連続した質問だけをまとめる。",
    )
    parser.add_argument(
        "--no-gating",
        action="store_true",
        help="ゲーティングを無効にする。route と is_ood は null になる。",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="出力先が既にある場合に上書きする。省略時は、存在すれば中断する。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """評価項目を読み込み、モデルの出力を収集して JSONL に保存する。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
    """
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        exit_usage_error(
            f"出力先が既に存在します: {args.output}。上書きするには --overwrite を指定してください。"
        )
    if not args.input.is_file():
        exit_usage_error(f"評価項目の JSONL が見つかりません: {args.input}。")
    items = load_items(args.input)
    query = http_query_fn(args.base_url, args.timeout)
    records = collect_outputs(
        query, items, batch_size=args.batch_size, gating=not args.no_gating
    )
    written = write_jsonl(args.output, records)
    print(f"{written} 件の記録を `{args.output}` へ保存。")
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
