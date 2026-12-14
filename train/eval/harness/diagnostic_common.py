"""診断用評価で共通の処理のモジュール。

推論の記録の収集、結果の保存、OOD の評価項目の組み立て、入力と記録の検証をまとめる。
個々の評価に固有の条件と集計は、各評価のモジュールに置く。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.harness.collect_model_outputs import EvalItem, collect_outputs, write_jsonl
from eval.harness.query import QueryFn

DEFAULT_PROGRESS_INTERVAL = 500
"""推論の進捗を表示する間隔 (件数) の既定値。"""


def collect_with_progress(
    query: QueryFn,
    items: Sequence[EvalItem],
    interval: int = DEFAULT_PROGRESS_INTERVAL,
) -> list[dict[str, Any]]:
    """全質問を 1 問ずつ推論し、進捗を標準エラーに表示しながら記録を集める。

    Args:
        query (QueryFn): 推論呼び出し関数。
        items (Sequence[EvalItem]): 評価項目。
        interval (int): 進捗を表示する件数の間隔。1 以上。

    Returns:
        list[dict[str, Any]]: 項目と同じ順の記録。推論に失敗した質問の記録も含む。

    Raises:
        ValueError: `interval` が 1 未満の場合。
    """
    if interval < 1:
        raise ValueError(f"interval は 1 以上にする必要があります: {interval}。")
    records: list[dict[str, Any]] = []
    for record in collect_outputs(query, items, batch_size=1):
        records.append(record)
        if len(records) % interval == 0:
            print(f"{len(records)}/{len(items)}", file=sys.stderr, flush=True)
    return records


def save_outputs(
    output_dir: Path,
    items: Sequence[EvalItem],
    records: Sequence[dict[str, Any]],
    summary_payload: Mapping[str, Any],
) -> None:
    """評価項目 (items.jsonl)、記録 (records.jsonl)、集計 (summary.json) を保存する。

    Args:
        output_dir (Path): 保存先のディレクトリ。親も含めて新しく作る。
        items (Sequence[EvalItem]): 評価項目。
        records (Sequence[dict[str, Any]]): 推論の記録。
        summary_payload (Mapping[str, Any]): JSON にできる集計結果。

    Raises:
        FileExistsError: `output_dir` が既に存在する場合。
    """
    output_dir.mkdir(parents=True)
    write_jsonl(
        output_dir / "items.jsonl",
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
    write_jsonl(output_dir / "records.jsonl", records)
    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def make_ood_item(
    *,
    scenario: str,
    seed: int,
    item_id: str,
    sample: Mapping[str, Any],
    candidate_domain: str,
    candidates: Sequence[str],
    descriptions: Mapping[str, str],
    instructions: str,
    is_ood: bool,
    with_descriptions: bool,
    utterance_domain: str | None = None,
) -> EvalItem:
    """候補の並びから、OOD の評価の Choice の項目を 1 つ作る。

    `label` は ID で発話の意図、OOD で `None` とする。`meta` には `scenario`、`seed`、`sample_id`、
    `domain` (候補群のドメイン)、`num_candidates`、`is_ood`、`target` (発話の本来の意図)、
    `with_descriptions` を入れる。`utterance_domain` を渡した場合は、`domain` の次に入れる。

    Args:
        scenario (str): シナリオ名。
        seed (int): 候補の選び方を変えるシード。
        item_id (str): 項目の識別子。
        sample (Mapping[str, Any]): 発話。`sample_id`、`state`、`target` を持つ。
        candidate_domain (str): 候補群のドメイン名。
        candidates (Sequence[str]): 候補の識別子の並び。この順で `criteria` に入れる。
        descriptions (Mapping[str, str]): 識別子から説明文への対応。
        instructions (str): 質問文。
        is_ood (bool): 正解が候補に無い質問かどうか。
        with_descriptions (bool): `False` の場合、説明文をすべて `None` にする。
        utterance_domain (str | None): 発話の出所のドメイン名。

    Returns:
        EvalItem: 評価項目。

    Raises:
        KeyError: 説明文を付けるときに、候補が `descriptions` に無い場合。
    """
    target = sample["target"]
    meta: dict[str, Any] = {
        "scenario": scenario,
        "seed": seed,
        "sample_id": sample["sample_id"],
        "domain": candidate_domain,
    }
    if utterance_domain is not None:
        meta["utterance_domain"] = utterance_domain
    meta.update(
        num_candidates=len(candidates),
        is_ood=is_ood,
        target=target,
        with_descriptions=with_descriptions,
    )
    return EvalItem(
        item_id=item_id,
        state=sample["state"],
        question={
            "type": "choice",
            "instructions": instructions,
            "criteria": {
                name: (descriptions[name] if with_descriptions else None)
                for name in candidates
            },
        },
        label=None if is_ood else target,
        meta=meta,
    )


def require_text(value: Any, name: str) -> str:
    """空でない文字列であることを確かめ、そのまま返す。

    Args:
        value (Any): 確かめる値。
        name (str): エラーメッセージに出す項目名。

    Returns:
        str: `value`。前後の空白は除かない。

    Raises:
        ValueError: 文字列でない、または空白のみの場合。
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} は空でない文字列にしてください。")
    return value


def check_noul_success_record(record: Mapping[str, Any]) -> None:
    """成功した Noul の記録の確率と正解が、集計できる形かを確かめる。

    Args:
        record (Mapping[str, Any]): `id`、`probability`、`label` を持つ記録。

    Raises:
        ValueError: `probability` が [0, 1] の数値でない場合。
        TypeError: `label` が真偽値でない場合。
    """
    probability = record.get("probability")
    if (
        not isinstance(probability, (int, float))
        or isinstance(probability, bool)
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError(
            f"{record.get('id')}: probability は [0, 1] の数値が必要です: {probability!r}。"
        )
    if not isinstance(record.get("label"), bool):
        raise TypeError(
            f"{record.get('id')}: Noul の正解は真偽値にする必要があります: {record.get('label')!r}。"
        )
