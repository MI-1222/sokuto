"""Hugging Face Hub へ sokuto モデル成果物をアップロードするスクリプト."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import HfApi, create_repo

from common.exit_codes import EXIT_SUCCESS, exit_usage_error

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

TIER_CONFIG = {
    "tier1": {
        "repo_id": "MI-1222/sokuto-ja-130m-int8",
        "local_dir": ROOT_DIR / "models" / "quantized",
        "title": "sokuto-ja-130m-int8 (Tier 1: 超低遅延 130M-INT8)",
        "backbone": "sbintuitions/modernbert-ja-130m",
        "adaptive_ece": "27.2%",
        "calibration_bias": "確信度が高く出る (過信) 傾向がある",
        "platform_difference": (
            "このモデルは、判定の約 14〜15% が macOS と違いました。指標の差は Tier 2 より小さく、"
            "JSTS の Score の MAE は約 0.56 から約 0.64 に変わりました。"
        ),
        "memory_usage": (
            "短い入力で約 1.1 GiB、3,200 文字の State に 8 問で約 3.1〜3.8 GiB でした。"
        ),
        "gating_note": (
            "`calibration.json` に `gating_thresholds` が無く、OOD 判定と自動実行の閾値は"
            "サーバーの既定値で動きます。どのモデルにも調整されていません。\n"
            "手作りの 26 件の評価では、この設定で ID の 13 件中 12 件 (92.3%) を棄却しました。"
            "OOD 判定を使う場合は、利用するデータで閾値を決めてください。"
        ),
    },
    "tier2": {
        "repo_id": "MI-1222/sokuto-ja-310m-int8",
        "local_dir": ROOT_DIR / "models" / "modernbert-310m-int8",
        "title": "sokuto-ja-310m-int8 (Tier 2: 標準高精度 310M-INT8)",
        "backbone": "sbintuitions/modernbert-ja-310m",
        "adaptive_ece": "32.1%",
        "calibration_bias": "確信度が低く出る (自信不足) 傾向がある",
        "platform_difference": (
            "このモデルは、Score の順位の相関 (JSTS の Spearman) が約 0.52 から約 0.14 に下がり、"
            "説明文の無い Choice (K=8) の正解率が約 73% から約 69% に下がりました。"
        ),
        "memory_usage": (
            "短い入力で約 2.0 GiB、3,200 文字の State に 8 問を 1 件ずつ送って"
            "約 5.0〜5.1 GiB でした。"
        ),
        "gating_note": "",
    },
}


def generate_model_card(tier: str) -> str:
    """指定 Tier のモデルカード (README.md) の内容を生成する.

    確率の較正は不十分であり、測定の記録が無い値は載せない。
    載せる ECE は、配布モデルをサーバー経由で測った値に限る。
    動かす環境と入力の長さによる制限の値は、`docs/` の実測と合わせる。
    """
    conf = TIER_CONFIG[tier]
    gating_section = ""
    if conf["gating_note"]:
        gating_section = f"""
## OOD 判定と自動実行の閾値
{conf["gating_note"]}
"""
    return f"""---
language:
  - ja
license: mit
tags:
  - onnx
  - modernbert
  - zero-shot
  - classification
  - system-one
  - sokuto
pipeline_tag: text-classification
---

# {conf["title"]}

日本語特化・TypeSafe AI「Jev (System 1)」のローカル推論基盤 [`sokuto`](https://github.com/MI-1222/sokuto) 用の公式モデル成果物です。
文章生成を行わず、日本語ネイティブ (ModernBERT-ja) の単一フォワードパスで型付き確率決定 (Choice / Score / Noul) をミリ秒単位で返します。

## モデル仕様
- **バックボーン**: `{conf["backbone"]}`
- **量子化**: ハイブリッド動的 INT8 (バックボーンのみ INT8 化、ヘッドは FP32 保持)
- **構成**: 旧構成 (契約 v1)。読み込みには互換フラグが要ります (「利用時の注意」を参照)

## 確率の較正
較正は不十分です。確率値を、実際の正答率と一致する値として扱わないでください。

- **Adaptive ECE**: Choice で {conf["adaptive_ece"]} (Banking77-ja、K=8、説明文あり、770 問、サーバー経由、等頻度ビン)
- **傾向**: {conf["calibration_bias"]}
- 事後温度スケーリングのパラメータ (`calibration.json`) を同梱しています。較正後の ECE が低いことを示す測定は、現時点でありません
- 配布モデルの学習は、RLCD を通っていません

測定の条件と詳細は、[ベンチマークの文書](https://github.com/MI-1222/sokuto/blob/main/docs/benchmarks/accuracy-calibration.md)にあります。
{gating_section}
## 動かす環境と入力の長さによる制限

### CPU の環境による判定の違い
公開している精度と ECE は、Apple M4 Pro の macOS で測った値です。同じ機械の Linux (aarch64) コンテナでは、INT8 の計算結果が変わりました。
{conf["platform_difference"]}

原因は CPU の機能 (SME) の有無と推測していますが、確かめていません (原因の切り分けは Tier 2 のモデルで行いました)。実機の Linux と x86_64 は測っていません。配備先で、自分のデータの判定を確かめてから使ってください ([詳細](https://github.com/MI-1222/sokuto/blob/main/docs/benchmarks/quantization-parity.md#4-cpu-の環境による-int8-の結果の差))。

### メモリと長い入力
`sokuto` のサーバーを Linux のコンテナ (Apple Silicon の Docker、セッションのプールは 2) で動かした場合のメモリのピークは、{conf["memory_usage"]}

サーバーが受け付ける範囲の入力でも、長い State、多くの質問、同時の要求が重なると、メモリ不足で強制終了されます。8,000 文字の State に 3 問を付けた要求を 2 件同時に送ると、上限を 7 GiB にしても終了しました。呼び出し側で、State の長さ、質問数、同時に送る数を抑えてください ([段階ごとの実測](https://github.com/MI-1222/sokuto/blob/main/docs/operations/optimization.md#32-linux-コンテナの実測と長い入力の限界))。

## 学習データ
JGLUE の 4 種 (JNLI、JCommonsenseQA、JSTS、MARC-ja) だけで指示学習 (SFT) しました。MASSIVE と Banking77-ja は、評価にだけ使っています。

- JNLI、JCommonsenseQA、JSTS: CC BY-SA 4.0
- MARC-ja: 上流の Amazon レビューの配布が停止しており、一次配布元でライセンスを確かめられていません

## 利用時の注意
このモデルは旧構成 (契約 v1) です。`sokuto` のサーバーは、既定で読み込みを拒否します。
環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` を指定してください。ソースからビルドした版では、引数 `--allow-contract-v1` も使えます。

## 同梱ファイル
- `model.onnx`: INT8 量子化済み ONNX 推論モデル
- `tokenizer.json`, `tokenizer_config.json`: トークナイザー定義・設定
- `config.json`: モデルアーキテクチャ設定
- `calibration.json`: 事後温度スケーリング較正パラメータ
- `quantize_metadata.json`: 量子化メタデータ
"""


def upload_tier(tier: str, tag: str | None = None, tag_only: bool = False) -> None:
    """指定 Tier のモデル成果物を Hugging Face Hub にアップロードまたはタグ付けする.

    公開するモデルカードは、常に `generate_model_card` の雛形である。
    手元の `README.md` は公開せず、書き換えもしない。カードを直す場合は雛形を編集する。
    """
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    conf = TIER_CONFIG[tier]
    repo_id = str(conf["repo_id"])
    local_dir = Path(str(conf["local_dir"]))

    print(f"[*] リポジトリを確認/作成中: {repo_id}")
    create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, token=token)

    if tag_only:
        if tag:
            print(f"[*] リリースタグ {tag} を作成中 (tag-only モード)...")
            api.create_tag(repo_id=repo_id, tag=tag, repo_type="model")
            print(f"[✓] タグ作成完了: https://huggingface.co/{repo_id}/tree/{tag}")
        return

    if not local_dir.exists():
        print(f"[WARN] モデルディレクトリが見つかりません: {local_dir}")
        if tag:
            print(
                f"[*] ディレクトリ不在のため、リリースタグ {tag} の作成のみ実行します..."
            )
            api.create_tag(repo_id=repo_id, tag=tag, repo_type="model")
            print(f"[✓] タグ作成完了: https://huggingface.co/{repo_id}/tree/{tag}")
        return

    card = generate_model_card(tier)
    readme_path = local_dir / "README.md"
    if readme_path.exists() and readme_path.read_text(encoding="utf-8") != card:
        print(f"[WARN] {readme_path} は雛形と内容が違うため、公開しません。")

    print(f"[*] {local_dir} 内のファイルを {repo_id} にアップロード中...")
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release {tag or 'latest'} model artifacts",
        ignore_patterns=["README.md"],
    )

    print("[*] 雛形から作ったモデルカードをアップロード中...")
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release {tag or 'latest'} model card",
    )

    if tag:
        print(f"[*] リリースタグ {tag} を作成中...")
        api.create_tag(repo_id=repo_id, tag=tag, repo_type="model")

    print(f"[✓] アップロード完了: https://huggingface.co/{repo_id}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリーポイント.

    Args:
        argv (Sequence[str] | None): コマンドライン引数。省略すると `sys.argv[1:]` を読む。

    Returns:
        int: 終了コード (`common.exit_codes`)。0 は成功、1 は不合格か失敗、2 は引数や前提の誤り。
        `--tag` も付けず、選んだ Tier のモデルのディレクトリが全て無い場合は、何も公開せずに 2 で止まる。
        一部の Tier だけ無い場合は、警告して残りを公開する。
    """
    parser = argparse.ArgumentParser(
        description="Upload sokuto models to Hugging Face Hub"
    )
    parser.add_argument("--tier", choices=["tier1", "tier2", "all"], default="all")
    parser.add_argument(
        "--tag", type=str, help="Release tag (例: v0.3.5)", default=None
    )
    parser.add_argument(
        "--tag-only",
        action="store_true",
        help="成果物アップロードを行わず、リリースタグのみを作成する",
    )
    args = parser.parse_args(argv)
    if args.tag_only and not args.tag:
        parser.error("--tag-only には --tag が必要です。")

    tiers = ["tier1", "tier2"] if args.tier == "all" else [args.tier]
    if not args.tag and not any(
        Path(str(TIER_CONFIG[t]["local_dir"])).is_dir() for t in tiers
    ):
        # タグも付けないのに、公開するものが何も無い場合は、リポジトリを作る前に止める。
        missing = ", ".join(str(TIER_CONFIG[t]["local_dir"]) for t in tiers)
        exit_usage_error(f"モデルのディレクトリが見つかりません: {missing}。")
    for t in tiers:
        upload_tier(t, tag=args.tag, tag_only=args.tag_only)
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
