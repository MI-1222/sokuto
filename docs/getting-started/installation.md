# インストール＆セットアップガイド

`sokuto` は、利用環境や運用方針に応じて以下の方法で導入できます。

```mermaid
flowchart TD
  START["導入方法の選択"]
  START --> BINARY["1. スタンドアロンバイナリ<br/>(推奨・最も手軽・Docker/Clone不要)"]
  START --> COMPOSE["2. リポジトリを clone して Docker Compose<br/>(開発・検証・ローカルビルド)"]
  START --> GHCR["3. GHCR 事前ビルド済みコンテナ<br/>(単体コンテナ起動・Clone不要)"]
  START --> SOURCE["4. ソースコードから Cargo ビルド<br/>(Rust 開発者向け)"]

  BINARY --> B1["GitHub Releases から tar.gz 取得"]
  BINARY --> B2["同梱 download_models.sh でモデル取得"]
  BINARY --> B3["./bin/sokuto serve で即時起動"]

  COMPOSE --> C1["git clone & cd sokuto"]
  COMPOSE --> C2["./scripts/download_models.sh"]
  COMPOSE --> C3["docker compose up -d sokuto-cpu"]

  GHCR --> G1["docker run ghcr.io/mi-1222/sokuto"]

  SOURCE --> S1["Rust 1.88+ (Edition 2024)"]
  SOURCE --> S2["cargo build --release -p sokuto-cli"]
```

---

## 0. 動作環境・システム要件

`sokuto` は純 Rust と ONNX Runtime で実装されており、Python ランタイムや GPU を必要とせず、一般的な CPU サーバーやローカル PC 上で動作します。

| 項目                     | 最小要件(Tier 1: 130M)                                                                                           | 推奨要件(Tier 2: 310M)                                           |
| :----------------------- | :--------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------- |
| **CPU アーキテクチャ**   | x86_64 または aarch64(Apple Silicon / ARM64)                                                                     | x86_64 または aarch64(Apple Silicon / ARM64)                     |
| **CPU コア数(目安)**     | 1 コア以上(2 スレッド割り当て)                                                                                   | 2 コア以上(4 スレッド割り当て)                                   |
| **メモリ(実測の常駐)**   | ピークが約 1.5 GB (回によって約 1.1〜1.5 GB。macOS、プール 1、2,352 文字の State まで。ファイル容量は 278.4 MiB) | 実測の常駐は約 0.9〜1.6 GB(macOS)。長い State では約 2.9〜3.3 GB |
| **ストレージ容量(目安)** | 500 MB 以上の空き容量                                                                                            | 1 GB 以上の空き容量                                              |
| **OS**                   | 下の注記を参照                                                                                                   | 下の注記を参照                                                   |
| **外部通信**             | 不要(完全オフライン・エアギャップ環境で動作可能)                                                                 | 不要(完全オフライン・エアギャップ環境で動作可能)                 |

> [!NOTE]
> CPU コア数とストレージ容量は目安であり、測っていません。ストレージ容量は、ファイル容量(Tier 1 は 291,956,556 B、Tier 2 は 563,632,511 B)から見積もった値です。
> OS の版は検証していません。リリースのバイナリは、Ubuntu 24.04(x86_64 と aarch64 のクロスビルド)と macOS 26(arm64)のランナーでビルドしています。性能の測定は、macOS の Apple Silicon だけで行いました。これ以外の OS と版は未検証です。
> Linux のバイナリは、glibc 2.39 の環境でビルドしています。これより古い glibc の環境で動くかは、確かめていません。

> [!WARNING]
> メモリの欄の「常駐」は、モデルのファイル容量(Tier 1 は 278.4 MiB、Tier 2 は 537.5 MiB)ではなく、推論中のプロセスのメモリ使用量です。
> 表の値は macOS の Apple Silicon で測ったものです。Linux のコンテナでは、短い入力で Tier 1 が約 1.1 GiB、Tier 2 が約 2.0 GiB、3,200 文字の State に 8 問で約 3.1〜3.8 GiB と約 5.0〜5.1 GiB でした。
> `docker-compose.yml` のメモリ上限は、Tier 2 が 6G、Tier 1(`sokuto-tier1`)が 4G です。3,200 文字の State に 8 問を 1 件ずつ送って耐えた値で、より長い入力ではサーバーが強制終了される場合があります。Tier 2 は、この要求を 2 件同時に送っただけでも強制終了されました([実測](../operations/optimization.md#32-linux-コンテナの実測と長い入力の限界))。
> 公開している精度は Apple M4 Pro の macOS の値で、Linux のコンテナなどでは INT8 の計算結果が大きく違うことがあります([CPU の環境による INT8 の結果の差](../benchmarks/quantization-parity.md#4-cpu-の環境による-int8-の結果の差))。配備先で、自分のデータの判定を確かめてください。
> 測定の条件は [ベンチマーク](../benchmarks/index.md) を参照してください。

### 配布モデルと互換フラグ

現在の配布モデルは旧構成(契約 v1)です。
サーバーは旧構成のモデルの読み込みを既定で拒否するため、起動時に互換フラグを指定してください。
指定しないと、次の趣旨のエラーで起動を終了します。

```text
モデルは契約 v1 (旧構成) のため、読み込みを拒否しました。読み込む場合は、互換フラグ (`--allow-contract-v1` または環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1`) を指定してください。
```

| 起動方法                                          | 指定の仕方                                                              |
| :------------------------------------------------ | :---------------------------------------------------------------------- |
| リリースのアーカイブの `./bin/sokuto`             | 環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1`                                   |
| ソースからビルドした `sokuto serve` / `benchmark` | 引数 `--allow-contract-v1`、または環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` |
| `docker run`                                      | `-e SOKUTO_ALLOW_CONTRACT_V1=1`                                         |
| リポジトリ・配布物の Compose                      | 定義済み(`environment` に `SOKUTO_ALLOW_CONTRACT_V1=1` を記載)          |

v0.3.6 以前のリリースのバイナリは、旧構成のモデルをそのまま読み込みます。
引数 `--allow-contract-v1` も無く、指定すると未知の引数として起動に失敗します。
環境変数は、引数の無い版のバイナリでは無視されるため、どの版でも指定できます。

互換フラグを指定すると、起動時に「互換フラグにより、契約 v1 (旧構成) のモデルを読み込みます。」という警告が出ます。
`RUST_LOG` を指定する場合は、この警告が出る `sokuto_runtime` を含めてください。

---

## 1. 方法 1: スタンドアロンバイナリによる導入(推奨・最も手軽・Docker/Clone不要)

Docker や Rust ツールチェーンのインストール、本リポジトリの `git clone` を行わずに、最速でローカルや本番サーバー上でネイティブ起動したい場合に推奨します。

[GitHub Releases](https://github.com/MI-1222/sokuto/releases) から各プラットフォーム向け(Linux x86_64 / Linux aarch64 / macOS Apple Silicon)の事前ビルド済みパッケージを取得します。
パッケージには実行バイナリ `bin/sokuto` とモデル取得スクリプト `download_models.sh` が同梱されています。
バイナリは ONNX Runtime を静的にリンクしているため、共有ライブラリの設定は不要です(アーカイブの `lib/` にある ONNX Runtime の共有ライブラリは読み込みません)。

> [!IMPORTANT]
> `docs/` の手順と応答例は、v0.3.6 より後の版を対象にしています。下の `VERSION` は、プレリリースの `v0.4.0-beta.2` です。プレリリースは GitHub の「最新のリリース」にならないため、版を指定して取得してください。
> v0.3.6 以前のリリースは、応答の形が異なります。応答の `model` と、各回答の `type`、`legend` が無く、`usage` のフィールドは `prompt_tokens`、`completion_tokens`、`total_tokens` です。

```bash
VERSION="v0.4.0-beta.2"
ARCH="aarch64-apple-darwin" # または x86_64-unknown-linux-gnu / aarch64-unknown-linux-gnu

# 1. アーカイブの取得と展開 (git clone 不要)
curl -sSL -O "https://github.com/MI-1222/sokuto/releases/download/${VERSION}/sokuto-${VERSION}-${ARCH}.tar.gz"
tar -xzf "sokuto-${VERSION}-${ARCH}.tar.gz"
cd "sokuto-${VERSION}-${ARCH}"

# 2. モデルの取得 (アーカイブ直下に同梱されたスクリプトを実行)
./download_models.sh tier2

# (macOS でセキュリティ機能 Gatekeeper により未署名バイナリがブロックされる場合)
# xattr -d com.apple.quarantine ./bin/sokuto

# 3. サーバー起動 (ポート 3000。互換フラグは、版によらず使える環境変数で指定する)
SOKUTO_ALLOW_CONTRACT_V1=1 ./bin/sokuto serve --model-dir ./models/modernbert-310m-int8 --port 3000
```

> [!NOTE]
> 配布アーカイブにはコンテナビルド用のファイル(`docker/` ディレクトリなど)は含まれていません。アーカイブ展開ディレクトリ内では `./bin/sokuto serve` を直接実行してください。

---

## 2. 方法 2: 本リポジトリを clone して Docker Compose で起動(開発・検証向け)

本プロジェクトの開発・検証を行う場合や、リポジトリ付属の Dockerfile や Docker Compose 定義を用いてローカルでビルド・起動したい場合の手順です。

### 構成 A: 標準ボリュームマウント構成

リポジトリを clone した後、モデルを取得してコンテナを起動します。

1. **リポジトリのクローンと移動**:

   ```bash
   git clone https://github.com/MI-1222/sokuto.git
   cd sokuto
   ```

2. **モデル成果物の取得**:

   ```bash
   # リポジトリ内 scripts/ 配下のスクリプトを実行
   ./scripts/download_models.sh tier2
   ```

3. **コンテナ起動**:

   ```bash
   # バックグラウンド起動 (ポート 3000)
   docker compose up -d sokuto-cpu
   ```

4. **Tier 1 (130M-INT8: 低遅延) への切り替え**:
   大量のイベントの粗い振り分けや、低遅延の前段フィルタに使う場合は、Tier 1 プロファイルを指定します。正解率は Tier 2 より大きく低くなります(Banking77-ja の K=8、説明文ありで、Tier 1 は 58.3%、Tier 2 は 85.7%)。
   ```bash
   ./scripts/download_models.sh tier1
   docker compose --profile tier1 up -d sokuto-tier1
   # ポート 3001 で待機
   ```
   メモリ上限は `4G` です。ファイル容量は Tier 2 の約半分ですが、長い入力でのメモリは半分にはなりません。3,200 文字の State に 8 問を付けた要求を 2 件同時に送っても耐えた値で、より長い入力では強制終了される場合があります([実測](../operations/optimization.md#32-linux-コンテナの実測と長い入力の限界))。

### 構成 B: All-in-One 自己完結イメージのローカルビルド

モデルファイルをコンテナイメージ内に内包(Bake-in)し、外部ボリュームマウントなしで単独起動可能なコンテナを作成します(本リポジトリの clone が前提です)。

```bash
# 内包するモデルを取得 (取得していないと、内包イメージのビルドに失敗する。構成 A で取得済みなら不要)
./scripts/download_models.sh tier2

# ベースとなる CPU 推論イメージをビルド (Rust のコンパイルが走ります)
docker build -t sokuto:cpu -f docker/Dockerfile.cpu .

# Tier 2 モデルを内包したイメージをビルド
docker build -t sokuto:allinone-tier2 \
  -f docker/Dockerfile.allinone \
  --build-arg MODEL_TIER=tier2 .

# 単一コンテナとして実行
docker run -d --name sokuto-app \
  -p 3000:3000 \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  --restart unless-stopped \
  sokuto:allinone-tier2
```

### 構成 C: オフライン・エアギャップ配備パッケージの生成

インターネットから完全隔離された本番環境へ持ち込むための配布アーカイブを自動生成できます(本リポジトリの clone が前提です)。

```bash
# 同梱するモデルを取得 (取得していないと、パッケージの生成に失敗する。構成 A や B で取得済みなら不要)
./scripts/download_models.sh tier2

# 配布用アーカイブを生成(dist/sokuto-*-cpu-tier2.tar.gz が生成される)
./scripts/package_release.sh --tier tier2 --flavor cpu

# 隔離サーバー上での展開と起動 (同梱の自動デプロイスクリプトを実行)
tar -xzf sokuto-*-cpu-tier2.tar.gz
cd sokuto-*-cpu-tier2
./deploy.sh
# (手動で行う場合: docker load -i sokuto-*-image.tar.gz && docker compose up -d)
```

---

## 3. 方法 3: GHCR 事前ビルド済み Docker イメージによる導入(Clone不要)

リポジトリのソースコードを clone せず、Docker コンテナとして単体起動したい場合の手順です。

> [!IMPORTANT]
> v0.3.6 以前のイメージは、[方法 1 の注記](#1-方法-1-スタンドアロンバイナリによる導入推奨最も手軽dockerclone不要) のとおり、応答の形が異なります。
> GHCR の `latest` はプレリリースでは更新されないため、下の例はタグ `0.4.0-beta.2` を指定しています。イメージのタグには、先頭の `v` が付きません。

```bash
# 1. 作業ディレクトリの作成と移動
mkdir -p sokuto && cd sokuto

# 2. モデル成果物をホスト側にダウンロード (hfを使用)
hf download MI-1222/sokuto-ja-310m-int8 \
  --local-dir models/modernbert-310m-int8

# 3. GHCR 事前ビルド済みイメージから直接起動 (ポート 3000)
docker run -d \
  --name sokuto \
  -p 3000:3000 \
  -v ./models/modernbert-310m-int8:/models/default:ro \
  -e SOKUTO_MODEL_DIR=/models/default \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  ghcr.io/mi-1222/sokuto:0.4.0-beta.2
```

---

## 4. 方法 4: ソースコードからビルド(Rust 開発者向け)

本リポジトリを clone し、ローカルの Cargo ツールチェーンを用いてビルドする場合の手順です。

```bash
# 1. リポジトリのクローン
git clone https://github.com/MI-1222/sokuto.git
cd sokuto

# 2. リリースビルド (Rust 1.88+ / Edition 2024。let チェーンを使っているため)
cargo build --release -p sokuto-cli

# 3. モデル成果物の取得
./scripts/download_models.sh tier2

# 4. ビルド済みバイナリで起動
./target/release/sokuto serve --model-dir ./models/modernbert-310m-int8 --port 3000 --allow-contract-v1
```

### (任意) システム全体へのバイナリ配置

ビルドしたバイナリ `sokuto` をシステムのパスへ配置して運用する場合の手順です(Linux と macOS で共通)。
既定のビルドは ONNX Runtime を静的にリンクするため、配置するのはバイナリだけです。

```bash
# バイナリの配置
sudo cp target/release/sokuto /usr/local/bin/
sudo chmod +x /usr/local/bin/sokuto
```

### アクセラレータ(CoreML / CUDA / TensorRT)

アクセラレータの Execution Provider は、対応する機能(feature)を付けてビルドした場合にだけ使えます。
既定のビルドとリリースのアーカイブには含まれず、`--provider` を指定しても CPU で動作します。

```bash
# macOS で CoreML を使う場合
cargo build --release -p sokuto-cli --features coreml

# CUDA / TensorRT を使う場合
cargo build --release -p sokuto-cli --features cuda
cargo build --release -p sokuto-cli --features tensorrt
```

CUDA や TensorRT の feature を付けてビルドすると、`target/release` に Execution Provider の共有ライブラリ(`libonnxruntime_providers_*.so`)が置かれることがあります。このビルドのバイナリを別の場所へ配置する手順は、確かめていません。

配布モデルの測定は、すべて CPU で行っています。アクセラレータでの遅延と精度は測っていません。

### サーバーの直接起動

次の例は、バイナリをパスの通った場所へ配置した場合の書き方です。配置していない場合は、`sokuto` を `./target/release/sokuto` に読み替えてください。

```bash
sokuto serve \
  --host 0.0.0.0 \
  --port 3000 \
  --model-dir ./models/modernbert-310m-int8 \
  --allow-contract-v1 \
  --pool-size 2 \
  --intra-threads 4 \
  --inter-threads 1
```

### 主要な CLI 引数

| 引数                  | 環境変数                   | デフォルト値     | 説明                                                                                                                                                                       |
| :-------------------- | :------------------------- | :--------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--host`              | `SOKUTO_HOST`              | `0.0.0.0`        | バインド先 IP アドレス                                                                                                                                                     |
| `--port`              | `SOKUTO_PORT`              | `3000`           | バインド先ポート番号                                                                                                                                                       |
| `--model-dir`         | `SOKUTO_MODEL_DIR`         | `models/default` | `model.onnx`, `tokenizer.json` が格納されたパス                                                                                                                            |
| `--pool-size`         | `SOKUTO_POOL_SIZE`         | `1`              | セッションプール(並行ワーカー)数。`docker-compose.yml` は環境変数で `2` を指定している                                                                                     |
| `--intra-threads`     | `SOKUTO_INTRA_THREADS`     | 自動算出         | オペレータ内の並列スレッド数。未指定時は `max(1, min(8, 物理コア数 / プール数))`                                                                                           |
| `--inter-threads`     | `SOKUTO_INTER_THREADS`     | `1`              | オペレータ間の並列スレッド数                                                                                                                                               |
| `--provider`          | `SOKUTO_PROVIDER`          | 未指定           | 実行プロバイダ (`cpu`, `cuda`, `tensorrt`, `coreml`, `auto`)。未指定は `auto` と同じで、macOS では CoreML、それ以外では TensorRT、CUDA の順に試し、使えなければ CPU になる |
| `--allow-contract-v1` | `SOKUTO_ALLOW_CONTRACT_V1` | 無効             | 契約 v1 (旧構成) のモデルの読み込みを許可 (配布モデルでは必須)                                                                                                             |

CoreML、CUDA、TensorRT は、対応する feature を付けたビルドでのみ使えます。付けていない場合は、`--provider` に何を指定しても CPU で動作します。

---

## 次のステップ(API の詳細スキーマや入力ガードレールの設定)

- [API 共通仕様・エラー構造](../api/index.md)
- [POST /v1/systemone 完全スキーマ](../api/systemone.md)
- [入力サニタイズとガードレール](../api/guardrails.md)
- [Prometheus メトリクスと監視](../api/monitoring.md)
