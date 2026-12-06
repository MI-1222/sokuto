# Docker コンテナ運用ガイド

本ドキュメントでは、
`sokuto` の本番運用向けコンテナイメージの設計思想、各 Dockerfile の使い分け、
Buildx による Multi-Arch ビルド、および Docker Compose によるサービス運用の手順を解説します。

---

## 1. コンテナイメージの選定マトリクス

リポジトリ直下の `docker/` ディレクトリには、
用途と配備要件に応じた 3 種類の主要 Dockerfile (および GPU 向けの `Dockerfile.cuda`) が用意されています。

| イメージ種別               | 対象 Dockerfile              | ビルド方式                                | モデル成果物の扱い                         | 主な用途・ユースケース                                                    |
| :------------------------- | :--------------------------- | :---------------------------------------- | :----------------------------------------- | :------------------------------------------------------------------------ |
| **CPU 標準ビルド**         | `docker/Dockerfile.cpu`      | ソースコードからフルビルド (`cargo-chef`) | 外部ボリュームマウント (`/models/default`) | ソースからのビルド、セキュリティ監査、開発・ステージング環境              |
| **事前ビルド・Multi-Arch** | `docker/Dockerfile.dist`     | 事前ビルド済みバイナリのアセンブリ        | 外部ボリュームマウント (`/models/default`) | CI/CD でのビルド (コンパイルを省く)、Kubernetes クラスタ、Multi-Arch 配布 |
| **自己完結型 (Bake-in)**   | `docker/Dockerfile.allinone` | 既存イメージにモデルを内包                | イメージ内部に静的内包 (`/models/default`) | エアギャップ閉域網配備、ストレージマウント不可環境、エッジデバイス        |
| **GPU アクセラレーション** | `docker/Dockerfile.cuda`     | CUDA/TensorRT マルチステージビルド        | 外部ボリュームマウント (`/models/default`) | NVIDIA GPU での推論 (動作と性能は未測定)                                  |

```mermaid
flowchart TD
  Start["要件の確認"] --> Q0{"NVIDIA GPU を<br />利用するか?"}
  Q0 -- Yes --> CUDA["Dockerfile.cuda<br />(CUDA 12.6 / Ubuntu 24.04)"]
  Q0 -- No --> Q1{"モデルをコンテナに<br />焼き込む必要があるか?"}
  Q1 -- Yes --> AllInOne["Dockerfile.allinone<br />(ストレージマウント不要、モデルを内包)"]
  Q1 -- No --> Q2{"ソースコードから<br />ビルドする必要があるか?"}
  Q2 -- Yes --> CPU["Dockerfile.cpu<br />(多段 cargo-chef ビルド、ソースからビルド)"]
  Q2 -- No --> Dist["Dockerfile.dist<br />(事前ビルドバイナリ利用、Multi-Arch)"]
```

---

## 2. 各 Dockerfile のアーキテクチャと詳細仕様

### 2.1 `Dockerfile.cpu`: ソースからのマルチステージビルド

`Dockerfile.cpu` は、
ホスト環境に Rust や C++ コンパイラが存在しない状態から、
バイナリと共有ライブラリを生成する 4 ステージ構成の定義です。
Rust のツールチェーンは `stable` を指定していて、版を固定していません。そのため、ビルドの時期によって生成物が変わることがあります。

- **Stage 1 (chef)**: Ubuntu 24.04 (GCC 14 / glibc 2.39) をベースに、Rust stable ツールチェーンと `cargo-chef` を導入
- **Stage 2 (planner)**: ソースコードからクレートの依存関係レシピ (`recipe.json`) を抽出
- **Stage 3 (builder)**: `cargo chef cook --release` によりサードパーティ依存関係のみを先行コンパイルし、Docker キャッシュを活用。その後 `sokuto-cli` をビルドし、ONNX Runtime 動的ライブラリ (`libonnxruntime.so*`) を抽出
- **Stage 4 (runtime)**: 最小限のランタイムパッケージ (`libstdc++6`, `ca-certificates`) のみに絞り込み、非 root ユーザー `jev` (UID: 10001) で実行

#### ビルド手順

```bash
# CPU 標準イメージのビルド
docker build -t sokuto:cpu -f docker/Dockerfile.cpu .
```

#### 実行手順 (モデルをマウントして起動)

デフォルトで `serve --host 0.0.0.0 --port 3000 --model-dir /models/default` が `CMD` として設定されているため、
マウント指定のみで起動可能です。

```bash
# ホスト上の models/modernbert-310m-int8 をマウントして起動
# 配布モデルは旧構成 (契約 v1) のため、互換フラグを環境変数で指定する
docker run -d \
  --name sokuto-cpu \
  -p 3000:3000 \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  -v $(pwd)/models/modernbert-310m-int8:/models/default:ro \
  sokuto:cpu
```

> [!NOTE]
> 互換フラグ `SOKUTO_ALLOW_CONTRACT_V1=1` は、イメージに焼き込まず、`docker run` の `-e` や Compose の `environment` で指定します。
> 旧構成 (契約 v1) のモデルを既定で拒否する安全装置を、イメージ側で無効にしないためです。
> 指定を忘れると、コンテナは契約 v1 を理由に起動を終了します (`docker logs` で確認できます)。

---

### 2.2 `Dockerfile.dist`: 事前ビルド済みバイナリを用いた Multi-Arch ビルド

`Dockerfile.dist` は、
GitHub Actions やローカルの `cargo build --release` で生成されたクロスコンパイル済みバイナリをアセンブリする専用イメージです。

#### 特徴と利点

1. **コンパイルの省略**:
   QEMU エミュレーションによる ARM64 クロスコンパイルは、ソースからのビルドを伴うため時間がかかります。`Dockerfile.dist` では、事前ビルド済みバイナリをコピーするだけなので、このビルドを省けます。ビルド時間とイメージのサイズは、測っていません。
2. **Docker Buildx との親和性**:
   `TARGETARCH` 引数に基づき、`dist/bin/${TARGETARCH}/sokuto` および `dist/lib/${TARGETARCH}/libonnxruntime.so*` を自動選択して配置します。
3. **自己完結型ヘルスチェック**:
   外部の `curl` コマンドに依存せず、内包されている `sokuto` バイナリ自身の `healthcheck` サブコマンドで稼働確認を行います。

```dockerfile
# 自己完結型ヘルスチェック (抜粋)
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/sokuto", "healthcheck", "--url", "http://127.0.0.1:3000/ready"]
```

#### ビルド手順 (Buildx による Multi-Arch イメージ生成)

```bash
# 事前準備: dist ディレクトリに必要なバイナリが配置されていること
# dist/bin/amd64/sokuto, dist/lib/amd64/libonnxruntime.so*
# dist/bin/arm64/sokuto, dist/lib/arm64/libonnxruntime.so*

docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t ghcr.io/mi-1222/sokuto:latest \
  -f docker/Dockerfile.dist \
  .
```

---

### 2.3 `Dockerfile.allinone`: 自己完結型 (Bake-in) モデル内包イメージ

`Dockerfile.allinone` は、
推論に必要なモデル成果物 (`model.onnx`, `tokenizer.json`, `config.json` 等) を
コンテナイメージ内部の `/models/default` に焼き込みます。

#### ビルド引数 (ARG)

- `BASE_IMAGE`: ベースとなる Sokuto ランタイムイメージ (デフォルト: `sokuto:cpu`)
- `MODEL_TIER`: 焼き込むモデルの Tier 指定 (`tier1`: 130M-INT8、`tier2`: 310M-INT8、デフォルト: `tier2`)

#### ビルド手順

```bash
# Tier 2 (310M-INT8) モデルを内包した自己完結型イメージの生成
docker build \
  --build-arg BASE_IMAGE=sokuto:cpu \
  --build-arg MODEL_TIER=tier2 \
  -t sokuto:allinone-tier2 \
  -f docker/Dockerfile.allinone \
  .

# Tier 1 (130M-INT8) モデルを内包したイメージの生成
docker build \
  --build-arg BASE_IMAGE=sokuto:cpu \
  --build-arg MODEL_TIER=tier1 \
  -t sokuto:allinone-tier1 \
  -f docker/Dockerfile.allinone \
  .
```

#### 実行手順 (マウント不要で即時起動)

```bash
# ボリュームマウントなしで単体起動
docker run -d \
  --name sokuto-standalone \
  -p 3000:3000 \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  sokuto:allinone-tier2
```

---

## 3. Docker Compose による本番運用

本番環境または開発環境での一括起動のため、
ルートディレクトリに `docker-compose.yml`、`docker/` ディレクトリ配下に
配布用の `docker/docker-compose.dist.yml` が配備されています。

### 3.1 構成概要 (`docker-compose.yml`)

`docker-compose.yml` では、用途に応じた 4 種類のサービス／プロファイルが定義されています。
いずれのサービスも、配布モデルが旧構成 (契約 v1) のため、`environment` で `SOKUTO_ALLOW_CONTRACT_V1=1` を指定しています。

| サービス名        | プロファイル          | モデル種別         | リソース制限 (`limits`) | 主な用途                                                 |
| :---------------- | :-------------------- | :----------------- | :---------------------- | :------------------------------------------------------- |
| `sokuto-cpu`      | デフォルト (指定不要) | Tier 2 (310M-INT8) | CPU 4.0, Mem 1GB        | 標準の CPU 推論サービス (ポート: 3000)                   |
| `sokuto-tier1`    | `tier1`               | Tier 1 (130M-INT8) | CPU 2.0, Mem 512MB      | Tier 1 の推論 (ポート: 3001。メモリ上限は下の警告を参照) |
| `sokuto-allinone` | `allinone`            | Tier 2 (内包)      | Mem 1GB                 | ボリュームマウント不要の自己完結実行 (ポート: 3002)      |
| `sokuto-gpu`      | `gpu`                 | Tier 2 (310M-INT8) | なし (GPU は全台を予約) | CUDA アクセラレータ推論 (ポート: 3003)                   |

> [!WARNING]
> Tier 2 の常駐メモリは、macOS の実測で約 0.9〜1.6GB で、長い State では約 2.9〜3.3GB です。`sokuto-cpu` と `sokuto-allinone` のメモリ上限 `1G` は、この実測より小さいため、起動後や長い入力の処理中に、コンテナが強制終了される場合があります。その場合は、`limits.memory` を引き上げてください。
> Tier 1 は、macOS の実測でピークが約 1.5GB (プール 1) と約 2.0GB (プール 2) です (6 回の中央値。回によって約 1.1〜1.5GB と約 1.7〜2.0GB)。測ったのは各セッション 4 スレッドの場合で、`sokuto-tier1` の設定 (プール 2、各 2 スレッド) とはスレッド数が違います。それでも、`sokuto-tier1` のメモリ上限 `512M` は、プール 1 の実測よりも小さくなっています。
> Linux のコンテナでの値は、測っていません。詳細は [パフォーマンス最適化](./optimization.md) の「メモリの見積もり」を参照してください。

#### `sokuto-cpu` 定義 (抜粋)

```yaml
services:
  sokuto-cpu:
    build:
      context: .
      dockerfile: docker/Dockerfile.cpu
    image: sokuto:cpu
    container_name: sokuto-cpu
    restart: unless-stopped
    ports:
      - '3000:3000'
    environment:
      - SOKUTO_HOST=0.0.0.0
      - SOKUTO_PORT=3000
      - SOKUTO_MODEL_DIR=/models/default
      - SOKUTO_POOL_SIZE=2
      - SOKUTO_INTRA_THREADS=4
      - SOKUTO_INTER_THREADS=1
      # 配布モデルは旧構成 (契約 v1) のため、読み込みを許可する互換フラグを指定する。
      - SOKUTO_ALLOW_CONTRACT_V1=1
      - RUST_LOG=sokuto_server=info,sokuto_runtime=info,sokuto_core=info,sokuto_cli=info,tower_http=info
      - HF_HUB_OFFLINE=1
      - TRANSFORMERS_OFFLINE=1
    volumes:
      - ./models/modernbert-310m-int8:/models/default:ro
    healthcheck:
      test:
        [
          'CMD',
          '/usr/local/bin/sokuto',
          'healthcheck',
          '--url',
          'http://127.0.0.1:3000/ready',
        ]
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 5s
    deploy:
      resources:
        limits:
          cpus: '4.0'
          memory: 1G
        reservations:
          cpus: '1.0'
          memory: 512M
```

#### 応答のモデル名の設定

推論の応答(`POST /v1/systemone` と `POST /v1/systemone/state-batch`)の `model` には、環境変数 `SOKUTO_MODEL_NAME` の値が入ります。
未設定、または空白のみの場合は、固定の文字列 `sokuto` を返します。モデルディレクトリのパスは使いません。
CLI では `sokuto serve --model-name <名前>` でも指定できます。

```yaml
environment:
  - SOKUTO_MODEL_NAME=sokuto-ja-310m-int8
```

#### モデル一覧の設定

`GET /v1/models` は、配信中のモデル 1 件を `{"models": [{"name", "description", "release_date"}]}` の形で返します。

| 項目           | 環境変数                    | CLI                    | 未設定の場合                                          |
| :------------- | :-------------------------- | :--------------------- | :---------------------------------------------------- |
| `name`         | `SOKUTO_MODEL_NAME`         | `--model-name`         | 固定の文字列 `sokuto` (推論の応答の `model` と同じ値) |
| `description`  | `SOKUTO_MODEL_DESCRIPTION`  | `--model-description`  | 固定の説明文                                          |
| `release_date` | `SOKUTO_MODEL_RELEASE_DATE` | `--model-release-date` | 応答から省略する                                      |

- `release_date` は `YYYY-MM-DD` 形式の実在する日付で指定します。解釈できない値は、警告ログを出して省略します。
- Jev は `release_date` を必須としていますが、sokuto にはモデルの公開日を知る手段がないため、指定がなければ偽の日付を入れず省略します。

```yaml
environment:
  - SOKUTO_MODEL_NAME=sokuto-ja-310m-int8
  - SOKUTO_MODEL_RELEASE_DATE=2026-09-15
```

#### CORS (ブラウザからの呼び出し) の設定

サーバーは認証機構を持たないため、既定では CORS ヘッダを付与せず、同一オリジンからのアクセスのみを許可します。
別オリジンの Web ページから直接呼び出す場合は、環境変数 `SOKUTO_CORS_ALLOWED_ORIGINS` に許可オリジンをカンマ区切りで指定してください。

```yaml
environment:
  - SOKUTO_CORS_ALLOWED_ORIGINS=https://app.example.com,http://localhost:5173
```

- 形式は `scheme://host[:port]` で、末尾スラッシュやパスは指定できません。
- `*` を指定すると全オリジンを許可します。認証の無い API が任意の Web ページから呼べるようになるため、閉域網での検証用途に限定してください。
- `sokuto serve` では `--cors-allowed-origin` でも指定できます。
- サーバー間通信 (cURL や SDK 等) は CORS の対象外のため、設定は不要です。

### 3.2 サービス起動コマンド

```bash
# 標準 CPU 版サービスのバックグラウンド起動 (デフォルト)
docker compose up -d sokuto-cpu

# Tier 1 (130M-INT8) エッジ向けサービスの起動
docker compose --profile tier1 up -d sokuto-tier1

# All-in-One 自己完結型サービスの起動
docker compose --profile allinone up -d sokuto-allinone

# GPU (CUDA) 版サービスの起動
docker compose --profile gpu up -d sokuto-gpu

# ログの確認
docker compose logs -f sokuto-cpu

# ヘルスチェック状態の確認
docker inspect --format='{{json .State.Health.Status}}' sokuto-cpu
```

### 3.3 配布用 Compose (`docker/docker-compose.dist.yml`)

GitHub Packages (GHCR) に公開された事前ビルド済み Multi-Arch イメージを使用する場合、
ローカルでのビルドを行わずに即時起動できます。

```bash
# GHCR の事前ビルド済みイメージを用いて起動
docker compose -f docker/docker-compose.dist.yml up -d
```

- イメージのタグは、環境変数 `SOKUTO_VERSION` で指定します(未指定は `latest`)。公開されるタグは [CI/CD パイプライン](./cicd.md) を参照してください
- マウントするモデルのディレクトリは、環境変数 `SOKUTO_MODEL_PATH` で指定します(未指定は `./models/modernbert-310m-int8`。Tier 1 は `./models/quantized`)
- ポートは `SOKUTO_PORT` でホスト側を変えられます(未指定は 3000)
- メモリ上限は `sokuto-cpu` と同じ `1G` です。既定の Tier 2 では、3.1 節の注意のとおり、コンテナが強制終了される場合があります

---

## 4. GPU バリアント (`Dockerfile.cuda`)

NVIDIA GPU 環境 (CUDA / TensorRT) を利用する場合向けに、`docker/Dockerfile.cuda` が提供されています。

- **ビルドベースイメージ**: `nvidia/cuda:12.6.0-devel-ubuntu24.04`
- **ランタイムベースイメージ**: `nvidia/cuda:12.6.0-runtime-ubuntu24.04` (Ubuntu 24.04: GCC 14 / glibc 2.39)
- **ハードウェア要件**: `nvidia/cuda:12.6.0` に対応する NVIDIA ドライバ、および NVIDIA Container Toolkit (ドライバの版は確かめていません。GPU での動作と性能は測っていません)
- **用途**: NVIDIA GPU での推論 (動作と性能は測っていません)
- **起動例**:
  ```bash
  docker run -d \
    --gpus all \
    -p 3000:3000 \
    -e SOKUTO_ALLOW_CONTRACT_V1=1 \
    -v $(pwd)/models/modernbert-310m-int8:/models/default:ro \
    sokuto:cuda \
    serve --model-dir /models/default --provider cuda
  ```

---

## 5. 関連ドキュメント

- [エアギャップ完全閉域網運用ガイド](./airgap.md): 自己完結型パッケージの作成と外部遮断検証
- [パフォーマンス最適化 & リソースチューニング](./optimization.md): CPU コア・スレッド制御と省メモリ運用
- [CI/CD パイプライン & リリース自動化](./cicd.md): GitHub Actions による自動リリース
