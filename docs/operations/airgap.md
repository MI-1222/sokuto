# エアギャップ完全閉域網運用ガイド

本ドキュメントでは、
外部インターネットから物理的・論理的に隔離されたエアギャップ環境に、
`sokuto` を持ち込み、配備・検証する手順を解説します。

---

## 1. エアギャップ運用の設計思想

一般的な LLM や深層学習モデルの運用では、
初期化時に Hugging Face Hub やクラウドストレージから重みや辞書ファイルを暗黙的にダウンロードする挙動が障害となります。
`sokuto` は、以下の方針でエアギャップ運用に対応しています。

1. **外部へ接続しないサーバー**:
   `sokuto serve` は、Hugging Face Hub などの外部へ接続する処理を持たず、モデル、トークナイザー、較正設定を `--model-dir` のローカルのファイルから読み込みます。
   コンテナイメージと Compose が設定する `HF_HUB_OFFLINE=1` と `TRANSFORMERS_OFFLINE=1` は、Hugging Face の Python ライブラリ向けの変数で、Rust のサーバーは参照しません。
2. **自己完結型配布パッケージ (`package_release.sh`)**:
   Docker イメージ tarball、モデル成果物、Docker Compose 定義、展開スクリプト、SHA256 チェックサムを単一アーカイブに集約します。
3. **遮断下での起動の確認 (`test_airgap.sh`)**:
   Docker の `--network none` オプションで、ネットワークインターフェースが無い状態でも、推論の実行とサーバーの起動ができることを確認します。常駐メモリは `docker stats` の値を表示するだけで、基準との比較や合否の判定は行いません。

閉域網では、`confirm_or_escalate` と `fallback` の転送先(人の確認窓口や System 2 の LLM)も、網の内側に用意する必要があります。System 2 の呼び出しはクライアントまたは SDK が行い、サーバーは呼び出しません([Gating](../architecture/gating.md))。Tier 2 は、診断用評価(K=8、770 問)の約 74% が `fallback` になるため、転送先が無いと、多くの入力の行き先がありません。

```mermaid
flowchart LR
  subgraph OnlineZone ["オンライン環境 (ビルド・パッケージング)"]
    Repo["Git リポジトリ & モデル成果物"]
    PkgScript["scripts/package_release.sh"]
    Tarball["sokuto-vX.Y.Z-cpu-tier2.tar.gz<br />+ .sha256"]
    Repo --> PkgScript --> Tarball
  end

  subgraph SecurityGate ["セキュリティチェック & 持ち込み"]
    Scan["マルウェア検査 ＆ チェックサム照合<br />(sha256sum -c *.tar.gz.sha256)"]
    Media["セキュア USB / 承認済み転送経路"]
    Tarball --> Scan --> Media
  end

  subgraph AirgapZone ["エアギャップ閉域網 (運用環境)"]
    DeployScript["deploy.sh 実行<br />(docker load ＆ compose up)"]
    TestScript["scripts/test_airgap.sh 検証<br />(--network none)"]
    RunningApp["Sokuto 推論サービス稼働<br />(外部へ接続しない)"]
    Media --> DeployScript --> TestScript --> RunningApp
  end
```

---

## 2. 配布パッケージの生成 (`package_release.sh`)

インターネットに接続されたビルド環境にて、`scripts/package_release.sh` を実行してオフライン配布パッケージを作成します。

### 2.1 スクリプトのオプション仕様

- `--tier <tier1|tier2>`: 採用するモデル Tier を指定 (`tier1`: 130M-INT8、`tier2`: 310M-INT8、デフォルト: `tier2`)
- `--flavor <cpu|cuda|allinone|binary>`: 配布形態・実行環境フレーバー (デフォルト: `cpu`)
  - `cpu`: CPU 向け Docker イメージアーカイブ + 外部モデル構成
  - `cuda`: CUDA/TensorRT 対応 Docker イメージアーカイブ + 外部モデル構成
  - `allinone`: モデル成果物をコンテナ内部 (`/models/default`) に焼き込んだ All in One のイメージ構成
  - `binary`: Docker を使用せず直接実行可能なスタンドアロンバイナリ + 共有ライブラリ構成
- `--version <vX.Y.Z>`: バージョン文字列 (デフォルト: `Cargo.toml` のバージョン)
- `--out-dir <path>`: パッケージ出力先ディレクトリ (デフォルト: `dist/`)

### 2.2 パッケージ生成の実行例

```bash
# Tier 2 (310M-INT8) CPU 版のオフラインパッケージを生成 (デフォルト)
# ※ --version を省略すると Cargo.toml の最新バージョンが自動適用されます
./scripts/package_release.sh --tier tier2 --flavor cpu

# 出力先: dist/sokuto-vX.Y.Z-cpu-tier2.tar.gz

# Docker 不要環境向けにスタンドアロンバイナリ版パッケージを生成する場合
./scripts/package_release.sh --tier tier2 --flavor binary
```

### 2.3 パッケージの同梱内容

生成されたアーカイブを展開すると、以下のディレクトリ構造が構築されます。
(GitHub Releases で自動配布されるバイナリパッケージには`models/default/`は存在しません。)

```text
sokuto-vX.Y.Z-cpu-tier2/
├── sokuto-vX.Y.Z-cpu-tier2-image.tar.gz # docker save されたコンテナイメージアーカイブ
├── models/
│   └── default/
│       ├── model.onnx                  # INT8 最適化済み ONNX モデル
│       ├── tokenizer.json              # トークナイザー辞書
│       ├── config.json                 # モデル設定
│       └── calibration.json            # 事後較正パラメータ (温度パラメータ等)
├── scripts/
│   └── download_models.sh              # モデルダウンロードスクリプト
├── docker-compose.yml                  # オフライン起動用 Compose 定義
├── deploy.sh                           # イメージ読み込み & コンテナ起動自動化スクリプト
├── README.md                           # 運用担当者向け導入手順書
└── SHA256SUMS                          # 同梱ファイルの SHA-256 チェックサム
```

---

## 3. 持ち込みとチェックサム検証

エアギャップ環境のホストマシンにアーカイブを持ち込んだ後、改ざんや転送エラーがないことを検証します。

### 3.1 チェックサムの検証

```bash
# アーカイブ自体のチェックサム検証 (オンライン環境で作成した .sha256 と照合)
# Linux:
sha256sum -c sokuto-*-cpu-tier2.tar.gz.sha256
# macOS:
shasum -a 256 -c sokuto-*-cpu-tier2.tar.gz.sha256

# アーカイブの展開
tar -xzf sokuto-*-cpu-tier2.tar.gz
cd sokuto-*-cpu-tier2

# 同梱物全ファイルの完全性検証
# Linux:
sha256sum -c SHA256SUMS
# macOS:
shasum -a 256 -c SHA256SUMS
```

すべてのファイルに対して `OK` と出力されることを確認します。

### 3.2 展開と起動 (`deploy.sh`)

同梱されている `deploy.sh` を実行することで、Docker イメージのロードとサービス起動が自動的に行われます。

```bash
# 実行権限を付与してデプロイを実行
chmod +x deploy.sh
./deploy.sh
```

`deploy.sh` 内部で実行される処理:

1. `docker load -i sokuto-*-image.tar.gz` によるイメージインポート
2. `docker compose up -d` によるサービス立ち上げ (コンテナ内の自己完結ヘルスチェック自動開始)
3. 起動完了の案内と確認用エンドポイント (`http://localhost:3000/ready`) の出力 (オペレーターは `curl` や `docker inspect` で健全性を確認可能)

---

## 4. 外部ネットワークを遮断した起動テスト (`test_airgap.sh`)

配備したイメージが、外部ネットワークを遮断した状態 (`--network none`) で起動し、推論できることを確かめるため、
`scripts/test_airgap.sh` を実行します。
このテストは、外部への接続を試みないことまでは確かめません。接続を試みて失敗した場合も、推論が成功すれば合格になります。

```bash
# エアギャップ検証テストの実行
./scripts/test_airgap.sh --image sokuto:cpu --tier tier2
```

### 4.1 テストの 3 段階検証プロセス

```mermaid
sequenceDiagram
    autonumber
    actor Operator as 運用・セキュリティ監査担当
    participant Script as test_airgap.sh
    participant Docker as Docker Engine (--network none)
    participant Sokuto as Sokuto 推論エンジン

    Operator->>Script: ./scripts/test_airgap.sh 実行
    Note over Script,Docker: Step 1: インプロセス推論ベンチマーク
    Script->>Docker: docker run --network none (benchmark)
    Docker->>Sokuto: 初期化 & 推論テスト (ウォームアップ 2 回、5 反復)
    Sokuto-->>Docker: 正常終了
    Docker-->>Script: Success

    Note over Script,Docker: Step 2: 独立名前空間でのサーバー稼働 & ヘルスチェック
    Script->>Docker: docker run -d --network none (serve)
    Docker->>Sokuto: ポート 3000 でリッスン開始
    Script->>Docker: docker exec sokuto /usr/local/bin/sokuto healthcheck --url http://127.0.0.1:3000/ready
    Docker-->>Script: Healthy (Status: 200 OK)

    Note over Script,Docker: Step 3: メモリ使用量の表示
    Script->>Docker: docker stats (MemUsage)
    Docker-->>Script: メモリ使用量を表示 (合否の判定はしない)
```

1. **Step 1: `--network none` 下でのインプロセス推論ベンチマーク**:
   外部ネットワークを切断した状態 (`--network none`) でコンテナを起動し、`sokuto benchmark`(ウォームアップ 2 回、5 反復、1 問のシナリオ)で、モデル読み込み、トークナイズ、フォワードパスが単体完結して成功することを確認します。
   配布モデルは旧構成 (契約 v1) のため、スクリプトは互換フラグを環境変数 `SOKUTO_ALLOW_CONTRACT_V1=1` で指定します。
2. **Step 2: 独立ネットワーク名前空間でのサーバー起動 & ヘルスチェック**:
   バックグラウンドで HTTP サーバーを起動し、コンテナ内部から `sokuto healthcheck --url http://127.0.0.1:3000/ready` を実行してレディネスを確認します (`curl` コマンドがコンテナ内に存在しない状態でも自己完結して稼働)。
3. **Step 3: メモリ使用量の表示**:
   `docker stats --no-stream` で、コンテナのメモリ使用量を表示します。サーバーが `/ready` に応答した直後の値で、推論のリクエストを処理した後の値ではありません。表示するだけで、基準との比較や合否の判定はしません。メモリの見積もりは [パフォーマンス最適化](./optimization.md) の「メモリの見積もり」を参照してください。

スクリプトの合否は、Step 1 の推論の成功と、Step 2 の `/ready` の応答(最大 15 秒の待機)だけで決まります。最後に表示される「すべてのエアギャップ起動検証テストに合格しました」は、この 2 つの結果を表します。

---

## 5. エアギャップ運用のトラブルシューティング

| 事象                                     | 原因                                          | 対処方法                                                                             |
| :--------------------------------------- | :-------------------------------------------- | :----------------------------------------------------------------------------------- |
| **起動時にモデルが見つからない**         | ボリュームマウントパスの不整合                | マウント先がコンテナ内の `/models/default` と一致しているか確認してください。        |
| **契約 v1 を理由に起動を終了する**       | 配布モデルが旧構成で、互換フラグが未指定      | `-e SOKUTO_ALLOW_CONTRACT_V1=1` を指定してください (同梱の Compose は指定済み)。     |
| **`docker load` でディスクフル**         | ホストマシンの `/var/lib/docker` 容量不足     | `docker system prune` を実行するか、データルートを大容量ディスクへ移行してください。 |
| **ヘルスチェックがタイムアウト**         | 初期化中の CPU リソース競合                   | マシンの物理コア数に合わせて `SOKUTO_POOL_SIZE` を 1〜2 に調整してください。         |
| **macOS でバイナリ起動時に `Killed: 9`** | Gatekeeper による未署名バイナリの実行ブロック | `xattr -d com.apple.quarantine ./bin/sokuto` を実行して隔離属性を解除してください。  |

---

## 6. 関連ドキュメント

- [Docker コンテナ運用ガイド](./docker.md): マルチステージビルドと Multi-Arch 配布イメージ
- [パフォーマンス最適化 & リソースチューニング](./optimization.md): CPU コア・スレッド制御と省メモリ運用
- [CI/CD パイプライン & リリース自動化](./cicd.md): GitHub Actions による自動リリース
