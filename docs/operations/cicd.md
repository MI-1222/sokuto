# CI/CD パイプライン & リリース自動化

本ドキュメントでは、
GitHub Actions を用いたクロスプラットフォーム・ネイティブバイナリのビルド、ONNX Runtime の共有ライブラリの同梱、
ブラウザ向けの WASM パッケージの生成、Docker Buildx による Multi-Arch イメージ生成、および GitHub Releases への自動配布の仕組みを解説します。

---

## 1. CI/CD パイプラインの全体構造

### 1.1 ワークフロー一覧

`.github/workflows/` には、次の 4 つのワークフローがあります。

| ファイル           | 契機                                                                                                                                                    | 内容                                                                                                                                                                                                                                                        |
| :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `release.yml`      | Git タグ(`v*.*.*`)の push、手動実行                                                                                                                     | バイナリと WASM パッケージのビルド、GHCR への Multi-Arch イメージの公開、GitHub Releases への公開(本章以降で解説)                                                                                                                                           |
| `docs.yml`         | `main` への push と、`main` への Pull Request、手動実行                                                                                                 | `cargo doc --workspace --all-features --no-deps` を、警告をエラーとして(`RUSTDOCFLAGS=-D warnings`)実行し、Rustdoc をビルドする。`main` への push と手動実行では、GitHub Pages に公開する                                                                   |
| `export-gates.yml` | `main` への push と Pull Request(`train/`、`crates/`、`Cargo.toml`、`Cargo.lock`、`.cargo/`、このファイルの変更時)、手動実行                            | 層を減らしたランダム初期化の小さなモデルを過学習させて、ONNX への書き出し、グラフの監査、データに依存しない振る舞い(置換同変性、パディングの不変性、型の切り替え)の確認、契約 v2 の結合テスト(Rust)を行う。配布モデルと Hugging Face Hub は使わない         |
| `wasm.yml`         | `main` への push と Pull Request(`crates/`、`Cargo.toml`、`Cargo.lock`、`.cargo/`、`scripts/generate_wasm_licenses.sh`、このファイルの変更時)、手動実行 | `sokuto-wasm` を `wasm-pack build --target web` で wasm32 向けにビルドし、WASM のサイズ(非圧縮と gzip)を実行の概要に残す。サイズは合否に使わない。第三者ライセンスの一覧も生成し、生成できなければ失敗する。テストと、JavaScript からの呼び出しは実行しない |

`cargo test` でワークスペース全体のテストを実行するワークフローは、ありません。実モデルを使う検証は、手元で実行します。

### 1.2 リリースのパイプライン

`release.yml` は、
Git タグ (`v*.*.*`) のプッシュ、または手動トリガー (`workflow_dispatch`) を契機に実行されます。
パイプラインは以下の 4 つのジョブで構成されています。

```mermaid
flowchart TD
  Tag["Git タグプッシュ (v*.*.*) / 手動実行"] --> Job1["1. クロスプラットフォーム・マトリクスビルド<br />(matrix-build)"]

  subgraph Matrix ["ターゲットマトリクス"]
    T1["Linux x86_64<br />(ubuntu-24.04 / ネイティブ)"]
    T2["Linux aarch64<br />(ubuntu-24.04 / cross)"]
    T3["macOS Apple Silicon<br />(macos-26 / M-series)"]
  end

  Job1 --> T1
  Job1 --> T2
  Job1 --> T3

  T1 -->|中間バイナリ成果物| Job2["3. Multi-Arch Docker イメージ生成<br />(docker-multiarch-release)"]
  T2 -->|中間バイナリ成果物| Job2

  Job2 --> GHCR["GitHub Container Registry (GHCR)<br />linux/amd64, linux/arm64"]

  Tag --> JobWasm["2. WASM パッケージ生成<br />（wasm-package）"]
  JobWasm -->|ビルド完了| Job2

  T1 -->|スタンドアロンアーカイブ| Job3["4. GitHub Releases 自動公開<br />(publish-release)"]
  T2 -->|スタンドアロンアーカイブ| Job3
  T3 -->|スタンドアロンアーカイブ| Job3
  JobWasm -->|WASM アーカイブ| Job3
  Job2 -->|Docker 公開完了| Job3

  Job3 --> ReleaseAssets["GitHub Releases<br />・ネイティブバイナリ (.tar.gz)<br />・WASM パッケージ (.tar.gz)<br />・download_models.sh<br />・SHA256SUMS"]
```

---

## 2. クロスプラットフォーム・マトリクスビルド (`matrix-build`)

各 OS / アーキテクチャ向けのリリースビルドのバイナリを、並列にビルドします。

### 2.1 ビルドマトリクス仕様

| ターゲットトリプル          | ランナー OS    | アーキテクチャ | ビルド手法                       | 備考                        |
| :-------------------------- | :------------- | :------------- | :------------------------------- | :-------------------------- |
| `x86_64-unknown-linux-gnu`  | `ubuntu-24.04` | amd64          | ネイティブ `cargo build`         | GCC 14, glibc 2.39          |
| `aarch64-unknown-linux-gnu` | `ubuntu-24.04` | arm64          | コンテナ内クロスビルド (`cross`) | AWS Graviton / Linux ARM64  |
| `aarch64-apple-darwin`      | `macos-26`     | arm64          | ネイティブ `cargo build`         | Apple Silicon (M1/M2/M3/M4) |

### 2.2 キャッシュ戦略

ビルド時間を短縮するため、`Swatinem/rust-cache@v2` を利用して
ターゲットごとに Cargo の依存関係キャッシュを復元・保存します。
依存関係に変更がない場合は、キャッシュを使うため、依存クレートのコンパイルを省けます。

---

## 3. ONNX Runtime の共有ライブラリの同梱

`sokuto` の推論バックエンドである `ort` クレートは、ビルド時に ONNX Runtime のビルド済みライブラリを取得します(`download-binaries`)。
開発機の macOS(Apple Silicon)のデバッグビルドでは、ONNX Runtime がバイナリに静的にリンクされ、`libonnxruntime.dylib` に依存していません。
Linux のリリースのバイナリが共有ライブラリ(`libonnxruntime.so`)に依存するかは、確かめていません。

ワークフローは、共有ライブラリが必要な場合に「ライブラリが見つからない」エラーが出ないよう、`target` に生成された共有ライブラリをアーカイブの `lib/` に同梱し、見つからないときは、次の自動解決処理を行います。

```mermaid
flowchart TD
  BuildBin["cargo / cross build 完了"] --> Scan["target ディレクトリ内の<br />libonnxruntime 共有ライブラリ探索"]
  Scan --> Found{"ライブラリが<br />存在するか?"}
  Found -- Yes --> Copy["dist/{pkg}/lib/ へコピー"]
  Found -- No --> Download["Microsoft 公式 GitHub Release から<br />特定バージョンの tarball を取得・展開"]
  Download --> Copy
  Copy --> Bundle["bin/sokuto と共に<br />スタンドアロンアーカイブ化"]
```

### 3.1 フォールバックダウンロードロジック

クレートのビルドキャッシュから共有ライブラリが直接取得できない場合、
Microsoft 公式のリリース資産 (ONNX Runtime v1.20.1) をターゲットアーキテクチャに合わせて自動取得し、
`dist/lib/` 配下に配置します。取得するバージョンは、ワークフローの `ORT_VERSION` に固定されています。

### 3.2 スタンドアロンパッケージの構造

生成された各アーカイブ (`sokuto-${VERSION}-${TARGET}.tar.gz`) は、単体で展開して即座に実行可能な構成となっています。

```text
sokuto-vX.Y.Z-x86_64-unknown-linux-gnu/
├── bin/
│   └── sokuto                  # CLI 実行バイナリ
├── lib/
│   └── libonnxruntime.so*      # バンドル済み共有ライブラリ
├── download_models.sh          # Hugging Face Hub からのモデル取得スクリプト
└── README.md                   # クイックスタートガイド
```

---

### 3.3 rpath 埋め込みによる動的ライブラリ自動探索

配布バイナリ `bin/sokuto` がユーザー環境で `LD_LIBRARY_PATH` や `DYLD_LIBRARY_PATH` の環境変数設定なしに起動できるよう、
リポジトリルートの [`.cargo/config.toml`](../../.cargo/config.toml) にてリンカフラグ (`rpath`) を埋め込んでいます。

```toml
# .cargo/config.toml
[target.x86_64-unknown-linux-gnu]
rustflags = ["-C", "link-args=-Wl,-rpath,$ORIGIN/../lib:$ORIGIN"]

[target.aarch64-unknown-linux-gnu]
rustflags = ["-C", "link-args=-Wl,-rpath,$ORIGIN/../lib:$ORIGIN"]

[target.aarch64-apple-darwin]
rustflags = ["-C", "link-args=-Wl,-rpath,@executable_path/../lib -Wl,-rpath,@loader_path"]
```

- **Linux**: `$ORIGIN/../lib` により、実行バイナリの親ディレクトリ配下にある `lib/` を最優先で探索します。
- **macOS**: `@executable_path/../lib` により、同一パッケージ内の `lib/` を自動参照します。

---

## 4. WASM パッケージの生成 (`wasm-package`)

ブラウザ向けの前後処理のクレート `sokuto-wasm` を `wasm-pack build --target web` でビルドし、出力を `sokuto-wasm-${VERSION}.tar.gz` にまとめます。
`wasm-pack` の版は `wasm.yml` と同じ版に固定しています。`wasm-pack` はビルドの前に `Cargo.lock` を書き換えるため、`--locked` を付けても不整合を検出できません。先に `cargo metadata --locked` で確かめます。

```text
sokuto-wasm-vX.Y.Z/
├── sokuto_wasm_bg.wasm       # 前処理と後処理の WebAssembly
├── sokuto_wasm.js            # JavaScript の読み込みコード (ES モジュール)
├── sokuto_wasm.d.ts          # 型定義
├── sokuto_wasm_bg.wasm.d.ts  # WebAssembly の型定義
├── package.json
├── LICENSE
└── THIRD-PARTY-LICENSES.txt  # 依存クレートのライセンス
```

- モデル、`tokenizer.json`、`calibration.json`、フォワードパスの実行環境(onnxruntime-web など)は含みません
- `wasm-pack` が出力する `.gitignore` は、アーカイブに入れません。中身が `*` のため、展開先を git で管理すると、すべてのファイルが除外されます
- このジョブが失敗した場合は、Docker イメージと GitHub Releases の公開も行いません
- アーカイブに必要なファイルが欠けている場合は、ジョブが失敗します

`THIRD-PARTY-LICENSES.txt` は、版を固定した `cargo-about` を使い、`scripts/generate_wasm_licenses.sh` で生成します。`wasm.yml` も同じスクリプトを実行するため、生成の失敗は Pull Request の段階で分かります。設定は `crates/sokuto-wasm/about.toml`、出力の形は同じディレクトリの `third-party-licenses.hbs` にあります。

- 許可していないライセンスの依存が加わると、生成に失敗します。許可する前に、再配布の条件を確かめます
- `regex-syntax` の Unicode の表のライセンスは、`about.toml` の `clarify` で指定しています。対象のファイルが変わるとこの表示が抜けるため、スクリプトは表示の有無を確かめて失敗します
- 依存ツリーのクレートが一覧に無い場合も、スクリプトは失敗します
- Rust の標準ライブラリのライセンスは、一覧に含みません

---

## 5. Multi-Arch Docker イメージ生成 (`docker-multiarch-release`)

Linux 版のビルド成果物 (amd64 / arm64) を利用し、
[`docker/Dockerfile.dist`](../../docker/Dockerfile.dist) をベースにした Multi-Arch コンテナイメージをビルドします。

### 5.1 アセンブリ方式

QEMU エミュレータ上で Rust のフルコンパイルを実行すると CPU 時間を大きく消費しますが、
本ワークフローではネイティブおよび `cross` で事前ビルドしたバイナリをアセンブリする手法を採用しています。
これにより、イメージの生成では、コンパイルを行いません。

```bash
# ビルドコンテキストの組み立て (GitHub Actions 内部処理抜粋)
mkdir -p dist/bin/amd64 dist/lib/amd64
mkdir -p dist/bin/arm64 dist/lib/arm64

# 各ジョブでビルドされたバイナリと共有ライブラリを配置
find tmp-amd64 -name "sokuto" -type f -exec cp {} dist/bin/amd64/ \;
find tmp-amd64 -name "libonnxruntime*.so*" -exec cp -a {} dist/lib/amd64/ \;
find tmp-arm64 -name "sokuto" -type f -exec cp {} dist/bin/arm64/ \;
find tmp-arm64 -name "libonnxruntime*.so*" -exec cp -a {} dist/lib/arm64/ \;
```

組み立てたコンテキストは、`docker/build-push-action` が `docker/Dockerfile.dist` で `linux/amd64` と `linux/arm64` の 2 つのプラットフォーム向けにビルドし、GHCR へ push します。タグとラベルは、`docker/metadata-action` が生成します。

### 5.2 GHCR のタグ

イメージのリポジトリは `ghcr.io/<オーナー>/<リポジトリ>`(このリポジトリでは `ghcr.io/mi-1222/sokuto`)です。公開されるタグは、次のとおりです。

| タグ                  | 生成の規則                                                      | 付く条件                                                            |
| :-------------------- | :-------------------------------------------------------------- | :------------------------------------------------------------------ |
| `{{version}}`         | `semver` のバージョン。先頭の `v` を除く(`v1.2.3` なら `1.2.3`) | 常に                                                                |
| `{{major}}.{{minor}}` | `semver` のメジャーとマイナー(`v1.2.3` なら `1.2`)              | 正式版のとき                                                        |
| `latest`              | 固定                                                            | 正式版で、実行の対象が Git のタグのとき(`github.ref_type == 'tag'`) |
| `cpu`                 | 固定                                                            | 正式版のとき。手動実行(`workflow_dispatch`)でも付く                 |

- タグの `v` は、イメージのタグに含まれません。`v1.2.3` のリリースのイメージは `ghcr.io/mi-1222/sokuto:1.2.3` です
- タグ名に `-` を含むもの(`v1.2.3-beta.1` など)は、プレリリースです。イメージのタグは `1.2.3-beta.1` だけが付き、`latest`、`cpu`、`1.2` は変わりません。GitHub Release もプレリリースになり、最新のリリースになりません
- 手動実行では、入力したタグ名から `semver` のタグを作ります。`latest` は、ブランチを選ぶと付きません
- `docker/docker-compose.dist.yml` は、環境変数 `SOKUTO_VERSION`(既定は `latest`)でタグを選びます

---

## 6. GitHub Releases への自動公開 (`publish-release`)

すべてのビルドジョブが正常終了した後、GitHub Releases ページへリリース成果物が一括公開されます。

### 添付アセット一覧

GitHub Releases ページには、次のアセットが自動添付されます。

1. **各 OS / アーキテクチャ向けバイナリアーカイブ (`sokuto-*.tar.gz`)**:
   - `x86_64-unknown-linux-gnu`
   - `aarch64-unknown-linux-gnu`
   - `aarch64-apple-darwin`
2. **ブラウザ向けの WASM パッケージ (`sokuto-wasm-${VERSION}.tar.gz`)**:
   - 推論の前処理と後処理([第 4 節](#4-wasm-パッケージの生成-wasm-package))
3. **モデルダウンロードスクリプト (`download_models.sh`)**:
   - Hugging Face Hub より Tier 1 / Tier 2 モデルを取得するスクリプト
4. **統合チェックサムファイル (`SHA256SUMS`)**:
   - 全バイナリアーカイブ、WASM パッケージ、`download_models.sh` の SHA-256 チェックサム一覧

> [!NOTE]
> 各ターゲットビルド時に生成される個別チェックサム (`.tar.gz.sha256`) は
> GitHub Actions の中間アーティファクトとして保持され、最終リリース時には `SHA256SUMS` に統合されます。
> また、バイナリ利用者が Docker や git clone を行わずに即時実行できるようにする設計(スタンドアロン性の担保)に基づき、
> `docker-compose.yml` はリポジトリ本体管理へ集約されています。

```bash
# リリース資産のチェックサム一括検証 (Linux)
sha256sum -c SHA256SUMS

# リリース資産のチェックサム一括検証 (macOS)
shasum -a 256 -c SHA256SUMS
```

---

## 7. 関連ドキュメント

- [Docker コンテナ運用ガイド](./docker.md): マルチステージビルドと Multi-Arch 配布イメージ
- [エアギャップ完全閉域網運用ガイド](./airgap.md): 自己完結型パッケージの作成と外部遮断検証
- [パフォーマンス最適化 & リソースチューニング](./optimization.md): CPU コア・スレッド制御と省メモリ運用
