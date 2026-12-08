#!/usr/bin/env bash
# ==============================================================================
# `sokuto-wasm` の配布物に同梱する, 第三者ライセンスの一覧の生成。
#
# 使い方: scripts/generate_wasm_licenses.sh <出力先>
# 前提: `cargo-about` が `PATH` にあり, 依存クレートが取得済みであること
# (`--frozen` で実行するため, 通信しない)。
#
# 生成の後に, 次の 2 点を確かめる。
# - 依存ツリーの外部クレートが, すべて一覧にあること。
# - `regex-syntax` の Unicode の表の表示があること。`cargo-about` は `about.toml` の
#   `clarify` の検証に失敗しても警告だけで成功し, 該当の表示が抜ける。
# ==============================================================================

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "使い方: $0 <出力先>" >&2
    exit 2
fi
OUTPUT="$1"
CRATE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/crates/sokuto-wasm"

cargo about generate --frozen --fail \
    --manifest-path "${CRATE_DIR}/Cargo.toml" \
    --config "${CRATE_DIR}/about.toml" \
    --output-file "${OUTPUT}" \
    "${CRATE_DIR}/third-party-licenses.hbs"

# 代入に分けるのは, `cargo tree` の失敗を `set -e` で検出するため。
# 末尾が ` (/...)` の行は, このリポジトリのクレートである。
DEPENDENCIES="$(cargo tree --frozen --manifest-path "${CRATE_DIR}/Cargo.toml" \
    --target wasm32-unknown-unknown --edges normal --prefix none --format '{p}' \
    | grep -v ' (/' \
    | awk '{ sub(/^v/, "", $2); print $1, $2 }' \
    | LC_ALL=C sort -u)"
LISTED="$(awk '/^- / { print $2, $3 }' "${OUTPUT}" | LC_ALL=C sort -u)"
MISSING="$(LC_ALL=C comm -23 <(printf '%s\n' "${DEPENDENCIES}") <(printf '%s\n' "${LISTED}"))"
if [ -n "${MISSING}" ]; then
    echo '次のクレートが一覧に無いことが原因で失敗しました。' >&2
    echo "${MISSING}" >&2
    exit 1
fi

# 節は `=` の罫線と, ライセンス名の行で始まる。
if ! awk '
    /^=+$/ { getline title; in_section = index(title, "(Unicode-DFS-2016)"); next }
    in_section && /^- regex-syntax / { found = 1 }
    END { exit !found }
' "${OUTPUT}"; then
    echo 'regex-syntax の Unicode の表示が無いことが原因で失敗しました。about.toml の clarify を確認してください。' >&2
    exit 1
fi
