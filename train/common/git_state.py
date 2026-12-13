"""実行の記録に残す、Git のコミットと作業ツリーの状態を取得するモジュール。

学習、較正、エクスポート、評価は、成果物と一緒に Git のコミットを記録する。
記録の形 (キーの名前や入れ子、取得できない場合の値) は成果物ごとに違うため、ここでは値の取得だけを受け持つ。
torch などの重いライブラリを読み込まない。評価の CLI が、起動のたびに読み込まないようにするためである。
"""

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _run_git(args: list[str], cwd: Path | None) -> str | None:
    """Git のコマンドを実行し、成功したときだけ標準出力を返す。

    Args:
        args (list[str]): `git` に続く引数。
        cwd (Path | None): 実行するディレクトリ。None なら現在のディレクトリ。

    Returns:
        str | None: 標準出力。終了コードが 0 でない場合と、実行できない場合は None。
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            # ロケールによらず、日本語のファイル名を含む出力で例外にならないようにする。
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as error:
        logger.warning("Git 情報の取得に失敗しました: %s。", error)
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def read_git_commit(cwd: Path | None = None) -> str | None:
    """`HEAD` のコミットのハッシュを返す。

    Args:
        cwd (Path | None): リポジトリの中のディレクトリ。None なら現在のディレクトリ。

    Returns:
        str | None: コミットのハッシュ。Git のリポジトリでない場合や、Git を実行できない場合は None。
    """
    output = _run_git(["rev-parse", "HEAD"], cwd)
    return None if output is None else output.strip()


def read_git_dirty(cwd: Path | None = None) -> bool | None:
    """作業ツリーに、コミットしていない変更があるかを返す。

    `git status --porcelain` の出力の有無で決める。
    追跡していないファイルも変更に数える。ただし、Git の設定が `status.showUntrackedFiles=no` なら数えない。

    Args:
        cwd (Path | None): リポジトリの中のディレクトリ。None なら現在のディレクトリ。

    Returns:
        bool | None: 変更があれば True。Git のリポジトリでない場合や、Git を実行できない場合は None。
    """
    output = _run_git(["status", "--porcelain"], cwd)
    return None if output is None else bool(output.strip())


def read_git_state(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """コミットのハッシュと変更の有無を、両方とも取得できたときだけ返す。

    片方だけ取得できた場合も、両方を None にする。
    コミットの無いリポジトリ (`rev-parse` だけが失敗する) などで、一方だけを記録しないためである。

    Args:
        cwd (Path | None): リポジトリの中のディレクトリ。None なら現在のディレクトリ。

    Returns:
        tuple[str | None, bool | None]: コミットのハッシュと、変更があるか。取得できなければ両方 None。
    """
    commit = read_git_commit(cwd)
    if commit is None:
        return None, None
    dirty = read_git_dirty(cwd)
    if dirty is None:
        return None, None
    return commit, dirty
