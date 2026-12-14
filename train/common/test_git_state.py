"""Git の状態の取得 (`common/git_state.py`) のテスト。"""

import logging
import subprocess
from pathlib import Path

import pytest

from common import git_state
from common.git_state import (
    read_git_commit,
    read_git_dirty,
    read_git_state,
)


def _git(repo: Path, *args: str) -> str:
    """一時リポジトリで Git を実行し、標準出力を返す。"""
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            # 利用者の全体の設定にあるフックや署名を、一時リポジトリでは使わない。
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _isolate_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Git が、一時ディレクトリの外のリポジトリを使わないようにする。

    Git のフックから pytest を動かすと `GIT_DIR` などが設定され、
    一時リポジトリへの操作が、実際のリポジトリに向くことがある。
    """
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """1 つのコミットを持つ、変更の無い一時リポジトリを作る。"""
    _isolate_git(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    # 利用者の全体の設定で、追跡していないファイルを隠していても数えるようにする。
    _git(repo, "config", "status.showUntrackedFiles", "normal")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_read_git_commit_returns_head_hash(repo: Path) -> None:
    """`HEAD` のコミットのハッシュを、改行を除いて返す。"""
    assert read_git_commit(repo) == _git(repo, "rev-parse", "HEAD").strip()


def test_read_git_dirty_detects_modified_and_untracked_files(repo: Path) -> None:
    """変更が無ければ False、追跡中のファイルの変更か、追跡していないファイルがあれば True を返す。"""
    assert read_git_dirty(repo) is False

    (repo / "a.txt").write_text("b", encoding="utf-8")
    assert read_git_dirty(repo) is True

    _git(repo, "checkout", "-q", "--", "a.txt")
    (repo / "new.txt").write_text("c", encoding="utf-8")
    assert read_git_dirty(repo) is True


def test_git_functions_return_none_outside_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git のリポジトリでないディレクトリでは、どれも None を返す。"""
    _isolate_git(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()

    assert read_git_commit(outside) is None
    assert read_git_dirty(outside) is None
    assert read_git_state(outside) == (None, None)


def test_read_git_state_returns_both_values(repo: Path) -> None:
    """両方を取得できれば、コミットのハッシュと変更の有無の組を返す。"""
    commit = _git(repo, "rev-parse", "HEAD").strip()
    assert read_git_state(repo) == (commit, False)

    (repo / "a.txt").write_text("b", encoding="utf-8")
    assert read_git_state(repo) == (commit, True)


def test_read_git_state_drops_both_when_commit_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """コミットの無いリポジトリでは、変更の有無を取得できても、両方 None を返す。"""
    _isolate_git(tmp_path, monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    _git(empty, "init", "-q")
    _git(empty, "config", "status.showUntrackedFiles", "normal")
    (empty / "a.txt").write_text("a", encoding="utf-8")

    assert read_git_commit(empty) is None
    assert read_git_dirty(empty) is True
    assert read_git_state(empty) == (None, None)


def test_git_functions_return_none_and_warn_when_git_is_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Git を実行できない場合は、警告を残して None を返す。"""

    def missing_git(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing_git)

    with caplog.at_level(logging.WARNING, logger="common.git_state"):
        assert read_git_commit() is None
        assert read_git_dirty() is None

    assert len(caplog.records) == 2


def test_read_git_state_drops_both_when_status_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """変更の有無を取得できなければ、コミットのハッシュを取得できても、両方 None を返す。"""
    monkeypatch.setattr(git_state, "read_git_dirty", lambda _cwd=None: None)

    assert read_git_commit(repo) is not None
    assert read_git_state(repo) == (None, None)


def test_git_output_is_decoded_as_utf8_regardless_of_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git の出力は、ロケールによらず UTF-8 で読み、読めないバイトは置き換える。

    ファイル名を引用符で囲まない設定 (`core.quotepath=false`) では、日本語のファイル名がそのまま出る。
    ロケールの文字コードで読むと、UTF-8 でないロケールで例外になる。
    """
    calls: list[dict[str, object]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout=" M 日本語.txt\n")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert read_git_dirty() is True
    assert calls[0]["encoding"] == "utf-8"
    assert calls[0]["errors"] == "replace"
