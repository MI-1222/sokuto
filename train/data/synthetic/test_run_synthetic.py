"""合成データ生成のコマンド `run_synthetic` の、終了コードのテスト。"""

from pathlib import Path
from typing import Any

import pytest

from data.synthetic import run_synthetic
from data.synthetic.client import MockLLMClient
from data.synthetic.config import SyntheticPipelineConfig
from data.synthetic.pipeline import PipelineStatistics


class _FailingClient(MockLLMClient):
    """生成が必ず例外になる、クライアントの代用。"""

    async def generate_sample(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        """通信の失敗を模して、例外を送出する。"""
        raise RuntimeError("生成に失敗しました。")


def _stub_pipeline(
    monkeypatch: pytest.MonkeyPatch, stats: PipelineStatistics
) -> list[object]:
    """実行の結果の統計だけを返すパイプラインに差し替え、作られた回数の記録を返す。"""
    created: list[object] = []

    class StubPipeline:
        def __init__(self, **_: object) -> None:
            created.append(self)

        async def run(self) -> PipelineStatistics:
            return stats

    monkeypatch.setattr(run_synthetic, "SyntheticPipeline", StubPipeline)
    return created


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (PipelineStatistics(total_attempted=3, total_passed=2), 0),
        (PipelineStatistics(total_attempted=3, total_passed=0), 1),
        (PipelineStatistics(total_attempted=0, total_passed=0), 0),
    ],
    ids=["passed", "all-failed", "nothing-to-do"],
)
def test_main_returns_exit_code_from_statistics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stats: PipelineStatistics,
    expected: int,
) -> None:
    """通過した件数と試行の件数から、終了コードを決める。試行が無い実行は失敗にしない。"""
    _stub_pipeline(monkeypatch, stats)

    assert run_synthetic.main(["--mock", "--output-dir", str(tmp_path)]) == expected


def test_main_succeeds_again_when_output_already_reached_target(tmp_path: Path) -> None:
    """同じ出力先で続けて実行し、2 回目は新しく生成しなくても、成功とする。"""
    argv = ["--mock", "--num-samples", "3", "--output-dir", str(tmp_path)]

    output = tmp_path / "synthetic_all.jsonl"

    assert run_synthetic.main(argv) == 0
    assert len(output.read_text(encoding="utf-8").splitlines()) == 3
    assert run_synthetic.main(argv) == 0
    assert len(output.read_text(encoding="utf-8").splitlines()) == 3


def test_main_returns_one_when_every_generation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """生成が全件で例外になり、1 件も通過しない場合は、終了コード 1 を返す。"""
    monkeypatch.setattr(run_synthetic, "MockLLMClient", _FailingClient)

    code = run_synthetic.main(
        ["--mock", "--num-samples", "3", "--output-dir", str(tmp_path)]
    )

    assert code == 1


@pytest.mark.parametrize("key_name", ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"])
def test_main_does_not_stop_when_one_api_key_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_name: str
) -> None:
    """どちらかの API キーがある場合は、キーの確認で止めず、生成へ進む。"""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv(key_name, "dummy")
    created = _stub_pipeline(monkeypatch, PipelineStatistics(1, 1))

    assert run_synthetic.main(["--output-dir", str(tmp_path)]) == 0
    assert len(created) == 1


@pytest.mark.parametrize("key_value", [None, ""])
def test_main_exits_with_usage_error_without_api_key_or_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_value: str | None
) -> None:
    """`--mock` も API キーも無い場合は、生成を始めずに終了コード 2 で止まる。"""
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if key_value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, key_value)
    created = _stub_pipeline(monkeypatch, PipelineStatistics(1, 1))

    with pytest.raises(SystemExit, match="APIキーが設定されていません") as raised:
        run_synthetic.main(["--output-dir", str(tmp_path)])

    assert raised.value.code == 2
    assert created == []


def test_default_output_dir_does_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """出力先の既定値は、実行したディレクトリによらず、`data/synthetic/output/` を指す。"""
    monkeypatch.chdir(tmp_path)

    args = run_synthetic.parse_args([])

    expected = Path(run_synthetic.__file__).resolve().parent / "output"
    assert Path(args.output_dir) == expected
    assert expected.parts[-4:] == ("train", "data", "synthetic", "output")
    assert SyntheticPipelineConfig().output_dir == expected
