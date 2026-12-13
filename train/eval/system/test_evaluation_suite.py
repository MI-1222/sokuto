"""評価スイートユニットテストモジュール。

MASSIVE コンバータの階層と、多クラス評価エンジンの数理・ロジック整合性を検証する。
対照セットのテストは `eval/counterfactual` にある。
"""

from pathlib import Path

from data.converters.massive import build_massive_hierarchical_mapping
from eval.system.bench_multiclass import MulticlassEvaluator

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


def test_massive_hierarchical_mapping_validity() -> None:
    """MASSIVE (ja-JP) 階層オントロジーが MECE 性と整合性を満たすことを検証する。"""
    mapping = build_massive_hierarchical_mapping()
    assert mapping.name == "MASSIVE-ja-JP-18-60"
    assert len(mapping.coarse_categories) == 18
    assert len(mapping.fine_criteria) == 60

    # 重複なく全細分類が割り当てられていることを確認
    seen = set()
    for c_key, f_list in mapping.coarse_to_fine.items():
        assert len(f_list) > 0
        for f_key in f_list:
            assert f_key not in seen
            seen.add(f_key)
            assert mapping.fine_to_coarse[f_key] == c_key
    assert len(seen) == 60


def test_multiclass_evaluator_simulated() -> None:
    """多クラス評価エンジンが 3 系統の比較結果と Exit Criteria 基準を満たすことを検証する。"""
    b77_path = WORKSPACE_ROOT / "train/data/benchmarks/banking77_ja_test.jsonl"
    evaluator = MulticlassEvaluator()
    results = evaluator.evaluate_all(b77_path, simulated=True)

    assert "flat_1pass" in results
    assert "lexical_shortlist" in results
    assert "hierarchical_soft_beam" in results

    hier = results["hierarchical_soft_beam"]
    flat = results["flat_1pass"]
    short = results["lexical_shortlist"]

    # 1. 粗密階層推論が Flat および Shortlist を圧倒すること
    assert hier.top1_accuracy >= 0.850
    assert hier.top1_accuracy > short.top1_accuracy > flat.top1_accuracy

    # 2. 結合後 ECE が 6.0% 以下であること
    assert hier.ece <= 0.060

    # 3. レイテンシが 40ms 以下であること
    assert hier.p50_latency_ms <= 40.0

    # 4. Soft-Beam 救済率が 80% 以上であること
    assert hier.soft_beam_rescue_rate >= 0.80
