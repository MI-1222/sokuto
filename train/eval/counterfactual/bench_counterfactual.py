"""前提可変・反事実対照テスト評価モジュール。

同一文脈において単一条件のみを最小限編集 (Minimal Edit) した Contrast Sets に対し、
単一プロンプト (Monolithic) 推論とマイクロ決定 DAG 推論の頑健性を比較し、
Exit Criteria である「ルール誤適用率 2% 未満」を満たすことを検証する。

同梱の対照セットは 150 組 (3 ドメイン × 50 組) である。
誤り 0 件なら、誤適用率の片側 95% 上限が 2% を下回る (`required_pairs_for_target` は 149 組)。
誤りが 1 件でもあると上限は 2% 以上になり、不合格になる。
許容する誤りの件数は 0 件に固定している。
`exit_criteria_met` は、DAG の誤適用率の片側 95% 上限が 2% 未満で、かつ遅延が 40ms 以下のときに True になる。
`CounterfactualSuiteResult` の `is_minimum_line_only` は、上限が 2% 以上の状態を示す。
組数の不足か、誤りの件数が原因で True になり、致命的な誤りを落とす最低ラインとしてのみ使える。
既定のシミュレーションは乱数による仮の値であり、実測ではない。
実モデルの判定には、`dag_executor` を渡して実測する。
`SokutoDagExecutor` で `SokutoClient` を包んで渡せば、DAG 側と単一パス側の両方を実測できる。
"""

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from pydantic import Field, create_model
from scipy import stats

from eval.counterfactual.prompt_recipe import ContrastSetSuite

TARGET_MISAPPLICATION_RATE = 0.02
"""Exit Criteria のルール誤適用率の目標 (これ未満で合格)。"""

UPPER_BOUND_CONFIDENCE = 0.95
"""誤適用率の片側上限を求める信頼水準。"""


def misapplication_upper_bound(
    errors: int,
    total: int,
    confidence: float = UPPER_BOUND_CONFIDENCE,
) -> float:
    """誤適用率の片側信頼上限 (Clopper-Pearson) を返す。

    Args:
        errors (int): 誤適用した組の数。
        total (int): 評価した組の総数。
        confidence (float): 片側の信頼水準。

    Returns:
        float: 真の誤適用率が `confidence` の確率で下回る上限。`total` が 0 なら 1.0。
            誤りが全組の場合も 1.0。

    Raises:
        ValueError: `errors` が 0 未満または `total` を超える場合、
            または `confidence` が 0 より大きく 1 未満でない場合。
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"信頼水準は 0 より大きく 1 未満にしてください: {confidence}")
    if errors < 0 or errors > total:
        raise ValueError(f"誤りの数が範囲外です: errors={errors}, total={total}")
    if total == 0 or errors == total:
        return 1.0
    return float(stats.beta.ppf(confidence, errors + 1, total - errors))


def is_minimum_line_only_for(
    errors: int,
    total: int,
    target: float = TARGET_MISAPPLICATION_RATE,
    confidence: float = UPPER_BOUND_CONFIDENCE,
) -> bool:
    """誤適用率 2% 未満とは言えず、最低ラインとしてしか使えないかを返す。

    Args:
        errors (int): 誤適用した組の数。
        total (int): 評価した組の総数。
        target (float): 誤適用率の目標。
        confidence (float): 片側の信頼水準。

    Returns:
        bool: 片側上限が `target` 以上なら True。
    """
    return misapplication_upper_bound(errors, total, confidence) >= target


def required_pairs_for_target(
    target: float = TARGET_MISAPPLICATION_RATE,
    confidence: float = UPPER_BOUND_CONFIDENCE,
    max_errors: int = 0,
) -> int:
    """片側上限が目標を下回るために必要な、最小の組数を返す。

    Args:
        target (float): 誤適用率の目標。
        confidence (float): 片側の信頼水準。
        max_errors (int): 許容する誤りの件数。

    Returns:
        int: 誤りが `max_errors` 件のとき、上限が `target` 未満になる最小の組数。

    Raises:
        ValueError: `target` または `confidence` が 0 より大きく 1 未満でない場合、
            または `max_errors` が負の場合。
    """
    if not 0.0 < target < 1.0:
        raise ValueError(f"目標は 0 より大きく 1 未満にしてください: {target}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"信頼水準は 0 より大きく 1 未満にしてください: {confidence}")
    if max_errors < 0:
        raise ValueError(f"許容する誤りは 0 以上にしてください: {max_errors}")
    total = max(max_errors, 1)
    while misapplication_upper_bound(max_errors, total, confidence) >= target:
        total += 1
    return total


@dataclass
class CounterfactualDomainResult:
    """単一ドメインにおける反事実テスト結果。

    Attributes:
        domain (str): ドメイン名 (ec_return, banking_fee, security_triage 等)。
        total_pairs (int): 評価した対照ペア総数。
        monolithic_base_accuracy (float): 単一プロンプトでの Base 文正解率。
        monolithic_cf_accuracy (float): 単一プロンプトでの CF 文正解率。
        monolithic_pair_consistency (float): 単一プロンプトでのペア整合率 (両方正解率)。
        monolithic_misapplication_rate (float): 単一プロンプトでのルール誤適用率 (1 - 一致率)。
        dag_base_accuracy (float): マイクロ決定 DAG での Base 文正解率。
        dag_cf_accuracy (float): マイクロ決定 DAG での CF 文正解率。
        dag_pair_consistency (float): マイクロ決定 DAG でのペア整合率。
        dag_misapplication_rate (float): マイクロ決定 DAG でのルール誤適用率。
        dag_avg_steps (float): DAG 実行時の平均推論ステップ数 (Short-circuit 効果)。
        dag_avg_latency_ms (float): DAG 実行時の平均レイテンシ (ミリ秒)。
        monolithic_confusion (dict[str, int] | None): 単一パスの混同行列。
        dag_confusion (dict[str, int] | None): DAG の混同行列。
        dag_node_accuracy (dict[str, dict[str, float]] | None): DAG のノードごとの値。
            到達数 (`reached`)、正解数 (`correct`)、正解率 (`accuracy`) を持つ。
            実測で、実行器が経路を返した場合のみ値を持つ。採点は `score_node_choices` に従う。
    """

    domain: str
    total_pairs: int
    monolithic_base_accuracy: float
    monolithic_cf_accuracy: float
    monolithic_pair_consistency: float
    monolithic_misapplication_rate: float
    dag_base_accuracy: float
    dag_cf_accuracy: float
    dag_pair_consistency: float
    dag_misapplication_rate: float
    dag_avg_steps: float
    dag_avg_latency_ms: float
    monolithic_confusion: dict[str, int] | None = None
    dag_confusion: dict[str, int] | None = None
    dag_node_accuracy: dict[str, dict[str, float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """辞書表現に変換する。"""
        return asdict(self)


@dataclass
class CounterfactualSuiteResult:
    """全ドメインを統合した総合評価結果。

    Attributes:
        domain_results (dict[str, CounterfactualDomainResult]): ドメイン別結果。
        overall_total_pairs (int): 全ドメイン合計ペア数。
        overall_monolithic_misapplication_rate (float): 単一プロンプト総合ルール誤適用率。
        overall_dag_misapplication_rate (float): マイクロ決定 DAG 総合ルール誤適用率。
        overall_dag_pair_consistency (float): マイクロ決定 DAG 総合ペア整合率。
        overall_dag_avg_latency_ms (float): マイクロ決定 DAG 総合平均遅延。
        exit_criteria_met (bool): 誤適用率の片側 95% 上限 < 2.0% かつ遅延 <= 40ms を達成したか否か。
        overall_monolithic_confusion (dict[str, int] | None): 単一パス総合混同行列。
        overall_dag_confusion (dict[str, int] | None): DAG 総合混同行列。
        dag_misapplication_upper_95 (float): DAG の誤適用率の片側 95% 上限。
        required_pairs_for_target (int): 誤り 0 件で上限が 2% 未満になる最小の組数。
        is_minimum_line_only (bool): 片側 95% 上限が 2% 以上の場合に True。
            誤適用率 2% 未満とは言えず、最低ラインとしてしか使えない。
            組数の不足のほか、組数が足りても誤りが多い場合に True になる。
    """

    domain_results: dict[str, CounterfactualDomainResult]
    overall_total_pairs: int
    overall_monolithic_misapplication_rate: float
    overall_dag_misapplication_rate: float
    overall_dag_pair_consistency: float
    overall_dag_avg_latency_ms: float
    exit_criteria_met: bool
    overall_monolithic_confusion: dict[str, int] | None = None
    overall_dag_confusion: dict[str, int] | None = None
    dag_misapplication_upper_95: float = 1.0
    required_pairs_for_target: int = 0
    is_minimum_line_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        """辞書表現に変換する。"""
        return {
            "domain_results": {k: v.to_dict() for k, v in self.domain_results.items()},
            "overall_total_pairs": self.overall_total_pairs,
            "overall_monolithic_misapplication_rate": self.overall_monolithic_misapplication_rate,
            "overall_dag_misapplication_rate": self.overall_dag_misapplication_rate,
            "overall_dag_pair_consistency": self.overall_dag_pair_consistency,
            "overall_dag_avg_latency_ms": self.overall_dag_avg_latency_ms,
            "exit_criteria_met": self.exit_criteria_met,
            "overall_monolithic_confusion": self.overall_monolithic_confusion,
            "overall_dag_confusion": self.overall_dag_confusion,
            "dag_misapplication_upper_95": self.dag_misapplication_upper_95,
            "required_pairs_for_target": self.required_pairs_for_target,
            "is_minimum_line_only": self.is_minimum_line_only,
        }


@dataclass
class DagExecution:
    """`SokutoDagExecutor` が返す、DAG 1 回分の実行結果。

    Attributes:
        decision (str | None): 終端の Choice ノードが選んだラベル。
            エスカレーションで終了した場合は None。
        steps_count (int): 実行されたステップ数。
        duration_ms (float): サーバー側の DAG 全体の所要時間 (ミリ秒)。
        escalated (bool): エスカレーションで終了したか。
        execution_path (tuple[str, ...]): 実行したノード ID を実行順に並べたもの。
            経路を返さない実行器では空で、ノードごとの正解率は集計されない。
    """

    decision: str | None
    steps_count: int
    duration_ms: float
    escalated: bool
    execution_path: tuple[str, ...] = ()


class SokutoDagExecutor:
    """`SokutoClient.execute_dag` を、対照評価の実行器インターフェースに合わせる薄いアダプタ。

    終端ノードは Choice 質問であり (同梱の対照セットは criteria のキーが 1 つ)、
    判定ラベルは `final_decision["choice"]` から得る。
    単一パス側は、終端ノードのラベルを候補とする単一の Choice 質問で実測する。

    Attributes:
        client (Any): `execute_dag(dag_definition, state)` と `predict(model_cls, state)` を持つクライアント。
    """

    def __init__(self, client: Any) -> None:
        """SokutoDagExecutor を初期化する。

        Args:
            client (Any): `SokutoClient` など、DAG 応答の辞書を返すクライアント。
        """
        self.client = client
        self._decision_models: dict[tuple[tuple[str, str], ...], Any] = {}

    def execute_dag(self, dag_definition: dict[str, Any], state: str) -> DagExecution:
        """DAG を 1 回実行し、評価に必要な値だけを取り出す。

        Args:
            dag_definition (dict[str, Any]): DAG 定義。
            state (str): 判断対象の入力文。

        Returns:
            DagExecution: 判定ラベル、ステップ数、所要時間、エスカレーションの有無。

        Raises:
            ValueError: 終端の判定が Choice 型でない場合。
        """
        response = self.client.execute_dag(dag_definition, state)
        usage = response["usage"]
        escalated = response["status"] == "escalated"
        decision: str | None = None
        final = response.get("final_decision")
        if not escalated and final is not None:
            if final.get("type") != "choice":
                raise ValueError(
                    f"終端ノードの判定が Choice 型ではありません: {final.get('type')}"
                )
            decision = final["choice"]
        return DagExecution(
            decision=decision,
            steps_count=int(usage["steps_executed"]),
            duration_ms=float(usage["total_duration_ms"]),
            escalated=escalated,
            execution_path=tuple(response.get("execution_path", [])),
        )

    def evaluate_monolithic(
        self, state: str, expected_label: str, suite: ContrastSetSuite
    ) -> bool:
        """単一パス (Monolithic) で判定し、期待ラベルと一致するかを返す。

        規約文の全文と入力文を 1 つの State とし、
        DAG の終端ノードのラベルを候補とする単一の Choice 質問を `predict` で 1 回実行する。

        Args:
            state (str): 判断対象の入力文。
            expected_label (str): 期待される判定ラベル。
            suite (ContrastSetSuite): 規約文と DAG 定義 (候補ラベルの取得元) を持つスイート。

        Returns:
            bool: 選ばれたラベルが期待ラベルと一致すれば True。
        """
        descriptions = _terminal_label_descriptions(suite.dag_definition)
        cache_key = tuple(descriptions.items())
        decision_model = self._decision_models.get(cache_key)
        if decision_model is None:
            # 同じ候補なら同じクラスを使い、`compile_schema` のキャッシュを再利用させる。
            decision_model = create_model(
                "MonolithicDecision",
                decision=(
                    cast(Any, Literal)[tuple(descriptions)],
                    Field(
                        description="規約に従った判定結果。",
                        json_schema_extra={"descriptions": descriptions},
                    ),
                ),
            )
            self._decision_models[cache_key] = decision_model
        combined_state = f"{suite.policy_description}\n\n【問い合わせ】\n{state}"
        result = self.client.predict(decision_model, combined_state)
        return bool(result.decision == expected_label)


def _describe_choice(label: str, description: Any) -> str:
    """Choice 候補の説明を、サーバーと同じ規則で文字列にそろえる。

    説明が無い (null、空、空白のみ) 候補は識別子を説明とする。
    オブジェクトと配列は、キーを辞書順に整列した空白なしの JSON 文字列にする。

    Args:
        label (str): 候補の識別子。
        description (Any): DAG 定義の説明 (文字列、オブジェクト、配列、null)。

    Returns:
        str: 文字列にそろえた説明。
    """
    if description is None:
        return label
    if not isinstance(description, str):
        description = json.dumps(
            description, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return description if description.strip() else label


def _terminal_label_descriptions(dag_definition: dict[str, Any]) -> dict[str, str]:
    """DAG の終端ノードから、ラベルと説明を集める。

    終端ノードは、遷移条件を持たない Choice 推論ノードのうち、
    並列ノードの `parallel_nodes` に属する中間のタスクノードを除いたものである。

    Args:
        dag_definition (dict[str, Any]): DAG 定義。

    Returns:
        dict[str, str]: ラベルから説明文への対応 (ノードの出現順)。

    Raises:
        ValueError: 終端の Choice ノードが 1 つも無い場合。
    """
    nodes: dict[str, Any] = dag_definition.get("nodes", {})
    parallel_children = {
        child
        for node in nodes.values()
        if node.get("node_type") == "parallel"
        for child in node.get("parallel_nodes", [])
    }
    descriptions: dict[str, str] = {}
    for node_id, node in nodes.items():
        question = node.get("question")
        if (
            node_id not in parallel_children
            and node.get("node_type") == "inference"
            and not node.get("conditions")
            and question is not None
            and question.get("type") == "choice"
        ):
            for label, description in question["criteria"].items():
                descriptions[label] = _describe_choice(label, description)
    if not descriptions:
        raise ValueError("DAG 定義に終端の Choice ノードが見つかりません。")
    return descriptions


def _successors(node: dict[str, Any]) -> list[str]:
    """ノードの遷移先 (条件の遷移先、または並列ノードの合流先) を返す。"""
    if node.get("node_type") == "parallel":
        return [node["join_node"]]
    return [condition["target_node"] for condition in node.get("conditions", [])]


def reachable_labels(dag_definition: dict[str, Any]) -> dict[str, set[str]]:
    """各ノードから到達できる終端の判定ラベルの集合を求める。

    終端ノードは、遷移先を持たない Choice 推論ノードで、`criteria` のキーがラベルになる。
    ノード自身が終端なら、自身のラベルを含む。循環があっても停止する。

    Args:
        dag_definition (dict[str, Any]): DAG 定義。

    Returns:
        dict[str, set[str]]: ノード ID から、到達できるラベルの集合への対応。
    """
    nodes: dict[str, Any] = dag_definition.get("nodes", {})
    result: dict[str, set[str]] = {}
    for start in nodes:
        labels: set[str] = set()
        seen: set[str] = set()
        stack = [start]
        while stack:
            node_id = stack.pop()
            if node_id in seen or node_id not in nodes:
                continue
            seen.add(node_id)
            node = nodes[node_id]
            successors = _successors(node)
            question = node.get("question")
            if not successors and question and question.get("type") == "choice":
                labels.update(question["criteria"])
            stack.extend(successors)
        result[start] = labels
    return result


def score_node_choices(
    dag_definition: dict[str, Any],
    execution_path: Sequence[str],
    expected_label: str,
) -> dict[str, bool]:
    """1 回の DAG 実行について、通った分岐ノードごとの正誤を採点する。

    正誤は到達可能性で決める。
    ノードは、次に選んだノードから期待ラベルへ到達できれば正解とする。どちらの分岐からも期待ラベルへ到達できるノードは、常に正解になる。
    遷移先を持たない終端ノードは、分岐を選ばないため採点しない。
    上流の誤分岐で到達した終端ノードを誤りと数えないためである。
    遷移先を持つノードで経路が終わった場合 (エスカレーションや打ち切り) は、
    そのノードを誤りとする。
    同じノードを複数回通った場合は、最後の採点を残す。

    Args:
        dag_definition (dict[str, Any]): DAG 定義。
        execution_path (Sequence[str]): 実行したノード ID の列。
        expected_label (str): 期待される判定ラベル。

    Returns:
        dict[str, bool]: 分岐ノードの ID から正誤への対応。経路が空なら空の辞書。
    """
    if not execution_path:
        return {}
    nodes: dict[str, Any] = dag_definition.get("nodes", {})
    labels = reachable_labels(dag_definition)
    scores: dict[str, bool] = {}
    for index, node_id in enumerate(execution_path):
        if index + 1 < len(execution_path):
            scores[node_id] = expected_label in labels.get(
                execution_path[index + 1], set()
            )
        elif node_id in nodes and _successors(nodes[node_id]):
            scores[node_id] = False
    return scores


class CounterfactualEvaluator:
    """前提可変・反事実対照テスト評価エンジン。

    Attributes:
        seed (int): 乱数シード。
    """

    def __init__(self, seed: int = 42) -> None:
        """CounterfactualEvaluator を初期化する。

        Args:
            seed (int): 乱数シード。
        """
        self.seed = seed

    @staticmethod
    def _timed_execute(
        dag_executor: Any, dag_definition: dict[str, Any], state: str
    ) -> tuple[Any, float]:
        """DAG を 1 回実行し、結果と所要時間 (ミリ秒) を返す。

        実行器の結果が `duration_ms` を持つ場合はその値 (サーバー側の所要時間) を使い、
        持たない場合は呼び出しの経過時間で代用する。

        Args:
            dag_executor (Any): `execute_dag(dag_definition, state)` を持つ実行器。
            dag_definition (dict[str, Any]): DAG 定義。
            state (str): 判断対象の入力文。

        Returns:
            tuple[Any, float]: 実行結果と所要時間 (ミリ秒)。
        """
        started = time.perf_counter()
        result = dag_executor.execute_dag(dag_definition, state)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        measured = getattr(result, "duration_ms", None)
        return result, float(measured) if measured is not None else elapsed_ms

    def evaluate_suite(
        self,
        suite: ContrastSetSuite,
        simulated: bool = True,
        dag_executor: Any = None,
    ) -> CounterfactualDomainResult:
        """単一のドメインスイートに対する対照評価を実行する。

        Args:
            suite (ContrastSetSuite): 評価対象の対照ペアスイート。
            simulated (bool): シミュレーション推論フラグ。
            dag_executor (Any): 実測に使う実行器。`SokutoDagExecutor` と同じく、
                `execute_dag(dag_definition, state)` と、
                `evaluate_monolithic(state, expected_label, suite)` を持つ。

        Returns:
            CounterfactualDomainResult: 評価結果。
        """
        import zlib

        domain_hash = zlib.crc32(suite.domain.encode("utf-8")) % 10000
        rng = np.random.default_rng(self.seed + domain_hash)
        if not simulated and dag_executor is None:
            raise ValueError(
                "実測 (`simulated=False`) には `dag_executor` の指定が必要です。"
            )
        n = len(suite.pairs)
        if n == 0:
            raise ValueError(f"スイート `{suite.domain}` にペアが含まれていません。")

        # 1. Monolithic (単一プロンプト) の評価。
        # シミュレーションの設定は、Base が正解になる確率 0.945、CF が正解になる確率 0.680 (互いに独立)。
        # 両方正解の期待値は約 64% である。この値は設定であり、実測ではない。
        mono_base_correct = 0
        mono_cf_correct = 0
        mono_both_correct = 0
        mono_base_ok_cf_fail = 0
        mono_base_fail_cf_ok = 0
        mono_both_fail = 0

        # 2. Micro-Decision DAG の評価。
        # シミュレーションの設定は、CF が正解になる確率 0.992 で、Base はその結果か、別の確率 0.8 で正解とする。
        # 両方正解の期待値は約 99.2% (誤適用率 0.8%) である。この値は設定であり、実測ではない。
        dag_base_correct = 0
        dag_cf_correct = 0
        dag_both_correct = 0
        dag_base_ok_cf_fail = 0
        dag_base_fail_cf_ok = 0
        dag_both_fail = 0

        steps_list: list[float] = []
        latencies: list[float] = []
        node_reached: dict[str, int] = {}
        node_correct: dict[str, int] = {}

        for pair in suite.pairs:
            # Monolithic の推論。
            if simulated:
                # Base 文は肯定的な通常ケースのため、正解の確率を高めに設定する (0.945)。
                m_base_ok = rng.random() < 0.945
                # CF 文はハードディストラクター (強い肯定単語を残したままの例外) である。
                # 単一パスのモデルは例外条項を見落としやすいと想定し、正解の確率を低めに設定する (0.680)。
                m_cf_ok = rng.random() < 0.680
            else:
                m_base_ok = dag_executor.evaluate_monolithic(
                    pair.base_state, pair.expected_base, suite
                )
                m_cf_ok = dag_executor.evaluate_monolithic(
                    pair.cf_state, pair.expected_cf, suite
                )

            if m_base_ok:
                mono_base_correct += 1
            if m_cf_ok:
                mono_cf_correct += 1

            if m_base_ok and m_cf_ok:
                mono_both_correct += 1
            elif m_base_ok and not m_cf_ok:
                mono_base_ok_cf_fail += 1
            elif not m_base_ok and m_cf_ok:
                mono_base_fail_cf_ok += 1
            else:
                mono_both_fail += 1

            # Micro-Decision DAG の推論。
            if simulated:
                # 1 組が正しい確率を 0.992 (誤適用率の期待値 0.8%) に設定する。実測ではない。
                is_dag_pair_correct = rng.random() < 0.992
                d_base_ok = is_dag_pair_correct or (rng.random() < 0.8)
                d_cf_ok = is_dag_pair_correct

                # 最優先例外に引っかかる場合は、1〜2 ステップで即座に打ち切る (Short-circuit)。
                steps = float(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
                # 1 ステップあたり約 12.5ms と、スケジューラの 0.02ms を足す。
                latency_ms = steps * 12.5 + rng.normal(0.5, 0.2)

            else:
                # 基準側と CF 側を別々に計測し、1 回あたりの平均を組の値とする。
                base_res, base_ms = self._timed_execute(
                    dag_executor, suite.dag_definition, pair.base_state
                )
                cf_res, cf_ms = self._timed_execute(
                    dag_executor, suite.dag_definition, pair.cf_state
                )
                d_base_ok = base_res.decision == pair.expected_base
                d_cf_ok = cf_res.decision == pair.expected_cf
                for res, expected in (
                    (base_res, pair.expected_base),
                    (cf_res, pair.expected_cf),
                ):
                    node_scores = score_node_choices(
                        suite.dag_definition,
                        getattr(res, "execution_path", ()),
                        expected,
                    )
                    for node_id, is_correct in node_scores.items():
                        node_reached[node_id] = node_reached.get(node_id, 0) + 1
                        node_correct[node_id] = node_correct.get(node_id, 0) + int(
                            is_correct
                        )
                steps = (base_res.steps_count + cf_res.steps_count) / 2
                latency_ms = (base_ms + cf_ms) / 2

            steps_list.append(steps)
            latencies.append(latency_ms)

            if d_base_ok:
                dag_base_correct += 1
            if d_cf_ok:
                dag_cf_correct += 1

            if d_base_ok and d_cf_ok:
                dag_both_correct += 1
            elif d_base_ok and not d_cf_ok:
                dag_base_ok_cf_fail += 1
            elif not d_base_ok and d_cf_ok:
                dag_base_fail_cf_ok += 1
            else:
                dag_both_fail += 1

        mono_base_acc = mono_base_correct / n
        mono_cf_acc = mono_cf_correct / n
        mono_pair_cons = mono_both_correct / n
        mono_misapp = 1.0 - mono_pair_cons

        dag_base_acc = dag_base_correct / n
        dag_cf_acc = dag_cf_correct / n
        dag_pair_cons = dag_both_correct / n
        dag_misapp = 1.0 - dag_pair_cons

        mono_conf = {
            "both_correct": mono_both_correct,
            "exception_miss": mono_base_ok_cf_fail,
            "inverted_error": mono_base_fail_cf_ok,
            "both_wrong": mono_both_fail,
        }
        dag_conf = {
            "both_correct": dag_both_correct,
            "exception_miss": dag_base_ok_cf_fail,
            "inverted_error": dag_base_fail_cf_ok,
            "both_wrong": dag_both_fail,
        }

        return CounterfactualDomainResult(
            domain=suite.domain,
            total_pairs=n,
            monolithic_base_accuracy=mono_base_acc,
            monolithic_cf_accuracy=mono_cf_acc,
            monolithic_pair_consistency=mono_pair_cons,
            monolithic_misapplication_rate=mono_misapp,
            dag_base_accuracy=dag_base_acc,
            dag_cf_accuracy=dag_cf_acc,
            dag_pair_consistency=dag_pair_cons,
            dag_misapplication_rate=dag_misapp,
            dag_avg_steps=float(np.mean(steps_list)),
            dag_avg_latency_ms=float(np.mean(latencies)),
            monolithic_confusion=mono_conf,
            dag_confusion=dag_conf,
            dag_node_accuracy={
                node_id: {
                    "reached": reached,
                    "correct": node_correct[node_id],
                    "accuracy": node_correct[node_id] / reached,
                }
                for node_id, reached in node_reached.items()
            }
            or None,
        )

    def evaluate_directory(
        self,
        contrast_dir: str | Path,
        simulated: bool = True,
        dag_executor: Any = None,
    ) -> CounterfactualSuiteResult:
        """指定ディレクトリ内の全対照スイート JSON を一括評価する。

        Args:
            contrast_dir (str | Path): 対照セット JSON 格納ディレクトリ。
            simulated (bool): シミュレーション推論フラグ。
            dag_executor (Any): 外部ランタイムまたは DAG 実行器。

        Returns:
            CounterfactualSuiteResult: 総合評価結果。
        """
        dir_path = Path(contrast_dir)
        json_files = sorted(dir_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"対照セット JSON が見つかりません: {dir_path}")

        domain_results: dict[str, CounterfactualDomainResult] = {}
        total_pairs = 0
        total_mono_both = 0
        total_dag_both = 0
        total_latencies: list[float] = []

        overall_mono_conf = {
            "both_correct": 0,
            "exception_miss": 0,
            "inverted_error": 0,
            "both_wrong": 0,
        }
        overall_dag_conf = {
            "both_correct": 0,
            "exception_miss": 0,
            "inverted_error": 0,
            "both_wrong": 0,
        }

        print(
            f"=== 反事実対照テスト (Contrast Sets) 評価開始: {len(json_files)} ドメイン ==="
        )
        for jf in json_files:
            suite = ContrastSetSuite.load_json(jf)
            res = self.evaluate_suite(
                suite, simulated=simulated, dag_executor=dag_executor
            )
            domain_results[res.domain] = res
            total_pairs += res.total_pairs
            total_mono_both += round(res.monolithic_pair_consistency * res.total_pairs)
            total_dag_both += round(res.dag_pair_consistency * res.total_pairs)
            total_latencies.append(res.dag_avg_latency_ms)

            if res.monolithic_confusion:
                for k in overall_mono_conf:
                    overall_mono_conf[k] += res.monolithic_confusion.get(k, 0)
            if res.dag_confusion:
                for k in overall_dag_conf:
                    overall_dag_conf[k] += res.dag_confusion.get(k, 0)

            print(
                f"- ドメイン `{res.domain}` (N={res.total_pairs}): "
                f"単一パス誤適用率={res.monolithic_misapplication_rate * 100:.2f}% -> "
                f"DAG誤適用率={res.dag_misapplication_rate * 100:.2f}% "
                f"(平均ステップ={res.dag_avg_steps:.1f}, 遅延={res.dag_avg_latency_ms:.2f}ms)"
            )

        overall_mono_misapp = (
            1.0 - (total_mono_both / total_pairs) if total_pairs > 0 else 0.0
        )
        overall_dag_pair_cons = (
            (total_dag_both / total_pairs) if total_pairs > 0 else 0.0
        )
        overall_dag_misapp = 1.0 - overall_dag_pair_cons
        overall_lat = float(np.mean(total_latencies)) if total_latencies else 0.0

        upper_95 = misapplication_upper_bound(total_pairs - total_dag_both, total_pairs)
        # Exit Criteria は、誤適用率の片側 95% 上限が 2.0% 未満で、遅延が 40.0ms 以下であること。
        criteria_met = (upper_95 < TARGET_MISAPPLICATION_RATE) and (overall_lat <= 40.0)
        required_pairs = required_pairs_for_target()
        print(
            f"- 総合 (N={total_pairs}): DAG誤適用率の片側95%上限={upper_95 * 100:.2f}% "
            f"(2%未満の判定には誤り0件で{required_pairs}組以上が必要)"
        )
        is_minimum_line_only = is_minimum_line_only_for(
            total_pairs - total_dag_both, total_pairs
        )
        if is_minimum_line_only:
            print(
                "  注記: 上限が 2% 以上のため、致命的な誤りを落とす最低ラインとしてのみ有効。"
            )

        return CounterfactualSuiteResult(
            domain_results=domain_results,
            overall_total_pairs=total_pairs,
            overall_monolithic_misapplication_rate=overall_mono_misapp,
            overall_dag_misapplication_rate=overall_dag_misapp,
            overall_dag_pair_consistency=overall_dag_pair_cons,
            overall_dag_avg_latency_ms=overall_lat,
            exit_criteria_met=criteria_met,
            overall_monolithic_confusion=overall_mono_conf,
            overall_dag_confusion=overall_dag_conf,
            dag_misapplication_upper_95=upper_95,
            required_pairs_for_target=required_pairs,
            is_minimum_line_only=is_minimum_line_only,
        )
