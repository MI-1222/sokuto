"""E2E パリティのフィクスチャ生成における、バッチの組み方とルーティング判定のテスト。"""

import copy
import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime as ort
import pytest
from transformers import PreTrainedTokenizerFast

from contract import CalibrationConfig
from export import generate_parity_fixtures as fixtures_module
from export.generate_parity_fixtures import (
    EncodedQuestion,
    build_request_batch,
    generate_all_fixtures,
    main,
    run_inference_for_request,
    server_chunk_limit,
)

OP_TOKEN_ID = 99
"""代用トークナイザーが `[OP]` に割り当てるトークン ID。"""

PAD_TOKEN_ID = 7
"""代用トークナイザーのパディング ID。系列長をそろえるための ID (3) と区別できる値。"""

V1_INPUT_NAMES = ("input_ids", "attention_mask", "op_indices")
"""契約 v1 のグラフの入力名。"""

V2_INPUT_NAMES = (*V1_INPUT_NAMES, "question_type")
"""契約 v2 のグラフの入力名。"""

RELATIVE_DATE_PATTERN = re.compile(
    r"\b(?:today|yesterday|tomorrow|[0-9]+\s*days?\s*(?:ago|later))\b"
    r"|(?<![の0-9])[0-9]+\s*(?:日前|日まえ|日後)"
    r"|一昨日|おととい|昨日|きのう|今日|きょう|明日|あした|明後日|あさって",
    re.IGNORECASE,
)
"""サーバーが日付を注記する表現。

「の」に続く「N日前」「N日後」は、起点が基準時刻でないとみなされ、注記されないため除く。
"""


class FakeTokenizer:
    """1 文字を 1 トークン以上に、`[OP]` を 1 トークンにする代用トークナイザー。

    「あ」は `tokens_per_wide_char` 個のトークンにする。文字数とトークン数が違う入力を作れる。
    """

    cls_token_id = None
    sep_token_id = None

    def __init__(
        self, vocab: dict[str, int] | None = None, tokens_per_wide_char: int = 1
    ) -> None:
        self.vocab = {"<pad>": PAD_TOKEN_ID} if vocab is None else vocab
        self.tokens_per_wide_char = tokens_per_wide_char
        # サーバーは設定の値ではなく語彙を見るため、食い違う値を置く。
        self.pad_token_id = 55

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """`[OP]` を `OP_TOKEN_ID` に、ほかの文字を 1 にする。"""
        ids: list[int] = []
        for index, segment in enumerate(text.split("[OP]")):
            if index:
                ids.append(OP_TOKEN_ID)
            extra = segment.count("あ") * (self.tokens_per_wide_char - 1)
            ids.extend([1] * (len(segment) + extra))
        return ids

    def get_vocab(self) -> dict[str, int]:
        """語彙を返す。"""
        return self.vocab

    def convert_tokens_to_ids(self, token: str) -> int:
        """`[OP]` のトークン ID を返す。"""
        return OP_TOKEN_ID


class FakeInput:
    """推論セッションの入力の宣言。"""

    def __init__(self, name: str) -> None:
        self.name = name


class FakeSession:
    """渡された入力を記録して、ロジットを返す代用の推論セッション。

    ロジットを指定しない場合は、`100 * 呼び出し番号 + 10 * 行 + 候補` を返す。
    """

    def __init__(
        self,
        logits: list[float] | None = None,
        input_names: tuple[str, ...] = V2_INPUT_NAMES,
    ) -> None:
        self.logits = logits
        self.input_names = input_names
        self.feeds: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[FakeInput]:
        """グラフの入力の宣言を返す。"""
        return [FakeInput(name) for name in self.input_names]

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        """入力の名前を ONNX Runtime と同じように検査して、ロジットを返す。"""
        assert set(inputs) == set(self.input_names)
        call_index = len(self.feeds)
        self.feeds.append(dict(inputs))
        if self.logits is not None:
            return [np.array([self.logits], dtype=np.float32)]
        num_rows, num_options = inputs["op_indices"].shape
        rows = np.arange(num_rows, dtype=np.float32)[:, None]
        options = np.arange(num_options, dtype=np.float32)[None, :]
        return [100.0 * call_index + 10.0 * rows + options]


def run_request(
    session: FakeSession,
    questions: dict[str, dict[str, Any]],
    state: str = "本文。",
    gating_config: dict[str, Any] | None = None,
    tokenizer: FakeTokenizer | None = None,
) -> dict[str, dict[str, Any]]:
    """代用のセッションとトークナイザーで、1 リクエスト分の期待値を作る。"""
    return run_inference_for_request(
        session=cast(ort.InferenceSession, session),
        tokenizer=cast(PreTrainedTokenizerFast, tokenizer or FakeTokenizer()),
        op_token_id=OP_TOKEN_ID,
        state=state,
        questions=questions,
        calib_config=CalibrationConfig(),
        gating_config=gating_config,
    )


def run_with_logits(
    question_type: str,
    criteria: dict[str, str] | list[str],
    logits: list[float],
    gating_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """指定したロジットを返すセッションで、1 問の期待値を作る。"""
    question = {"type": question_type, "instructions": "判定せよ。"}
    question["criteria"] = criteria
    answers = run_request(
        FakeSession(logits=logits), {"q": question}, gating_config=gating_config
    )
    return answers["q"]


def noul_question(
    instructions: str = "言明「晴れ」の真偽を判定せよ。",
) -> dict[str, Any]:
    """Noul の質問定義を作る。"""
    return {"type": "noul", "instructions": instructions}


def score_question() -> dict[str, Any]:
    """3 段階の Score の質問定義を作る。"""
    return {
        "type": "score",
        "instructions": "評価せよ。",
        "criteria": ["低", "中", "高"],
    }


def choice_question() -> dict[str, Any]:
    """4 候補の Choice の質問定義を作る。"""
    return {
        "type": "choice",
        "instructions": "分類せよ。",
        "criteria": {"a": "A", "b": "B", "c": "C", "d": "D"},
    }


def mixed_questions() -> dict[str, dict[str, Any]]:
    """型の番号が行の位置と違う順 (Noul、Score、Choice) の質問群を作る。"""
    return {
        "q_noul": noul_question(),
        "q_score": score_question(),
        "q_choice": choice_question(),
    }


def encoded(question_type: str, input_ids: list[int], op_indices: list[int]) -> Any:
    """トークナイズ済みの 1 問を作る。"""
    return EncodedQuestion(
        question_type=question_type,
        input_ids=input_ids,
        op_indices=op_indices,
        option_keys=[str(i) for i in range(len(op_indices))],
    )


@pytest.mark.parametrize(
    ("num_state_tokens", "expected"),
    [(0, 16), (512, 16), (513, 4), (1536, 4), (1537, 2), (8000, 2)],
    ids=["empty", "short-max", "long-min", "long-max", "very-long-min", "huge"],
)
def test_server_chunk_limit_lowers_for_long_state(
    num_state_tokens: int, expected: int
) -> None:
    """1 回にまとめる質問数は、State のトークン数が閾値を超えると下がる。"""
    assert server_chunk_limit(num_state_tokens) == expected


def test_build_request_batch_pads_rows_then_aligns_length() -> None:
    """最長の行まではパディングの ID で、4 の倍数までは ID 3 で埋める。"""
    batch = build_request_batch(
        [
            encoded("choice", [10, 99, 11, 99, 12], [1, 3]),
            encoded("noul", [20, 99], [1]),
            encoded("score", [99, 99, 99], [0, 1, 2]),
        ],
        pad_token_id=PAD_TOKEN_ID,
        include_question_type=True,
    )

    assert set(batch) == set(V2_INPUT_NAMES)
    np.testing.assert_array_equal(
        batch["input_ids"],
        [
            [10, 99, 11, 99, 12, 3, 3, 3],
            [20, 99, 7, 7, 7, 3, 3, 3],
            [99, 99, 99, 7, 7, 3, 3, 3],
        ],
    )
    np.testing.assert_array_equal(
        batch["attention_mask"],
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
        ],
    )
    np.testing.assert_array_equal(
        batch["op_indices"], [[1, 3, -1], [1, -1, -1], [0, 1, 2]]
    )
    np.testing.assert_array_equal(batch["question_type"], [0, 2, 1])
    assert all(array.dtype == np.int64 for array in batch.values())


def test_build_request_batch_keeps_aligned_length() -> None:
    """最長の行が 4 の倍数の場合は、長さを変えない。"""
    batch = build_request_batch(
        [encoded("noul", [99, 99, 1, 1], [0, 1])],
        pad_token_id=PAD_TOKEN_ID,
        include_question_type=True,
    )

    np.testing.assert_array_equal(batch["input_ids"], [[99, 99, 1, 1]])
    np.testing.assert_array_equal(batch["attention_mask"], [[1, 1, 1, 1]])


def test_build_request_batch_omits_question_type_for_v1() -> None:
    """型の入力を持たないモデル向けには、`question_type` を作らない。"""
    batch = build_request_batch(
        [encoded("choice", [99, 99], [0, 1])],
        pad_token_id=PAD_TOKEN_ID,
        include_question_type=False,
    )

    assert set(batch) == set(V1_INPUT_NAMES)


@pytest.mark.parametrize(
    ("rows", "message"),
    [([], "質問がありません"), ([encoded("rank", [99], [0])], "未知の質問タイプ")],
    ids=["empty", "unknown-type"],
)
def test_build_request_batch_rejects_invalid_rows(
    rows: list[EncodedQuestion], message: str
) -> None:
    """行が無い場合と、型の番号が無い型は受け付けない。"""
    with pytest.raises(ValueError, match=message):
        build_request_batch(rows, PAD_TOKEN_ID, include_question_type=True)


def test_request_runs_all_questions_in_one_aligned_batch() -> None:
    """同じリクエストの質問は、型の番号を付けた 1 つのバッチで推論する。"""
    session = FakeSession()
    run_request(session, mixed_questions())

    assert len(session.feeds) == 1
    feed = session.feeds[0]
    np.testing.assert_array_equal(feed["question_type"], [2, 1, 0])
    num_rows, seq_len = feed["input_ids"].shape
    assert num_rows == 3
    assert seq_len % 4 == 0
    assert (feed["op_indices"] != -1).sum(axis=1).tolist() == [2, 3, 4]
    for row in range(num_rows):
        positions = feed["op_indices"][row][feed["op_indices"][row] != -1]
        assert (feed["input_ids"][row][positions] == OP_TOKEN_ID).all()


@pytest.mark.parametrize(
    ("vocab", "expected"),
    [
        ({"<pad>": 7, "[PAD]": 9}, 7),
        ({"[PAD]": 9}, 9),
        ({}, 0),
    ],
    ids=["angle-first", "bracket", "missing"],
)
def test_request_pads_rows_with_pad_id_from_vocab(
    vocab: dict[str, int], expected: int
) -> None:
    """最長の行までは、語彙の `<pad>`、`[PAD]` の順に調べた ID で埋め、無ければ 0 にする。"""
    session = FakeSession()
    run_request(session, mixed_questions(), tokenizer=FakeTokenizer(vocab=vocab))

    feed = session.feeds[0]
    lengths = feed["attention_mask"].sum(axis=1)
    longest = int(lengths.max())
    assert (lengths < longest).any()
    for row, length in enumerate(lengths.tolist()):
        assert (feed["input_ids"][row, length:longest] == expected).all()


def test_request_omits_question_type_for_v1_model() -> None:
    """グラフに `question_type` が無いモデルには、型を渡さない。"""
    session = FakeSession(input_names=V1_INPUT_NAMES)
    run_request(session, mixed_questions())

    assert set(session.feeds[0]) == set(V1_INPUT_NAMES)


def test_request_takes_each_rows_own_logits() -> None:
    """各質問は、自分の行の有効な候補のロジットから期待値を作る。"""
    answers = run_request(FakeSession(), mixed_questions())

    assert list(answers) == ["q_noul", "q_score", "q_choice"]
    assert answers["q_noul"]["logits"] == [0.0, 1.0]
    assert answers["q_score"]["logits"] == [10.0, 11.0, 12.0]
    assert answers["q_choice"]["logits"] == [20.0, 21.0, 22.0, 23.0]
    assert answers["q_noul"]["noul"] < 0.5
    assert answers["q_score"]["score"] > 1.0
    assert answers["q_choice"]["choice"] == "d"


@pytest.mark.parametrize(
    ("state_length", "num_questions", "expected_sizes"),
    [
        (3, 16, [16]),
        (3, 17, [16, 1]),
        (512, 5, [5]),
        (513, 5, [4, 1]),
        (1537, 3, [2, 1]),
    ],
    ids=["limit", "over-limit", "threshold", "long-state", "very-long-state"],
)
def test_request_splits_batches_like_server(
    state_length: int, num_questions: int, expected_sizes: list[int]
) -> None:
    """質問が上限を超える場合は、サーバーと同じ件数ずつに分けて推論する。"""
    session = FakeSession()
    questions = {f"q{i:02d}": noul_question() for i in range(num_questions)}
    answers = run_request(session, questions, state="あ" * state_length)

    assert [feed["input_ids"].shape[0] for feed in session.feeds] == expected_sizes
    assert list(answers) == list(questions)
    expected_logits = [
        [100.0 * call + 10.0 * row, 100.0 * call + 10.0 * row + 1.0]
        for call, size in enumerate(expected_sizes)
        for row in range(size)
    ]
    assert [answer["logits"] for answer in answers.values()] == expected_logits


def test_request_splits_by_state_tokens_not_characters() -> None:
    """分割の判定には、State の文字数ではなくトークン数を使う。"""
    session = FakeSession()
    questions = {f"q{i}": noul_question() for i in range(5)}
    # 300 文字が 600 トークンになる。
    run_request(
        session,
        questions,
        state="あ" * 300,
        tokenizer=FakeTokenizer(tokens_per_wide_char=2),
    )

    assert [feed["input_ids"].shape[0] for feed in session.feeds] == [4, 1]


def test_request_pads_each_chunk_separately() -> None:
    """分けたバッチは、そのバッチに入る質問だけから系列長と候補数を決める。"""
    session = FakeSession()
    long_choice = choice_question()
    long_choice["instructions"] = "分類せよ。" * 20
    questions = {"q00": long_choice}
    questions.update({f"q{i:02d}": noul_question() for i in range(1, 17)})
    run_request(session, questions)

    first, second = session.feeds
    alone = FakeSession()
    run_request(alone, {"q16": noul_question()})
    assert first["op_indices"].shape == (16, 4)
    assert second["op_indices"].shape == (1, 2)
    assert second["input_ids"].shape[1] < first["input_ids"].shape[1]
    for name, array in alone.feeds[0].items():
        np.testing.assert_array_equal(second[name], array, err_msg=name)


def test_request_rejects_unknown_question_type() -> None:
    """未知の型の質問は受け付けない。"""
    with pytest.raises(ValueError, match="未知の質問タイプ"):
        run_request(FakeSession(), {"q": {"type": "rank", "instructions": "並べよ。"}})


def test_all_fixtures_include_mixed_type_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """3 つの型が混ざるリクエストで、どの型も型の番号と違う行に置いたケースがある。"""
    (tmp_path / "model.onnx").touch()
    (tmp_path / "tokenizer.json").touch()
    session = FakeSession()
    monkeypatch.setattr(
        fixtures_module.ort, "InferenceSession", lambda *args, **kwargs: session
    )
    monkeypatch.setattr(
        fixtures_module.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    monkeypatch.setattr(fixtures_module, "PreTrainedTokenizerFast", FakeTokenizer)

    fixtures = generate_all_fixtures(tmp_path)

    # 1 ケースが 1 回の推論になり、型の番号は質問の順に並ぶ。
    assert len(session.feeds) == fixtures["num_cases"]
    type_ids = {"choice": 0, "score": 1, "noul": 2}
    for case, feed in zip(fixtures["cases"], session.feeds, strict=True):
        expected_types = [type_ids[q["type"]] for q in case["questions"].values()]
        assert feed["question_type"].tolist() == expected_types, case["id"]
        assert list(case["expected"]["answers"]) == list(case["questions"]), case["id"]
        assert feed["input_ids"].shape[1] % 4 == 0, case["id"]

    shifted_types = {
        type_id
        for feed in session.feeds
        if set(feed["question_type"].tolist()) == {0, 1, 2}
        for row, type_id in enumerate(feed["question_type"].tolist())
        if row != type_id
    }
    assert shifted_types == {0, 1, 2}


def test_all_fixtures_avoid_relative_date_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """State と指示文に、サーバーが日付を注記する表現を含むケースは無い。"""
    # 判定の表現が、注記される入力を拾い、注記されない入力を拾わないことを先に確かめる。
    for annotated in (
        "昨日届いた。",
        "締め日は明日だ。",
        "注文は3日前だ。",
        "3 days ago",
    ):
        assert RELATIVE_DATE_PATTERN.search(annotated), annotated
    assert not RELATIVE_DATE_PATTERN.search("月末の10日前までに申請する。")

    (tmp_path / "model.onnx").touch()
    (tmp_path / "tokenizer.json").touch()
    monkeypatch.setattr(
        fixtures_module.ort, "InferenceSession", lambda *args, **kwargs: FakeSession()
    )
    monkeypatch.setattr(
        fixtures_module.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    monkeypatch.setattr(fixtures_module, "PreTrainedTokenizerFast", FakeTokenizer)

    fixtures = generate_all_fixtures(tmp_path)

    found = [
        (case["id"], text)
        for case in fixtures["cases"]
        for text in [
            case["state"],
            *[q["instructions"] for q in case["questions"].values()],
        ]
        if RELATIVE_DATE_PATTERN.search(text)
    ]
    assert found == []


def test_score_route_ignores_top_margin_guard() -> None:
    """上位 2 段階が拮抗しても、確信度が高い Score は自動実行になる。"""
    # 確率は (約 0.00002, 0.498, 0.502) で、分散の確信度は高く、マージンは小さい。
    answer = run_with_logits("score", ["低", "中", "高"], [-10.0, 0.0, 0.008])

    gating = answer["gating"]
    assert gating["confidence"] >= 0.70
    assert gating["top_margin"] < 0.15
    assert gating["route"] == "auto_execute"
    assert gating["degradation_reason"] is None


def test_choice_route_keeps_top_margin_guard() -> None:
    """Choice は、確信度の下限を満たしても、拮抗していれば自動実行にしない。"""
    # 拮抗した候補の確信度はほぼ 0 になるため、下限を 0 にしてマージン検査だけを効かせる。
    answer = run_with_logits(
        "choice",
        {"a": "A", "b": "B"},
        [0.0, 0.008],
        gating_config={"high_threshold": 0.0, "low_threshold": 0.0},
    )

    assert answer["gating"]["top_margin"] < 0.15
    assert answer["gating"]["route"] == "confirm_or_escalate"


def patch_fixture_runtime(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> FakeSession:
    """モデルの読み込みを代用に差し替えて、使うセッションを返す。"""
    (model_dir / "model.onnx").touch()
    (model_dir / "tokenizer.json").touch()
    session = FakeSession()
    monkeypatch.setattr(
        fixtures_module.ort, "InferenceSession", lambda *args, **kwargs: session
    )
    monkeypatch.setattr(
        fixtures_module.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: FakeTokenizer(),
    )
    monkeypatch.setattr(fixtures_module, "PreTrainedTokenizerFast", FakeTokenizer)
    return session


def test_all_fixtures_use_given_scenarios_without_changing_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """指定したケースだけを質問 ID と候補キーの順に整えて使い、渡した値は変えない。"""
    session = patch_fixture_runtime(monkeypatch, tmp_path)
    scenarios = [
        {
            "id": "custom",
            "state": "本文。",
            "questions": {
                "q_b": noul_question(),
                "q_a": {
                    "type": "choice",
                    "instructions": "分類せよ。",
                    "criteria": {"y": "Y", "x": "X"},
                },
            },
            "gating": {"high_threshold": 0.9},
        }
    ]
    original = copy.deepcopy(scenarios)

    fixtures = generate_all_fixtures(tmp_path, scenarios=scenarios)

    assert scenarios == original
    assert list(scenarios[0]["questions"]) == ["q_b", "q_a"]
    assert list(scenarios[0]["questions"]["q_a"]["criteria"]) == ["y", "x"]
    assert fixtures["num_cases"] == 1
    (case,) = fixtures["cases"]
    assert case["id"] == "custom"
    assert case["gating_config"] == {"high_threshold": 0.9}
    assert list(case["questions"]) == ["q_a", "q_b"]
    assert list(case["questions"]["q_a"]["criteria"]) == ["x", "y"]
    assert list(case["expected"]["answers"]) == ["q_a", "q_b"]
    assert len(session.feeds) == 1


def test_all_fixtures_reject_empty_scenarios(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """空のケースの指定は、標準のケースに置き換えずに拒否する。"""
    patch_fixture_runtime(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="ケースがありません"):
        generate_all_fixtures(tmp_path, scenarios=[])


@pytest.mark.parametrize("missing", ["model.onnx", "tokenizer.json"])
def test_main_exits_with_code_2_when_model_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    """モデルかトークナイザーが無い場合は、出力を作らずに、終了コード 2 で終了する。"""
    for name in ("model.onnx", "tokenizer.json"):
        if name != missing:
            (tmp_path / name).write_bytes(b"")
    output = tmp_path / "out" / "fixtures.json"

    with pytest.raises(SystemExit) as exit_info:
        main(["--model-dir", str(tmp_path), "--output", str(output)])

    assert exit_info.value.code == 2
    assert missing in capsys.readouterr().err
    assert not output.parent.exists()
