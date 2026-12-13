"""動的 INT8 のバッチ間のずれを測るための、正解ラベル付きの質問セット。

1 つの State に Choice、Score、Noul を交互に 8 問載せる。
`eval.harness.collect_model_outputs.group_items` は連続し、かつ State が同一の質問を順にまとめるため、
バッチサイズ 2 から 8 のどれでも、型が混ざったバッチができる。

正解ラベルは、ずれの測定で ECE の差を出すためのもので、モデルの品質評価には使わない。
質問の文面と選択肢は全 State で共通とし、State だけを変える。
"""

from __future__ import annotations

from dataclasses import dataclass

from eval.harness.collect_model_outputs import EvalItem

QUESTIONS_PER_STATE = 8
"""1 つの State に載せる質問数。バッチサイズの上限 (8) と一致させる。"""

CATEGORY_QUESTION = {
    "type": "choice",
    "instructions": "問い合わせの分類として最も適切なものを選べ。",
    "criteria": {
        "billing": "請求や支払いに関する問い合わせ",
        "shipping": "配送や納期に関する問い合わせ",
        "product": "商品の仕様や不具合に関する問い合わせ",
        "account": "アカウントやログインに関する問い合わせ",
    },
}
URGENCY_QUESTION = {
    "type": "choice",
    "instructions": "対応の緊急度として最も適切なものを選べ。",
    "criteria": {
        "immediate": "直ちに対応が必要",
        "today": "当日中の対応が望ましい",
        "this_week": "週内の対応でよい",
        "none": "急ぎの対応は不要",
    },
}
TONE_QUESTION = {
    "type": "choice",
    "instructions": "顧客の感情として最も適切なものを選べ。",
    "criteria": {
        "angry": "怒りや強い不満",
        "anxious": "不安や困惑",
        "neutral": "事務的で感情が読み取れない",
        "satisfied": "満足や感謝",
    },
}
DISSATISFACTION_QUESTION = {
    "type": "score",
    "instructions": "顧客の不満の強さを評価せよ。",
    "criteria": [
        "不満なし",
        "わずかに不満",
        "ある程度の不満",
        "強い不満",
        "極めて強い不満",
    ],
}
SPECIFICITY_QUESTION = {
    "type": "score",
    "instructions": "問い合わせの内容の具体性を評価せよ。",
    "criteria": [
        "内容がほぼ不明",
        "状況は分かるが詳細が不足",
        "必要な情報が揃っている",
    ],
}
REFUND_QUESTION = {"type": "noul", "instructions": "顧客は返金を求めているか。"}
PERSONAL_QUESTION = {
    "type": "noul",
    "instructions": "文中に、氏名や電話番号などの個人情報が含まれているか。",
}
DEADLINE_QUESTION = {
    "type": "noul",
    "instructions": "対応の期限が文中で明示されているか。",
}


@dataclass(frozen=True)
class _StateCase:
    """1 つの State と、その 8 問の正解。

    Attributes:
        state (str): 問い合わせの本文。
        category (str): `CATEGORY_QUESTION` の正解。
        urgency (str): `URGENCY_QUESTION` の正解。
        tone (str): `TONE_QUESTION` の正解。
        dissatisfaction (int): `DISSATISFACTION_QUESTION` の正解の添字。
        specificity (int): `SPECIFICITY_QUESTION` の正解の添字。
        refund (bool): `REFUND_QUESTION` の正解。
        personal (bool): `PERSONAL_QUESTION` の正解。
        deadline (bool): `DEADLINE_QUESTION` の正解。
    """

    state: str
    category: str
    urgency: str
    tone: str
    dissatisfaction: int
    specificity: int
    refund: bool
    personal: bool
    deadline: bool


# 1 件を 1 行で読めるように、この表だけは整形の対象から外す。
# fmt: off
_CASES: tuple[_StateCase, ...] = (
    _StateCase(
        "先月の請求額が、契約したプランの金額より 3,000 円高くなっています。明細を確認のうえ、差額を返金してください。明日までに回答をお願いします。",
        "billing", "today", "angry", 3, 2, True, False, True,
    ),
    _StateCase(
        "注文した商品が予定日を過ぎても届きません。追跡番号は 1234-5678 で、3 日前から配送中のままです。",
        "shipping", "today", "anxious", 2, 2, False, False, False,
    ),
    _StateCase(
        "ログインしようとするとパスワードが違うと表示されます。再設定のメールも届きません。山田太郎、090-1234-5678 です。",
        "account", "today", "anxious", 2, 2, False, True, False,
    ),
    _StateCase(
        "届いたヘッドホンの右側から音が出ません。購入から 2 週間です。交換か返金をお願いします。",
        "product", "this_week", "angry", 3, 2, True, False, False,
    ),
    _StateCase(
        "迅速に対応していただき、ありがとうございました。おかげさまで問題なく使えています。",
        "product", "none", "satisfied", 0, 1, False, False, False,
    ),
    _StateCase(
        "お世話になっております。請求書の宛名を、法人名に変更したいのですが、手続きを教えてください。",
        "billing", "this_week", "neutral", 0, 1, False, False, False,
    ),
    _StateCase(
        "何度連絡しても返事がありません。いい加減にしてください。今すぐ担当者から電話をください。",
        "account", "immediate", "angry", 4, 0, False, False, True,
    ),
    _StateCase(
        "届いた荷物の箱がつぶれていましたが、中身は無事でした。次回から梱包を少し丁寧にしていただけると助かります。",
        "shipping", "none", "neutral", 1, 2, False, False, False,
    ),
    _StateCase(
        "二重に課金されています。カード会社の明細に同じ金額が 2 件あります。今週中に取り消してください。",
        "billing", "immediate", "angry", 4, 2, True, False, True,
    ),
    _StateCase(
        "商品の保証期間は何年ですか。購入を検討していて、念のため知りたいです。",
        "product", "none", "neutral", 0, 1, False, False, False,
    ),
    _StateCase(
        "配送先の住所を間違えて登録してしまいました。注文番号 A-9981 の配送先を、東京都港区の新しい住所へ変更できますか。",
        "shipping", "immediate", "anxious", 1, 2, False, False, False,
    ),
    _StateCase(
        "アカウントを退会したいのですが、メニューのどこにも見当たりません。方法を教えてください。",
        "account", "this_week", "neutral", 0, 1, False, False, False,
    ),
    _StateCase(
        "どうなっているのか分かりません。とにかく困っています。",
        "account", "today", "anxious", 2, 0, False, False, False,
    ),
    _StateCase(
        "商品が説明と違いました。サイズが 2 回り小さく、着られません。返品して全額を返してほしいです。担当は鈴木様でした。",
        "product", "this_week", "angry", 3, 2, True, True, False,
    ),
    _StateCase(
        "年会費の請求が来ましたが、解約したはずです。解約の手続きを済ませた日付は 5 月 12 日です。",
        "billing", "today", "anxious", 3, 2, True, False, False,
    ),
    _StateCase(
        "到着が遅れた件は、事情を伺い納得しました。丁寧なご連絡に感謝しています。特に対応は不要です。",
        "shipping", "none", "satisfied", 0, 1, False, False, False,
    ),
)
# fmt: on


def build_drift_items() -> list[EvalItem]:
    """バッチ間のずれの測定に使う質問を、State ごとにまとめて作る。

    State ごとに、Choice、Score、Noul、Choice、Score、Noul、Choice、Noul の順に並べる。
    先頭から何問ずつ区切っても、2 問以上の組には型が混ざる。

    Returns:
        list[EvalItem]: 記載順の評価項目。`id` は `s<State の番号>-q<質問の番号>`。
            `label` は正解で、型ごとに `metrics` が期待する形式 (Choice は候補名、Score は添字、Noul は真偽値) とする。
    """
    items: list[EvalItem] = []
    for state_index, case in enumerate(_CASES):
        questions = (
            (CATEGORY_QUESTION, case.category),
            (DISSATISFACTION_QUESTION, case.dissatisfaction),
            (REFUND_QUESTION, case.refund),
            (URGENCY_QUESTION, case.urgency),
            (SPECIFICITY_QUESTION, case.specificity),
            (PERSONAL_QUESTION, case.personal),
            (TONE_QUESTION, case.tone),
            (DEADLINE_QUESTION, case.deadline),
        )
        for question_index, (question, label) in enumerate(questions):
            items.append(
                EvalItem(
                    item_id=f"s{state_index:02d}-q{question_index}",
                    state=case.state,
                    question=dict(question),
                    label=label,
                    meta={"state_index": state_index},
                )
            )
    return items
