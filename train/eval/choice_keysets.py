"""Choice の診断用評価で使う並列キーセット (識別子の表記形式別辞書) のモジュール。

Banking77-ja の 77 意図に対し、同一の意図集合を 5 種類の識別子形式へ写像する辞書を提供する。
説明文を欠落させた条件 (`none`、`half`) で、識別子の表記形式による精度差を測るために使う。

対応する形式は次の 5 種類である。

    - `snake_case`: 原典の英語スネークケース (`activate_my_card`)。
    - `camel_case`: 英語キャメルケース (`activateMyCard`)。
    - `ja_short`: 日本語の短い名前 (`カード有効化`)。
    - `abbrev`: 実務システム風の略号 (`act_crd`)。
    - `sequential`: 情報を持たない連番 (`cat_01`〜`cat_77`)。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

KEY_STYLES: tuple[str, ...] = (
    "snake_case",
    "camel_case",
    "ja_short",
    "abbrev",
    "sequential",
)
"""識別子の表記形式の一覧。"""

DEFAULT_KEY_STYLE = "snake_case"
"""識別子の表記形式の既定値。"""

DEFAULT_SEQ_PREFIX = "cat_"
"""連番形式の識別子に付ける接頭辞の既定値。"""

BANKING77_INTENTS: tuple[str, ...] = (
    "activate_my_card",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_swallowed",
    "getting_spare_card",
    "getting_virtual_card",
    "order_physical_card",
    "pin_blocked",
    "balance_not_updated_after_bank_transfer",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "failed_transfer",
    "pending_transfer",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity_for_transfer",
    "wrong_amount_sent",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "declined_card_payment",
    "direct_debit_payment_problem",
    "disposable_card_limits",
    "extra_charge_on_statement",
    "pending_card_payment",
    "refund_not_showing_up",
    "transaction_charged_twice",
    "unable_to_refund",
    "atm_support",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "declined_cash_withdrawal",
    "supported_cards_currencies_at_atm",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
    "contactless_not_working",
    "declined_transfer",
    "automatic_top_up",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "pending_top_up",
    "reverted_card_payment",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "verify_top_up",
    "change_pin",
    "compromised_card",
    "edit_personal_details",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "passcode_forgotten",
    "terminate_account",
    "verify_my_identity",
    "verify_source_of_funds",
    "why_verify_identity",
    "age_limit",
    "country_support",
    "visa_or_mastercard",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "fiat_currency_support",
    "pending_cash_withdrawal",
    "request_refund",
    "receiving_money",
    "transfer_fee_refund",
    "wrong_amount_refunded",
    "other_or_unsupported",
)
"""Banking77-ja の全 77 意図 (基準の `snake_case` 識別子、出現順)。"""

BANKING77_JA_SHORT_KEYS: dict[str, str] = {
    "activate_my_card": "カード有効化",
    "card_about_to_expire": "カード期限更新",
    "card_acceptance": "カード利用可否",
    "card_arrival": "カード配送状況",
    "card_delivery_estimate": "カード到着予定",
    "card_linking": "カード連携",
    "card_not_working": "カード動作不良",
    "card_swallowed": "カード吸い込み",
    "getting_spare_card": "予備カード発行",
    "getting_virtual_card": "仮想カード発行",
    "order_physical_card": "物理カード注文",
    "pin_blocked": "PINロック",
    "balance_not_updated_after_bank_transfer": "振込残高未反映",
    "beneficiary_not_allowed": "振込先指定不可",
    "cancel_transfer": "送金取消",
    "failed_transfer": "送金失敗",
    "pending_transfer": "送金保留中",
    "transfer_fee_charged": "送金手数料請求",
    "transfer_into_account": "口座振込案内",
    "transfer_not_received_by_recipient": "送金未着",
    "transfer_timing": "送金所要時間",
    "unable_to_verify_identity_for_transfer": "送金本人確認不可",
    "wrong_amount_sent": "送金額誤り",
    "card_payment_fee_charged": "決済手数料請求",
    "card_payment_not_recognised": "不明カード決済",
    "card_payment_wrong_exchange_rate": "決済為替レート誤り",
    "declined_card_payment": "カード決済拒否",
    "direct_debit_payment_problem": "口座引落トラブル",
    "disposable_card_limits": "使い捨てカード上限",
    "extra_charge_on_statement": "明細追加請求",
    "pending_card_payment": "カード決済保留",
    "refund_not_showing_up": "返金未反映",
    "transaction_charged_twice": "二重請求",
    "unable_to_refund": "返金不可",
    "atm_support": "ATM利用案内",
    "cash_withdrawal_charge": "ATM出金手数料",
    "cash_withdrawal_not_recognised": "不明ATM出金",
    "declined_cash_withdrawal": "ATM出金拒否",
    "supported_cards_currencies_at_atm": "ATM対応通貨・カード",
    "wrong_amount_of_cash_received": "ATM出金額誤り",
    "wrong_exchange_rate_for_cash_withdrawal": "ATM為替レート誤り",
    "contactless_not_working": "タッチ決済不良",
    "declined_transfer": "送金拒否",
    "automatic_top_up": "自動チャージ設定",
    "balance_not_updated_after_cheque_or_cash_deposit": "入金残高未反映",
    "pending_top_up": "チャージ保留中",
    "reverted_card_payment": "決済取消・差戻",
    "top_up_by_bank_transfer_charge": "振込チャージ手数料",
    "top_up_by_card_charge": "カードチャージ手数料",
    "top_up_by_cash_or_cheque": "現金・小切手入金",
    "top_up_failed": "チャージ失敗",
    "top_up_limits": "チャージ上限",
    "top_up_reverted": "チャージ取消",
    "verify_top_up": "チャージ確認",
    "change_pin": "PIN変更",
    "compromised_card": "カード情報漏洩",
    "edit_personal_details": "個人情報変更",
    "lost_or_stolen_card": "カード紛失盗難",
    "lost_or_stolen_phone": "端末紛失盗難",
    "passcode_forgotten": "パスコード忘れ",
    "terminate_account": "口座解約",
    "verify_my_identity": "本人確認手続き",
    "verify_source_of_funds": "資金源確認",
    "why_verify_identity": "本人確認理由",
    "age_limit": "年齢制限",
    "country_support": "対応国・地域",
    "visa_or_mastercard": "カードブランド",
    "exchange_charge": "両替手数料",
    "exchange_rate": "為替レート確認",
    "exchange_via_app": "アプリ内両替",
    "fiat_currency_support": "対応法定通貨",
    "pending_cash_withdrawal": "ATM出金保留",
    "request_refund": "返金請求",
    "receiving_money": "入金受取案内",
    "transfer_fee_refund": "送金手数料返金",
    "wrong_amount_refunded": "返金額誤り",
    "other_or_unsupported": "その他・該当なし",
}
"""Banking77-ja の 77 意図に対する日本語の短い名前 (`ja_short`)。"""

BANKING77_ABBREV_KEYS: dict[str, str] = {
    "activate_my_card": "act_crd",
    "card_about_to_expire": "crd_exp",
    "card_acceptance": "crd_acc",
    "card_arrival": "crd_arr",
    "card_delivery_estimate": "crd_del_est",
    "card_linking": "crd_lnk",
    "card_not_working": "crd_err",
    "card_swallowed": "crd_swl",
    "getting_spare_card": "spr_crd",
    "getting_virtual_card": "vrt_crd",
    "order_physical_card": "ord_phy_crd",
    "pin_blocked": "pin_blk",
    "balance_not_updated_after_bank_transfer": "bal_unupd_xfr",
    "beneficiary_not_allowed": "ben_blk",
    "cancel_transfer": "cncl_xfr",
    "failed_transfer": "fail_xfr",
    "pending_transfer": "pnd_xfr",
    "transfer_fee_charged": "xfr_fee",
    "transfer_into_account": "xfr_in_acct",
    "transfer_not_received_by_recipient": "xfr_unrcvd",
    "transfer_timing": "xfr_tmg",
    "unable_to_verify_identity_for_transfer": "xfr_id_fail",
    "wrong_amount_sent": "wrng_amt_xfr",
    "card_payment_fee_charged": "pmt_fee",
    "card_payment_not_recognised": "pmt_unrec",
    "card_payment_wrong_exchange_rate": "pmt_fx_err",
    "declined_card_payment": "dec_pmt",
    "direct_debit_payment_problem": "dd_pmt_err",
    "disposable_card_limits": "dsp_crd_lim",
    "extra_charge_on_statement": "ext_chg_stmt",
    "pending_card_payment": "pnd_pmt",
    "refund_not_showing_up": "rfnd_unshw",
    "transaction_charged_twice": "tx_dbl_chg",
    "unable_to_refund": "rfnd_unabl",
    "atm_support": "atm_sup",
    "cash_withdrawal_charge": "wdl_fee",
    "cash_withdrawal_not_recognised": "wdl_unrec",
    "declined_cash_withdrawal": "dec_wdl",
    "supported_cards_currencies_at_atm": "atm_sup_cur",
    "wrong_amount_of_cash_received": "wrng_amt_wdl",
    "wrong_exchange_rate_for_cash_withdrawal": "wdl_fx_err",
    "contactless_not_working": "nfc_err",
    "declined_transfer": "dec_xfr",
    "automatic_top_up": "auto_top",
    "balance_not_updated_after_cheque_or_cash_deposit": "bal_unupd_dep",
    "pending_top_up": "pnd_top",
    "reverted_card_payment": "rev_pmt",
    "top_up_by_bank_transfer_charge": "top_xfr_fee",
    "top_up_by_card_charge": "top_crd_fee",
    "top_up_by_cash_or_cheque": "top_csh_chq",
    "top_up_failed": "fail_top",
    "top_up_limits": "top_lim",
    "top_up_reverted": "rev_top",
    "verify_top_up": "ver_top",
    "change_pin": "chg_pin",
    "compromised_card": "cmp_crd",
    "edit_personal_details": "edt_prof",
    "lost_or_stolen_card": "lost_crd",
    "lost_or_stolen_phone": "lost_phn",
    "passcode_forgotten": "pwd_frgt",
    "terminate_account": "term_acct",
    "verify_my_identity": "ver_id",
    "verify_source_of_funds": "ver_sof",
    "why_verify_identity": "why_ver_id",
    "age_limit": "age_lim",
    "country_support": "ctry_sup",
    "visa_or_mastercard": "crd_brnd",
    "exchange_charge": "fx_fee",
    "exchange_rate": "fx_rate",
    "exchange_via_app": "fx_app",
    "fiat_currency_support": "fiat_sup",
    "pending_cash_withdrawal": "pnd_wdl",
    "request_refund": "req_rfnd",
    "receiving_money": "rcv_mny",
    "transfer_fee_refund": "xfr_fee_rfnd",
    "wrong_amount_refunded": "wrng_amt_rfnd",
    "other_or_unsupported": "oth_unsup",
}
"""Banking77-ja の 77 意図に対する実務システム風の略号 (`abbrev`)。"""


def to_camel_case(snake_key: str) -> str:
    """`snake_case` の識別子を `camelCase` に変換する。

    Args:
        snake_key (str): `_` 区切りの識別子。空白や空の要素を含まない。

    Returns:
        str: 先頭を小文字、後続語の先頭を大文字にした識別子。

    Raises:
        ValueError: 空文字、空白を含む文字列、または先頭・末尾・連続の `_` を含む場合。
    """
    if not snake_key or any(ch.isspace() for ch in snake_key):
        raise ValueError(f"空白または空の識別子は変換できません: {snake_key!r}。")
    parts = snake_key.split("_")
    if any(not part for part in parts):
        raise ValueError(f"空の語を含む識別子は変換できません: {snake_key!r}。")
    head, *tail = parts
    return head.lower() + "".join(part[:1].upper() + part[1:].lower() for part in tail)


def build_sequential_key_map(
    intents: Sequence[str], prefix: str = DEFAULT_SEQ_PREFIX
) -> dict[str, str]:
    """意図の並びから、連番識別子への対応表を作る。

    1 始まりのゼロ埋め番号 (`cat_01`〜`cat_77` など) を順に割り当てる。
    桁数は 2 桁以上とし、件数が 100 以上の場合は件数の桁数に合わせる。

    Args:
        intents (Sequence[str]): 意図名の並び。重複や空文字を含まない。
        prefix (str): 連番に付ける接頭辞。

    Returns:
        dict[str, str]: 意図名から連番識別子への対応。

    Raises:
        ValueError: `intents` が空、重複または空文字を含む、または `prefix` が空・空白を含む場合。
    """
    if not intents:
        raise ValueError("連番を割り当てる意図の並びが空です。")
    if not prefix or any(ch.isspace() for ch in prefix):
        raise ValueError(f"接頭辞が空または空白を含んでいます: {prefix!r}。")
    seen: set[str] = set()
    for intent in intents:
        if not intent.strip():
            raise ValueError("空または空白のみの意図名が含まれています。")
        if intent in seen:
            raise ValueError(f"意図名が重複しています: {intent}。")
        seen.add(intent)
    width = max(2, len(str(len(intents))))
    return {
        intent: f"{prefix}{index:0{width}d}"
        for index, intent in enumerate(intents, start=1)
    }


def validate_key_map(
    key_map: Mapping[str, str], expected_intents: Sequence[str]
) -> None:
    """並列キー辞書が `expected_intents` と 1 対 1 で対応するかを検証する。

    Args:
        key_map (Mapping[str, str]): 検証対象の対応表。
        expected_intents (Sequence[str]): 期待する意図名の並び。

    Raises:
        ValueError: `expected_intents` に重複がある、キーの過不足がある、
            変換後の識別子が空・空白のみ、または変換後の識別子に重複がある場合。
    """
    if len(set(expected_intents)) != len(expected_intents):
        raise ValueError("期待する意図の並びに重複があります。")
    expected_set = set(expected_intents)
    actual_set = set(key_map)
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        raise ValueError(
            f"並列キー辞書のキーが一致しません (不足={missing}, 余剰={extra})。"
        )
    seen_values: dict[str, str] = {}
    for intent in expected_intents:
        mapped = key_map[intent].strip()
        if not mapped:
            raise ValueError(f"意図 {intent} の変換後識別子が空です。")
        if mapped in seen_values:
            raise ValueError(
                f"変換後識別子 {mapped!r} が {seen_values[mapped]} と {intent} で重複しています。"
            )
        seen_values[mapped] = intent


def get_banking77_key_map(
    style: str, intents: Sequence[str] = BANKING77_INTENTS
) -> dict[str, str]:
    """指定した表記形式の、Banking77-ja 向け並列キー辞書を返す。

    `sequential` は `BANKING77_INTENTS` の順序で `cat_01`〜`cat_77` を割り当ててから、
    `intents` の部分集合または順序へ射影する。

    Args:
        style (str): `KEY_STYLES` のいずれか。
        intents (Sequence[str]): 対象とする意図名の並び。既定は全 77 意図。

    Returns:
        dict[str, str]: `intents` の各要素から表記形式別の識別子への対応。

    Raises:
        ValueError: `style` が未知、`intents` が空・重複を含む、
            または `BANKING77_INTENTS` に無い意図を含む場合。
    """
    if style not in KEY_STYLES:
        raise ValueError(f"未知の識別子形式です: {style}。")
    if not intents:
        raise ValueError("対象の意図の並びが空です。")
    if len(set(intents)) != len(intents):
        raise ValueError("対象の意図の並びに重複があります。")
    unknown = [intent for intent in intents if intent not in BANKING77_INTENTS]
    if unknown:
        raise ValueError(f"Banking77 に無い意図が含まれています: {unknown}。")

    if style == "snake_case":
        full_map = {k: k for k in BANKING77_INTENTS}
    elif style == "camel_case":
        full_map = {k: to_camel_case(k) for k in BANKING77_INTENTS}
    elif style == "ja_short":
        full_map = BANKING77_JA_SHORT_KEYS
    elif style == "abbrev":
        full_map = BANKING77_ABBREV_KEYS
    else:
        full_map = build_sequential_key_map(BANKING77_INTENTS)

    projected = {intent: full_map[intent] for intent in intents}
    validate_key_map(projected, intents)
    return projected


def build_banking77_key_maps(
    styles: Sequence[str] = KEY_STYLES,
    intents: Sequence[str] = BANKING77_INTENTS,
) -> dict[str, dict[str, str]]:
    """複数の表記形式について、並列キー辞書をまとめて作る。

    Args:
        styles (Sequence[str]): 作る表記形式の並び。重複不可。
        intents (Sequence[str]): 対象とする意図名の並び。

    Returns:
        dict[str, dict[str, str]]: 表記形式名から並列キー辞書への対応。

    Raises:
        ValueError: `styles` が空・重複・未知の形式を含む場合、または `intents` が不正な場合。
    """
    if not styles:
        raise ValueError("識別子形式の並びが空です。")
    if len(set(styles)) != len(styles):
        raise ValueError("識別子形式の並びに重複があります。")
    return {style: get_banking77_key_map(style, intents) for style in styles}
