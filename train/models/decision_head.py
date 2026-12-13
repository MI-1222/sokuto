"""動的スキーマ対応デシジョンヘッドおよび Jev 統合モデルモジュール。

バックボーンエンコーダの最終隠れ状態から、各候補マーカー `[OP]` の隠れベクトルを
Gather 抽出層で抽出し、質問の型を受け取るデシジョンヘッド (型の FiLM 変調、
置換同変アテンション (Set Attention Block: SAB)、全候補で共有の MLP) を経由して、
候補ごとの決定ロジットを算出する。
"""

import logging
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PreTrainedModel

from contract import (
    DEFAULT_MASK_VALUE,
    TENSOR_ATTENTION_MASK,
    TENSOR_INPUT_IDS,
    TENSOR_LOGITS,
    TENSOR_OP_INDICES,
    TENSOR_QUESTION_TYPE,
)
from data.schema import QuestionType

logger = logging.getLogger(__name__)

QUESTION_TYPE_IDS: dict[QuestionType, int] = {
    QuestionType.CHOICE: 0,
    QuestionType.SCORE: 1,
    QuestionType.NOUL: 2,
}
"""質問の型と、`TypedDecisionHead` の各実装に渡す型の番号の対応。"""

NUM_QUESTION_TYPES = len(QUESTION_TYPE_IDS)
"""型の番号の種類数。"""

FILM_PARAMETER_NAME = "type_film"
"""`FiLMTypedDecisionHead` の FiLM の埋め込みの属性名。

オプティマイザは、この名前を含むパラメータに重み減衰をかけない。
0 で初期化した FiLM の重みが、重み減衰で 0 に引き戻されるのを防ぐためである。
"""


def _resolve_question_type(question_type: object) -> QuestionType:
    """質問の型の指定を `QuestionType` に変換する。

    Args:
        question_type (object): `QuestionType`、または型名の文字列 (大文字と小文字は区別しない)。

    Returns:
        QuestionType: 変換後の型。

    Raises:
        ValueError: `None`、未知の型名、文字列以外の値を渡した場合。
    """
    if isinstance(question_type, str):
        try:
            return QuestionType(question_type.lower())
        except ValueError:
            pass
    expected = ", ".join(q.value for q in QuestionType)
    raise ValueError(
        f"質問の型は {expected} のいずれかで指定する必要があります: {question_type!r}。"
    )


def build_question_type_ids(
    question_type: (
        str
        | QuestionType
        | list[str | QuestionType]
        | tuple[str | QuestionType, ...]
        | Tensor
    ),
    batch_size: int,
    device: torch.device,
) -> Tensor:
    """質問の型の指定を、`TypedDecisionHead` に渡す型の番号に変換する。

    1 つの値を指定した場合は、件数をバッチサイズに合わせて展開する。
    この展開はトレースに残るため、エクスポートしたグラフはどのバッチサイズでも計算できる。
    リストとタプルの指定は、件数がトレース時の値に固定される。

    型の番号のテンソルは、値を変えずに `device` に置いて返す。ONNX のエクスポートでは、このテンソルがグラフの入力になる。
    番号の範囲はここでは検査しない。範囲外の番号は、PyTorch ではヘッドの計算がエラーにする。
    ONNX は負の番号を末尾の型として計算しうるため、呼び出し側は `QUESTION_TYPE_IDS` の値を渡す。

    Args:
        question_type (str | QuestionType | list | tuple | Tensor): 質問種別 (`choice`, `score`, `noul`)。
            1 つの値は全サンプルに適用し、リストとタプルはサンプルごとの種別をバッチサイズと同じ件数で並べる。
            テンソルは、型の番号 `[batch_size]` (int64) を渡す。
        batch_size (int): バッチサイズ。
        device (torch.device): 戻り値を置くデバイス。

    Returns:
        Tensor: 型の番号 `[batch_size]` (int64)。番号は `QUESTION_TYPE_IDS` に従う。

    Raises:
        ValueError: 質問種別が `None` や未知の値の場合、リストの件数がバッチサイズと違う場合、
            またはテンソルが int64 の `[batch_size]` でない場合 (トレース中は検査しない)。
    """
    if isinstance(question_type, Tensor):
        # トレース中の比較はグラフに残らず警告になるため、検査しない。
        if not torch.jit.is_tracing() and (
            question_type.dtype != torch.long or question_type.shape != (batch_size,)
        ):
            raise ValueError(
                f"型の番号のテンソルは、int64 の [batch_size] ({batch_size}) である必要があります: "
                f"dtype={question_type.dtype}、形={tuple(question_type.shape)}。"
            )
        return question_type.to(device)
    if isinstance(question_type, (list, tuple)):
        if len(question_type) != batch_size:
            raise ValueError(
                f"質問の型の件数 ({len(question_type)}) が"
                f"バッチサイズ ({batch_size}) と一致しません。"
            )
        return torch.tensor(
            [QUESTION_TYPE_IDS[_resolve_question_type(q)] for q in question_type],
            dtype=torch.long,
            device=device,
        )
    type_id = QUESTION_TYPE_IDS[_resolve_question_type(question_type)]
    return torch.full((batch_size,), type_id, dtype=torch.long, device=device)


class OptionGatherLayer(nn.Module):
    """`[OP]` トークン位置の隠れベクトルを抽出する Gather 層。

    バックボーンが出力する全トークンの隠れ状態系列から、
    候補位置インデックスに対応するスライスを並列に収集する。
    無効候補 (-1) が含まれる場合でも安全にクランプして抽出し、
    無効位置をゼロベクトルでマスクする。
    """

    def forward(self, hidden_states: Tensor, op_indices: Tensor) -> Tensor:
        """隠れ状態テンソルから op_indices で指定された位置のベクトルを抽出する。

        処理の内容は次のとおりである。
        1. 隠れ層の次元数 `hidden_size` を取得する。
        2. `op_indices` を 0 以上にクランプして安全なインデックス列を生成する。
        3. `torch.gather` を系列長次元 (`dim=1`) に適用してマーカーベクトルを抽出する。
        4. 元の `op_indices` が -1 の位置をゼロベクトルでマスクする。

        Args:
            hidden_states (Tensor): バックボーン最終層の隠れ状態 `[batch_size, seq_len, hidden_size]`。
            op_indices (Tensor): 各候補の `[OP]` トークン位置インデックス `[batch_size, num_options]`。

        Returns:
            Tensor: 候補マーカー隠れベクトル `[batch_size, num_options, hidden_size]`。
        """
        hidden_size = hidden_states.shape[-1]
        safe_indices = op_indices.clamp(min=0)
        expanded_indices = safe_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
        gathered = torch.gather(hidden_states, dim=1, index=expanded_indices)
        valid_mask = (op_indices != -1).unsqueeze(-1).to(gathered.dtype)
        return gathered * valid_mask


class SetAttentionBlock(nn.Module):
    """位置エンコーディングを持たない置換同変アテンションブロック (Set Attention Block: SAB)。

    候補マーカー表現間の相互比較を可能にしつつ、提示順序に対する置換同変性
    (Permutation Equivariance) を数学的に保証する。
    ONNX エクスポート互換性を最大化するため、未サポートカーネルを回避し
    標準的なテンソル演算 (MatMul, Softmax, Transpose) で自己注意を構成する。

    Mathematical Specification:
    位置埋め込みを含めない自己注意機構と残差接続・LayerNorm により構成される：
    $$H_{\\text{sab}} = \\text{LayerNorm}(H_{\\text{op}} + \\text{MHA}(Q=H_{\\text{op}}, K=H_{\\text{op}}, V=H_{\\text{op}}))$$
    任意の置換行列 $\\Pi$ に対し、$\\text{SAB}(\\Pi H) = \\Pi \\text{SAB}(H)$ が厳密に成立する。
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        """SAB ブロックを初期化する。

        Args:
            hidden_size (int): 隠れ層次元数。
            num_heads (int): マルチヘッドアテンションのヘッド数。
            dropout (float): ドロップアウト率。
        """
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) は num_heads ({num_heads}) で割り切れる必要があります。"
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        option_vectors: Tensor,
        op_mask: Tensor | None = None,
    ) -> Tensor:
        """候補マーカーベクトルに対して置換同変自己注意を適用する。

        処理の内容は次のとおりである。
        1. Q, K, V を線形変換し、[B, num_heads, K, head_dim] に転置する。
        2. Scaled Dot-Product Attention を計算する: scores = Q K^T / sqrt(d_k)。
        3. `op_mask` が提供されている場合、無効候補位置の注意重みを `DEFAULT_MASK_VALUE` で遮断する。
        4. Softmax 正規化および V との内積により集約表現を得る。
        5. 出力線形変換、残差加算、および LayerNorm 正規化を施す。

        Args:
            option_vectors (Tensor): 候補マーカーベクトル `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor | None): 有効候補マスク `[batch_size, num_options]` (有効: True, 無効: False)。

        Returns:
            Tensor: 置換同変特徴量テンソル `[batch_size, num_options, hidden_size]`。
        """
        b_sz, num_opts, _ = option_vectors.shape

        # Q, K, V の線形射影とマルチヘッド展開: [B, num_heads, K, head_dim]
        q = (
            self.q_proj(option_vectors)
            .view(b_sz, num_opts, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(option_vectors)
            .view(b_sz, num_opts, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(option_vectors)
            .view(b_sz, num_opts, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # Scaled Dot-Product: [B, num_heads, K, K]
        scale = float(self.head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if op_mask is not None:
            # key_padding_mask: [B, 1, 1, K] で Key 次元にブロードキャスト
            key_mask = (~op_mask).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(key_mask, DEFAULT_MASK_VALUE)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # [B, num_heads, K, head_dim] -> [B, K, hidden_size]
        attn_out = torch.matmul(attn_weights, v)
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(b_sz, num_opts, self.hidden_size)
        )
        attn_out = self.out_proj(attn_out)

        normed = self.layer_norm(option_vectors + attn_out)

        if op_mask is not None:
            normed = normed * op_mask.unsqueeze(-1).to(normed.dtype)

        return normed


class ChoiceHead(nn.Module):
    """2層 MLP による Choice プリミティブ向け候補ロジット射影ヘッド。

    Mathematical Specification:
    $$z_i = W_2 \\cdot \\text{GELU}(W_1 h_i + b_1) + b_2$$
    無効候補スロットに対しては負のマスク値 (既定は `DEFAULT_MASK_VALUE`) を付与する。
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_size: int | None = None,
        dropout: float = 0.0,
        mask_value: float = DEFAULT_MASK_VALUE,
    ) -> None:
        """Choice ヘッドを初期化する。

        Args:
            hidden_size (int): バックボーンの隠れ層次元数。
            mlp_hidden_size (int | None): MLP 中間層次元数 (未指定時は `hidden_size // 2`)。
            dropout (float): ドロップアウト率。
            mask_value (float): 無効候補に代入する負のマスク値。
        """
        super().__init__()
        mid_size = mlp_hidden_size if mlp_hidden_size is not None else hidden_size // 2
        self.dense = nn.Linear(hidden_size, mid_size)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(mid_size, 1)
        self.mask_value = mask_value

    def forward(
        self,
        option_vectors: Tensor,
        op_mask: Tensor | None = None,
    ) -> Tensor:
        """候補マーカーベクトルから候補ごとのスカラーロジットを算出する。

        Args:
            option_vectors (Tensor): 候補マーカーベクトル `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor | None): 有効候補マスク `[batch_size, num_options]`。

        Returns:
            Tensor: 候補ロジットテンソル `[batch_size, num_options]`。
        """
        hidden = self.dropout(self.act(self.dense(option_vectors)))
        logits = self.out_proj(hidden).squeeze(-1)
        if op_mask is not None:
            logits = logits.masked_fill(~op_mask, self.mask_value)
        return logits


DecisionHead = ChoiceHead
"""後方互換性のためのエイリアス。"""


class TypedDecisionHead(nn.Module):
    """質問の型の番号を受け取るデシジョンヘッドの共通インターフェース。

    型の情報の使い方が違うヘッドを、同じ引数と戻り値で差し替えるための基底クラスである。
    入力は候補表現 `[batch_size, num_options, hidden_size]`、有効候補のマスク `[batch_size, num_options]`、
    型の番号 `[batch_size]` で、出力は FP32 のロジット `[batch_size, num_options]` とする。
    入力の形の検査と、autocast を切る処理はこのクラスが持ち、派生クラスは `_score_options` を実装する。

    Notes:
    計算は、どの実装も autocast を切って FP32 で行う。方式を比べるときに、計算の精度の条件をそろえるためである。
    ヘッドのパラメータは FP32 で持つ前提であり、モデル全体を bf16 に変換した場合は計算できない。

    Attributes:
        hidden_size (int): バックボーンの隠れ層次元数。
    """

    def __init__(self, hidden_size: int) -> None:
        """基底クラスの状態を初期化する。

        Args:
            hidden_size (int): バックボーンの隠れ層次元数 $H$。
        """
        super().__init__()
        self.hidden_size = hidden_size

    def forward(
        self,
        option_vectors: Tensor,
        op_mask: Tensor,
        question_type_ids: Tensor,
    ) -> Tensor:
        """候補表現と型の番号から、候補ごとのロジットを計算する。

        処理の流れは次のとおり。

        1. 入力の形を検査する。
        2. autocast を切り、候補表現を FP32 に変換する。
        3. 派生クラスの `_score_options` でロジットを計算する。

        Args:
            option_vectors (Tensor): Gather で取り出した候補表現 `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor): 有効候補のマスク `[batch_size, num_options]` (有効: True、無効: False)。
            question_type_ids (Tensor): 質問ごとの型の番号 `[batch_size]` (int64)。番号は `QUESTION_TYPE_IDS` に従う。

        Returns:
            Tensor: 候補ごとの FP32 のロジット `[batch_size, num_options]`。無効候補はマスク値になる。

        Raises:
            ValueError: `option_vectors` が 3 次元でない場合、`op_mask` の形が `[batch_size, num_options]` でない場合、
                `question_type_ids` の形が `[batch_size]` でない場合。トレース中は検査しない。
            IndexError: PyTorch の CPU 実行で、FiLM ヘッドに範囲外の型の番号を渡した場合。
            RuntimeError: PyTorch で、型別 MLP ヘッドに範囲外の型の番号を渡した場合。
                MPS では、どちらの実装も `RuntimeError` の派生 (`AcceleratorError`) になり、
                デバイスと同期する時点で送出される。
        """
        # 件数が 1 の型の番号や、候補数が 1 のマスクは、エラーにならず全体へブロードキャストされるため、形を検査する。
        # トレース中の比較はグラフに残らず警告になるため、検査しない。
        if not torch.jit.is_tracing():
            if option_vectors.dim() != 3:
                raise ValueError(
                    f"option_vectors の形 {tuple(option_vectors.shape)} が"
                    "[batch_size, num_options, hidden_size] ではありません。"
                )
            if op_mask.shape != option_vectors.shape[:2]:
                raise ValueError(
                    f"op_mask の形 {tuple(op_mask.shape)} が"
                    f"[batch_size, num_options] {tuple(option_vectors.shape[:2])} と一致しません。"
                )
            if (
                question_type_ids.dim() != 1
                or question_type_ids.shape[0] != option_vectors.shape[0]
            ):
                raise ValueError(
                    f"question_type_ids の形 {tuple(question_type_ids.shape)} が"
                    f"[batch_size] ({option_vectors.shape[0]}) と一致しません。"
                )

        with torch.autocast(device_type=option_vectors.device.type, enabled=False):
            return self._score_options(
                option_vectors.float(), op_mask, question_type_ids
            )

    def _score_options(
        self,
        option_vectors: Tensor,
        op_mask: Tensor,
        question_type_ids: Tensor,
    ) -> Tensor:
        """検査済みの FP32 の候補表現からロジットを計算する。派生クラスで実装する。

        Args:
            option_vectors (Tensor): FP32 の候補表現 `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor): 有効候補のマスク `[batch_size, num_options]`。
            question_type_ids (Tensor): 質問ごとの型の番号 `[batch_size]`。

        Returns:
            Tensor: 候補ごとのロジット `[batch_size, num_options]`。

        Raises:
            NotImplementedError: 派生クラスが実装していない場合。
        """
        raise NotImplementedError


class FiLMTypedDecisionHead(TypedDecisionHead):
    """質問の型で候補表現を変調する、3 つの型で共有のデシジョンヘッド。

    Gather で取り出した `[OP]` の表現に、型の埋め込みから作る FiLM 変調をかけ、
    SAB で候補を比べてから、全候補で共有のスカラー MLP でロジットにする。
    型ごとの分岐を持たないため、型が混ざったバッチを 1 回のテンソル演算で計算できる。

    Mathematical Specification:
    型の番号 $t$ の埋め込み $e_t = [\\Delta_t; \\beta_t] \\in \\mathbb{R}^{2H}$ から、
    $$\\tilde{h}_i = (1 + \\Delta_t) \\odot h_i + \\beta_t$$
    $$z_i = \\text{MLP}(\\text{SAB}(\\tilde{H})_i)$$
    を計算する。変調は全 `[OP]` に同じものをかけるため、置換同変性を保つ。
    埋め込みは 0 で初期化し、学習の開始時は型によらず恒等変換 ($\\gamma = 1, \\beta = 0$) になる。

    Notes:
    bf16 では 1.0 付近の刻みが $2^{-7} \\approx 0.0078$ のため、$1 + \\Delta$ の小さな $\\Delta$ が丸めで消える。
    基底クラスが FP32 で計算するため、この丸めは起きない。

    Attributes:
        type_film (nn.Embedding): 型の番号から $[\\Delta; \\beta]$ を引く埋め込み `[NUM_QUESTION_TYPES, 2H]`。
        sab (SetAttentionBlock): 変調後の候補表現にかける置換同変アテンション。
        option_scorer (ChoiceHead): 全候補で共有のスカラー MLP。無効候補のロジットをマスク値で埋める。
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_size: int | None = None,
        num_attention_heads: int = 4,
        sab_dropout: float = 0.0,
        head_dropout: float = 0.0,
        mask_value: float = DEFAULT_MASK_VALUE,
    ) -> None:
        """ヘッドを初期化する。

        Args:
            hidden_size (int): バックボーンの隠れ層次元数 $H$。
            mlp_hidden_size (int | None): MLP の中間層次元数 (未指定時は `hidden_size // 2`)。
            num_attention_heads (int): SAB のアテンションヘッド数。
            sab_dropout (float): SAB のドロップアウト率。
            head_dropout (float): MLP のドロップアウト率。
            mask_value (float): 無効候補のロジットに入れる負の値。
        """
        super().__init__(hidden_size)
        self.type_film = nn.Embedding(NUM_QUESTION_TYPES, 2 * hidden_size)
        nn.init.zeros_(self.type_film.weight)
        self.sab = SetAttentionBlock(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            dropout=sab_dropout,
        )
        self.option_scorer = ChoiceHead(
            hidden_size=hidden_size,
            mlp_hidden_size=mlp_hidden_size,
            dropout=head_dropout,
            mask_value=mask_value,
        )

    def _score_options(
        self,
        option_vectors: Tensor,
        op_mask: Tensor,
        question_type_ids: Tensor,
    ) -> Tensor:
        """型で候補表現を変調してから、候補を比べてロジットにする。

        処理の流れは次のとおり。

        1. 型の番号から $\\Delta$ と $\\beta$ を引き、$\\gamma = 1 + \\Delta$ として全候補を変調する。
        2. SAB で候補を比べる。無効候補はキーから外すため、有効候補の結果に影響しない。
        3. 共有の MLP でロジットにし、無効候補をマスク値で埋める。

        Args:
            option_vectors (Tensor): FP32 の候補表現 `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor): 有効候補のマスク `[batch_size, num_options]`。
            question_type_ids (Tensor): 質問ごとの型の番号 `[batch_size]`。

        Returns:
            Tensor: 候補ごとのロジット `[batch_size, num_options]`。
        """
        film_params = self.type_film(question_type_ids).float()
        gamma_delta, beta = film_params.chunk(2, dim=-1)
        gamma = 1.0 + gamma_delta
        modulated = gamma.unsqueeze(1) * option_vectors + beta.unsqueeze(1)
        mixed = self.sab(modulated, op_mask=op_mask)
        return self.option_scorer(mixed, op_mask=op_mask)


class PerTypeDecisionHead(TypedDecisionHead):
    """SAB を 3 つの型で共有し、型ごとに別の MLP でロジットを計算するデシジョンヘッド。

    `FiLMTypedDecisionHead` と比べるための、型ごとに出力層を分ける方式である。
    全ての型の MLP を全サンプルに適用してから、サンプルの型の結果を 1 つ選ぶ。
    型ごとの分岐を持たないため、型が混ざったバッチをそのまま計算でき、
    出力の形も `[batch_size, num_options]` の 1 つで変わらない。

    Mathematical Specification:
    型の番号 $t$ の MLP を $f_t$ とすると、
    $$z_i = f_t(\\text{SAB}(H)_i)$$
    である。型の選択は候補の位置によらないため、置換同変性を保つ。

    Notes:
    バッチに現れない型の MLP には、0 の勾配が流れる。勾配は `None` ではないため、
    AdamW は重み減衰と過去のモーメントによる更新を、その型の MLP にも適用する。

    Attributes:
        sab (SetAttentionBlock): 3 つの型で共有の置換同変アテンション。
        type_scorers (nn.ModuleList): 型の番号の順に並べた `NUM_QUESTION_TYPES` 個の `ChoiceHead`。
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_size: int | None = None,
        num_attention_heads: int = 4,
        sab_dropout: float = 0.0,
        head_dropout: float = 0.0,
        mask_value: float = DEFAULT_MASK_VALUE,
    ) -> None:
        """ヘッドを初期化する。引数は `FiLMTypedDecisionHead` と同じである。

        Args:
            hidden_size (int): バックボーンの隠れ層次元数 $H$。
            mlp_hidden_size (int | None): 各 MLP の中間層次元数 (未指定時は `hidden_size // 2`)。
            num_attention_heads (int): SAB のアテンションヘッド数。
            sab_dropout (float): SAB のドロップアウト率。
            head_dropout (float): 各 MLP のドロップアウト率。
            mask_value (float): 無効候補のロジットに入れる負の値。
        """
        super().__init__(hidden_size)
        self.sab = SetAttentionBlock(
            hidden_size=hidden_size,
            num_heads=num_attention_heads,
            dropout=sab_dropout,
        )
        self.type_scorers = nn.ModuleList(
            ChoiceHead(
                hidden_size=hidden_size,
                mlp_hidden_size=mlp_hidden_size,
                dropout=head_dropout,
                mask_value=mask_value,
            )
            for _ in range(NUM_QUESTION_TYPES)
        )

    def _score_options(
        self,
        option_vectors: Tensor,
        op_mask: Tensor,
        question_type_ids: Tensor,
    ) -> Tensor:
        """候補を比べてから全型の MLP を適用し、サンプルの型の結果を選ぶ。

        処理の流れは次のとおり。

        1. 共有の SAB で候補を比べる。
        2. 全ての型の MLP でロジットを計算し、`[batch_size, NUM_QUESTION_TYPES, num_options]` に積む。
        3. `torch.gather` で、サンプルの型の行を選ぶ。範囲外の型の番号はここでエラーになる。

        Args:
            option_vectors (Tensor): FP32 の候補表現 `[batch_size, num_options, hidden_size]`。
            op_mask (Tensor): 有効候補のマスク `[batch_size, num_options]`。
            question_type_ids (Tensor): 質問ごとの型の番号 `[batch_size]`。

        Returns:
            Tensor: 候補ごとのロジット `[batch_size, num_options]`。
        """
        mixed = self.sab(option_vectors, op_mask=op_mask)
        logits_by_type = torch.stack(
            [scorer(mixed, op_mask=op_mask) for scorer in self.type_scorers], dim=1
        )
        num_options = logits_by_type.shape[2]
        type_index = question_type_ids.view(-1, 1, 1).expand(-1, 1, num_options)
        # `squeeze(1)` は、大きさ 1 が静的に分からない次元のため、ONNX で条件分岐 (`If`) になる。添字で取り出す。
        return torch.gather(logits_by_type, dim=1, index=type_index)[:, 0]


class JevDecisionModel(nn.Module):
    """Jev アーキテクチャに準拠した非自己回帰型決定モデル。

    入力トークン列を受け取り、単一フォワードパスで各候補の決定ロジットを出力する。
    `OptionGatherLayer` で取り出した `[OP]` の表現を、3 つの型で共有の `FiLMTypedDecisionHead` に渡す。
    どの型も候補ごとのスカラーロジットになるため、型が混ざったバッチを 1 回のテンソル演算で計算できる。

    Attributes:
        backbone (PreTrainedModel): 事前学習済みエンコーダバックボーン。
        gather_layer (OptionGatherLayer): `[OP]` 位置の隠れベクトルを取り出す層。
        decision_head (FiLMTypedDecisionHead): 質問の型を受け取るデシジョンヘッド。
    """

    def __init__(
        self,
        backbone: PreTrainedModel,
        mlp_hidden_size: int | None = None,
        num_attention_heads: int = 4,
        sab_dropout: float = 0.0,
        head_dropout: float = 0.0,
    ) -> None:
        """Jev 決定モデルを初期化する。

        Args:
            backbone (PreTrainedModel): 事前学習済みエンコーダバックボーン (ModernBERT / mmBERT 等)。
            mlp_hidden_size (int | None): デシジョンヘッドの MLP 中間次元数。
            num_attention_heads (int): SAB ブロックのアテンションヘッド数。
            sab_dropout (float): SAB ブロックのドロップアウト率。
            head_dropout (float): デシジョンヘッドの MLP のドロップアウト率。
        """
        super().__init__()
        self.backbone = backbone
        hidden_size = cast(int, backbone.config.hidden_size)

        self.gather_layer = OptionGatherLayer()
        self.decision_head = FiLMTypedDecisionHead(
            hidden_size=hidden_size,
            mlp_hidden_size=mlp_hidden_size,
            num_attention_heads=num_attention_heads,
            sab_dropout=sab_dropout,
            head_dropout=head_dropout,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        op_indices: Tensor,
        question_type: (
            str
            | QuestionType
            | list[str | QuestionType]
            | tuple[str | QuestionType, ...]
            | Tensor
        ),
        op_mask: Tensor | None = None,
        return_features: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """単一フォワードパスで決定ロジットを算出する。

        処理の内容は次のとおりである。
        1. `question_type` を検査し、サンプルごとの型の番号に変換する。
        2. バックボーンエンコーダで全系列の隠れ状態 `last_hidden_state` を取得する。
        3. `OptionGatherLayer` で `op_indices` に対応する各候補マーカーの隠れベクトルを抽出する。
        4. `op_mask` が未指定の場合、`op_indices != -1` から有効候補マスクを自動導出する。
        5. デシジョンヘッドで、型の変調と候補間の比較を行い、候補ごとのロジットを得る。
        6. `return_features=True` の場合は中間状態を同時に返却する。

        Args:
            input_ids (Tensor): トークンID列 `[batch_size, seq_len]`。
            attention_mask (Tensor): アテンションマスク `[batch_size, seq_len]`。
            op_indices (Tensor): 候補マーカー位置インデックス `[batch_size, num_options]`。
            question_type (str | QuestionType | list | tuple | Tensor): 質問種別 (`choice`, `score`, `noul`)。省略不可。
                1 つの値は全サンプルに適用し、リストとタプルはサンプルごとの種別をバッチサイズと同じ件数で並べる。
                テンソルは型の番号 `[batch_size]` (int64、番号は `QUESTION_TYPE_IDS`) で、
                ONNX のグラフの入力はこの形になる。
            op_mask (Tensor | None): 有効候補マスク `[batch_size, num_options]` (有効: True、無効: False)。
            return_features (bool): 文脈埋め込みおよび候補隠れ状態を同時に返却するかどうか。

        Returns:
            Tensor | tuple[Tensor, Tensor, Tensor]:
                - 通常時: 各候補の FP32 のロジット `[batch_size, num_options]`。無効候補はマスク値になる。
                - 特徴量返却時: (logits, state_repr, option_vectors) のタプル。
                  `state_repr` は有効トークンの平均 `[batch_size, hidden_size]`、
                  `option_vectors` はヘッドに入る前の Gather の出力で、
                  形は `[batch_size, num_options, hidden_size]` である。

        Raises:
            ValueError: 質問種別が `None` や未知の値の場合、リストの件数がバッチサイズと違う場合、
                またはテンソルが int64 の `[batch_size]` でない場合。
            IndexError: PyTorch の CPU 実行で、範囲外の型の番号を渡した場合。
        """
        # 型の誤りは、バックボーンの計算より前に検出する。
        question_type_ids = build_question_type_ids(
            question_type, input_ids.size(0), input_ids.device
        )

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        last_hidden_state: Tensor = outputs.last_hidden_state

        if op_mask is None:
            op_mask = op_indices != -1

        option_vectors = self.gather_layer(last_hidden_state, op_indices)
        logits = self.decision_head(option_vectors, op_mask, question_type_ids)

        if return_features:
            # 文脈表現の平均プーリング。
            mask_expanded = attention_mask.unsqueeze(-1).float()
            state_repr = (last_hidden_state * mask_expanded).sum(
                dim=1
            ) / mask_expanded.sum(dim=1).clamp(min=1e-8)
            return logits, state_repr, option_vectors

        return logits

    @classmethod
    def get_input_names(cls) -> list[str]:
        """ONNX エクスポート時の入力テンソル名リストを取得する。

        Returns:
            list[str]: 入力テンソル名のリスト。
        """
        return [
            TENSOR_INPUT_IDS,
            TENSOR_ATTENTION_MASK,
            TENSOR_OP_INDICES,
            TENSOR_QUESTION_TYPE,
        ]

    @classmethod
    def get_output_names(cls) -> list[str]:
        """ONNX エクスポート時の出力テンソル名リストを取得する。

        Returns:
            list[str]: 出力テンソル名のリスト。
        """
        return [TENSOR_LOGITS]

    @classmethod
    def get_dynamic_axes(cls) -> dict[str, dict[int, str]]:
        """ONNX エクスポート時の動的軸定義辞書を取得する。

        Returns:
            dict[str, dict[int, str]]: 動的軸の辞書。
        """
        return {
            TENSOR_INPUT_IDS: {0: "batch_size", 1: "sequence_length"},
            TENSOR_ATTENTION_MASK: {0: "batch_size", 1: "sequence_length"},
            TENSOR_OP_INDICES: {0: "batch_size", 1: "num_options"},
            TENSOR_QUESTION_TYPE: {0: "batch_size"},
            TENSOR_LOGITS: {0: "batch_size", 1: "num_options"},
        }
