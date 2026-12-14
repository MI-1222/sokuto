"""長系列拡張モジュール。

ModernBERT の 1G+2L ハイブリッド注意構造において局所窓層 (128幅) を固定保護しながら、
大域注意層のみに YaRN (周波数帯域分割補間) を適用してコンテキスト長を 8,192〜16,384+ へ安全拡張する。
"""

import logging
import math

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


class YaRNScaledRotaryEmbedding(nn.Module):
    """ModernBERT の Global Layer に適用する YaRN RoPE スケーリングモジュール。

    周波数帯域分割補間 (YaRN) により、短波長 (高周波・局所順序) を変更せず維持し、
    長波長 (低周波・大域関係) のみをスケーリング倍率 s に応じて補間する。
    さらに系列拡張に伴うアテンションエントロピー爆発を防ぐ温度補正係数 mscale を適用する。

    Mathematical Specification:
    $$s = L_{\\text{target}} / L_{\\text{original}}$$
    $$r(i) = L_{\\text{original}} / \\lambda_i$$
    $$\\gamma(r(i)) = \\mathrm{clamp}\\left(\\frac{r(i) - \\alpha}{\\beta - \\alpha}, 0, 1\\right)$$
    $$\\theta_i' = (1 - \\gamma(r(i))) \\frac{\\theta_i}{s} + \\gamma(r(i)) \\theta_i$$
    $$m = 0.1 \\ln(s) + 1.0 \\quad (s > 1.0)$$
    """

    inv_freq: Tensor

    def __init__(
        self,
        dim: int,
        original_max_position: int = 8192,
        target_max_position: int = 16384,
        base: float = 160000.0,
        alpha: float = 1.0,
        beta: float = 32.0,
    ) -> None:
        """YaRN RoPE スケーリングモジュールを初期化する。

        Args:
            dim (int): ヘッドあたりの RoPE 埋め込み次元数 (head_dim)。
            original_max_position (int): 事前学習時の最大系列長。
            target_max_position (int): 拡張後の目標最大系列長。
            base (float): RoPE の基底周波数 theta (大域層は 160,000.0)。
            alpha (float): 低周波補間の下限しきい値。
            beta (float): 高周波保護の上限しきい値。
        """
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim ({dim}) は偶数である必要があります。")
        if target_max_position < original_max_position:
            raise ValueError(
                f"target_max_position ({target_max_position}) は original_max_position "
                f"({original_max_position}) 以上である必要があります。"
            )

        self.dim = dim
        self.original_max_position = original_max_position
        self.target_max_position = target_max_position
        self.scale = float(target_max_position) / float(original_max_position)
        self.base = base
        self.alpha = alpha
        self.beta = beta

        inv_freq, mscale = self.compute_yarn_parameters(
            dim=dim,
            original_max_position=original_max_position,
            target_max_position=target_max_position,
            base=base,
            alpha=alpha,
            beta=beta,
        )
        self.register_buffer("inv_freq", inv_freq)
        self.mscale = mscale

    @staticmethod
    def compute_yarn_parameters(
        dim: int,
        original_max_position: int = 8192,
        target_max_position: int = 16384,
        base: float = 160000.0,
        alpha: float = 1.0,
        beta: float = 32.0,
        device: torch.device | None = None,
    ) -> tuple[Tensor, float]:
        """YaRN スケーリング後の周波数テーブルおよび温度補正係数を算出する。

        Args:
            dim (int): ヘッド次元数。
            original_max_position (int): 事前学習時系列長。
            target_max_position (int): 目標系列長。
            base (float): RoPE 基底値。
            alpha (float): 補間開始しきい値。
            beta (float): 補間完了しきい値。
            device (torch.device | None): 出力デバイス。

        Returns:
            tuple[Tensor, float]: (スケーリング後 inv_freq, 温度補正係数 mscale)。
        """
        scale = float(target_max_position) / float(original_max_position)
        pos = torch.arange(0, dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (pos / dim))

        if scale <= 1.0:
            return inv_freq, 1.0

        wavelength = 2.0 * math.pi / inv_freq
        ratio = original_max_position / wavelength

        # 高周波 (ratio > beta): gamma=1 (未補間), 低周波 (ratio < alpha): gamma=0 (1/scale 補間)
        gamma = torch.clamp((ratio - alpha) / (beta - alpha), min=0.0, max=1.0)
        yarn_inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq
        mscale = 0.1 * math.log(scale) + 1.0

        return yarn_inv_freq, mscale

    def forward(self, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """指定系列長に対する Cosine および Sine 埋め込みを算出する。

        Args:
            seq_len (int): 計算対象のトークン系列長。
            device (torch.device): テンソル配置デバイス。

        Returns:
            tuple[Tensor, Tensor]: (cos テンソル [seq_len, dim], sin テンソル [seq_len, dim])。
        """
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.mscale
        sin = emb.sin() * self.mscale
        return cos, sin


def apply_yarn_to_modernbert(
    model: PreTrainedModel,
    target_max_position: int = 16384,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> None:
    """ModernBERT モデルの大域注意層 (Global Layers) のみに YaRN RoPE スケーリングを安全適用する。

    ModernBERT の局所スライディングウィンドウ注意層 (128幅, local_rope_theta = 10,000) は、
    相対距離が常に 128 トークン以内であるため元の周波数を完全に固定保護する。
    大域注意層 (global_rope_theta = 160,000) のみ周波数帯域分割補間と温度補正 (mscale) を適用する。

    Args:
        model (PreTrainedModel): 対象の ModernBERT バックボーンモデル。
        target_max_position (int): 拡張後の目標最大位置長 (デフォルト: 16,384)。
        alpha (float): YaRN 補間下限パラメータ。
        beta (float): YaRN 補間上限パラメータ。

    Notes:
        rotary_emb の inv_freq バッファをインプレースで書き換えるため、
        モデルを Accelerator や DDP/FSDP、または特定デバイスへ転送 (.to(device)) する前に
        本関数を実行してください (初期化順序: バックボーン生成 -> YaRN 適用 -> Accelerator 準備)。
    """

    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("モデルに config 属性が存在しません。")

    original_max_position = getattr(config, "max_position_embeddings", 8192)
    if target_max_position <= original_max_position:
        logger.info(
            "target_max_position (%d) <= original_max_position (%d) のため、YaRN スケーリングをスキップします。",
            target_max_position,
            original_max_position,
        )
        return

    # ModernBERT の rotary_emb 属性を探索
    rotary_emb = None
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rotary_emb = model.model.rotary_emb
    elif hasattr(model, "rotary_emb"):
        rotary_emb = model.rotary_emb

    if rotary_emb is None:
        logger.warning(
            "モデル内に rotary_emb が検出されませんでした。YaRN のインプレース適用をスキップします。"
        )
        return

    full_inv_freq = getattr(rotary_emb, "full_attention_inv_freq", None)
    if isinstance(full_inv_freq, Tensor):
        dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        base = config.rope_parameters["full_attention"]["rope_theta"]
        curr_device = full_inv_freq.device

        yarn_inv_freq, mscale = YaRNScaledRotaryEmbedding.compute_yarn_parameters(
            dim=dim,
            original_max_position=original_max_position,
            target_max_position=target_max_position,
            base=base,
            alpha=alpha,
            beta=beta,
            device=curr_device,
        )

        with torch.no_grad():
            full_inv_freq.copy_(yarn_inv_freq)
            if hasattr(rotary_emb, "full_attention_attention_scaling"):
                object.__setattr__(
                    rotary_emb, "full_attention_attention_scaling", mscale
                )

        logger.info(
            "ModernBERT の Global Attention 層に YaRN を適用しました (original: %d -> target: %d, mscale: %.4f)。局所層は固定保護されています。",
            original_max_position,
            target_max_position,
            mscale,
        )
    else:
        logger.warning(
            "rotary_emb 内に full_attention_inv_freq が見つかりませんでした。"
        )

    # config の最大系列長を更新
    config.max_position_embeddings = target_max_position
