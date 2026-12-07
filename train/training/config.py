"""SFT 学習設定モジュール。

教師あり指示学習(SFT)のハイパーパラメータおよび入出力設定を定義し、
YAML および JSON による相互シリアライズと厳密な再現性を担保する。
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from contract import MAX_SEQUENCE_LENGTH
from data.length_grouping import DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER
from data.type_sampler import DEFAULT_TYPE_SAMPLING_ALPHA
from models.backbone import DEFAULT_BACKBONE_MODEL_ID
from training.diagnostics import (
    DEFAULT_CONFIDENT_WRONG_THRESHOLD,
    DEFAULT_TYPE_GRAD_NORM_INTERVAL,
)

logger = logging.getLogger(__name__)


@dataclass
class SFTConfig:
    """SFT 学習ループの包括的設定 dataclass。

    Attributes:
        model_name_or_path (str): バックボーンモデル識別子またはローカルパス。
        mlp_hidden_size (int | None): デシジョンヘッドの MLP 中間次元数。None の場合は隠れ層次元の半分 (`hidden_size // 2`)。
        max_sequence_length (int): トークナイズ時の最大許容系列長。
        dataset_names (list[str]): 学習に使用するデータセット名のリスト。
        negative_ratio (float): Choice 型のサンプルと合成ネガティブの合計に対する、合成ネガティブの混入比率。
        max_samples_per_dataset (int | None): データセットごとの最大取得サンプル数。データバランシングや高速検証に使用。
        type_sampling_alpha (float): 質問タイプの温度サンプリングの指数 α。型の抽出確率を件数の α 乗に比例させる。0 で型ごとに均等、1 で件数の比のまま。訓練にだけ使い、検証は全件を同じ順で読む。
        length_grouping (bool): 長さの近いサンプルを同じバッチへまとめるか。型の温度サンプリングで引いた並びを、大きな塊に区切り、塊の中で長さ順に並べてからバッチに分け、バッチの順を混ぜる。各サンプルの出現回数 (型の抽出確率) は変わらない。訓練にだけ使い、検証の順は変えない。
        length_group_chunk_multiplier (int): 長さ順に並べる塊の大きさの、バッチサイズに対する倍数。大きいほどバッチ内の長さがそろうが、バッチの構成が元の並びから離れる。`length_grouping` が真のときだけ使う。
        batch_size (int): デバイスあたりのミニバッチサイズ。
        gradient_accumulation_steps (int): 勾配累積ステップ数。
        learning_rate_backbone (float): 事前学習済みバックボーン Transformer レイヤーの学習率。
        learning_rate_embed (float): [OP] を含む入力埋め込み層の学習率。
        learning_rate_head (float): デシジョンヘッド (および OptionGatherLayer) の学習率。
        weight_decay (float): オプティマイザの重み減衰率。
        num_epochs (int): 学習エポック数。
        warmup_ratio (float): ウォームアップステップの比率。
        mixed_precision (str): 混合精度モード ('no', 'fp16', 'bf16')。
        max_grad_norm (float): 勾配クリッピングの最大ノルム。
        early_stopping_patience (int | None): 早期終了の許容エポック数。None の場合は早期終了なし。
        eval_metric (str): 最良チェックポイントおよび早期終了の判定に使用するメトリクス名。大きいほど良い指標 ('composite_metric', 'choice_accuracy', 'accuracy', 'score_qwk', 'noul_auc' 等) と、小さいほど良い指標 ('loss', 'score_mae', 'score_normalized_rps', 'choice_ece' 等) を、向きに従って比較する。向きの不明な名前と、学習前 (ゼロショット) の検証の結果に無い名前は ValueError になる。エポックの検証で定義できなかった指標 (正解と予測が単一の段階に揃った Score の QWK など) は、警告を出して改善とみなさず、学習は続ける。
        evaluate_position_bias (bool): 検証フェーズで Choice 型の選択肢順序シャッフル不変性 (位置バイアス) を自動評価するかどうか。
        seed (int): 乱数シード。
        output_dir (str): 成果物およびログのベース出力ディレクトリ。
        label_smoothing (float): Choice 型のラベル平滑化係数。0 で無効化。
        focal_gamma (float): Choice 型の Focal Loss 変調係数。0.0 で無効化。
        score_loss_type (str): Score 型損失種別 ('rps': K−1 で正規化した RPS、'emd': Wasserstein 順序尺度損失)。
        score_loss_power (int): Score 型 EMD 損失のべき数 (1: Smooth L1 / L1, 2: 二乗 Wasserstein)。
        noul_loss_type (str): Noul 型損失種別 ('bce': 2 候補の softmax の CE と同じ BCE、'asl': 非対称損失)。
        noul_pos_weight (float): Noul 型 BCE 損失における正例 (True) の重み係数。
        noul_label_smoothing (float): Noul 型 BCE 損失のラベル平滑化係数。0 で無効化。'asl' では使われない。
        contrastive_weight (float): 補助対照損失 (InfoNCE) の重み係数。0.0 で無効化。
        contrastive_temperature (float): 補助対照損失の温度パラメータ。
        choice_weight (float): マルチタスク損失における Choice 型の損失重み。
        score_weight (float): マルチタスク損失における Score 型の損失重み。
        noul_weight (float): マルチタスク損失における Noul 型の損失重み。
        description_bias_weight (float): 説明文の有無による偏りの罰則の係数。説明文のある候補と無い候補の平均ロジットの差の二乗に掛ける。0 で無効化。
        type_grad_norm_interval (int): 型ごとの勾配ノルムを測るバッチ間隔。型の数だけ逆伝播が増えるため、このバッチ数ごとに測る。0 で無効化。測る範囲は、決定ヘッドとバックボーン最終層のパラメータ。
        confident_wrong_threshold (float): Score で「確信を持って誤った」とみなす、正解の段階の確率の閾値。この値未満の確率を持つサンプルを数える。0 より大きく 1 以下。
    """

    model_name_or_path: str = DEFAULT_BACKBONE_MODEL_ID
    mlp_hidden_size: int | None = None
    max_sequence_length: int = MAX_SEQUENCE_LENGTH
    gradient_checkpointing: bool = False

    dataset_names: list[str] = field(
        default_factory=lambda: [
            "jglue_marc_ja",
            "jglue_jnli",
            "jglue_jsts",
            "jglue_jcommonsenseqa",
        ]
    )
    negative_ratio: float = 0.15
    max_samples_per_dataset: int | None = 5000
    type_sampling_alpha: float = DEFAULT_TYPE_SAMPLING_ALPHA

    length_grouping: bool = True
    length_group_chunk_multiplier: int = DEFAULT_LENGTH_GROUP_CHUNK_MULTIPLIER

    batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate_backbone: float = 2e-5
    learning_rate_embed: float = 5e-5
    learning_rate_head: float = 2e-4
    weight_decay: float = 0.01
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    mixed_precision: str = "no"
    max_grad_norm: float = 1.0
    early_stopping_patience: int | None = 3
    eval_metric: str = "composite_metric"
    evaluate_position_bias: bool = True

    # JevMultiTaskLoss 関連ハイパーパラメータ
    label_smoothing: float = 0.0
    focal_gamma: float = 0.0
    score_loss_type: str = "rps"
    score_loss_power: int = 2
    noul_loss_type: str = "bce"
    noul_pos_weight: float = 1.0
    noul_label_smoothing: float = 0.0
    contrastive_weight: float = 0.0
    contrastive_temperature: float = 0.07
    choice_weight: float = 1.0
    score_weight: float = 1.0
    noul_weight: float = 1.0
    description_bias_weight: float = 0.0

    # 型ごとの勾配の診断
    type_grad_norm_interval: int = DEFAULT_TYPE_GRAD_NORM_INTERVAL
    confident_wrong_threshold: float = DEFAULT_CONFIDENT_WRONG_THRESHOLD

    # 長系列拡張 & Late Chunking / InSeNT パラメータ
    use_yarn: bool = False
    original_max_position: int = 8192
    target_max_position: int = 16384
    yarn_alpha: float = 1.0
    yarn_beta: float = 32.0
    pooling_strategy: str = "mean"
    top_k_chunks: int = 5
    insent_weight: float = 0.0
    insent_temperature: float = 0.05
    insent_lambda_seq: float = 0.2

    seed: int = 42
    output_dir: str = "runs/sft"

    def to_dict(self) -> dict[str, Any]:
        """設定を辞書型に変換する。

        Returns:
            dict[str, Any]: 全フィールドの辞書表現。
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SFTConfig":
        """辞書型データから設定インスタンスを復元する。

        Args:
            data (dict[str, Any]): 設定パラメータ辞書。

        Returns:
            SFTConfig: 復元された設定インスタンス。
        """
        known_keys = set(cls.__dataclass_fields__.keys())
        filtered_data = {k: v for k, v in data.items() if k in known_keys}
        return cls(**filtered_data)

    def to_yaml(self) -> str:
        """設定を YAML 文字列として出力する。

        Returns:
            str: 整形された YAML 文字列。
        """
        return yaml.dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def save_yaml(self, path: Path | str) -> Path:
        """設定を YAML ファイルとして保存する。

        Args:
            path (Path | str): 保存先ファイルパス。

        Returns:
            Path: 保存されたファイルパス。
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(self.to_yaml(), encoding="utf-8")
        logger.info("SFT 設定を YAML に保存しました: %s。", save_path)
        return save_path

    @classmethod
    def from_yaml(cls, path_or_content: Path | str) -> "SFTConfig":
        """YAML ファイルパスまたは YAML 文字列から設定を読み込む。

        Args:
            path_or_content (Path | str): ファイルパスまたは YAML 文字列。

        Returns:
            SFTConfig: 復元された設定インスタンス。
        """
        path = Path(path_or_content)
        if path.is_file():
            content = path.read_text(encoding="utf-8")
        else:
            content = str(path_or_content)
        data = yaml.safe_load(content)
        if not isinstance(data, dict):
            raise TypeError(f"YAML のパース結果が辞書型ではありません: {type(data)}。")
        return cls.from_dict(data)

    def to_json(self, indent: int = 2) -> str:
        """設定を JSON 文字列として出力する。

        Args:
            indent (int): インデント幅。

        Returns:
            str: 整形された JSON 文字列。
        """
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save_json(self, path: Path | str) -> Path:
        """設定を JSON ファイルとして保存する。

        Args:
            path (Path | str): 保存先ファイルパス。

        Returns:
            Path: 保存されたファイルパス。
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(self.to_json(), encoding="utf-8")
        logger.info("SFT 設定を JSON に保存しました: %s。", save_path)
        return save_path

    @classmethod
    def from_json(cls, path_or_content: Path | str) -> "SFTConfig":
        """JSON ファイルパスまたは JSON 文字列から設定を読み込む。

        Args:
            path_or_content (Path | str): ファイルパスまたは JSON 文字列。

        Returns:
            SFTConfig: 復元された設定インスタンス。
        """
        path = Path(path_or_content)
        if path.is_file():
            content = path.read_text(encoding="utf-8")
        else:
            content = str(path_or_content)
        data = json.loads(content)
        if not isinstance(data, dict):
            raise TypeError(f"JSON のパース結果が辞書型ではありません: {type(data)}。")
        return cls.from_dict(data)

    def save(self, path: Path | str) -> Path:
        """拡張子に応じて YAML または JSON で設定を自動保存する。

        Args:
            path (Path | str): 保存先ファイルパス。

        Returns:
            Path: 保存されたファイルパス。
        """
        save_path = Path(path)
        if save_path.suffix.lower() in [".yaml", ".yml"]:
            return self.save_yaml(save_path)
        return self.save_json(save_path)
