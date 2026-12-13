"""学習のテストで、実際のバックボーンとトークナイザの代わりに使う軽量な部品。"""

from pathlib import Path
from typing import Any

import torch
from torch import nn


class DummyBackboneConfig:
    """ダミーのバックボーン設定。"""

    hidden_size: int = 16


class DummyBackbone(nn.Module):
    """単体テスト用の軽量ダミーバックボーン。"""

    def __init__(self, vocab_size: int = 100, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = DummyBackboneConfig()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        """トークンの埋め込みを、そのまま最後の隠れ状態として返す。

        Args:
            input_ids (torch.Tensor): トークン ID。形は `[batch, seq_len]`。
            attention_mask (torch.Tensor): 使わない。バックボーンの引数に合わせるために受け取る。

        Returns:
            Any: `last_hidden_state` (形は `[batch, seq_len, hidden_size]`) を持つオブジェクト。
        """

        class Output:
            """`last_hidden_state` だけを持つ、バックボーンの出力の代わり。"""

            def __init__(self, hidden_state: torch.Tensor) -> None:
                self.last_hidden_state = hidden_state

        emb = self.embedding(input_ids)
        return Output(emb)


class DummyTokenizer:
    """単体テスト用のモックトークナイザー。"""

    pad_token_id: int = 0

    def save_pretrained(self, output_dir: Path | str) -> None:
        """空の `tokenizer.json` だけを書き出す。

        Args:
            output_dir (Path | str): 書き出し先のディレクトリ。無ければ作る。
        """
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer.json").write_text("{}", encoding="utf-8")
