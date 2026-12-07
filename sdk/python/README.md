# sokuto Python SDK

日本語特化・TypeSafe AI「sokuto (System One)」の Python クライアント SDK です。
文章生成を行わず、Pydantic v2 スキーマから型安全な決定（Choice, Score, Noul）を取得します。

## インストール

パッケージ名は `sokuto-sdk` で、Python 3.13 以上が必要です。PyPI には公開していないため、リポジトリのディレクトリから入れます。

```bash
pip install ./sdk/python
```

## クイックスタート

サーバー (`sokuto-server`) を既定のポート 3000 で起動しておきます。

```python
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from sokuto.schema import SokutoClient, Uncertain


class TriageDecision(BaseModel):
    category: Literal["tech", "billing", "fraud"] = Field(description="問い合わせカテゴリ。")
    is_urgent: bool = Field(description="至急対応が必要か。")
    severity: Uncertain[Annotated[int, Field(ge=1, le=5, description="重要度 (1〜5)。")]]


client = SokutoClient(base_url="http://localhost:3000")
result = client.predict(TriageDecision, state="ログインできずに困っています。")

# 出力は一例である。値はモデルと入力によって変わる。
print(result.category)  # "tech"
print(result.is_urgent)  # True
print(result.severity.value)  # 4
print(result.severity.meta.confidence)  # 0.94
```
