"""学習データの変換、合成、整形。

データセットを統一スキーマ `UnifiedSample` に変換し (`converters/`)、
プロンプトの組み立て、トークン化、バッチ化までを受け持つ。
LLM による合成データの生成 (`synthetic/`)、ベンチマークのデータ (`benchmarks/`)、
評価セットとの重なりの検査 (`contamination.py`) も置く。
各モジュールは名前を指定して直接 import する (`from data.schema import UnifiedSample`)。
"""
