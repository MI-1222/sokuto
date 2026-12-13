"""データセットを `UnifiedSample` に変換する変換器。

公開データセットのほか、合成データ、ベンチマーク、組み込みの文書を読む変換器もある。
変換器は `base.BaseDatasetConverter` を継承する。
学習に使う変換器は、`data.builders.UnifiedDatasetBuilder` に登録名で登録する。
"""
