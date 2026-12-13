# 第三者のデータの帰属表示

このリポジトリは、MIT License ([LICENSE](../../../../LICENSE)) で公開しています。
ただし、このディレクトリの次のデータは第三者の著作物を含み、そのライセンスに従います。

## CLINC150

`clinc150_oos_ja.json` は、CLINC150 の範囲外 (out-of-scope) の発話を、日本語に訳したものです。
原文は、同じファイルの `english` に併記しています。

- 原典: CLINC150 (`clinc/oos-eval`、`plus` の `test` の範囲外の発話)
  - 作者: Stefan Larson ほか
  - 論文: "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction" (EMNLP-IJCNLP 2019)
  - 配布元: https://github.com/clinc/oos-eval
- ライセンス: Creative Commons Attribution 3.0 (CC BY 3.0) https://creativecommons.org/licenses/by/3.0/
- 変更の内容
  - 範囲外の発話のうち、100 件を選び、日本語に訳しました (翻案)
  - 金融、時刻、天気など業務の候補群や、MASSIVE の意図と話題が重なる発話は、除きました
  - 日本語訳は、本プロジェクトによるものです。原典の作者による訳ではなく、原典の作者や配布元が、この訳や本プロジェクトを推奨するものでもありません
- 用途: 配布モデルの評価 (OOD 検知の評価) だけに使っています。配布モデルの学習には使っていません
