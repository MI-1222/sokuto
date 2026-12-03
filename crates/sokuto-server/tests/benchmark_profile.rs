//! # Pillar 1: 本番パイプライン経由のレイテンシ検証スイート
//!
//! HTTP ハンドラーと同一の経路 (`SystemOneRequest::validate` → `InferenceService::execute`) で
//! 4 つの代表シナリオを実行し、ガードレール、`spawn_blocking` によるスレッド転送、
//! トークナイズ (`prompt_tokens` 算出用の全質問分を含む)、ONNX forward、OOD 計算、
//! ゲーティング、後処理ガードレールをすべて含むエンドツーエンドのパーセンタイル分布と、
//! シナリオ A (単一質問) の p50 が 300ms 未満であることを検証する。
//! 300ms は、極端な性能の劣化を検出するための緩い上限で、性能の目標値ではない。
//!
//! HTTP ソケット I/O と JSON のデシリアライズ・シリアライズは計測対象外である。
//! 区間別の内訳は本番サービス内部の計装が必要となるため、このスイートでは扱わない。

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{BenchmarkStats, ScenarioBuilder, init_production_like_app_state};
use sokuto_core::schema::SystemOneRequest;
use sokuto_server::InferenceService;

/// 単一リクエストを本番と同一の経路で実行し、所要時間と回答数を返す。
///
/// `system_one_handler` と同様に `validate` を経て `InferenceService::execute` を呼び出す。
/// 所要時間にはリクエストの検証から回答の返却までが含まれる。
///
/// # 引数
/// - `service`: 本番と同一構成の推論サービス。
/// - `req`: 実行対象のリクエスト。
///
/// # Panics
/// 検証または推論に失敗した場合、もしくは回答数が質問数と一致しない場合。
async fn measure_single_request(service: &InferenceService, req: SystemOneRequest) -> Duration {
    let question_count = req.questions.len();

    let start = Instant::now();
    req.validate().expect("スキーマ検証に失敗しました。");
    let output = service
        .execute(req, None)
        .await
        .expect("推論サービスの実行に失敗しました。");
    let elapsed = start.elapsed();

    assert_eq!(
        output.answers.len(),
        question_count,
        "回答数が質問数と一致しません。"
    );
    elapsed
}

#[tokio::test]
async fn test_pillar1_latency_via_inference_service() {
    // 本番と同じくゲーティングを有効にした構成で計測する。
    let state = match init_production_like_app_state(128, 1) {
        Some(s) => s,
        None => {
            eprintln!("モデルファイルが見つからないため、ベンチマークをスキップします。");
            return;
        }
    };

    println!("\n================================================================================");
    println!(" [Pillar 1] 本番パイプライン経由 (InferenceService::execute) レイテンシ検証");
    println!("================================================================================\n");

    // 環境変数 SOKUTO_BENCH_FULL=1 が設定されている場合はフル試行、通常テスト時は軽量試行とする。
    let is_full_bench = std::env::var("SOKUTO_BENCH_FULL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // 1. ウォームアップ実行 (コールドスタートの排除)
    let warmup_count = if is_full_bench { 20 } else { 3 };
    let service = InferenceService::new(Arc::clone(&state));

    println!("ウォームアップを {} 回実行中...", warmup_count);
    let warmup_req = ScenarioBuilder::build_lightweight();
    for _ in 0..warmup_count {
        measure_single_request(&service, warmup_req.clone()).await;
    }
    println!("ウォームアップ完了。キャッシュおよびアリーナ確保が定常化しました。\n");

    // 測定シナリオ定義
    let scenarios = vec![
        (
            "Scenario A: Lightweight (Choice x 1)",
            ScenarioBuilder::build_lightweight(),
            if is_full_bench { 30 } else { 5 },
        ),
        (
            "Scenario B: Prefix-Sharing (Mixed x 8)",
            ScenarioBuilder::build_prefix_sharing_batch(),
            if is_full_bench { 20 } else { 3 },
        ),
        (
            "Scenario C: Coarse-to-Fine (77 Options x 1)",
            ScenarioBuilder::build_coarse_to_fine_77(),
            if is_full_bench { 20 } else { 3 },
        ),
        (
            "Scenario D: Stress Heavy (State 2000tok, 16 Questions)",
            ScenarioBuilder::build_stress_heavy(),
            if is_full_bench { 10 } else { 2 },
        ),
    ];

    let mut overall_stats = Vec::new();

    for (name, req_template, iterations) in scenarios {
        let mut total_durations = Vec::with_capacity(iterations);

        let q_count = req_template.questions.len();
        let loop_start = Instant::now();

        for _ in 0..iterations {
            total_durations.push(measure_single_request(&service, req_template.clone()).await);
        }

        let loop_elapsed = loop_start.elapsed();
        let stats = BenchmarkStats::calculate(name, total_durations, q_count, loop_elapsed);
        overall_stats.push(stats.clone());

        println!("### {}", name);
        println!("- 試行回数: {} 回, 質問数/Req: {} 問", iterations, q_count);
        println!(
            "- レイテンシ: p50 = {:.2} ms, p95 = {:.2} ms, p99 = {:.2} ms, Mean = {:.2} ms",
            stats.p50.as_secs_f64() * 1000.0,
            stats.p95.as_secs_f64() * 1000.0,
            stats.p99.as_secs_f64() * 1000.0,
            stats.mean.as_secs_f64() * 1000.0,
        );
        println!(
            "- スループット: RPS = {:.2} req/s, DPS = {:.2} decisions/s",
            stats.rps, stats.dps
        );
        println!();
    }

    println!("#### [総合サマリーテーブル]");
    println!(
        "| シナリオ | サンプル数 | 最小 | p50 (中央値) | p95 | p99 | RPS | DPS (スループット) |"
    );
    println!("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |");
    for s in &overall_stats {
        println!("{}", s.to_markdown_row());
    }
    println!();

    // シナリオ A (Lightweight) の p50 が、緩い上限 (300ms) を超えていないことを検証
    let scenario_a = &overall_stats[0];
    let p50_millis = scenario_a.p50.as_secs_f64() * 1000.0;
    println!(
        "[判定] シナリオ A 単一即応 p50: {:.2} ms (上限 300.0 ms)",
        p50_millis
    );
    assert!(
        p50_millis < 300.0,
        "CPU環境での単一質問 p50 ({:.2} ms) が上限 300ms を超過しました。",
        p50_millis
    );
}
