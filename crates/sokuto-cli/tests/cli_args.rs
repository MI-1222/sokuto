//! # CLI 引数パース統合テスト
//!
//! `clap` を用いた各サブコマンドの引数パース、
//! デフォルト値設定、およびオプション指定の正当性を検証する。

use std::path::PathBuf;

use clap::builder::Resettable;
use clap::{CommandFactory, Parser};
use sokuto_cli::{BenchmarkScenario, Cli, Commands, ExecutionProviderArg};

#[test]
fn test_parse_export_openapi_default() {
    let args = ["sokuto", "export-openapi"];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::ExportOpenapi { output } => {
            assert_eq!(output, None);
        }
        _ => panic!("ExportOpenapi コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_export_openapi_with_output() {
    let args = ["sokuto", "export-openapi", "--output", "openapi.json"];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::ExportOpenapi { output } => {
            assert_eq!(output, Some(PathBuf::from("openapi.json")));
        }
        _ => panic!("ExportOpenapi コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_serve_defaults() {
    let args = ["sokuto", "serve"];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.host, "0.0.0.0");
            assert_eq!(args.port, 3000);
            assert_eq!(args.model_dir, PathBuf::from("models/default"));
            assert_eq!(args.session.pool_size, 1);
            assert_eq!(args.session.provider, None);
            assert_eq!(args.session.intra_threads, None);
            assert_eq!(args.session.inter_threads, None);
            assert!(!args.session.no_mem_arena);
            assert!(!args.session.allow_contract_v1);
            assert_eq!(args.reference_time, None);
            assert!(!args.no_attach_reference_time);
        }
        _ => panic!("Serve コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_serve_reference_time_options() {
    let args = [
        "sokuto",
        "serve",
        "--reference-time",
        "2026-01-01T00:00:00Z",
        "--no-attach-reference-time",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.reference_time.as_deref(), Some("2026-01-01T00:00:00Z"));
            assert!(args.no_attach_reference_time);
        }
        _ => panic!("Serve コマンドのパースに失敗。"),
    }
}

/// 基準時刻の 2 つの引数は、`sokuto-server` と同じ名前の環境変数を参照する。
#[test]
fn test_serve_reference_time_args_read_env() {
    let command = Cli::command();
    let serve = command
        .find_subcommand("serve")
        .expect("serve サブコマンドがあること。");

    for (id, env) in [
        ("reference_time", "SOKUTO_REFERENCE_TIME"),
        (
            "no_attach_reference_time",
            "SOKUTO_NO_ATTACH_REFERENCE_TIME",
        ),
    ] {
        let arg = serve
            .get_arguments()
            .find(|arg| arg.get_id() == id)
            .unwrap_or_else(|| panic!("引数 `{id}` があること。"));
        assert_eq!(
            arg.get_env().and_then(|name| name.to_str()),
            Some(env),
            "引数 `{id}` の環境変数が不一致。"
        );
    }
}

/// 付加を止める指定の値は、`sokuto-server` の環境変数の解釈と同じ結果になる。
///
/// プロセスの環境変数を変えないよう、環境変数の参照を外した引数の既定値として値を渡す。
#[test]
fn test_serve_no_attach_reference_time_values_follow_server_rule() {
    for (raw, expected) in [
        ("1", true),
        ("true", true),
        ("YES", true),
        ("on", true),
        ("0", false),
        ("false", false),
        ("no", false),
        ("OFF", false),
        // 真偽値として解釈できない値は、既定 (付加する) になる。
        ("", false),
        ("maybe", false),
        ("y", false),
    ] {
        let command = Cli::command().mut_subcommand("serve", |serve| {
            serve.mut_arg("no_attach_reference_time", |arg| {
                arg.env(Resettable::Reset).default_value(raw)
            })
        });
        let matches = command
            .try_get_matches_from(["sokuto", "serve"])
            .unwrap_or_else(|err| panic!("値 `{raw}` の解釈に失敗: {err}"));
        let no_attach = matches
            .subcommand_matches("serve")
            .expect("serve サブコマンドの解析結果があること。")
            .get_flag("no_attach_reference_time");
        assert_eq!(no_attach, expected, "値 `{raw}` の解釈が不一致。");
    }
}

/// 旧構成のモデルの互換フラグは、`serve` と `benchmark` の両方で指定でき、セッション設定に反映される。
#[test]
fn test_parse_allow_contract_v1_flag_reaches_session_config() {
    for subcommand in ["serve", "benchmark"] {
        let args = ["sokuto", subcommand, "--allow-contract-v1"];
        let cli = Cli::try_parse_from(args)
            .unwrap_or_else(|err| panic!("{subcommand} の引数パースに失敗: {err}"));
        let session = match cli.command {
            Commands::Serve(args) => args.session,
            Commands::Benchmark(args) => args.session,
            _ => panic!("serve または benchmark としてパースされること。"),
        };
        assert!(session.allow_contract_v1, "{subcommand}");
        assert!(session.build_config().allow_contract_v1, "{subcommand}");
    }
}

/// `SOKUTO_ALLOW_CONTRACT_V1` の値は、`sokuto-server` と同じ規則で解釈する。
#[test]
fn test_serve_allow_contract_v1_values_follow_server_rule() {
    for (raw, expected) in [
        ("1", true),
        ("true", true),
        ("YES", true),
        ("on", true),
        ("0", false),
        ("false", false),
        ("no", false),
        ("OFF", false),
        // 真偽値として解釈できない値は、既定 (拒否) になる。
        ("", false),
        ("maybe", false),
        ("y", false),
    ] {
        let command = Cli::command().mut_subcommand("serve", |serve| {
            serve.mut_arg("allow_contract_v1", |arg| {
                arg.env(Resettable::Reset).default_value(raw)
            })
        });
        let matches = command
            .try_get_matches_from(["sokuto", "serve"])
            .unwrap_or_else(|err| panic!("値 `{raw}` の解釈に失敗: {err}"));
        let allow = matches
            .subcommand_matches("serve")
            .expect("serve サブコマンドの解析結果があること。")
            .get_flag("allow_contract_v1");
        assert_eq!(allow, expected, "値 `{raw}` の解釈が不一致。");
    }
}

/// 互換フラグの環境変数名が、引数の定義と一致する。
#[test]
fn test_allow_contract_v1_arg_reads_expected_env() {
    let command = Cli::command();
    for subcommand in ["serve", "benchmark"] {
        let arg = command
            .find_subcommand(subcommand)
            .and_then(|sub| {
                sub.get_arguments()
                    .find(|arg| arg.get_id() == "allow_contract_v1")
            })
            .unwrap_or_else(|| panic!("{subcommand} に互換フラグの引数があること。"));
        assert_eq!(
            arg.get_env().and_then(|env| env.to_str()),
            Some("SOKUTO_ALLOW_CONTRACT_V1"),
            "{subcommand}"
        );
    }
}

#[test]
fn test_parse_serve_custom_options() {
    let args = [
        "sokuto",
        "serve",
        "-H",
        "127.0.0.1",
        "-p",
        "8080",
        "-m",
        "custom_models",
        "--pool-size",
        "4",
        "--provider",
        "cpu",
        "--intra-threads",
        "4",
        "--inter-threads",
        "2",
        "--no-mem-arena",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Serve(args) => {
            assert_eq!(args.host, "127.0.0.1");
            assert_eq!(args.port, 8080);
            assert_eq!(args.model_dir, PathBuf::from("custom_models"));
            assert_eq!(args.session.pool_size, 4);
            assert_eq!(args.session.provider, Some(ExecutionProviderArg::Cpu));
            assert_eq!(args.session.intra_threads, Some(4));
            assert_eq!(args.session.inter_threads, Some(2));
            assert!(args.session.no_mem_arena);
        }
        _ => panic!("Serve コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_benchmark_defaults() {
    let args = ["sokuto", "benchmark"];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Benchmark(args) => {
            assert_eq!(args.model_dir, PathBuf::from("models/default"));
            assert_eq!(args.iterations, 50);
            assert_eq!(args.warmup, 10);
            assert_eq!(args.scenario, BenchmarkScenario::All);
            assert_eq!(args.session.pool_size, 1);
            assert_eq!(args.session.provider, None);
            assert_eq!(args.session.intra_threads, None);
            assert_eq!(args.session.inter_threads, None);
            assert!(!args.session.no_mem_arena);
            assert!(!args.session.allow_contract_v1);
            assert!(!args.json);
        }
        _ => panic!("Benchmark コマンドのパースに失敗。"),
    }
}

#[test]
fn test_parse_benchmark_custom_options() {
    let args = [
        "sokuto",
        "benchmark",
        "-m",
        "bench_model",
        "-n",
        "100",
        "-w",
        "20",
        "--provider",
        "coreml",
        "-s",
        "batch",
        "--pool-size",
        "4",
        "--intra-threads",
        "2",
        "--inter-threads",
        "1",
        "--no-mem-arena",
        "--json",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Benchmark(args) => {
            assert_eq!(args.model_dir, PathBuf::from("bench_model"));
            assert_eq!(args.iterations, 100);
            assert_eq!(args.warmup, 20);
            assert_eq!(args.scenario, BenchmarkScenario::Batch);
            assert_eq!(args.session.pool_size, 4);
            assert_eq!(args.session.provider, Some(ExecutionProviderArg::Coreml));
            assert_eq!(args.session.intra_threads, Some(2));
            assert_eq!(args.session.inter_threads, Some(1));
            assert!(args.session.no_mem_arena);
            assert!(args.json);
        }
        _ => panic!("Benchmark コマンドのパースに失敗。"),
    }
}

#[test]
fn test_parse_benchmark_unknown_provider_fails() {
    let args = ["sokuto", "benchmark", "--provider", "unknown_backend"];
    let result = Cli::try_parse_from(args);
    assert!(result.is_err(), "未知の provider はエラーになること。");
}

#[test]
fn test_parse_benchmark_iterations_zero_fails() {
    // 0 はバリデーションエラーとなる
    let args_zero = ["sokuto", "benchmark", "-n", "0"];
    let result_zero = Cli::try_parse_from(args_zero);
    assert!(
        result_zero.is_err(),
        "iterations に 0 を指定した場合はパースエラーとなること。"
    );

    // 1 以上は正常にパースできる
    let args_valid = ["sokuto", "benchmark", "-n", "1"];
    let cli = Cli::try_parse_from(args_valid).expect("iterations=1 は正常にパースできること。");
    match cli.command {
        Commands::Benchmark(b_args) => {
            assert_eq!(b_args.iterations, 1);
        }
        _ => panic!("Benchmark コマンドであること。"),
    }
}

#[test]
fn test_parse_serve_unknown_provider_fails() {
    let args = ["sokuto", "serve", "--provider", "invalid_backend"];
    let result = Cli::try_parse_from(args);
    assert!(result.is_err(), "未知の provider はエラーになること。");
}

#[test]
fn test_parse_benchmark_unknown_scenario_fails() {
    let args = ["sokuto", "benchmark", "--scenario", "unknown_scenario"];
    let result = Cli::try_parse_from(args);
    assert!(
        result.is_err(),
        "未知のシナリオ指定時にパースエラーで拒否されることに成功。"
    );
}

#[test]
fn test_parse_quantize_defaults() {
    let args = [
        "sokuto",
        "quantize",
        "--checkpoint",
        "runs/sft/best_checkpoint",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Quantize(args) => {
            assert_eq!(args.model_dir, PathBuf::from("models/default"));
            assert_eq!(args.output_dir, PathBuf::from("models/quantized"));
            assert_eq!(args.checkpoint, PathBuf::from("runs/sft/best_checkpoint"));
            assert!(args.per_channel);
            assert!(args.verify);
            assert_eq!(args.script_path, None);
        }
        _ => panic!("Quantize コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_quantize_requires_checkpoint() {
    let args = ["sokuto", "quantize"];
    let result = Cli::try_parse_from(args);
    let err = result.expect_err("チェックポイントを省いた場合にパースエラーで拒否されること。");
    assert!(
        err.to_string().contains("--checkpoint"),
        "エラーに --checkpoint が含まれること: {err}"
    );
}

#[test]
fn test_parse_quantize_custom_options() {
    let args = [
        "sokuto",
        "quantize",
        "--model-dir",
        "input_dir",
        "--output-dir",
        "output_dir",
        "--checkpoint",
        "ckpt_dir",
        "--per-channel=false",
        "--verify=false",
        "--script-path",
        "custom/quantize.py",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Quantize(args) => {
            assert_eq!(args.model_dir, PathBuf::from("input_dir"));
            assert_eq!(args.output_dir, PathBuf::from("output_dir"));
            assert_eq!(args.checkpoint, PathBuf::from("ckpt_dir"));
            assert!(!args.per_channel);
            assert!(!args.verify);
            assert_eq!(args.script_path, Some(PathBuf::from("custom/quantize.py")));
        }
        _ => panic!("Quantize コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_healthcheck_defaults() {
    let args = ["sokuto", "healthcheck"];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Healthcheck(args) => {
            assert_eq!(args.url, "http://127.0.0.1:3000/ready");
            assert_eq!(args.timeout_secs, 3);
        }
        _ => panic!("Healthcheck コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_healthcheck_custom() {
    let args = [
        "sokuto",
        "healthcheck",
        "-u",
        "http://localhost:8080/health",
        "-t",
        "5",
    ];
    let cli = Cli::try_parse_from(args).expect("引数パースに成功すること。");

    match cli.command {
        Commands::Healthcheck(args) => {
            assert_eq!(args.url, "http://localhost:8080/health");
            assert_eq!(args.timeout_secs, 5);
        }
        _ => panic!("Healthcheck コマンドがパースされること。"),
    }
}

#[test]
fn test_parse_invalid_command() {
    let args = ["sokuto", "unknown-command"];
    let result = Cli::try_parse_from(args);
    assert!(
        result.is_err(),
        "未定義のコマンドはパースエラーとなること。"
    );
}
