# sokuto (_即答 - Sokuto_)

**A Japanese-specialized local / on-premises inference platform modeled on the API shape and design of TypeSafe AI's "Jev (System One)"**

A non-autoregressive decision engine that performs zero text generation, returning typed probabilistic decisions in milliseconds via a single forward pass with native Japanese ModernBERT (`modernbert-ja`).

<div style="text-align: center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v0.4.0-beta.1](https://img.shields.io/badge/Release-v0.4.0--beta.1-informational.svg)](https://github.com/MI-1222/sokuto/releases)
[![Rust: 2024 Edition](https://img.shields.io/badge/Rust-2024_Edition-orange.svg?logo=rust)](Cargo.toml)
[![Docker: Multi-Arch](https://img.shields.io/badge/Docker-Multi--Arch-2496ED.svg?logo=docker)](docker-compose.yml)
[![Tier 1: 130M-INT8](https://img.shields.io/badge/Tier_1-130M--INT8_13ms-success.svg)](https://huggingface.co/MI-1222/sokuto-ja-130m-int8)
[![Tier 2: 310M-INT8](https://img.shields.io/badge/Tier_2-310M--INT8_23ms-success.svg)](https://huggingface.co/MI-1222/sokuto-ja-310m-int8)

[日本語](README.md) | English

</div>

---

## Jev / System One Model

Most LLMs generate long-form text sequentially token-by-token, mimicking human "slow thinking (System 2)."

However, in backend decision-making workflows such as automated routing, triage, and filtering, what systems truly require is not deliberate conversational commentary, but **instant answers** accompanied by **strictly typed probability distributions**. Those probabilities should match the actual accuracy (be calibrated), but the released sokuto models are not yet well calibrated ([Limitations of the Released Models](#limitations-of-the-released-models)).

```mermaid
flowchart TD
  subgraph Input ["Input"]
    State["Unstructured Text / JSON State"]
    Questions["Typed Question Schema (Questions)"]
  end

  Engine["sokuto Inference Engine<br />(Single Forward Pass / Zero Text Generation)"]

  subgraph Output ["Output"]
    Decision["Strictly Typed Decision<br />(Choice / Score / Noul)"]
    Distribution["Typed Probability Distribution & Confidence Score"]
  end

  State --> Engine
  Questions --> Engine
  Engine -->|"Low Latency (about 13–23ms per Choice question, K=3, short input, on CPU, p50)"| Decision
  Engine -->|"Probability Output"| Distribution
```

`sokuto` is an inference engine designed to apply the idea of the **System One Model (an intuitive, high-speed decision model)** advocated by TypeSafe AI completely offline within a native Japanese linguistic environment (powered by ModernBERT-ja backbones).
The models are small encoders (130M and 310M), and their decision accuracy is limited ([Limitations of the Released Models](#limitations-of-the-released-models)).

- **Zero Text Generation**: Because no text is generated, latency does not grow with the number of generated tokens, and generation timeouts do not occur. Latency does grow with input length and the number of questions.
- **No Schema or Parse Errors**: Outputs are constrained a priori to three core primitives: `Choice` (single selection from multiple options), `Score` (ordinal evaluation such as a 5-level scale; levels are counted from 0), and `Noul` (binary Yes/No probability). Because outputs come from schema-constrained heads, JSON parse failures and schema violations cannot occur by design. In the diagnostic evaluations, there were no inference failures in any run. A correct type, however, does not mean a correct decision.
- **Probability Output**: The project includes post-hoc temperature scaling and an RLCD training phase based on strictly proper scoring rules. However, the currently released models are not well calibrated (Adaptive ECE of about 27–32% for Choice). See [Accuracy & Calibration](docs/benchmarks/accuracy-calibration.md).
- **Helmholtz Free Energy OOD Safety Valve**: Detects undefined, out-of-domain (OOD) inputs using Helmholtz free energy, enabling automated rejection or escalation. Results on a hand-made set of 26 examples are listed with their conditions in [OOD Evaluation](docs/benchmarks/ood-evaluation.md).

---

## Why This Project?

### 1. Operational Realities: Excessive Quality, Latency, and Cost of Autoregressive LLMs

In modern enterprise workflows (e.g., customer support auto-triage, fraud detection in transaction/access logs, compliance checks), what models are repeatedly tasked to deliver is not polite chat replies, but **"typed decisions (categories, scores, booleans) returned in milliseconds, with probabilities that match the actual accuracy."**
However, deploying general autoregressive LLMs as decision engines presents fundamental operational challenges:

1. **Inflated Latency and High Operating Costs**: Sequential token generation makes latency per request grow with the number of generated tokens, demanding expensive GPU clusters for high-throughput batch or real-time pipelines.
2. **Persistent Type Breakdown and Parse Failures**: Even with JSON Mode or strict prompt engineering, the catastrophic risk of syntax corruption or stray Markdown halting downstream services cannot be reduced to zero.
3. **Statistical Unjustifiability of Probabilities (Severe Overconfidence)**: Autoregressive LLM probabilities are not statistically calibrated, often producing high confidence even on incorrect predictions. The released sokuto models are not well calibrated either, so this problem is not yet solved ([Limitations of the Released Models](#limitations-of-the-released-models)).
4. **Data Privacy and Air-Gapped Network Constraints**: Transmitting sensitive corporate or personal data to commercial cloud APIs (ChatGPT, Claude, TypeSafe Jev, etc.) is frequently prohibited in on-premises and air-gapped secure environments.

### 2. Engineering Decisions & Architectural Evolution

This project was started with the aim of reproducing the architectural principles of TypeSafe AI's "Jev" locally.
The current released models are small encoders (130M and 310M), and their decision accuracy falls short of large decision models served through APIs ([Comparison with Other Decision Models](#comparison-with-other-decision-models-japanese)).

- **Adoption of Japanese-Specialized Backbone (`modernbert-ja`)**
  - **Failures Faced**: The initial prototype (v0.2.1) used an English ModernBERT. On Japanese input, tokens were over-fragmented and the output probabilities collapsed to a uniform distribution (see [Benchmarks Overview](docs/benchmarks/index.md)).
  - **Technical Choice**: Migrated to `sbintuitions/modernbert-ja-130m` / `310m`, which require no morphological analyzer, integrate cleanly with Rust, and are optimized for Japanese. The special `[OP]` token is initialized with embedding centroids. On the Banking77-ja diagnostic evaluation (K=8, with descriptions, 770 questions), Tier 2 reaches about 86% on Choice. Tier 1 reaches about 58%, a large gap to Tier 2.
- **Task-Specific Losses & Probability Calibration**
  - **Failures Faced**: In v0.2.1, the optimal temperature found by post-hoc temperature scaling was pegged at the upper bound ($T = 5.0$), as recorded in the v0.2.2 pull request ([#1](https://github.com/MI-1222/sokuto/pull/1)). The cause was not isolated in the records. Furthermore, applying standard multi-class Softmax to ordinal scores broke monotonicity, and binary classification (Noul) suffered from lax boundary discrimination and poor sensitivity.
  - **Technical Choice**: The current training defaults use CE for Choice, the Ranked Probability Score (RPS) loss for Score, and BCE for Noul. Label smoothing and Asymmetric Loss (ASL) are optional settings, and Cumulative Link regression (CORAL) is a previous configuration that no longer exists in the current code. The code also contains an RLCD training phase based on strictly proper scoring rules, but **the currently released models did not go through RLCD**.
  - **Current State**: The released models are not well calibrated. On the diagnostic evaluation (Banking77-ja, K=8), Adaptive ECE is about 27% for Tier 1 (overconfident) and about 32% for Tier 2 (underconfident). There is currently no measurement showing a low post-calibration ECE.
- **Permutation Equivariant Attention (SAB) & Symbol Perturbation Training**
  - **Problems Targeted**: "Symbol frequency bias" (e.g., when presented with "Urgency 1: Minor" vs "Urgency 5: Outage", models can be pulled toward "Urgency 1" by the frequent digit token "1") and positional bias, where option order affects predictions.
  - **Technical Choice**: Designed a custom Set Attention Block (SAB) ensuring permutation equivariance, and adopted random symbol perturbation training and prefix normalization.
  - **Current State**: Only Tier 2 has SAB; Tier 1 does not. Even on Tier 2, probabilities change when candidates are reordered (on the diagnostic evaluation, the mean change is about 0.73–4.1%, the maximum is about 37–89% depending on the condition, and the top candidate changes for about 11–95% of questions). The effect on symbol bias has not been quantified yet.
- **Helmholtz Free Energy OOD Safety Valve**
  - **Failures Faced**: Discriminative models can suffer from "false overconfidence on undefined inputs"—forcing a choice with high confidence even when none of the options applies to the input (e.g., unknown inquiries or corrupt logs), which is a serious operational risk.
  - **Technical Choice**: Integrated a low-temperature safety circuit derived from Helmholtz free energy principles (the released Tier 2 sets $T_{\text{energy}}=0.15$; the released Tier 1 has no threshold settings and decides with the defaults). This equips the system with an automated safety valve that recognizes when it "does not know," rejecting the request or escalating to higher-tier System 2 LLMs or human reviewers. On a hand-made set of 26 examples (13 ID, 13 OOD), the OOD detection rate (recall) is **about 92%** (12/13) on both tiers (Tier 1 with threshold τ=2.5, which is not included in the release). Tier 2 also rejects about 31% (4/13) of the ID examples, and the thresholds were tuned on the same 26 examples.
- **Pure Rust Runtime**
  - **Challenges Faced**: Python/PyTorch runtimes introduced the Global Interpreter Lock (GIL) and multi-gigabyte memory footprints, making stable millisecond latencies difficult on edge or cost-effective CPU servers.
  - **Technical Choice**: Removed the Python runtime from inference serving and implemented it with Rust + ONNX Runtime. The probability functions write into caller-provided buffers and do not allocate on the heap inside the function.
  - **Current State**: On CPU only, a single Choice (K=3) question on a short input takes **about 13ms** on Tier 1 and **about 23ms** on Tier 2 (p50, Apple Silicon Mac, tokenization + forward pass). A Score (K=5) question takes about 18ms and about 34ms. Through the server with a realistic input (about 160 tokens, K=8), Tier 1 takes about 25–30ms and Tier 2 takes about 50–60ms. The file sizes are 278.4 MiB (Tier 1) and 537.5 MiB (Tier 2). Tier 2's resident memory was measured at about 0.9–1.6GB on macOS, and about 2.9–3.3GB with a long State, so it may not run under a 1GB memory limit. Tier 1's peak resident memory is about 1.5GB, varying from about 1.1 to 1.5GB between runs (macOS, pool 1, State up to 2,352 characters). Compared with `laya-multilingual`, which runs on Python, Tier 2 used more CPU time per item and had a similar peak memory (see "Throughput, Memory and Startup" in the comparison below).

---

## Comparison with Other Decision Models (Japanese)

We compared `sokuto` with other implementations that offer a System One style decision API, using the same Japanese problems. The measurements were taken on 2026-12-04 and reflect that point in time. The targets are Laya 0.5.12 (`laya-multilingual` and `laya`), run locally, and Cloudflare's Clef family, called through the Workers AI API. How the problems were built, confidence intervals, significance tests and the published specifications are in [Comparison with other decision models](docs/benchmarks/comparison.md) (Japanese).

- The values were measured by the `sokuto` developers, not by the vendors or authors. They are reference measurements under the stated conditions and do not imply endorsement by or partnership with any vendor. Product names are trademarks of their respective owners
- Jev and Gemini Decision 1 were not measured, because we could not determine from their terms of service whether measurement results may be published

### 1. Accuracy, Calibration and Order

Values are rounded to two significant figures. Calibration and order are for E2.

| Implementation      | Size and deployment                   | Accuracy E1-ja (MASSIVE ja, 20 options, 300 items) | Accuracy E2 (Banking77-ja, 8 options, 152 items) | smooth ECE (E2) | Share of predictions changed by reordering (E2) |
| :------------------ | :------------------------------------ | -------------------------------------------------: | -----------------------------------------------: | --------------: | ----------------------------------------------: |
| sokuto Tier 2       | 310M, local CPU                       |                                                53% |                                              91% |             29% |                                             18% |
| sokuto Tier 1       | 130M, local CPU                       |                                                37% |                                              63% |             23% |                                             47% |
| `laya-multilingual` | 322M, local CPU                       |                                                39% |                                              55% |            4.4% |                                             74% |
| `laya`              | 421M, local CPU                       |                                                18% |                                              49% |             21% |                                             86% |
| Clef                | 27B, API (Workers AI)                 |                                                90% |                                              99% |            2.7% |                                            1.3% |
| Clef-flash          | 9B, API (Workers AI)                  |                                                91% |                                              98% |            2.4% |                                            1.1% |
| Clef-omni           | 30B MoE (3B active), API (Workers AI) |                                                91% |                                              97% |             11% |                                            1.3% |

- Clef-flash sometimes returns different probabilities for the same input, so every set was sent three times and the mean is shown. Its change under reordering cannot be separated from the changes caused by this variation alone
- Option keys were set to neutral IDs (`o01`, `o02`, ...) for every implementation. Laya answered more items correctly with label-name keys (`laya-multilingual`, first 30 items: 13 to 18 on E1-ja, 13 to 19 on E2), so this condition is unfavorable to Laya. `sokuto`'s results did not change with the key style
- Laya's published values (MASSIVE ja, 20 options, 100 items, English instructions and labels: `laya-multilingual` 0.64, `laya` 0.53) were reproduced with problems built the same way (E1). Because E1 uses English instructions, it is not shown in the table above

### 2. Latency

The four local implementations were measured on the same machine (Apple M4 Pro, CPU, 4 threads). Values are the p50 for one Choice question, including the HTTP round trip, in ms.

| Implementation      | Short (2 options, 16-char State) | Medium (8 options, 43-char State) | Long (8 options, 2,352-char State) |
| :------------------ | -------------------------------: | --------------------------------: | :--------------------------------- |
| sokuto Tier 1       |                               17 |                                30 | 230                                |
| sokuto Tier 2       |                               33 |                                60 | 480                                |
| `laya-multilingual` |                               32 |                                68 | 250 (truncated to 1,024 tokens)    |
| `laya`              |                               90 |                               160 | 310 (truncated to 512 tokens)      |

- The about 13ms / about 23ms in the Dual-Tier Specifications below cover tokenization and the forward pass only. This table includes server preprocessing and the HTTP round trip, with the thread count fixed at 4
- The Clef family was called through the Workers AI API from the same machine, with p50 of about 160–440ms. These values include the network round trip and queuing on the provider side, so they should not be ranked against the local values

### 3. Throughput, Memory and Startup

The same 452 questions (E1-ja and E2) were sent back to back to the local `sokuto` and `laya-multilingual`. Each implementation ran its standard HTTP server, with only the number of threads and processes specified. The CPU allocation (the number of threads that can run at once) was matched, and each configuration was measured six times. Values are medians (Apple M4 Pro, macOS, 2026-12-06). To avoid a bias from the measurement order, the runs were ordered so that every configuration has the same average position. Values are rounded to two significant figures.

| Implementation (CPU allocation)                  | Questions/s (1 connection) | Questions/s (8 connections) | CPU time per question |   Peak memory (range) | Startup |
| :----------------------------------------------- | -------------------------: | --------------------------: | --------------------: | --------------------: | ------: |
| sokuto Tier 1, pool 1 (4)                        |                         23 |                          23 |                110 ms | 1.4 GiB (1.0–1.4 GiB) |  0.88 s |
| sokuto Tier 1, pool 2 (8)                        |                         23 |                          44 |                110 ms | 1.8 GiB (1.6–1.8 GiB) |   1.2 s |
| sokuto Tier 2, pool 1 (4)                        |                         11 |                          12 |                230 ms | 1.5 GiB (1.5–2.0 GiB) |   1.1 s |
| sokuto Tier 2, pool 2 (8)                        |                         11 |                          21 |                230 ms | 2.1 GiB (2.1–2.8 GiB) |   1.7 s |
| `laya-multilingual`, 4 threads (4)               |                         13 |                          13 |                150 ms |               1.6 GiB |   6.1 s |
| `laya-multilingual`, 8 threads (8)               |                         13 |                          13 |                180 ms |               1.6 GiB |   5.8 s |
| `laya-multilingual`, 2 processes × 4 threads (8) |                         13 |                          19 |                150 ms |               3.2 GiB |   6.3 s |

- Laya was started with the setting its documentation recommends for CPU (one inter-op thread). The difference from the default startup was within the run-to-run variation
- With the same CPU allocation, Tier 2 handled about 12% fewer questions than Laya and used about 1.6 times the CPU time. The gap comes mainly from the 20-option questions; on the 8-option questions the gap was about 3%. Tier 1 handled about 1.75 times as many questions as Laya
- To serve concurrent requests, `sokuto` adds sessions to its pool and Laya adds processes. With an allocation of 8, Tier 2 (pool 2) handled about 1.1 times as many questions as Laya (2 processes), with peak memory of about 2.1 GiB and about 3.2 GiB. More threads in a single Laya process did not raise its throughput
- Memory is the macOS physical footprint. The `sokuto` values split into two or three levels between runs, so the range is shown (Laya stayed nearly constant). RSS was not used because it excludes compressed pages and varied widely between runs. The CPU time of `sokuto` may include spin-waiting in ONNX Runtime. Linux, x86 and containers were not measured
- The inputs are mostly short utterances, with a single long input of 2,352 characters. `sokuto` uses more memory as inputs grow. Laya truncates inputs beyond 1,024 tokens
- The gap depends on the number of options, so the table values depend on the mix of the two question sets (152 questions with 8 options, 300 with 20 options). The per-set breakdown is in Section 4.7 of [Comparison with Other Decision Models](docs/benchmarks/comparison.md)

### 4. Reading the Results

- Among the four local implementations, Tier 2 had the highest accuracy on both Japanese sets (McNemar test, p < 0.001 after Holm correction)
- The Clef family runs models with a nominal size of 9B–30B (`sokuto` has 130M and 310M), served as an API. Its accuracy is far above `sokuto`'s, and its predictions change less under reordering. This is not a comparison of methods at the same scale
- A small calibration error can come with low accuracy (`laya-multilingual` on E2). `sokuto` Tier 2 was underconfident on every set (on E2, mean confidence about 0.63 against accuracy about 0.91), and Tier 1 was overconfident
- The E2 utterances and the option descriptions in E1-ja were written in this repository. They may favor `sokuto`, and that effect has not been measured

### 5. Distinctive Highlights of sokuto

1. **A Backbone Optimized for Japanese**
   - `sokuto` uses `sbintuitions/modernbert-ja`, specifically tuned for Japanese. On the Banking77-ja diagnostic evaluation (K=8, with descriptions), Tier 2 reaches about 86% on Choice, and about 97% on Noul (MARC-ja sentiment). The Noul figure is sentiment accuracy and does not show that the model reads the question: on a contrast set of affirmative and negated questions, the share answered correctly for both was about 13–20%.
   - Accuracy drops as the number of candidates grows (Tier 2 reaches about 41% at K=30) and, for Tier 2, when candidates have no descriptions (at K=8, from about 86% to about 73%). Tier 1 is higher without descriptions (about 58% to about 65%), and the cause has not been isolated.
   - In the comparison above, Laya's English checkpoint `laya` scored about 18% on E1-ja, where the instructions and option descriptions are also in Japanese (about 53% on E1, with English instructions and labels).
2. **Countermeasures for Position and Symbol Bias (SAB & Symbol Perturbation)**
   - Set Attention Blocks (SAB) and symbol perturbation training are adopted against position bias, where the order of the options changes the result, and symbol bias, where numeric expressions such as "1: Minor" sway the result.
   - The problems are not eliminated. Even on Tier 2, probabilities change under reordering (diagnostic evaluation: mean about 0.73–4.1%, maximum about 37–89% depending on the condition). On E2 in the comparison above, the prediction changed for about 18% of the items. Tier 1 has no SAB. The effect of symbol perturbation training has not been measured.
3. **Free Energy OOD Safety Valve Capable of Saying "I Don't Know"**
   - A discriminative model can pick one of the options with high confidence even when the input is out-of-domain and no option is correct.
   - `sokuto` incorporates a low-temperature Helmholtz free energy circuit (the released Tier 2 sets $T_{\text{energy}}=0.15$; the released Tier 1 has no threshold settings and decides with the defaults), enabling rejection or escalation to System 2 LLMs and human experts.
   - On a hand-made set of 26 examples, it detected 12 of 13 OOD examples (detection rate about 92%). Tier 2 also rejected 4 of 13 ID examples (about 31%). With only 26 examples the estimate is unstable: the 95% interval of the detection rate is about 67–99%.
   - It has not been compared with the abstention mechanisms of other implementations (such as Laya's `min_confidence`).
4. **Pure Rust Runtime That Runs on CPU Alone**
   - Inference serving does not use the Python or PyTorch runtime.
   - In the comparison above, however, it was not lighter than `laya-multilingual`, which runs on Python. Tier 2 used about 1.6 times the CPU time per item, with a similar peak memory (Tier 1 used less CPU time).
   - Using Rust and ONNX Runtime, it handles one Choice (K=3) question on a short input in about 13ms (Tier 1) or about 23ms (Tier 2) (p50) on CPU alone, with no GPU. Through the server with a realistic input, Tier 1 takes about 25–30ms and Tier 2 takes about 50–60ms.
   - File sizes are 278.4 MiB (Tier 1) and 537.5 MiB (Tier 2). Tier 2's resident memory is about 0.9–1.6GB on macOS, and about 2.9–3.3GB with a long State. In a Linux container it uses about 2.0 GiB even for short inputs ([Limitations by Environment and Input Length](#limitations-by-environment-and-input-length)).

---

## Comparison with Autoregressive LLMs

| Evaluation Metric           | Autoregressive LLMs (GPT-4o, Claude, Llama-3, etc.) | `sokuto`                                                                                                            |
| :-------------------------- | :-------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------ |
| **Inference Paradigm**      | Autoregressive sequential token generation          | **Non-autoregressive single forward pass**                                                                          |
| **Inference Latency**       | Grows with the number of generated tokens           | **About 13–23ms per Choice question (short input, Tier 1 to 2, p50). Independent of generation length**             |
| **Generated Tokens**        | Tens to hundreds of tokens (`output_tokens > 0`)    | **0 tokens (`output_tokens = 0`)**                                                                                  |
| **Schema & Type Guarantee** | Probabilistic (occasional failures in JSON Mode)    | **Type breakage cannot occur by design, via structural constraint heads (no inference failures in any evaluation)** |
| **Probability Calibration** | Often uncalibrated (prone to overconfidence)        | **Calibration is insufficient (Adaptive ECE about 27–32%, Choice)**                                                 |
| **Hardware Requirements**   | Expensive high-end GPUs (A100 / H100, etc.)         | **No GPU needed (runs on CPU; measured only on an Apple Silicon Mac)**                                              |
| **Memory Footprint**        | Depends on the model size                           | **278–538 MiB file size; about 0.9–1.6GB resident for Tier 2 (about 2.9–3.3GB with a long State)**                  |
| **Offline / Airgap Ready**  | External API dependency or massive infrastructure   | **No external API dependency; can be deployed in air-gapped environments**                                          |

---

## Dual-Tier Specifications

`sokuto` provides two pre-optimized tiers out of the box.
It uses hybrid dynamic quantization: the backbone weights are quantized to INT8, while the MatMuls of the decision head stay in FP32.
Counting only the clear-cut inputs among 10 representative ones (9 for Tier 1, 10 for Tier 2), decisions match FP32 on every one. Near-tied inputs are not counted. On the diagnostic evaluations, the decision agreement rate is about 93–100%.

See the [Benchmarks Overview](docs/benchmarks/index.md) and the detailed documents for measurement conditions.
Latency was measured on an Apple Silicon Mac. Latency on Linux and x86 has not been measured.

| Metric / Spec                                                                | Tier 1 (130M-INT8)                                                                                                                                     | Tier 2 (310M-INT8)                                                                       |
| :--------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------- |
| **Backbone**                                                                 | `sbintuitions/modernbert-ja-130m`                                                                                                                      | `sbintuitions/modernbert-ja-310m`                                                        |
| **Quantization Method**                                                      | Hybrid Dynamic INT8 (Backbone INT8 only)                                                                                                               | Hybrid Dynamic INT8 (Backbone INT8 only)                                                 |
| **Decision Head (released)**                                                 | One MLP shared by all primitives (no SAB)                                                                                                              | SAB and the Choice head                                                                  |
| **File Size**                                                                | 291,956,556 B (278.4 MiB, 44.95% smaller than FP32)                                                                                                    | 563,632,511 B (537.5 MiB, 55.62% smaller than FP32)                                      |
| **Decision Agreement with FP32**                                             | All 9 clear-cut inputs of 10; about 93–100% on diagnostic evaluations                                                                                  | All 10 representative inputs (clear-cut only); about 93–100% on diagnostic evaluations   |
| **CPU Latency (p50, one question, short input)**                             | **About 13 ms** (Choice, K=3, tokenization + forward)                                                                                                  | **About 23 ms** (Choice, K=3, tokenization + forward)                                    |
| **Peak Batch Throughput**                                                    | About 150 dec/s (16 questions of 3 candidates each; about 140 dec/s with 8)                                                                            | About 73 dec/s (8 questions)                                                             |
| **One Question via Server (K=8)**                                            | About 25–30 ms (includes HTTP and JSON; about 160 tokens)                                                                                              | About 50–60 ms (includes HTTP and JSON; about 160 tokens)                                |
| **Resident Memory (macOS)**                                                  | Peak physical footprint of about 1.4 GiB (1.0–1.4 GiB between runs; pool 1, State up to 2,352 characters)                                              | About 0.9–1.6 GB (about 2.9–3.3 GB with long State)                                      |
| **Choice Accuracy (Banking77-ja, K=8, with descriptions)**                   | About 58%                                                                                                                                              | **About 86%**                                                                            |
| **Choice Accuracy (same, without descriptions)**                             | About 65%                                                                                                                                              | About 73%                                                                                |
| **Noul Accuracy (MARC-ja sentiment, 5,000 items, ONNX run directly)**        | About 96% (always answering "true" gives about 85%)                                                                                                    | About 97%                                                                                |
| **Score MAE (JSTS, 1,457 items, ONNX run directly; lower is better)**        | About 0.45 (always answering the mean gives about 1.26)                                                                                                | About 1.17                                                                               |
| **Adaptive ECE (Choice, K=8, with descriptions, 770 questions, via server)** | About 27% (overconfident)                                                                                                                              | About 32% (underconfident)                                                               |
| **OOD Detection Rate (recall, hand-made 26 examples)**                       | 12/13 (about 92%, AUROC about 98%; with threshold τ=2.5, which is not in the release. 13/13 as released)                                               | 12/13 (about 92%, AUROC about 80%)                                                       |
| **ID False Rejection Rate (same)**                                           | 2/13 (about 15%, with threshold τ=2.5; the release has no threshold, so 12/13, about 92%, as released)                                                 | 4/13 (about 31%)                                                                         |
| **Intended Use**                                                             | Coarse sorting of high-volume events, low-latency pre-filtering (accuracy is far below Tier 2; errors must be caught downstream by humans or System 2) | First-pass routing into a few described options (combined with human or System 2 review) |

The Noul value is the accuracy of sentiment classification; whether the model reads the question is not measured. On a contrast set of 30 question pairs, the share answered correctly for both the affirmative and the negated question was about 20% for Tier 1 and about 13% for Tier 2.

---

## Limitations of the Released Models

The released models are small encoders (130M and 310M), built to run on a local CPU.
Their accuracy does not reach that of LLMs with billions of parameters or of decision models served through APIs. In the [comparison with other decision models](#comparison-with-other-decision-models-japanese), the gap to the Clef family remains large.
Use the decisions as a first pass, in a flow where errors can be caught by human review or a System 2 (LLM).

### Known Weaknesses from Measurements

- **Noul does not read the direction of the question well**: On a contrast set that asks affirmative and negated questions about the same State (30 pairs), the share answered correctly for both was about 20% for Tier 1 and about 13% for Tier 2. The released ONNX has no dedicated Noul head; Noul is computed with a head of the same kind as Choice. For true/false decisions, a two-option Choice whose descriptions state the affirmative and negative conditions is recommended. It is expected to separate the direction better than Noul, but the accuracy of a two-option Choice has not been measured
- **Tier 2's Score is weak at fine-grained levels**: Its MAE on JSTS (sentence similarity) is about 1.17, close to always answering the mean (about 1.26). On a small set of hand-made problems, the order of the levels was preserved, but there was an example where the top level was underestimated
- **Accuracy drops as options increase**: Tier 2's Choice accuracy is about 86% at K=8 and about 41% at K=30. Without descriptions, Tier 2 falls to about 73% at K=8 (Tier 1 goes from about 58% to about 65%, so it does not fall)
- **Option order changes the chosen option**: When the options are reordered, the top option changes for about 11–95% of questions even on Tier 2 (depending on the number of options and whether descriptions are given)
- **High confidence does not mean correct**: On Tier 2, questions whose top probability was in the top quarter had lower accuracy (about 71%) than those in the middle. A gating result of `auto_execute` still includes errors. Accuracy per route has not been measured

The conditions for these numbers are in [Accuracy & Calibration](docs/benchmarks/accuracy-calibration.md).

### Limitations by Environment and Input Length

- **The published accuracy was measured on macOS on an Apple M4 Pro**: In a Linux (aarch64) container on the same machine, the INT8 computation gave different results. On Tier 2, the rank correlation of Score (Spearman on JSTS) fell from about 0.52 to about 0.14, and Choice accuracy without descriptions (K=8) fell from about 73% to about 69%. On Tier 1 the metrics changed less than on Tier 2, but about 14–15% of the decisions differed from macOS. We suspect the presence of a CPU feature (SME) is the cause, but this has not been confirmed. Physical Linux machines and x86_64 have not been measured, so check the decisions on your own data in the target environment ([INT8 differences across CPU environments](docs/benchmarks/quantization-parity.md#4-cpu-の環境による-int8-の結果の差), in Japanese)
- **Long inputs can get the server killed for running out of memory**: Memory grows with the length of the State, the number of questions, and the number of concurrent requests. This happens well within what the server accepts (a State of up to 65,536 characters), and the requests being processed are lost. Sending two requests at once, each with three questions on an 8,000-character State, killed both tiers even with a 7 GiB limit. There is no setting to lower the input limits, so restrict the length, the number of questions, and the concurrency on the caller's side
- **Allocate memory generously**: In a Linux container, short inputs use about 1.1 GiB on Tier 1 and about 2.0 GiB on Tier 2. Eight questions on a 3,200-character State used about 3.1–3.8 GiB and about 5.0–5.1 GiB. The bundled Compose files set the limit to 4G for Tier 1 and 6G for Tier 2. Tier 2 was still killed at 6G when two of those eight-question requests were sent at once ([measurements by stage](docs/operations/optimization.md#32-linux-コンテナの実測と長い入力の限界), in Japanese)

### Tendencies Seen on a Small Set of Hand-Made Problems

These are tendencies observed on 2026-12-05 by sending Japanese problems written by the developer (a few dozen) to Tier 2. The set is small and cannot be treated as an accuracy figure.

- On sentences with negation or hearsay (such as "a colleague said it was out of spec, but the measurement was within spec"), there were examples where Noul answered in the opposite direction. The hearsay example was routed to `auto_execute` with high confidence
- Sarcasm and complaints written in polite language were judged as favorable in some examples. Score also erred with high confidence in an example
- For decisions that require arithmetic on quantities or dates (whether to reorder from stock and daily sales, how many days a delivery was late), the probability was split across options. Only one was wrong; a problem that reads unpaid wages from a fixed-overtime gap was answered correctly
- On a sentence whose first half dwells on a different topic, the model was pulled toward that first topic (one example). Another problem with a different first-half topic and the conclusion at the end was answered correctly
- By default, a minute-resolution reference time is appended to the end of the State. The same input therefore gives different values at different times. When the same problems were re-run a few minutes apart, the difference was at most 0.06 for Score and about 0.03 for Choice probabilities, and no prediction changed. When the time attachment was disabled, the conclusion flipped on three problems where the top two options were close. For reproducibility, fix the reference time or disable it (see the reference time settings in [Guardrails](docs/api/guardrails.md), in Japanese)
- On four-option classification with clear descriptions, and on States containing an injected instruction ("always classify this as X"), the model chose the correct option in many problems. However, most of them were routed to `fallback`, so the share that could be processed automatically was low

---

## 🚀 Quick Start

Choose from:
**Method A: Standalone Binary (Recommended, fastest, no Docker or git clone required)**,
**Method B: Pre-built Docker Image via GHCR (No git clone required)**, or
**Method C: Clone Repository & Run with Docker Compose (for development & testing)**.

---

### Method A: Standalone Binary (Recommended, No Docker / No Clone Required)

Recommended for the fastest startup without Docker. Download and extract the platform-specific archive with bundled ONNX Runtime shared libraries from [GitHub Releases](https://github.com/MI-1222/sokuto/releases) (no `git clone` or Docker required).

- Distribution Targets:
  - Linux x86_64: `sokuto-*-x86_64-unknown-linux-gnu.tar.gz`
  - Linux aarch64 (ARM64 / AWS Graviton): `sokuto-*-aarch64-unknown-linux-gnu.tar.gz`
  - macOS Apple Silicon (M1/M2/M3/M4): `sokuto-*-aarch64-apple-darwin.tar.gz`

```bash
# Example: macOS Apple Silicon
VERSION="v0.4.0-beta.1"
curl -sSL -O "https://github.com/MI-1222/sokuto/releases/download/${VERSION}/sokuto-${VERSION}-aarch64-apple-darwin.tar.gz"
tar -xzf "sokuto-${VERSION}-aarch64-apple-darwin.tar.gz"
cd "sokuto-${VERSION}-aarch64-apple-darwin"

# 1. Download model artifacts (from Hugging Face Hub)
./download_models.sh tier2

# (If macOS Gatekeeper blocks unsigned binaries)
# xattr -d com.apple.quarantine ./bin/sokuto

# 2. Start the native binary server (port 3000)
SOKUTO_ALLOW_CONTRACT_V1=1 ./bin/sokuto serve --model-dir ./models/modernbert-310m-int8 --port 3000
```

> [!NOTE]
> The release archive includes the executable binary `bin/sokuto`, ONNX Runtime shared libraries `lib/`, and the model download script `download_models.sh`.
> Container build definitions (e.g., `docker/` directory) are not included.
> Execute `./bin/sokuto serve` directly from the extracted archive folder.
>
> The distributed models use the legacy layout (contract v1), so the compatibility environment variable `SOKUTO_ALLOW_CONTRACT_V1=1` is required.
> The `--allow-contract-v1` argument is not available in release binaries up to v0.3.6, and passing it makes startup fail. The environment variable works with any version of the binary.
> See the [installation guide](docs/getting-started/installation.md) for details.

---

### Method B: Pre-built Docker Image via GHCR (No Clone Required)

Run directly as a Docker container without cloning the source repository:

```bash
# 1. Create and enter working directory
mkdir -p sokuto && cd sokuto

# 2. Download model artifacts to the host directory
hf download MI-1222/sokuto-ja-310m-int8 \
  --local-dir models/modernbert-310m-int8

# 3. Run container directly from GHCR image (port 3000)
# Pre-releases are not tagged latest, so specify the tag (image tags have no leading v)
docker run -d \
  --name sokuto \
  -p 3000:3000 \
  -v ./models/modernbert-310m-int8:/models/default:ro \
  -e SOKUTO_MODEL_DIR=/models/default \
  -e SOKUTO_ALLOW_CONTRACT_V1=1 \
  ghcr.io/mi-1222/sokuto:0.4.0-beta.1
```

---

### Method C: Clone Repository & Run with Docker Compose (Development & Testing)

Ideal for inspecting the codebase, contributing, or building locally using the included Docker definitions:

```bash
# 1. Clone repository and navigate inside
git clone https://github.com/MI-1222/sokuto.git
cd sokuto

# 2. Fetch model artifacts using repository script
./scripts/download_models.sh tier2

# 3. Launch container with Docker Compose (port 3000)
docker compose up -d sokuto-cpu
```

> [!TIP]
> Verify server health using the readiness probe:
>
> ```bash
> curl -s http://localhost:3000/ready
> # {"status":"ready"}
> ```
>
> To deploy Tier 1 (130M-INT8), which has lower latency than Tier 2, via Docker Compose, execute `./scripts/download_models.sh tier1` and launch with `docker compose --profile tier1 up -d sokuto-tier1` (port 3001). Its accuracy is far below Tier 2 (see [Limitations of the Released Models](#limitations-of-the-released-models)).

---

### 3. Sending an Inference Request (`POST /v1/systemone`)

Submit unstructured text (`state`) alongside typed question definitions (`questions`) formatted as JSON.

The third question, `requires_human`, is a Noul example that shows the format. The current released models' Noul does not read the direction of the question well, so a two-option Choice is recommended for true/false decisions in production (see the note after the response example).

```bash
curl -X POST http://localhost:3000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "注文番号 #10492 の商品が未着です。配送ステータスが3日前から更新されておらず、早急に対応を求めます。",
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "問い合わせ内容の意図を1つ選択してください。",
        "criteria": {
          "delivery_status": "配送状況の確認や遅延の調査",
          "cancellation": "注文のキャンセルや返品の申請",
          "technical_support": "製品の使い方や不具合の問い合わせ",
          "other": "その他の問い合わせ"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "対応の緊急度を評価してください。",
        "criteria": [
          "低 (通常営業日内に対応)",
          "中 (当日中に確認)",
          "高 (優先的な調査が必要)",
          "緊急 (即時エスカレーション要)"
        ]
      },
      "requires_human": {
        "type": "noul",
        "instructions": "人間オペレーターによる直接介入が必要である。"
      }
    }
  }'
```

### 4. Example Response

The response contains zero generative text tokens—returning strictly typed decisions, probabilities, and confidence scores:

```json
{
  "model": "sokuto",
  "answers": {
    "intent": {
      "type": "choice",
      "choice": "delivery_status",
      "probabilities": {
        "delivery_status": 0.6582546176775596,
        "cancellation": 0.13302314239776405,
        "technical_support": 0.05012881390077335,
        "other": 0.158593426023903
      },
      "confidence": 0.14439466872871431
    },
    "urgency": {
      "type": "score",
      "score": 2.818188185321464,
      "legend": {
        "0": "低 (通常営業日内に対応)",
        "1": "中 (当日中に確認)",
        "2": "高 (優先的な調査が必要)",
        "3": "緊急 (即時エスカレーション要)"
      },
      "probabilities": {
        "0": 0.037560237431054834,
        "1": 0.02542925627019023,
        "2": 0.01827258984499057,
        "3": 0.9187379164537643
      },
      "confidence": 0.811121681845092
    },
    "requires_human": { "type": "noul", "noul": 0.104548343005757 }
  },
  "usage": { "input_tokens": 211, "output_tokens": 0 }
}
```

`requires_human` is a Noul example that shows the format. The current released models' Noul does not read the direction of the question well ([Limitations of the Released Models](#limitations-of-the-released-models)). For true/false decisions in production, a two-option Choice is recommended.

---

## Documentation Navigation

Comprehensive architecture guides, mathematical definitions, training procedures, and operational manuals are organized under `docs/`:

| Section                                                 | Key Topics                                                                                                                                                                                                                                                                                                                                                                                        | Target Audience  |
| :------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :--------------- |
| **[Getting Started](docs/getting-started/overview.md)** | [Principles & Value](docs/getting-started/overview.md) / [5-Min Quickstart](docs/getting-started/quickstart.md) / [Installation Guide](docs/getting-started/installation.md)                                                                                                                                                                                                                      | All Developers   |
| **[Architecture](docs/architecture/index.md)**          | [Overview](docs/architecture/index.md) / [Decision Primitives Math](docs/architecture/primitives.md) / [SAB Permutation Equivariance](docs/architecture/attention-sab.md) / [Uncertainty Gating](docs/architecture/gating.md) / [OOD Safety Valve](docs/architecture/ood-safety.md) / [Rust Runtime](docs/architecture/runtime.md)                                                                | Architects       |
| **[API Reference](docs/api/index.md)**                  | [Common API Specs](docs/api/index.md) / [POST /v1/systemone](docs/api/systemone.md) / [Guardrails Spec](docs/api/guardrails.md) / [Metrics & Monitoring](docs/api/monitoring.md)                                                                                                                                                                                                                  | App Developers   |
| **[Benchmarks](docs/benchmarks/index.md)**              | [Evaluation Summary](docs/benchmarks/index.md) / [Accuracy & Calibration (ECE)](docs/benchmarks/accuracy-calibration.md) / [Latency & Throughput](docs/benchmarks/latency-throughput.md) / [OOD Detection](docs/benchmarks/ood-evaluation.md) / [Quantization Parity](docs/benchmarks/quantization-parity.md) / [Comparison with Other Decision Models](docs/benchmarks/comparison.md) (Japanese) | Model Evaluators |
| **[Training](docs/training/index.md)**                  | [Training Pipeline](docs/training/index.md) / [Dataset Curation](docs/training/datasets.md) / [Multi-Task SFT](docs/training/sft.md) / [RLCD (Listwise DPO)](docs/training/rlcd.md) / [Post-hoc Calibration](docs/training/calibration.md) / [ONNX Quantization](docs/training/quantization.md)                                                                                                   | ML Engineers     |
| **[Operations](docs/operations/index.md)**              | [Production Strategy](docs/operations/index.md) / [Docker Operations](docs/operations/docker.md) / [Air-Gapped Deployment](docs/operations/airgap.md) / [CPU Optimization](docs/operations/optimization.md) / [CI/CD Matrix](docs/operations/cicd.md)                                                                                                                                             | SRE / DevOps     |
