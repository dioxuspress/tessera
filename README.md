# tessera

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/tessera/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/tessera/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**Zero-`unwrap()`, offline-verifiable Pure-Rust Dual-Engine Block-Diffusion, Gated DeltaNet & Fine-Grained Sparse MoE Inference Engine**—bridging next-generation non-autoregressive & hybrid LLM primitives (`BD3-LM / Clover` `2L×2L` staircase attention mask, `Gated DeltaNet` online Householder state recurrence with `FP32` log-decay guard and zero-leakage intra-block `Right-Conv`, `Clover BlockCoreset` sparse MoE routing with shared experts and hot-swappable `Expert-LoRA`, `LowConfidence` deadlock-free parallel unmasking with `visible_close` anti-duplicate-`</think>` guard, `Delta = 64` periodic checkpoint `CoW` hybrid state pool, and temperature-calibrated `Jev` compliance guardrails) across isolated native **`Candle 0.11`** and **`Burn 0.22.1 Flex`** backends plus a **`Tokio 1.49`** CoW-pooled adaptive remasking gateway in a single **`3.77 MiB`** stripped Release binary.

`tessera` is split along strict compilation and runtime dependency boundaries into a **4-crate Rust 2024 Cargo Workspace** (`tessera-core`, `tessera-candle`, `tessera-burn`, and `tessera`). Every crate enforces workspace-wide `rust::unsafe_op_in_unsafe_fn = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, and `clippy::undocumented_unsafe_blocks = "deny"`. All **12 cross-language parity checks** match the cloud **NVIDIA L4 PyTorch** `IEEE-754 FP32` golden fixture (`fixtures/tessera_rust_fixture.json`, SHA-256 locked, TF32 disabled) within **`< 1.0 × 10⁻⁵`**—with **`0.0`** incremental prefix cache drift, **`0.0`** `Jev` score error, and **`0`** expert-index or parallel-unmasked token mismatches—and all **12 offline tests**, **8 CLI subcommands**, and the full Release benchmark suite run 100% offline in **`0.18 s`** with zero external services.

- **Companion 9-Chapter / 36-Lesson Column (Chinese)**: [Frontier LLM Architectures & Fine-Tuning in Practice (`tessera v0.1 → v1.1`)](https://rustineverything.app/course/frontier-arch-finetuning)
- **Engineering Case Study**: [rustineverything.app/case/tessera](https://rustineverything.app/case/tessera)
- **Companion Rust & AI Deep-Dives**: [`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [Gated DeltaNet Lab](https://rustineverything.app/ai/components/linear-attention-gated-deltanet) · [Sparse MoE Lab](https://rustineverything.app/ai/components/sparse-moe-auxfree-routing) · [Paged/Radix KV Lab](https://rustineverything.app/ai/components/paged-and-radix-attention)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="tessera v1.0.0 Pure-Rust Dual-Engine Block-Diffusion, Gated DeltaNet and BlockCoreset MoE Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map (4 Physical-Boundary Crates)

| Crate | Physical Boundary & Responsibility | Zero-Coupling Guarantee (CI `cargo tree` Enforced) | Tests |
| :--- | :--- | :--- | :---: |
| [`tessera-core`](crates/tessera-core) | Pure-Rust hybrid Block-Diffusion & state primitives: FIPS-180-4 SHA-256 fixture lock (`1f77b7a3...`), byte-deterministic zero-pickle `SafeTensors` packer (`9116131b...`, `29` tensors / `32,619` F32 params), `BD3-LM / Clover` `2L×2L` staircase mask & zero-leakage verifier, deterministic `BlockCoreset` MoE router (`K <= \|U_b\| <= \|C_b\|` & `top_p` sweep), `LowConfidence` + `Clover` `think_end_bias` / `visible_close` / `length_penalty` controllers, generic `Delta = 64` `HybridRadixStatePool<S>` with unaligned rollback planner & `Clover-35B` scaling ledger, and parity gates | **Zero ML backends, zero async runtime** — normal deps are strictly `serde`, `serde_json`, and `safetensors` (`candle`, `burn`, and `tokio` completely absent) | `6` unit & reverse gates |
| [`tessera-candle`](crates/tessera-candle) | Isolated **`Candle 0.11.0`** hybrid engine: `CandleTesseraEngine` implementing `GatedDeltaNet` (`FP32` log-decay, exact `max(\|\|x\|\|_2, eps)` L2 norm, active-block `Right-Conv` bridge), `BlockCoreset` routed MoE + shared expert + hot-swappable `Expert-LoRA` (`lora_scale = 0.0` instant base toggle), `LowConfidence` parallel unmasking, and temperature-calibrated `Jev` compliance head | **Zero `burn`, zero `tokio`** — isolates `candle-core` / `candle-nn` cleanly behind `tessera-core` contracts | `2` engine & negative |
| [`tessera-burn`](crates/tessera-burn) | Isolated **`Burn 0.22.1` (`Flex` SIMD)** hybrid engine: `BurnTesseraEngine` enforcing explicit 3D routed expert weight transposition (`[E, d_out, d_in] -> swap_dims(1, 2) -> [E, d_in, d_out]`), 1:1 parity across `GatedDeltaNet`, `Right-Conv`, `BlockCoreset`, `Expert-LoRA`, `LowConfidence`, and `Jev` | **Zero `candle`, zero `tokio`** — isolates `burn` cleanly behind `tessera-core` contracts | `2` engine & reverse transpose gate |
| [`tessera`](crates/tessera) | Bounded **`Tokio 1.49`** serving gateway (`Arc<RwLock<HashMap>>` `CoW` prefix slot sharing with `0.0` mutation, bounded `mpsc` burst backpressure, `Semaphore` isolation, and `Jev`-triggered self-healing remask at `tau = 0.96`), end-to-end verifier, microbenchmark runner, and zero-extra-dep 8-subcommand binary (**`3.77 MiB`** stripped Release) | Composes all three decoupled crates at the application root with zero cross-backend leakage | `2` full-stack & CLI |

---

## Cloud NVIDIA L4 PyTorch vs. Native Rust 12-Metric Parity Ledger

All parity metrics below are verified offline against [`fixtures/tessera_rust_fixture.json`](fixtures/tessera_rust_fixture.json) (exported on cloud **NVIDIA L4 `sm_89`**, PyTorch `2.14.1+cu130`, Ada `TF32` explicitly disabled via [`reference/python/export_tessera_rust_fixture.py`](reference/python/export_tessera_rust_fixture.py), SHA-256 `1f77b7a3a8d6b727cf78db791e9a5a02d1b9d2ade5b646f81b7214a61b578bd6`):

| Verification Target (`Batch = 3` · `29` F32 Tensors · `32,619` Params) | PyTorch `IEEE-754 FP32` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 (Flex)` | Gate |
| :--- | :---: | :---: | :---: | :---: |
| **`s_prefix_state` (GDN Recurrent Matrix `S_pre`) Max Abs Err** | `0.0` (ref) | **`1.34 × 10⁻⁷`** | **`1.79 × 10⁻⁷`** | `< 1.0e-5` |
| **`left_conv_cache` (Causal Conv Window) Max Abs Err** | `0.0` (ref) | **`4.77 × 10⁻⁷`** | **`7.15 × 10⁻⁷`** | `< 1.0e-5` |
| **Incremental Prefix Cache Warm-Start vs Full Two-Stage Forward** | `0.0` | **`0.0` (Bit-Exact!)** | **`0.0` (Bit-Exact!)** | `< 1.0e-6` |
| **`clean_active_logits` (GDN + Right-Conv + MoE + LoRA)** | `0.0` (ref) | **`2.86 × 10⁻⁶`** | **`2.62 × 10⁻⁶`** | `< 1.0e-5` |
| **Hot-Swapped Base Mode (`lora_scale = 0.0`) Logits Max Abs Err** | `0.0` (ref) | **`3.58 × 10⁻⁶`** | **`2.86 × 10⁻⁶`** | `< 1.0e-5` |
| **`BlockCoreset (top_p = 0.85)` Weight Err / Expert Index Mismatches** | `0.0` / `0` | **`1.79 × 10⁻⁷` / `0`** | **`1.79 × 10⁻⁷` / `0`** | `0` mismatch |
| **`step0_masked_logits` (Full `[MASK]` Step-0 Prediction)** | `0.0` (ref) | **`4.29 × 10⁻⁶`** | **`6.68 × 10⁻⁶`** | `< 1.0e-5` |
| **`LowConfidence (tau = 0.90)` Unmasked Tokens / Step Mismatches** | `0` / `0` | **`0` / `0` (100% Exact)** | **`0` / `0` (100% Exact)** | `0` mismatch |
| **`Jev` Guardrail (`T* = 1.32`) Logits / Probs / Scores Max Abs Err** | `[1.9985, 1.9945, 1.9973]` | **`4.77e-7` / `5.96e-8` / `0.0`** | **`9.54e-7` / `5.96e-8` / `0.0`** | `0.0` score err |
| **`Tokio` CoW Serving Audit (Slots / Mutation / Clean / Heal / Reject / BP)** | — | **`1` / `0.0` / `1×` / `2× (1.9985)` / `true` / `true`** | — | Fail-closed |

### Four Cross-Framework Numerical Pitfalls Caught by Reverse Red/Green Gates

1. **Ada/Hopper `TF32` 10-bit Mantissa Truncation**: Leaving `allow_tf32 = True` injects **`2.815 × 10⁻²`** single-GEMM drift (`2,815×` over the `1e-5` gate).
2. **`Burn` 3D Expert Axis Contract**: Failing to apply `.swap_dims(1, 2)` on `[E, d_out, d_in]` routed experts explodes output drift (`5.3983` on L4; asserted in `test_reverse_gate_untransposed_3d_expert_causes_massive_drift`).
3. **`F.normalize` Denominator Formula**: Using `sqrt(||x||_2^2 + eps)` instead of `max(||x||_2, eps)` injects `2.456 × 10⁻⁵` drift across 16 recurrent steps.
4. **Clover `visible_close` & `BlockCoreset` Identity Fast-Path**: Disabling `check_visible_close_in_block` re-boosts `</think>` (`+4.653`) on already-closed blocks (caught by `test_clover_visible_close_guard_prevents_duplicate_think_end`); `top_p >= 1.0` explicitly preserves all experts without pruning zero-mass slots.

---

## Verified Offline Release Benchmark Ledger

Recorded directly in [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json) via `python3 scripts/run_offline_benchmarks.py --profile release` (`rustc 1.101.0`, `Darwin arm64`, `suite_wall_s = 0.18 s`, `100%` offline, `0` failures):

| Subsystem / Benchmark Stage | Release Mean Latency | Throughput | Key Engineering Detail |
| :--- | :---: | :---: | :--- |
| **Stripped Dual-Engine Single Binary (`tessera`)** | **`3.77 MiB`** (`3,954,160 B`) | — | Contains Candle `0.11`, Burn `0.22.1 Flex`, SafeTensors & Tokio `1.49` |
| **Byte-Deterministic `SafeTensors` Pack + `SHA-256`** | **`626.57 µs`** | `1,596.0 /s` | `132,828 B`, `29` F32 tensors, fixed digest `9116131b...` |
| **`BD3-LM / Clover` `256×256` Staircase Mask + Verify** | **`127.71 µs`** | `7,830.5 /s` | `L=128, B=32`, verifies `0` clean-to-noisy / future leaks |
| **`Clover BlockCoreset` Routing (`24 tok × 8 exp`)** | **`5.48 µs`** | **`182,558 /s`** | Deterministic `m - e*1e-7` tie-break + `K <= \|U_b\| <= \|C_b\|` |
| **`Delta = 64` `HybridRadixStatePool` (`16` Sess Fork + Rollback)** | **`17.31 µs`** | **`57,762 /s`** | `15/15` zero-copy forks + rollback `213 -> 192` (`21` tail toks) |
| **`Candle 0.11` Prefix Prefill (`Batch = 3`, `8` Tok)** | **`159.22 µs`** | `6,280.6 /s` | Causal `GatedDeltaNet` (`Right-Conv` off) + `BlockCoreset` |
| **`Candle 0.11` Active Block Decode (`Batch = 3`, `8` Tok)** | **`189.11 µs`** | `5,287.9 /s` | Warm-start `S_prefix`, `Right-Conv` on, `Expert-LoRA` + `Jev` |
| **`Candle 0.11` `LowConfidence` Parallel Unmask (`Batch = 3`)** | **`368.46 µs`** | `2,714.0 /s` | `100%` exact block recovery + final `Jev` verification |
| **`Burn 0.22.1 Flex` Active Block Decode (`Batch = 3`, `8` Tok)** | **`279.89 µs`** | `3,572.9 /s` | Pure-Rust SIMD backend with 3D `swap_dims(1, 2)` experts |
| **`Burn 0.22.1 Flex` `LowConfidence` Parallel Unmask (`Batch = 3`)** | **`571.88 µs`** | `1,748.6 /s` | `0` token mismatches vs PyTorch & Candle |
| **`Tokio` CoW Serving Audit (`3` Req + Backpressure)** | **`1.05 ms`** | `953.2 /s` | `1` shared slot (`0.0` mutation), `tau=0.96` self-heal, reject & BP |

---

## Companion Cloud GPU Scaling Highlights (`fixtures/colab_metrics.json` & Ch. 09)

- **Hybrid CoW State Pool (`NVIDIA L4`, `16` Sessions × `2,048` Context)**: `Delta = 64` CoW drops recurrent snapshot VRAM from `2,144.0 MiB` to **`8.96 MiB` (`-99.58%`)** and accelerates 16-session unaligned speculative rollback (`pos 2048 -> 2029`) from `9,175.27 ms` to **`247.92 ms` (`37.01×`)**; projected to `Clover-35B-A3B` (`16 × 16K`), total pool shrinks from `7,680.0 GiB` to **`37.578 GiB` (`-99.51%`)**.
- **Selective MoE Quantization (`OLMoE-1B-7B`)**: Keeping the `4.0 MiB` (`0.0303%`) `mlp.gate` router in `BF16` while quantizing `93.11%` routed experts to Ada `FP8 E4M3` saves **`45.83%`** VRAM with **`98.78%`** Top-8 expert recall (`PPL 29.21 -> 29.49`), whereas quantizing *only* the `4.0 MiB` router to `INT4` degrades PPL by `+56.8%` (`45.80`).
- **Flagship `Clover-35B-A3B-Preview` Fine-Tuning (`tessera v1.1`, `A100 80GB INT8` / `40GB INT4`)**: Zero-sync Grouped-BMM accelerates 256-expert dispatch **`34.48×`** (`91.81 -> 2.66 ms`), two-phase SFT + coupled `VRPO` lifts unseen `Strandset-Rust` strict contract pass rate `0.0% -> 75.0%` and `Hermes` valid XML rate `50.0% -> 100.0%`, while boosting `LowConfidence` throughput **`2.50 -> 6.55 Tokens/NFE`** (`3.38×` end-to-end speedup).

---

## Quick Start (100% Offline)

### 1. Format, Strict Clippy, 4-Crate Physical Boundary Check & All 12 Tests

```bash
git clone https://github.com/dioxuspress/tessera.git && cd tessera
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. Run All 8 Production CLI Subcommands

```bash
# Build stripped Release binary (3.77 MiB)
cargo build --release -p tessera --bin tessera

# 1) Full L4 IEEE-754 FP32 cross-language parity across Candle, Burn Flex & Tokio
./target/release/tessera verify-golden

# 2) Assemble and inspect the byte-deterministic 29-tensor SafeTensors image
./target/release/tessera safetensors-inspect

# 3) Build & verify BD3-LM / Clover 2L x 2L staircase attention mask (zero leakage)
./target/release/tessera staircase-mask --seq-len 16 --block-size 4

# 4) Sweep Clover BlockCoreset expert union compression and HBM bandwidth savings
./target/release/tessera coreset --top-p 0.85

# 5) Run LowConfidence parallel unmasking + Clover visible_close guard demo
./target/release/tessera decode --tau 0.90 --engine both

# 6) Run Delta=64 periodic CoW pool rollback & Clover-35B 16x16K scaling ledger
./target/release/tessera cow-pool --delta 64 --rollback-pos 213

# 7) Run Tokio CoW prefix pool, bounded backpressure & Jev self-healing audit
./target/release/tessera serve-audit

# 8) Run full offline verification gate + microbenchmark suite (--json for ledger output)
./target/release/tessera bench --json
```

### 3. Reproduce the Verified Release Benchmark Ledger

```bash
python3 scripts/run_offline_benchmarks.py --profile release
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
