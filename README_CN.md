# tessera

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/tessera/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/tessera/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**零 `unwrap()`、100% 离线可验证的纯 Rust 双引擎块扩散 × 混合线性状态 × 细粒度稀疏 MoE 推理与异步调度引擎**——将新一代非自回归/混合大模型核心原语（`BD3-LM / Clover` `2L×2L` 拼接阶梯注意力掩码、`Gated DeltaNet` 在线 Householder 擦写状态机 + `FP32` 对数衰减保护 + 活跃块零越界 `Right-Conv` 双向桥、`Clover BlockCoreset` 块级核心集稀疏专家路由 + 常驻共享专家 + 热插拔 `Expert-LoRA`、`LowConfidence` 防死锁并行揭秘 + `visible_close` 防同块多重 `</think>` 门控、`Delta = 64` 周期检查点写时复制 `CoW` 混合状态池与温度校准 `Jev` 合规护栏）原生落地至物理隔离的 **`Candle 0.11`** 与 **`Burn 0.22.1 Flex`** 双后端及 **`Tokio 1.49`** 自适应重掩码异步网关，stripped Release 双引擎单体二进制仅 **`3.77 MiB`**。

`tessera` 沿真实编译与运行时依赖边界拆分为 **4-Crate Rust 2024 Cargo Workspace**（`tessera-core`、`tessera-candle`、`tessera-burn`、`tessera`）。全工作区强制启用 `rust::unsafe_op_in_unsafe_fn = "deny"`、`clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"` 与 `clippy::undocumented_unsafe_blocks = "deny"`。全部 **12 项跨语言数值断言**与云端 **NVIDIA L4 PyTorch** `IEEE-754 FP32` 黄金夹具（`fixtures/tessera_rust_fixture.json`，SHA-256 锁定，关闭 Ada TF32）对齐误差均 **`< 1.0 × 10⁻⁵`**——其中前缀增量缓存热启动误差严格为 **`0.0`**、`Jev` 护栏评分误差严格为 **`0.0`**、专家路由下标与并行揭秘词元错位数均为 **`0`**；全部 **12 项离线测试**、**8 个 CLI 子命令**与 Release 压测套件在 **`0.18 s`** 内 100% 离线跑完，零外部服务依赖。

- **配套 9 章 36 课深度专栏**：[新范式大模型原理与微调实战（`tessera v0.1 → v1.1`）](https://rustineverything.app/course/frontier-arch-finetuning)
- **工程案例解析**：[rustineverything.app/case/tessera](https://rustineverything.app/case/tessera)
- **配套 Rust 与 AI 源码/实验台**：[`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [Gated DeltaNet 实验台](https://rustineverything.app/ai/components/linear-attention-gated-deltanet) · [细粒度稀疏 MoE 实验台](https://rustineverything.app/ai/components/sparse-moe-auxfree-routing) · [Paged/Radix KV 实验台](https://rustineverything.app/ai/components/paged-and-radix-attention)

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="tessera v1.0.0 纯 Rust 双引擎块扩散、Gated DeltaNet 与 BlockCoreset 稀疏 MoE 架构图" src="docs/images/arch.light.svg">
</picture>

---

## 4-Crate 物理边界映射

| Crate | 物理边界与核心职责 | 零耦合保证（CI `cargo tree` 强门禁） | 测试 |
| :--- | :--- | :--- | :---: |
| [`tessera-core`](crates/tessera-core) | 零 ML、零异步纯 Rust 核心原语：FIPS-180-4 SHA-256 夹具锁定（`1f77b7a3...`）、跨进程字节级确定性 `SafeTensors` 组装器（`9116131b...`，`29` 张量 / `32,619` F32 参数）、`BD3-LM / Clover` `2L×2L` 拼接阶梯掩码与零泄漏断言、确定性 `BlockCoreset` 路由核（`K <= \|U_b\| <= \|C_b\|` 与 `top_p` 压缩扫描）、`LowConfidence` + `Clover` `think_end_bias`/`visible_close`/`length_penalty` 控制、泛型 `Delta = 64` `HybridRadixStatePool<S>` 非对齐回滚规划与 `Clover-35B` 显存账本及数值对账门禁 | **零 ML 框架、零异步运行时** — 正常依赖严格仅含 `serde`、`serde_json` 与 `safetensors`（完全无 `candle`、`burn`、`tokio`） | `6` 项单测与反向必红门禁 |
| [`tessera-candle`](crates/tessera-candle) | 物理隔离的 **`Candle 0.11.0`** 混合推理引擎：`CandleTesseraEngine` 实现 `GatedDeltaNet`（`FP32` 对数衰减保护、精确 `max(\|\|x\|\|_2, eps)` 归一化、活跃块零越界 `Right-Conv` 双向桥）、`BlockCoreset` 稀疏专家 + 常驻共享专家 + 动态热插拔 `Expert-LoRA`（`lora_scale = 0.0` 瞬时切回基座）、`LowConfidence` 并行去噪与温度校准 `Jev` 合规头 | **零 `burn`、零 `tokio`** — 将 `candle-core` / `candle-nn` 干净隔离在 `tessera-core` 数据契约之后 | `2` 项引擎与负面测试 |
| [`tessera-burn`](crates/tessera-burn) | 物理隔离的 **`Burn 0.22.1`（`Flex` 纯 Rust SIMD）** 混合推理引擎：`BurnTesseraEngine` 显式履行三维路由专家权重转置契约（`[E, d_out, d_in] -> swap_dims(1, 2) -> [E, d_in, d_out]`），全链路 1:1 对齐 `GatedDeltaNet`、`Right-Conv`、`BlockCoreset`、`Expert-LoRA`、`LowConfidence` 与 `Jev` | **零 `candle`、零 `tokio`** — 将 `burn` 干净隔离在 `tessera-core` 数据契约之后 | `2` 项引擎与未转置反向必红门禁 |
| [`tessera`](crates/tessera) | 有界 **`Tokio 1.49`** 异步服务网关（`Arc<RwLock<HashMap>>` `CoW` 前缀状态槽共享且回滚污染 `0.0`、有界 `mpsc` 洪峰微秒拒载、`Semaphore` 并发隔离、`Jev` 触发 `tau = 0.96` 自动重掩码自愈状态机）、端到端对账器、微秒基准套件与零额外 CLI 依赖 8 子命令单体二进制（stripped Release **`3.77 MiB`**） | 仅在应用组合根汇合三大解耦库，零跨后端泄漏 | `2` 项全栈与 CLI 单测 |

---

## 云端 NVIDIA L4 PyTorch vs 原生 Rust 双引擎 12 项对账单

以下全部指标均针对 [`fixtures/tessera_rust_fixture.json`](fixtures/tessera_rust_fixture.json) 100% 离线确定性复现（导出自云端 **NVIDIA L4 `sm_89`**，PyTorch `2.14.1+cu130`，通过 [`reference/python/export_tessera_rust_fixture.py`](reference/python/export_tessera_rust_fixture.py) 强制关闭 Ada `TF32`，SHA-256 锁定为 `1f77b7a3a8d6b727cf78db791e9a5a02d1b9d2ade5b646f81b7214a61b578bd6`）：

| 核验维度（`Batch = 3` · `29` 个 F32 张量 · `32,619` 参数） | PyTorch `IEEE-754 FP32` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 (Flex)` | 验收红线 |
| :--- | :---: | :---: | :---: | :---: |
| **`s_prefix_state`（GDN 前缀递推矩阵 `S_pre`）最大绝对误差** | `0.0`（基准） | **`1.34 × 10⁻⁷`** | **`1.79 × 10⁻⁷`** | `< 1.0e-5` |
| **`left_conv_cache`（因果短卷积滑窗缓存）最大绝对误差** | `0.0`（基准） | **`4.77 × 10⁻⁷`** | **`7.15 × 10⁻⁷`** | `< 1.0e-5` |
| **前缀增量缓存热启动 vs 整段两阶段前向等价误差** | `0.0` | **`0.0`（逐比特全等！）** | **`0.0`（逐比特全等！）** | `< 1.0e-6` |
| **`clean_active_logits`（GDN + Right-Conv + MoE + LoRA）** | `0.0`（基准） | **`2.86 × 10⁻⁶`** | **`2.62 × 10⁻⁶`** | `< 1.0e-5` |
| **热插拔零倍率基座切换（`lora_scale = 0.0`）最大误差** | `0.0`（基准） | **`3.58 × 10⁻⁶`** | **`2.86 × 10⁻⁶`** | `< 1.0e-5` |
| **`BlockCoreset (top_p = 0.85)` 路由权重误差 / 专家下标错位** | `0.0` / `0` | **`1.79 × 10⁻⁷` / `0`** | **`1.79 × 10⁻⁷` / `0`** | `0` 错位 |
| **`step0_masked_logits`（全 `[MASK]` 首步预测）最大误差** | `0.0`（基准） | **`4.29 × 10⁻⁶`** | **`6.68 × 10⁻⁶`** | `< 1.0e-5` |
| **`LowConfidence (tau = 0.90)` 并行揭秘词元 / 步数错位数** | `0` / `0` | **`0` / `0`（100% 命中）** | **`0` / `0`（100% 命中）** | `0` 错位 |
| **`Jev` 护栏（`T* = 1.32`）Logits / Probs / Scores 误差** | `[1.9985, 1.9945, 1.9973]` | **`4.77e-7` / `5.96e-8` / `0.0`** | **`9.54e-7` / `5.96e-8` / `0.0`** | 评分 `0.0` 误差 |
| **`Tokio` 调度审计（共享槽 / 污染 / 良片 / 自愈 / 拦截 / 背压）** | — | **`1` / `0.0` / `1×` / `2× (1.9985)` / `true` / `true`** | — | 零死锁零泄漏 |

### 反向必红门禁锁死的四大跨框架数值暗礁

1. **Ada/Hopper `TF32` 10 位尾数截断**：未关闭 `allow_tf32` 时单次矩阵乘即引入 **`2.815 × 10⁻²`** 误差（超 `1e-5` 红线 `2,815` 倍）。
2. **`Burn` 三维路由专家 `swap_dims(1, 2)` 契约**：读取 `[E, d_out, d_in]` 若漏转置，专家投影误差立即飙至 **`5.3983`**（由 `test_reverse_gate_untransposed_3d_expert_causes_massive_drift` 反向锁定）。
3. **`F.normalize` 分母公式细节**：把 `eps` 误加在根号内 `sqrt(||x||_2^2 + eps)` 而非 `max(||x||_2, eps)` 会在 16 步递推后造成 `2.456 × 10⁻⁵` 越界漂移。
4. **Clover `visible_close` 与 `BlockCoreset` 恒等快路径**：关闭 `check_visible_close_in_block` 会在已闭合块上继续叠加 `+4.653` 的 `</think>` 偏置引发重复闭合事故（由 `test_clover_visible_close_guard_prevents_duplicate_think_end` 反向锁定）；`top_p >= 1.0` 走显式全保留快路径防止误裁零流量专家。

---

## 离线 Release 基准实测账本

全部延迟与吞吐指标均由 `python3 scripts/run_offline_benchmarks.py --profile release` 直接落盘至 [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json)（`rustc 1.101.0`，`Darwin arm64`，全套校验+压测总耗时 **`0.18 s`**，100% 离线零失败）：

| 子系统 / 基准阶段 | Release 平均耗时 | 吞吐 | 核心工程特征 |
| :--- | :---: | :---: | :--- |
| **双引擎 Stripped 单体二进制（`tessera`）** | **`3.77 MiB`** (`3,954,160 B`) | — | 内置 Candle `0.11`、Burn `0.22.1 Flex`、SafeTensors 与 Tokio `1.49` |
| **字节级确定性 `SafeTensors` 组装 + `SHA-256`** | **`626.57 µs`** | `1,596.0 /s` | `132,828 B`、`29` 张量，跨进程恒定摘要 `9116131b...` |
| **`BD3-LM / Clover` `256×256` 阶梯掩码 + 零泄漏校验** | **`127.71 µs`** | `7,830.5 /s` | `L=128, B=32`，全象限校验 `0` 泄漏 |
| **`Clover BlockCoreset` 路由（`24 tok × 8 exp`）** | **`5.48 µs`** | **`182,558 /s`** | `m - e*1e-7` 确定性破平局 + `K <= \|U_b\| <= \|C_b\|` 硬约束 |
| **`Delta = 64` `HybridRadixStatePool`（16 会话分叉+回滚）** | **`17.31 µs`** | **`57,762 /s`** | `15/15` 零拷贝分叉 + 非对齐回滚 `213 -> 192`（仅重放 `21` 词） |
| **`Candle 0.11` 前缀 Prefill（`Batch = 3`, `8` 词）** | **`159.22 µs`** | `6,280.6 /s` | 因果 `GatedDeltaNet`（关闭 `Right-Conv`）+ `BlockCoreset` |
| **`Candle 0.11` 活跃块解码（`Batch = 3`, `8` 词）** | **`189.11 µs`** | `5,287.9 /s` | 热启动 `S_prefix`，开启 `Right-Conv`、`Expert-LoRA` 与 `Jev` |
| **`Candle 0.11` `LowConfidence` 并行去噪（`Batch = 3`）** | **`368.46 µs`** | `2,714.0 /s` | `100%` 精确还原目标块 + 终态 `Jev` 复核 |
| **`Burn 0.22.1 Flex` 活跃块解码（`Batch = 3`, `8` 词）** | **`279.89 µs`** | `3,572.9 /s` | 纯 Rust SIMD 后端 + 3D 专家 `swap_dims(1, 2)` |
| **`Burn 0.22.1 Flex` `LowConfidence` 并行去噪（`Batch = 3`）** | **`571.88 µs`** | `1,748.6 /s` | 与 PyTorch/Candle 词元错位严格为 `0` |
| **`Tokio` 异步 CoW 调度审计（3 请求 + 背压）** | **`1.05 ms`** | `953.2 /s` | `1` 共享槽（`0.0` 污染）、`tau=0.96` 自愈、损坏流拦截与背压拒载 |

---

## 配套云端 GPU 真机扩展实测（`fixtures/colab_metrics.json` & 第 09 章）

- **混合 CoW 状态池（`NVIDIA L4`，`16` 并发 × `2,048` 上下文）**：`Delta = 64` CoW 将递推快照显存由 `2,144.0 MiB` 压至 **`8.96 MiB`（省 `99.58%`）**，16 路非对齐投机回滚（`pos 2048 -> 2029`）耗时由 `9,175.27 ms` 降至 **`247.92 ms`（提速 `37.01×`）**；按 `Clover-35B-A3B`（`16 × 16K`）折算，总状态池由 `7,680.0 GiB` 降至 **`37.578 GiB`（省 `99.51%`）**。
- **稀疏 MoE 选择性量化（真实 `OLMoE-1B-7B`）**：锁死仅占 `0.0303%`（`4.0 MiB`）的 `BF16` Router、将占 `93.11%` 的路由专家压至 Ada `FP8 E4M3`，模型体积直降 **`45.83%`** 且 Top-8 专家召回高达 **`98.78%`**（`PPL 29.21 -> 29.49`）；反之若仅把 `4.0 MiB` Router 压为 `INT4`，PPL 立即恶化 `+56.8%`（`45.80`）。
- **旗舰 `Clover-35B-A3B-Preview` 双档 `A100` 微调（`tessera v1.1`）**：零同步 Grouped-BMM 256 专家派发提速 **`34.48×`**（`91.81 -> 2.66 ms`），两阶段 SFT + 耦合 `VRPO` 将未见 `Strandset-Rust` 四门禁严格通过率由 `0.0%` 拉升至 **`75.0%`**、`Hermes` 原生 XML 合法率由 `50.0%` 拉满至 **`100.0%`**，`LowConfidence` 并行吞吐由 `2.50` 跃升至 **`6.55 Tokens/NFE`**（端到端提速 **`3.38×`**）。

---

## 快速上手（100% 离线）

### 1. 格式化、零 `unwrap()` Clippy、4-Crate 物理边界核验与全部 12 项测试

```bash
git clone https://github.com/dioxuspress/tessera.git && cd tessera
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. 运行全部 8 个生产 CLI 子命令

```bash
# 编译 stripped Release 单体二进制（3.77 MiB）
cargo build --release -p tessera --bin tessera

# 1) 全链路 L4 IEEE-754 FP32 黄金对账（Candle + Burn Flex + Tokio）
./target/release/tessera verify-golden

# 2) 组装并检视字节级确定性 29 张量 SafeTensors 镜像
./target/release/tessera safetensors-inspect

# 3) 构造并核验 BD3-LM / Clover 2L x 2L 拼接阶梯掩码（零泄漏）
./target/release/tessera staircase-mask --seq-len 16 --block-size 4

# 4) 扫描 Clover BlockCoreset 专家并集压缩比与 HBM 带宽节省
./target/release/tessera coreset --top-p 0.85

# 5) 演示 LowConfidence 并行去噪 + Clover visible_close 排他关闭门控
./target/release/tessera decode --tau 0.90 --engine both

# 6) 演示 Delta=64 周期 CoW 池回滚规划与 Clover-35B 16x16K 显存账本
./target/release/tessera cow-pool --delta 64 --rollback-pos 213

# 7) 运行 Tokio CoW 前缀池、有界背压与 Jev 自适应重掩码调度审计
./target/release/tessera serve-audit

# 8) 运行全量离线门禁与微秒级子系统压测（--json 输出机器可读账本）
./target/release/tessera bench --json
```

### 3. 一键复现 Release 离线性能账本

```bash
python3 scripts/run_offline_benchmarks.py --profile release
```

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 协议开源。
