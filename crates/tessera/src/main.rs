//! Production CLI for `tessera` v1.0.0 — zero extra CLI crate dependencies.

use std::env;
use std::time::Instant;

use serde::Serialize;
use tessera::serving::run_tokio_hybrid_serving_audit;
use tessera::{TesseraVerificationSummary, execute_full_verification};
use tessera_burn::BurnTesseraEngine;
use tessera_candle::CandleTesseraEngine;
use tessera_core::{
  CloverControlConfig, HybridRadixStatePool, TesseraError, TesseraResult,
  apply_clover_think_and_length_controls, build_bd3lm_staircase_mask,
  compute_block_coreset_routing, estimate_clover_35b_ledger, inspect_safetensors_header,
  load_default_locked_fixture, pack_weights_to_safetensors_bytes, sweep_coreset_top_p,
};

#[derive(Debug, Clone, Serialize)]
struct TimingMetric {
  iterations: u32,
  mean_us: f64,
  ops_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct FullBenchmarkReport {
  all_gates_passed: bool,
  golden_parity: TesseraVerificationSummary,
  safetensors_pack_and_sha256: TimingMetric,
  staircase_mask_256x256_verify: TimingMetric,
  coreset_routing_24tok_8exp: TimingMetric,
  cow_pool_16sess_fork_and_rollback: TimingMetric,
  candle_prefill_batch3_8tok: TimingMetric,
  candle_decode_batch3_active_block: TimingMetric,
  candle_parallel_unmask_batch3: TimingMetric,
  burn_flex_decode_batch3_active_block: TimingMetric,
  burn_flex_parallel_unmask_batch3: TimingMetric,
  tokio_cow_serving_audit_3req_and_bp: TimingMetric,
}

fn round2(v: f64) -> f64 {
  (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
  (v * 1000.0).round() / 1000.0
}

fn measure_sync<F>(iterations: u32, mut f: F) -> TesseraResult<TimingMetric>
where
  F: FnMut() -> TesseraResult<()>,
{
  let iters = iterations.max(1);
  // Warmup
  f()?;
  let t0 = Instant::now();
  for _ in 0..iters {
    f()?;
  }
  let elapsed_us = t0.elapsed().as_secs_f64() * 1.0e6;
  let mean_us = elapsed_us / f64::from(iters);
  let ops_per_sec = if mean_us > 0.0 { 1.0e6 / mean_us } else { 0.0 };
  Ok(TimingMetric { iterations: iters, mean_us: round3(mean_us), ops_per_sec: round2(ops_per_sec) })
}

fn parse_flag_value(args: &[String], flag: &str) -> TesseraResult<Option<String>> {
  let mut idx = 0;
  while idx < args.len() {
    if args[idx] == flag {
      let val = args
        .get(idx + 1)
        .ok_or_else(|| TesseraError::InvalidInput(format!("missing value after {flag}")))?;
      return Ok(Some(val.clone()));
    }
    idx += 1;
  }
  Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
  args.iter().any(|a| a == flag)
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> TesseraResult<usize> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<usize>()
      .map_err(|_| TesseraError::InvalidInput(format!("invalid usize for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn parse_u32_flag(args: &[String], flag: &str, default: u32) -> TesseraResult<u32> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<u32>()
      .map_err(|_| TesseraError::InvalidInput(format!("invalid u32 for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn parse_f32_flag(args: &[String], flag: &str, default: f32) -> TesseraResult<f32> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<f32>()
      .map_err(|_| TesseraError::InvalidInput(format!("invalid f32 for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn print_help() {
  println!(
    "\
tessera v1.0.0 — Pure-Rust Dual-Engine Block-Diffusion, Gated DeltaNet & BlockCoreset MoE Engine

USAGE:
  tessera <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  verify-golden        Run full L4 IEEE-754 FP32 cross-language parity across Candle 0.11, Burn 0.22.1 Flex & Tokio
  safetensors-inspect  Assemble and inspect the zero-pickle 29-tensor SafeTensors weight image
  staircase-mask       Build & verify BD3-LM / Clover 2L x 2L staircase attention mask (--seq-len 16 --block-size 4)
  coreset              Sweep Clover BlockCoreset expert union & HBM savings (--top-p 0.85)
  decode               Run LowConfidence parallel unmasking + Clover visible_close guard demo (--tau 0.90 --engine both)
  cow-pool             Run Delta=64 periodic CoW hybrid state pool rollback & Clover-35B scaling ledger (--delta 64 --rollback-pos 213)
  serve-audit          Execute Tokio CoW prefix pool, bounded backpressure & Jev adaptive remasking audit
  bench                Run full verification gate + subsystem microbenchmarks (--json --verify-only --iterations N)
"
  );
}

fn cmd_safetensors_inspect(args: &[String]) -> TesseraResult<()> {
  let loaded = load_default_locked_fixture()?;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let report = inspect_safetensors_header(&st_bytes)?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== Tessera SafeTensors Image Audit ===");
  println!("Fixture SHA-256 : {}", loaded.sha256);
  println!("Total bytes     : {} B", report.total_bytes);
  println!("Header JSON     : {} B", report.header_json_bytes);
  println!("Tensor count    : {}", report.tensor_count);
  println!("Total F32 params: {}", report.total_f32_params);
  println!("Image SHA-256   : {}", report.sha256);
  for (name, weight) in &loaded.fixture.weights {
    println!("  - {:26} shape={:?} elems={}", name, weight.shape, weight.data.len());
  }
  Ok(())
}

fn cmd_staircase_mask(args: &[String]) -> TesseraResult<()> {
  let seq_len = parse_usize_flag(args, "--seq-len", 16)?;
  let block_size = parse_usize_flag(args, "--block-size", 4)?;
  let mask = build_bd3lm_staircase_mask(seq_len, block_size)?;
  let stats = mask.verify_zero_leakage()?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&stats)?);
    return Ok(());
  }
  println!(
    "=== BD3-LM / Clover 2L x 2L Staircase Mask (L={}, B={}, dim={}x{}) ===",
    stats.seq_len, stats.block_size, stats.matrix_dim, stats.matrix_dim
  );
  println!(
    "M_BC={} | Zero_Leaks={} | M_OBC={} | M_BD={} | Density={:.2}%",
    stats.m_bc_allowed,
    stats.clean_to_noisy_leak_count,
    stats.m_obc_allowed,
    stats.m_bd_allowed,
    (stats.density_pct_x100 as f64) / 100.0
  );
  if seq_len <= 16 {
    println!("{}", mask.render_ascii());
  }
  Ok(())
}

fn cmd_coreset(args: &[String]) -> TesseraResult<()> {
  let top_p = parse_f32_flag(args, "--top-p", 0.85)?;
  // Representative 3-block (24 tokens) x 8-expert skewed MoE router logits matching Clover topology.
  let mut synthetic_logits = Vec::with_capacity(24 * 8);
  for blk in 0..3_usize {
    for tok in 0..8_usize {
      for exp in 0..8_usize {
        let primary_a = (blk * 2) % 8;
        let primary_b = (blk * 2 + 1) % 8;
        let tail_e = (blk * 2 + 2 + (tok % 5)) % 8;
        let v = if exp == primary_a {
          4.2 - (tok as f32) * 0.05
        } else if exp == primary_b {
          3.6 - (tok as f32) * 0.04
        } else if exp == tail_e && tok == 7 {
          3.9
        } else {
          -1.5 - (exp as f32) * 0.1
        };
        synthetic_logits.push(v);
      }
    }
  }
  let sweep = sweep_coreset_top_p(&synthetic_logits, 24, 8, 8, 2, &[1.0, 0.90, top_p, 0.70, 0.50])?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&sweep)?);
    return Ok(());
  }
  println!("=== Clover BlockCoreset Top-P Sweep (24 toks, B=8, E=8, K=2) ===");
  for pt in &sweep {
    println!(
      "top_p={:.2} | mean_|C_b|={:.3} | mean_|U_b|={:.3} | HBM saving vs full union={:.2}%",
      pt.top_p,
      pt.mean_coreset_size,
      pt.mean_unique_active_experts,
      pt.hbm_saving_vs_full_union_pct
    );
  }
  Ok(())
}

fn cmd_decode(args: &[String]) -> TesseraResult<()> {
  let tau = parse_f32_flag(args, "--tau", 0.90)?;
  let engine_sel = parse_flag_value(args, "--engine")?.unwrap_or_else(|| "both".to_string());
  let loaded = load_default_locked_fixture()?;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let cfg = &loaded.fixture.config;
  let bsz = loaded.fixture.test_inputs.batch_size;

  let candle_pack = if engine_sel == "candle" || engine_sel == "both" {
    let eng = CandleTesseraEngine::from_safetensors_bytes(&st_bytes, cfg)?;
    let (_, pre) = eng.prefill_prefix(&loaded.fixture.test_inputs.prefix_ids, bsz, 1.0)?;
    Some(eng.parallel_unmask(&pre, bsz, tau)?)
  } else {
    None
  };

  let burn_pack = if engine_sel == "burn" || engine_sel == "both" {
    let eng = BurnTesseraEngine::from_safetensors_bytes(&st_bytes, cfg)?;
    let (_, pre) = eng.prefill_prefix(&loaded.fixture.test_inputs.prefix_ids, bsz, 1.0)?;
    Some(eng.parallel_unmask(&pre, bsz, tau)?)
  } else {
    None
  };

  // Demonstrate Clover visible_close intra-block guard.
  let ctrl_safe = CloverControlConfig {
    mask_id: 0,
    think_end_id: 6,
    eos_id: 7,
    think_end_start: 4096,
    think_end_window: 4096,
    think_end_bias: 10.0,
    length_penalty_start: 8192,
    length_penalty_window: 8192,
    length_penalty: 10.0,
    check_visible_close_in_block: true,
    intra_block_rep_penalty: 1.25,
  };
  let mut ctrl_unsafe = ctrl_safe.clone();
  ctrl_unsafe.check_visible_close_in_block = false;
  let base_logits = vec![0.0_f32; 4 * 8];
  let blk_toks = vec![0, 6, 0, 0];
  let blk_pos = vec![6000, 6001, 6002, 6003];
  let adj_unsafe = apply_clover_think_and_length_controls(
    &base_logits,
    8,
    &blk_toks,
    &blk_pos,
    false,
    &ctrl_unsafe,
  )?;
  let adj_safe = apply_clover_think_and_length_controls(
    &base_logits,
    8,
    &blk_toks,
    &blk_pos,
    false,
    &ctrl_safe,
  )?;

  #[derive(Serialize)]
  struct DecodeDemoReport {
    tau: f32,
    engine: String,
    candle_steps: Option<Vec<usize>>,
    candle_jev_scores: Option<Vec<f32>>,
    burn_steps: Option<Vec<usize>>,
    burn_jev_scores: Option<Vec<f32>>,
    visible_close_off_slot2_think_bias: f32,
    visible_close_on_slot2_think_bias: f32,
  }

  let report = DecodeDemoReport {
    tau,
    engine: engine_sel,
    candle_steps: candle_pack.as_ref().map(|p| p.steps_per_sample.clone()),
    candle_jev_scores: candle_pack.as_ref().map(|p| p.final_jev_scores.clone()),
    burn_steps: burn_pack.as_ref().map(|p| p.steps_per_sample.clone()),
    burn_jev_scores: burn_pack.as_ref().map(|p| p.final_jev_scores.clone()),
    visible_close_off_slot2_think_bias: adj_unsafe[2 * 8 + 6],
    visible_close_on_slot2_think_bias: adj_safe[2 * 8 + 6],
  };

  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== LowConfidence Parallel Decoding & Clover visible_close Guard (tau={tau:.2}) ===");
  if let Some(steps) = &report.candle_steps {
    println!("Candle steps/sample : {:?} | Jev={:?}", steps, report.candle_jev_scores);
  }
  if let Some(steps) = &report.burn_steps {
    println!("Burn   steps/sample : {:?} | Jev={:?}", steps, report.burn_jev_scores);
  }
  println!(
    "Clover </think> bias on slot 2: visible_close=OFF -> +{:.3} (duplicate hazard!), ON -> +{:.3} (revoked)",
    report.visible_close_off_slot2_think_bias, report.visible_close_on_slot2_think_bias
  );
  Ok(())
}

fn cmd_cow_pool(args: &[String]) -> TesseraResult<()> {
  let delta = parse_usize_flag(args, "--delta", 64)?;
  let rollback_pos = parse_usize_flag(args, "--rollback-pos", 213)?;

  let mut pool: HybridRadixStatePool<Vec<f32>> = HybridRadixStatePool::new(delta, 16)?;
  let shared_prefix: Vec<usize> = (1..=(delta * 2)).collect();
  let _ = pool.create_or_fork_session("agent-0", &shared_prefix, vec![0.0; 4])?;
  let _ = pool.commit_tokens("agent-0", &shared_prefix[..delta], vec![1.0; 4], true)?;
  let _ = pool.commit_tokens("agent-0", &shared_prefix[delta..], vec![2.0; 4], true)?;

  // 15 additional concurrent sessions fork zero-copy from the same Radix prefix.
  let mut zero_copy_forks = 0_usize;
  for s_idx in 1..16_usize {
    let f = pool.create_or_fork_session(&format!("agent-{s_idx}"), &shared_prefix, vec![0.0; 4])?;
    if f.matched_checkpoint_pos == delta * 2 && f.uncached_tail_tokens.is_empty() {
      zero_copy_forks += 1;
    }
  }

  // Advance agent-0 past rollback_pos (up to 4 * delta + 24) and roll back to rollback_pos.
  let target_end = rollback_pos.max(delta * 4) + 24;
  let mut cur = delta * 2;
  let mut step_val = 3.0_f32;
  while cur < target_end {
    let next = (cur + delta).min(target_end);
    let seg: Vec<usize> = ((cur + 1)..=next).collect();
    let _ = pool.commit_tokens("agent-0", &seg, vec![step_val; 4], false)?;
    cur = next;
    step_val += 1.0;
  }

  let plan = pool.rollback_to("agent-0", rollback_pos)?;
  let stats = pool.stats();
  let clover_ledger = estimate_clover_35b_ledger(16, 16_384, 12_288, delta);

  #[derive(Serialize)]
  struct CowPoolDemoReport {
    zero_copy_radix_forks: usize,
    rollback_target_pos: usize,
    restored_checkpoint_pos: usize,
    tail_tokens_replayed: usize,
    released_private_slots: usize,
    pool_stats: tessera_core::PoolAuditStats,
    clover_35b_16x16k_ledger: tessera_core::Clover35bScalingLedger,
  }

  let report = CowPoolDemoReport {
    zero_copy_radix_forks: zero_copy_forks,
    rollback_target_pos: rollback_pos,
    restored_checkpoint_pos: plan.checkpoint_pos,
    tail_tokens_replayed: plan.tail_tokens_to_replay.len(),
    released_private_slots: plan.released_private_slots,
    pool_stats: stats,
    clover_35b_16x16k_ledger: clover_ledger,
  };

  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== HybridRadixStatePool (Delta={delta}) & Clover-35B 16x16K Ledger ===");
  println!(
    "Zero-copy forks: {}/15 | Rollback {} -> ckpt {} (replay {} < {} toks, released {} private slots)",
    report.zero_copy_radix_forks,
    report.rollback_target_pos,
    report.restored_checkpoint_pos,
    report.tail_tokens_replayed,
    delta,
    report.released_private_slots
  );
  println!(
    "Clover-35B (16x16K): naive={:.1} GiB -> CoW GDN={:.3} GiB + Radix KV={:.3} GiB = {:.3} GiB (saving {:.2}%)",
    report.clover_35b_16x16k_ledger.naive_per_token_gdn_gib,
    report.clover_35b_16x16k_ledger.hybrid_cow_gdn_gib,
    report.clover_35b_16x16k_ledger.hybrid_radix_10layer_kv_gib,
    report.clover_35b_16x16k_ledger.hybrid_total_pool_gib,
    report.clover_35b_16x16k_ledger.saving_vs_naive_pct
  );
  Ok(())
}

async fn cmd_serve_audit(args: &[String]) -> TesseraResult<()> {
  let loaded = load_default_locked_fixture()?;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let candle_engine = std::sync::Arc::new(CandleTesseraEngine::from_safetensors_bytes(
    &st_bytes,
    &loaded.fixture.config,
  )?);
  let report = run_tokio_hybrid_serving_audit(candle_engine, &loaded.fixture.test_inputs).await?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== Tokio CoW Hybrid Serving & Jev Adaptive Remasking Audit ===");
  println!(
    "CoW slots={} (mutation_err={:.1e}) | clean={}x (Jev={:.4}) | hazard_healed={}x (Jev={:.4}) | bad_rejected={} | backpressure={}",
    report.cow_prefix_slots_allocated,
    report.cow_shared_slot_mutation_err,
    report.clean_req_attempts,
    report.clean_req_jev_score,
    report.hazard_draft_recovered_attempts,
    report.hazard_draft_recovered_jev_score,
    report.corrupted_req_rejected_by_guardrail,
    report.burst_backpressure_dropped_when_full
  );
  Ok(())
}

async fn cmd_bench(args: &[String]) -> TesseraResult<()> {
  let verify_only = has_flag(args, "--verify-only");
  let base_iters = parse_u32_flag(args, "--iterations", if verify_only { 5 } else { 40 })?;
  let fast_iters = if verify_only { 5 } else { 200 };
  let tokio_iters = if verify_only { 3 } else { 20 };

  let golden_parity = execute_full_verification(base_iters).await?;

  let loaded = load_default_locked_fixture()?;
  let fixture = &loaded.fixture;
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let candle_engine =
    std::sync::Arc::new(CandleTesseraEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?);
  let burn_engine = BurnTesseraEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;
  let bsz = fixture.test_inputs.batch_size;

  let safetensors_pack_and_sha256 = measure_sync(if verify_only { 3 } else { 30 }, || {
    let bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let rep = inspect_safetensors_header(&bytes)?;
    if rep.tensor_count != 29 {
      return Err(TesseraError::InvariantViolation("unexpected tensor count".to_string()));
    }
    Ok(())
  })?;

  let staircase_mask_256x256_verify = measure_sync(fast_iters, || {
    let m = build_bd3lm_staircase_mask(128, 32)?;
    let _ = m.verify_zero_leakage()?;
    Ok(())
  })?;

  let synthetic_router: Vec<f32> =
    (0..(24 * 8)).map(|i| ((i * 17) % 23) as f32 * 0.25 - 2.0).collect();
  let coreset_routing_24tok_8exp = measure_sync(fast_iters, || {
    let _ = compute_block_coreset_routing(&synthetic_router, 24, 8, 8, 2, 0.85)?;
    Ok(())
  })?;

  let shared_128: Vec<usize> = (1..=128).collect();
  let priv_64: Vec<usize> = (129..=192).collect();
  let priv_88: Vec<usize> = (193..=280).collect();
  let cow_pool_16sess_fork_and_rollback = measure_sync(fast_iters, || {
    let mut pool: HybridRadixStatePool<[f32; 4]> = HybridRadixStatePool::new(64, 16)?;
    let _ = pool.create_or_fork_session("s0", &shared_128, [0.0; 4])?;
    let _ = pool.commit_tokens("s0", &shared_128[..64], [1.0; 4], true)?;
    let _ = pool.commit_tokens("s0", &shared_128[64..], [2.0; 4], true)?;
    for idx in 1..16_usize {
      let _ = pool.create_or_fork_session(&format!("s{idx}"), &shared_128, [0.0; 4])?;
    }
    let _ = pool.commit_tokens("s0", &priv_64, [3.0; 4], false)?;
    let _ = pool.commit_tokens("s0", &priv_88, [4.0; 4], false)?;
    let plan = pool.rollback_to("s0", 213)?;
    if plan.checkpoint_pos != 192 || plan.tail_tokens_to_replay.len() != 21 {
      return Err(TesseraError::InvariantViolation("unexpected rollback plan".to_string()));
    }
    Ok(())
  })?;

  let (_, c_pre) = candle_engine.prefill_prefix(&fixture.test_inputs.prefix_ids, bsz, 1.0)?;
  let candle_prefill_batch3_8tok = measure_sync(base_iters, || {
    let _ = candle_engine.prefill_prefix(&fixture.test_inputs.prefix_ids, bsz, 1.0)?;
    Ok(())
  })?;
  let candle_decode_batch3_active_block = measure_sync(base_iters, || {
    let _ =
      candle_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &c_pre, 1.0)?;
    Ok(())
  })?;
  let candle_parallel_unmask_batch3 = measure_sync(base_iters, || {
    let _ = candle_engine.parallel_unmask(&c_pre, bsz, fixture.config.decode_tau)?;
    Ok(())
  })?;

  let (_, b_pre) = burn_engine.prefill_prefix(&fixture.test_inputs.prefix_ids, bsz, 1.0)?;
  let burn_flex_decode_batch3_active_block = measure_sync(base_iters, || {
    let _ =
      burn_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &b_pre, 1.0)?;
    Ok(())
  })?;
  let burn_flex_parallel_unmask_batch3 = measure_sync(base_iters, || {
    let _ = burn_engine.parallel_unmask(&b_pre, bsz, fixture.config.decode_tau)?;
    Ok(())
  })?;

  // Warmup + measure Tokio hybrid serving audit.
  let _ =
    run_tokio_hybrid_serving_audit(std::sync::Arc::clone(&candle_engine), &fixture.test_inputs)
      .await?;
  let t_srv = Instant::now();
  for _ in 0..tokio_iters {
    let _ =
      run_tokio_hybrid_serving_audit(std::sync::Arc::clone(&candle_engine), &fixture.test_inputs)
        .await?;
  }
  let srv_mean_us = t_srv.elapsed().as_secs_f64() * 1.0e6 / f64::from(tokio_iters);
  let tokio_cow_serving_audit_3req_and_bp = TimingMetric {
    iterations: tokio_iters,
    mean_us: round3(srv_mean_us),
    ops_per_sec: round2(if srv_mean_us > 0.0 { 1.0e6 / srv_mean_us } else { 0.0 }),
  };

  let report = FullBenchmarkReport {
    all_gates_passed: golden_parity.fixture_sha256_matches_l4_lock
      && golden_parity.candle_prefix_cache_vs_full_err == 0.0
      && golden_parity.burn_prefix_cache_vs_full_err == 0.0
      && golden_parity.tokio_serving_audit.cow_shared_slot_mutation_err == 0.0,
    golden_parity,
    safetensors_pack_and_sha256,
    staircase_mask_256x256_verify,
    coreset_routing_24tok_8exp,
    cow_pool_16sess_fork_and_rollback,
    candle_prefill_batch3_8tok,
    candle_decode_batch3_active_block,
    candle_parallel_unmask_batch3,
    burn_flex_decode_batch3_active_block,
    burn_flex_parallel_unmask_batch3,
    tokio_cow_serving_audit_3req_and_bp,
  };

  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!(
    "tessera bench PASS | CandleDecode={:.2}us | BurnFlexDecode={:.2}us | Coreset={:.2}us | Staircase256={:.2}us | CowPool16={:.2}us | TokioAudit={:.2}us",
    report.candle_decode_batch3_active_block.mean_us,
    report.burn_flex_decode_batch3_active_block.mean_us,
    report.coreset_routing_24tok_8exp.mean_us,
    report.staircase_mask_256x256_verify.mean_us,
    report.cow_pool_16sess_fork_and_rollback.mean_us,
    report.tokio_cow_serving_audit_3req_and_bp.mean_us
  );
  Ok(())
}

#[tokio::main]
async fn main() -> TesseraResult<()> {
  let raw_args: Vec<String> = env::args().skip(1).collect();
  let sub = raw_args.first().map(String::as_str).unwrap_or("verify-golden");
  let rest = if raw_args.len() > 1 { &raw_args[1..] } else { &[] };

  match sub {
    "-h" | "--help" | "help" => {
      print_help();
      Ok(())
    }
    "verify-golden" => {
      let summary = execute_full_verification(40).await?;
      println!("{}", serde_json::to_string_pretty(&summary)?);
      Ok(())
    }
    "safetensors-inspect" => cmd_safetensors_inspect(rest),
    "staircase-mask" => cmd_staircase_mask(rest),
    "coreset" => cmd_coreset(rest),
    "decode" => cmd_decode(rest),
    "cow-pool" => cmd_cow_pool(rest),
    "serve-audit" => cmd_serve_audit(rest).await,
    "bench" => cmd_bench(rest).await,
    other => {
      print_help();
      Err(TesseraError::InvalidInput(format!("unknown subcommand: {other}")))
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_cli_flag_parsers() -> TesseraResult<()> {
    let args = vec![
      "--seq-len".to_string(),
      "32".to_string(),
      "--top-p".to_string(),
      "0.85".to_string(),
      "--json".to_string(),
    ];
    assert_eq!(parse_usize_flag(&args, "--seq-len", 16)?, 32);
    assert_eq!(parse_usize_flag(&args, "--block-size", 4)?, 4);
    assert!((parse_f32_flag(&args, "--top-p", 1.0)? - 0.85).abs() < 1e-6);
    assert!(has_flag(&args, "--json"));
    assert!(!has_flag(&args, "--verify-only"));
    Ok(())
  }
}
