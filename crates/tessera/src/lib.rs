//! Dual-engine verification and Tokio hybrid serving orchestrator for `tessera` v1.0.0.

pub mod serving;

use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;
use tessera_burn::BurnTesseraEngine;
use tessera_candle::CandleTesseraEngine;
use tessera_core::{
  ParityReport, SafetensorsHeaderReport, TESSERA_V1_FIXTURE_SHA256, TesseraError, TesseraResult,
  assert_parity_under_limit, compare_against_golden, inspect_safetensors_header,
  load_default_locked_fixture, pack_weights_to_safetensors_bytes,
};

use crate::serving::{TokioSchedulerReport, run_tokio_hybrid_serving_audit};

#[derive(Debug, Clone, Serialize)]
pub struct TesseraVerificationSummary {
  pub fixture_sha256: String,
  pub fixture_sha256_matches_l4_lock: bool,
  pub safetensors: SafetensorsHeaderReport,
  pub calibrated_temperature_t_star: f32,
  pub guardrail_min_jev_score: f32,
  pub candle_parity: ParityReport,
  pub candle_prefix_cache_vs_full_err: f32,
  pub burn_flex_parity: ParityReport,
  pub burn_prefix_cache_vs_full_err: f32,
  pub candle_batch3_decode_latency_us: f64,
  pub burn_flex_batch3_decode_latency_us: f64,
  pub tokio_serving_audit: TokioSchedulerReport,
}

pub async fn execute_full_verification(
  bench_iters: u32,
) -> TesseraResult<TesseraVerificationSummary> {
  let loaded = load_default_locked_fixture()?;
  let fixture = &loaded.fixture;
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let st_report = inspect_safetensors_header(&st_bytes)?;

  let candle_engine =
    Arc::new(CandleTesseraEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?);
  let burn_engine = BurnTesseraEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

  let (candle_out, candle_cache_err) = candle_engine.run_full_suite(&fixture.test_inputs)?;
  let (burn_out, burn_cache_err) = burn_engine.run_full_suite(&fixture.test_inputs)?;

  let candle_parity = compare_against_golden(&candle_out, &fixture.pytorch_golden_outputs)?;
  let burn_parity = compare_against_golden(&burn_out, &fixture.pytorch_golden_outputs)?;

  assert_parity_under_limit("Candle-0.11.0", &candle_parity, 1.0e-5)?;
  assert_parity_under_limit("Burn-0.22.1-Flex", &burn_parity, 1.0e-5)?;
  if candle_cache_err >= 1.0e-6 || burn_cache_err >= 1.0e-6 {
    return Err(TesseraError::ParityViolation(format!(
      "prefix cache equivalence drifted: candle={candle_cache_err:.3e}, burn={burn_cache_err:.3e}"
    )));
  }

  let iters = bench_iters.max(1);
  let bsz = fixture.test_inputs.batch_size;
  let (_, c_pre) = candle_engine.prefill_prefix(&fixture.test_inputs.prefix_ids, bsz, 1.0)?;
  let _ =
    candle_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &c_pre, 1.0)?;
  let t_c0 = Instant::now();
  for _ in 0..iters {
    let _ =
      candle_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &c_pre, 1.0)?;
  }
  let candle_us = t_c0.elapsed().as_secs_f64() * 1.0e6 / f64::from(iters);

  let (_, b_pre) = burn_engine.prefill_prefix(&fixture.test_inputs.prefix_ids, bsz, 1.0)?;
  let _ =
    burn_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &b_pre, 1.0)?;
  let t_b0 = Instant::now();
  for _ in 0..iters {
    let _ =
      burn_engine.decode_active_block(&fixture.test_inputs.clean_active_ids, bsz, &b_pre, 1.0)?;
  }
  let burn_us = t_b0.elapsed().as_secs_f64() * 1.0e6 / f64::from(iters);

  let tokio_report =
    run_tokio_hybrid_serving_audit(Arc::clone(&candle_engine), &fixture.test_inputs).await?;

  Ok(TesseraVerificationSummary {
    fixture_sha256_matches_l4_lock: loaded.sha256 == TESSERA_V1_FIXTURE_SHA256,
    fixture_sha256: loaded.sha256,
    safetensors: st_report,
    calibrated_temperature_t_star: fixture.config.calibrated_temperature_t_star,
    guardrail_min_jev_score: fixture.config.guardrail_min_jev_score,
    candle_parity,
    candle_prefix_cache_vs_full_err: candle_cache_err,
    burn_flex_parity: burn_parity,
    burn_prefix_cache_vs_full_err: burn_cache_err,
    candle_batch3_decode_latency_us: (candle_us * 100.0).round() / 100.0,
    burn_flex_batch3_decode_latency_us: (burn_us * 100.0).round() / 100.0,
    tokio_serving_audit: tokio_report,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn test_end_to_end_dual_engine_and_tokio_serving_parity() -> TesseraResult<()> {
    let summary = execute_full_verification(4).await?;
    assert!(summary.fixture_sha256_matches_l4_lock);
    assert_eq!(summary.candle_prefix_cache_vs_full_err, 0.0);
    assert_eq!(summary.burn_prefix_cache_vs_full_err, 0.0);
    assert_eq!(summary.tokio_serving_audit.cow_shared_slot_mutation_err, 0.0);
    assert_eq!(summary.tokio_serving_audit.cow_prefix_slots_allocated, 1);
    assert_eq!(summary.tokio_serving_audit.clean_req_attempts, 1);
    assert_eq!(summary.tokio_serving_audit.hazard_draft_recovered_attempts, 2);
    assert!(summary.tokio_serving_audit.corrupted_req_rejected_by_guardrail);
    assert!(summary.tokio_serving_audit.burst_backpressure_dropped_when_full);
    Ok(())
  }
}
