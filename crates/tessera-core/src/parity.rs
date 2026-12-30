use serde::Serialize;

use crate::error::{TesseraError, TesseraResult};
use crate::fixture::GoldenOutputs;

#[derive(Debug, Clone, Serialize)]
pub struct ParityReport {
  pub s_prefix_state_max_abs_err: f32,
  pub left_conv_cache_max_abs_err: f32,
  pub clean_active_logits_max_abs_err: f32,
  pub nolora_active_logits_max_abs_err: f32,
  pub coreset_weights_max_abs_err: f32,
  pub coreset_exact_index_mismatches: usize,
  pub step0_masked_logits_max_abs_err: f32,
  pub parallel_unmask_token_mismatches: usize,
  pub parallel_steps_mismatches: usize,
  pub jev_logits_max_abs_err: f32,
  pub jev_probs_max_abs_err: f32,
  pub jev_scores_max_abs_err: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParallelUnmaskPack {
  pub tokens: Vec<usize>,
  pub steps_per_sample: Vec<usize>,
  pub step0_logits: Vec<f32>,
  pub final_jev_scores: Vec<f32>,
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> TesseraResult<f32> {
  if a.len() != b.len() {
    return Err(TesseraError::ShapeMismatch(format!(
      "slice length mismatch: {} vs {}",
      a.len(),
      b.len()
    )));
  }
  let mut max_d = 0.0_f32;
  for (&x, &y) in a.iter().zip(b.iter()) {
    if x.is_nan() || y.is_nan() {
      return Err(TesseraError::ParityViolation(
        "NaN encountered during parity comparison".to_string(),
      ));
    }
    let d = (x - y).abs();
    if d > max_d {
      max_d = d;
    }
  }
  Ok(max_d)
}

pub fn count_usize_mismatches(a: &[usize], b: &[usize]) -> TesseraResult<usize> {
  if a.len() != b.len() {
    return Err(TesseraError::ShapeMismatch(format!(
      "index slice length mismatch: {} vs {}",
      a.len(),
      b.len()
    )));
  }
  Ok(a.iter().zip(b.iter()).filter(|(x, y)| x != y).count())
}

pub fn compare_against_golden(
  cand: &GoldenOutputs,
  gold: &GoldenOutputs,
) -> TesseraResult<ParityReport> {
  Ok(ParityReport {
    s_prefix_state_max_abs_err: max_abs_diff(&cand.s_prefix_state, &gold.s_prefix_state)?,
    left_conv_cache_max_abs_err: max_abs_diff(&cand.left_conv_cache, &gold.left_conv_cache)?,
    clean_active_logits_max_abs_err: max_abs_diff(
      &cand.clean_active_logits,
      &gold.clean_active_logits,
    )?,
    nolora_active_logits_max_abs_err: max_abs_diff(
      &cand.nolora_active_logits,
      &gold.nolora_active_logits,
    )?,
    coreset_weights_max_abs_err: max_abs_diff(
      &cand.coreset_routing_weights,
      &gold.coreset_routing_weights,
    )?,
    coreset_exact_index_mismatches: count_usize_mismatches(
      &cand.coreset_selected_experts,
      &gold.coreset_selected_experts,
    )?,
    step0_masked_logits_max_abs_err: max_abs_diff(
      &cand.step0_masked_logits,
      &gold.step0_masked_logits,
    )?,
    parallel_unmask_token_mismatches: count_usize_mismatches(
      &cand.parallel_unmasked_tokens,
      &gold.parallel_unmasked_tokens,
    )?,
    parallel_steps_mismatches: count_usize_mismatches(
      &cand.parallel_steps_per_sample,
      &gold.parallel_steps_per_sample,
    )?,
    jev_logits_max_abs_err: max_abs_diff(&cand.jev_clean_logits, &gold.jev_clean_logits)?,
    jev_probs_max_abs_err: max_abs_diff(&cand.jev_clean_probs, &gold.jev_clean_probs)?,
    jev_scores_max_abs_err: max_abs_diff(&cand.jev_clean_scores, &gold.jev_clean_scores)?,
  })
}

pub fn assert_parity_under_limit(
  engine_name: &str,
  rep: &ParityReport,
  limit: f32,
) -> TesseraResult<()> {
  let float_checks = [
    ("s_prefix_state", rep.s_prefix_state_max_abs_err),
    ("left_conv_cache", rep.left_conv_cache_max_abs_err),
    ("clean_active_logits", rep.clean_active_logits_max_abs_err),
    ("nolora_active_logits", rep.nolora_active_logits_max_abs_err),
    ("coreset_weights", rep.coreset_weights_max_abs_err),
    ("step0_masked_logits", rep.step0_masked_logits_max_abs_err),
    ("jev_logits", rep.jev_logits_max_abs_err),
    ("jev_probs", rep.jev_probs_max_abs_err),
    ("jev_scores", rep.jev_scores_max_abs_err),
  ];
  for (field, err) in float_checks {
    if err >= limit {
      return Err(TesseraError::ParityViolation(format!(
        "{engine_name} {field} max_abs_err {err:.3e} exceeded threshold {limit:.1e}"
      )));
    }
  }
  if rep.coreset_exact_index_mismatches != 0 {
    return Err(TesseraError::ParityViolation(format!(
      "{engine_name} coreset selected expert mismatches: {}",
      rep.coreset_exact_index_mismatches
    )));
  }
  if rep.parallel_unmask_token_mismatches != 0 || rep.parallel_steps_mismatches != 0 {
    return Err(TesseraError::ParityViolation(format!(
      "{engine_name} parallel unmasking mismatch: tokens={}, steps={}",
      rep.parallel_unmask_token_mismatches, rep.parallel_steps_mismatches
    )));
  }
  Ok(())
}
