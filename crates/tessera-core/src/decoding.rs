//! Parallel Block-Diffusion decoding controllers:
//! 1. `apply_low_confidence_step`: commits all masked slots with `max_v p(v) >= tau`, with a
//!    guaranteed Top-1 deadlock-prevention fallback so every block terminates in <= `B` NFEs.
//! 2. `apply_clover_think_and_length_controls`: reproduces Clover's progressive `think_end_bias`,
//!    `visible_close` intra-block duplicate-closure guard, `length_penalty`, and intra-block
//!    repetition suppression.

use serde::{Deserialize, Serialize};

use crate::error::{TesseraError, TesseraResult};
use crate::fixture::TesseraBridgeConfig;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CloverControlConfig {
  pub mask_id: usize,
  pub think_end_id: usize,
  pub eos_id: usize,
  pub think_end_start: usize,
  pub think_end_window: usize,
  pub think_end_bias: f32,
  pub length_penalty_start: usize,
  pub length_penalty_window: usize,
  pub length_penalty: f32,
  pub check_visible_close_in_block: bool,
  pub intra_block_rep_penalty: f32,
}

#[must_use]
pub fn compute_clover_linear_ramp(pos: usize, start: usize, window: usize, strength: f32) -> f32 {
  if strength == 0.0 || window == 0 || pos <= start {
    return 0.0;
  }
  let progress = ((pos - start) as f32 / (window as f32)).clamp(0.0, 1.0);
  progress * strength
}

/// Applies Clover `think_end_bias` (with optional `visible_close` intra-block exclusivity),
/// `length_penalty`, and `intra_block_rep_penalty` to a `[block_size, vocab_size]` logits buffer.
pub fn apply_clover_think_and_length_controls(
  logits: &[f32],
  vocab_size: usize,
  block_tokens: &[usize],
  block_positions: &[usize],
  seen_think_end_in_prefix: bool,
  ctrl: &CloverControlConfig,
) -> TesseraResult<Vec<f32>> {
  let block_size = block_tokens.len();
  if block_size == 0 || vocab_size == 0 {
    return Err(TesseraError::InvalidInput("block_size and vocab_size must be > 0".to_string()));
  }
  if block_positions.len() != block_size {
    return Err(TesseraError::ShapeMismatch(format!(
      "block_positions len {} != block_tokens len {}",
      block_positions.len(),
      block_size
    )));
  }
  if logits.len() != block_size * vocab_size {
    return Err(TesseraError::ShapeMismatch(format!(
      "logits len {} != block_size * vocab_size ({})",
      logits.len(),
      block_size * vocab_size
    )));
  }
  if ctrl.think_end_id >= vocab_size || ctrl.eos_id >= vocab_size {
    return Err(TesseraError::InvalidInput("special token id out of vocab range".to_string()));
  }

  let mut adjusted = logits.to_vec();

  // 1. Progressive </think> convergence bias, revoked immediately when </think> is visible.
  if ctrl.think_end_bias != 0.0 {
    let visible_close =
      block_tokens.iter().any(|&tok| tok != ctrl.mask_id && tok == ctrl.think_end_id);
    let is_closed =
      seen_think_end_in_prefix || (ctrl.check_visible_close_in_block && visible_close);
    if !is_closed {
      for (slot, &pos) in block_positions.iter().enumerate() {
        let ramp = compute_clover_linear_ramp(
          pos,
          ctrl.think_end_start,
          ctrl.think_end_window,
          ctrl.think_end_bias,
        );
        adjusted[slot * vocab_size + ctrl.think_end_id] += ramp;
      }
    }
  }

  // 2. Progressive EOS soft brake once response length crosses length_penalty_start.
  if ctrl.length_penalty != 0.0 {
    let visible_eos = block_tokens.iter().any(|&tok| tok != ctrl.mask_id && tok == ctrl.eos_id);
    if !visible_eos {
      for (slot, &pos) in block_positions.iter().enumerate() {
        let ramp = compute_clover_linear_ramp(
          pos,
          ctrl.length_penalty_start,
          ctrl.length_penalty_window,
          ctrl.length_penalty,
        );
        adjusted[slot * vocab_size + ctrl.eos_id] += ramp;
      }
    }
  }

  // 3. Intra-block repetition suppression on already-revealed non-special tokens.
  if ctrl.intra_block_rep_penalty > 1.0 {
    let mut revealed = Vec::new();
    for &tok in block_tokens {
      if tok != ctrl.mask_id
        && tok != ctrl.think_end_id
        && tok != ctrl.eos_id
        && tok < vocab_size
        && !revealed.contains(&tok)
      {
        revealed.push(tok);
      }
    }
    for slot in 0..block_size {
      let row_base = slot * vocab_size;
      for &tok in &revealed {
        let v = adjusted[row_base + tok];
        adjusted[row_base + tok] =
          if v > 0.0 { v / ctrl.intra_block_rep_penalty } else { v * ctrl.intra_block_rep_penalty };
      }
    }
  }

  Ok(adjusted)
}

/// Shared single-step `LowConfidence` parallel unmasking rule across Candle and Burn engines.
/// Returns `Ok(true)` if any `[MASK]` slot remains across the batch.
pub fn apply_low_confidence_step(
  canvas: &mut [usize],
  steps_taken: &mut [usize],
  logits_flat: &[f32],
  bsz: usize,
  cfg: &TesseraBridgeConfig,
  tau: f32,
) -> TesseraResult<bool> {
  let block_size = cfg.block_size;
  let vocab_size = cfg.vocab_size;
  let mask_token_id = cfg.mask_token_id;

  if canvas.len() != bsz * block_size {
    return Err(TesseraError::ShapeMismatch(format!(
      "canvas len {} != bsz * block_size ({})",
      canvas.len(),
      bsz * block_size
    )));
  }
  if steps_taken.len() != bsz {
    return Err(TesseraError::ShapeMismatch(format!(
      "steps_taken len {} != bsz ({bsz})",
      steps_taken.len()
    )));
  }
  if logits_flat.len() != bsz * block_size * vocab_size {
    return Err(TesseraError::ShapeMismatch(format!(
      "logits_flat len {} != bsz * block_size * vocab_size ({})",
      logits_flat.len(),
      bsz * block_size * vocab_size
    )));
  }

  let mut any_remaining = false;
  for b in 0..bsz {
    let blk_slice = &mut canvas[b * block_size..(b + 1) * block_size];
    if !blk_slice.contains(&mask_token_id) {
      continue;
    }
    steps_taken[b] += 1;
    let mut confs = vec![0.0_f32; block_size];
    let mut preds = vec![0_usize; block_size];

    for pos in 0..block_size {
      let base = (b * block_size + pos) * vocab_size;
      let row = &logits_flat[base..base + vocab_size];
      let max_v = row
        .iter()
        .enumerate()
        .map(|(v, &val)| if v == mask_token_id { -1.0e9 } else { val })
        .fold(f32::NEG_INFINITY, f32::max);
      let mut sum_exp = 0.0_f32;
      let mut best_v = 0_usize;
      let mut best_exp = -1.0_f32;
      for (v, &val) in row.iter().enumerate() {
        let adj = if v == mask_token_id { -1.0e9 } else { val };
        let ex = (adj - max_v).exp();
        sum_exp += ex;
        if ex > best_exp {
          best_exp = ex;
          best_v = v;
        }
      }
      confs[pos] = best_exp / sum_exp.max(1e-12);
      preds[pos] = best_v;
    }

    let mut committed_any = false;
    for pos in 0..block_size {
      if blk_slice[pos] == mask_token_id && confs[pos] >= tau {
        blk_slice[pos] = preds[pos];
        committed_any = true;
      }
    }
    if !committed_any {
      let mut best_pos = 0_usize;
      let mut best_c = -1.0_f32;
      for pos in 0..block_size {
        if blk_slice[pos] == mask_token_id && confs[pos] > best_c {
          best_c = confs[pos];
          best_pos = pos;
        }
      }
      blk_slice[best_pos] = preds[best_pos];
    }
    if blk_slice.contains(&mask_token_id) {
      any_remaining = true;
    }
  }
  Ok(any_remaining)
}
