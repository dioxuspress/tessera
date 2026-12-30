//! Deterministic Clover `BlockCoreset` sparse MoE router shared across Candle and Burn backends.
//!
//! Enforces:
//! - Deterministic `m - e * 1e-7` tie-breaking across languages and sorting libraries.
//! - Identity fast path when `top_p >= 1.0` so zero-mass experts are not pruned accidentally.
//! - Cardinality invariant `K <= |U_b| <= |C_b|` on every block.

use serde::Serialize;

use crate::error::{TesseraError, TesseraResult};

#[derive(Debug, Clone, Serialize)]
pub struct CoresetRoutingMeta {
  pub selected_experts: Vec<usize>,
  pub norm_weights: Vec<f32>,
  pub coreset_sizes: Vec<usize>,
  pub unique_active_per_block: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoresetSweepPoint {
  pub top_p: f32,
  pub mean_coreset_size: f64,
  pub mean_unique_active_experts: f64,
  pub hbm_saving_vs_full_union_pct: f64,
}

pub fn compute_block_coreset_routing(
  router_logits: &[f32],
  total_toks: usize,
  block_size: usize,
  num_experts: usize,
  top_k: usize,
  top_p: f32,
) -> TesseraResult<CoresetRoutingMeta> {
  if num_experts == 0 || top_k == 0 || top_k > num_experts {
    return Err(TesseraError::InvalidInput(format!(
      "invalid MoE router shape: num_experts={num_experts}, top_k={top_k}"
    )));
  }
  if block_size == 0 || total_toks == 0 || !total_toks.is_multiple_of(block_size) {
    return Err(TesseraError::InvalidInput(format!(
      "total_toks ({total_toks}) must be a positive multiple of block_size ({block_size})"
    )));
  }
  if router_logits.len() != total_toks * num_experts {
    return Err(TesseraError::ShapeMismatch(format!(
      "router_logits length {} != total_toks * num_experts ({})",
      router_logits.len(),
      total_toks * num_experts
    )));
  }
  if !top_p.is_finite() || top_p <= 0.0 {
    return Err(TesseraError::InvalidInput(format!("top_p ({top_p}) must be finite and > 0")));
  }

  let n_blks = total_toks / block_size;
  let mut sparse_probs = vec![0.0_f32; total_toks * num_experts];

  for t in 0..total_toks {
    let row = &router_logits[t * num_experts..(t + 1) * num_experts];
    let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<(usize, f32)> =
      row.iter().enumerate().map(|(e, &v)| (e, (v - max_v).exp())).collect();
    let sum_exp: f32 = exps.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for item in &mut exps {
      item.1 /= sum_exp;
    }
    exps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_sum: f32 = exps.iter().take(top_k).map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for &(e_idx, p_val) in exps.iter().take(top_k) {
      if let Some(slot) = sparse_probs.get_mut(t * num_experts + e_idx) {
        *slot = p_val / top_sum;
      }
    }
  }

  let mut selected_experts = Vec::with_capacity(total_toks * top_k);
  let mut norm_weights = Vec::with_capacity(total_toks * top_k);
  let mut coreset_sizes = Vec::with_capacity(n_blks);
  let mut unique_active_per_block = Vec::with_capacity(n_blks);

  for b in 0..n_blks {
    let mut blk_mass = vec![0.0_f32; num_experts];
    for i in 0..block_size {
      let tok_idx = b * block_size + i;
      for (e, m_ref) in blk_mass.iter_mut().enumerate() {
        *m_ref += sparse_probs[tok_idx * num_experts + e] / (block_size as f32);
      }
    }

    let mut ranked: Vec<(usize, f32, f32)> =
      blk_mass.iter().enumerate().map(|(e, &m)| (e, m - (e as f32) * 1.0e-7, m)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut coreset_keep = vec![false; num_experts];
    if top_p >= 1.0 {
      coreset_keep.fill(true);
    } else {
      let mut cum_prev = 0.0_f32;
      for (rank_pos, &(e_idx, _, real_m)) in ranked.iter().enumerate() {
        if rank_pos < top_k || cum_prev < top_p {
          coreset_keep[e_idx] = true;
        }
        cum_prev += real_m;
      }
    }
    let c_sz = coreset_keep.iter().filter(|&&k| k).count();
    coreset_sizes.push(c_sz);

    let mut unique_used = vec![false; num_experts];
    for i in 0..block_size {
      let tok_idx = b * block_size + i;
      let row = &router_logits[tok_idx * num_experts..(tok_idx + 1) * num_experts];
      let masked: Vec<f32> = row
        .iter()
        .enumerate()
        .map(|(e, &v)| if coreset_keep[e] { v } else { -1.0e9_f32 })
        .collect();
      let max_v = masked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
      let mut probs: Vec<(usize, f32)> =
        masked.iter().enumerate().map(|(e, &v)| (e, (v - max_v).exp())).collect();
      let denom: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
      for item in &mut probs {
        item.1 /= denom;
      }
      probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
      let w_sum: f32 = probs.iter().take(top_k).map(|(_, p)| *p).sum::<f32>().max(1e-12);
      for &(e_id, p_val) in probs.iter().take(top_k) {
        unique_used[e_id] = true;
        selected_experts.push(e_id);
        norm_weights.push(p_val / w_sum);
      }
    }
    let u_cnt = unique_used.iter().filter(|&&u| u).count();
    if u_cnt < top_k || u_cnt > c_sz {
      return Err(TesseraError::InvariantViolation(format!(
        "coreset cardinality invariant violated: K={top_k}, |U_b|={u_cnt}, |C_b|={c_sz}"
      )));
    }
    unique_active_per_block.push(u_cnt);
  }

  Ok(CoresetRoutingMeta { selected_experts, norm_weights, coreset_sizes, unique_active_per_block })
}

/// Evaluates `BlockCoreset` compression across a list of `top_p` thresholds relative to the
/// unconstrained `top_p = 1.0` parallel block expert union.
pub fn sweep_coreset_top_p(
  router_logits: &[f32],
  total_toks: usize,
  block_size: usize,
  num_experts: usize,
  top_k: usize,
  top_p_values: &[f32],
) -> TesseraResult<Vec<CoresetSweepPoint>> {
  let baseline =
    compute_block_coreset_routing(router_logits, total_toks, block_size, num_experts, top_k, 1.0)?;
  let n_blks = baseline.unique_active_per_block.len() as f64;
  let base_unique_mean =
    baseline.unique_active_per_block.iter().sum::<usize>() as f64 / n_blks.max(1.0);

  let mut points = Vec::with_capacity(top_p_values.len());
  for &p in top_p_values {
    let meta =
      compute_block_coreset_routing(router_logits, total_toks, block_size, num_experts, top_k, p)?;
    let mean_c = meta.coreset_sizes.iter().sum::<usize>() as f64 / n_blks.max(1.0);
    let mean_u = meta.unique_active_per_block.iter().sum::<usize>() as f64 / n_blks.max(1.0);
    let saving_pct =
      if base_unique_mean > 0.0 { (1.0 - mean_u / base_unique_mean) * 100.0 } else { 0.0 };
    points.push(CoresetSweepPoint {
      top_p: p,
      mean_coreset_size: (mean_c * 1000.0).round() / 1000.0,
      mean_unique_active_experts: (mean_u * 1000.0).round() / 1000.0,
      hbm_saving_vs_full_union_pct: (saving_pct * 100.0).round() / 100.0,
    });
  }
  Ok(points)
}
