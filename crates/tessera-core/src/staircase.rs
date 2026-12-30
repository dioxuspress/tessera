//! BD3-LM / Clover `2L x 2L` concatenated staircase attention mask (`[x_0 clean | x_t noisy]`).
//!
//! Quadrant invariants:
//! - Top-left `M_BC`  (`x_0 -> x_0`): `b(k) <= b(q)` (block-causal clean stream)
//! - Top-right `Zero` (`x_0 -> x_t`): strictly all `false` (zero noisy-to-clean leakage)
//! - Bottom-left `M_OBC` (`x_t -> x_0`): `b(k) < b(q)` (active noisy block reads finalized clean KV)
//! - Bottom-right `M_BD` (`x_t -> x_t`): `b(k) == b(q)` (full intra-block bidirectional denoising)

use serde::Serialize;

use crate::error::{TesseraError, TesseraResult};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct StaircaseMaskStats {
  pub seq_len: usize,
  pub block_size: usize,
  pub num_blocks: usize,
  pub matrix_dim: usize,
  pub m_bc_allowed: usize,
  pub clean_to_noisy_leak_count: usize,
  pub m_obc_allowed: usize,
  pub noisy_to_current_or_future_clean_leak_count: usize,
  pub m_bd_allowed: usize,
  pub cross_block_noisy_leak_count: usize,
  pub total_allowed: usize,
  pub density_pct_x100: usize,
}

#[derive(Debug, Clone)]
pub struct StaircaseMask {
  pub seq_len: usize,
  pub block_size: usize,
  pub dim: usize,
  pub allowed: Vec<bool>,
}

impl StaircaseMask {
  #[must_use]
  pub fn get(&self, row: usize, col: usize) -> bool {
    self.allowed.get(row * self.dim + col).copied().unwrap_or(false)
  }

  #[must_use]
  pub fn stats(&self) -> StaircaseMaskStats {
    let l = self.seq_len;
    let b = self.block_size;
    let num_blocks = l / b;

    let mut m_bc_allowed = 0_usize;
    let mut clean_to_noisy_leak_count = 0_usize;
    let mut m_obc_allowed = 0_usize;
    let mut noisy_to_current_or_future_clean_leak_count = 0_usize;
    let mut m_bd_allowed = 0_usize;
    let mut cross_block_noisy_leak_count = 0_usize;

    for r in 0..self.dim {
      let r_noisy = r >= l;
      let r_blk = (r % l) / b;
      for c in 0..self.dim {
        if !self.get(r, c) {
          continue;
        }
        let c_noisy = c >= l;
        let c_blk = (c % l) / b;
        match (r_noisy, c_noisy) {
          (false, false) => m_bc_allowed += 1,
          (false, true) => clean_to_noisy_leak_count += 1,
          (true, false) => {
            if c_blk < r_blk {
              m_obc_allowed += 1;
            } else {
              noisy_to_current_or_future_clean_leak_count += 1;
            }
          }
          (true, true) => {
            if c_blk == r_blk {
              m_bd_allowed += 1;
            } else {
              cross_block_noisy_leak_count += 1;
            }
          }
        }
      }
    }

    let total_allowed = m_bc_allowed + m_obc_allowed + m_bd_allowed;
    let total_cells = self.dim * self.dim;
    let density_pct_x100 = (total_allowed * 10_000).checked_div(total_cells).unwrap_or(0);

    StaircaseMaskStats {
      seq_len: l,
      block_size: b,
      num_blocks,
      matrix_dim: self.dim,
      m_bc_allowed,
      clean_to_noisy_leak_count,
      m_obc_allowed,
      noisy_to_current_or_future_clean_leak_count,
      m_bd_allowed,
      cross_block_noisy_leak_count,
      total_allowed,
      density_pct_x100,
    }
  }

  /// Verifies all BD3-LM / Clover staircase non-leakage mathematical invariants.
  pub fn verify_zero_leakage(&self) -> TesseraResult<StaircaseMaskStats> {
    let st = self.stats();
    let expected_m_bc = st.num_blocks * (st.num_blocks + 1) / 2 * self.block_size * self.block_size;
    let expected_m_obc =
      st.num_blocks * st.num_blocks.saturating_sub(1) / 2 * self.block_size * self.block_size;
    let expected_m_bd = st.num_blocks * self.block_size * self.block_size;

    if st.clean_to_noisy_leak_count != 0
      || st.noisy_to_current_or_future_clean_leak_count != 0
      || st.cross_block_noisy_leak_count != 0
    {
      return Err(TesseraError::InvariantViolation(format!(
        "staircase mask leakage detected: clean->noisy={}, noisy->cur/future_clean={}, cross_noisy={}",
        st.clean_to_noisy_leak_count,
        st.noisy_to_current_or_future_clean_leak_count,
        st.cross_block_noisy_leak_count
      )));
    }
    if st.m_bc_allowed != expected_m_bc
      || st.m_obc_allowed != expected_m_obc
      || st.m_bd_allowed != expected_m_bd
    {
      return Err(TesseraError::InvariantViolation(format!(
        "staircase quadrant counts mismatch: got ({}, {}, {}), expected ({}, {}, {})",
        st.m_bc_allowed,
        st.m_obc_allowed,
        st.m_bd_allowed,
        expected_m_bc,
        expected_m_obc,
        expected_m_bd
      )));
    }
    Ok(st)
  }

  /// Renders a compact ASCII view of the `2L x 2L` mask (`1` = visible, `.` = masked).
  #[must_use]
  pub fn render_ascii(&self) -> String {
    let l = self.seq_len;
    let mut lines = Vec::with_capacity(self.dim + 1);
    for r in 0..self.dim {
      if r == l {
        let mut sep = String::with_capacity(self.dim + 1);
        for c in 0..self.dim {
          if c == l {
            sep.push('+');
          }
          sep.push('-');
        }
        lines.push(sep);
      }
      let mut row = String::with_capacity(self.dim + 1);
      for c in 0..self.dim {
        if c == l {
          row.push('|');
        }
        row.push(if self.get(r, c) { '1' } else { '.' });
      }
      lines.push(row);
    }
    lines.join("\n")
  }
}

pub fn build_bd3lm_staircase_mask(
  seq_len: usize,
  block_size: usize,
) -> TesseraResult<StaircaseMask> {
  if seq_len == 0 || block_size == 0 || !seq_len.is_multiple_of(block_size) {
    return Err(TesseraError::InvalidInput(format!(
      "seq_len ({seq_len}) must be a positive multiple of block_size ({block_size})"
    )));
  }

  let dim = 2 * seq_len;
  let mut allowed = vec![false; dim * dim];

  for r in 0..dim {
    let r_noisy = r >= seq_len;
    let r_blk = (r % seq_len) / block_size;
    for c in 0..dim {
      let c_noisy = c >= seq_len;
      let c_blk = (c % seq_len) / block_size;
      let vis = match (r_noisy, c_noisy) {
        (false, false) => c_blk <= r_blk, // M_BC
        (false, true) => false,           // Zero
        (true, false) => c_blk < r_blk,   // M_OBC
        (true, true) => c_blk == r_blk,   // M_BD
      };
      allowed[r * dim + c] = vis;
    }
  }

  Ok(StaircaseMask { seq_len, block_size, dim, allowed })
}
