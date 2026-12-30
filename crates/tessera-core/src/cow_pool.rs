//! Periodic Checkpointing + Reference-Counted Copy-on-Write (`CoW`) Hybrid Radix State Pool.
//!
//! Solves the physical conflict between append-only Full-Attention `Paged KV` and irreversible
//! in-place `Gated DeltaNet` recurrent state matrices `S_t`:
//! - Checkpoints are materialized only on multiples of `checkpoint_interval` (e.g. `Delta = 64`),
//!   eliminating `63 / 64 = 98.44%` of per-token snapshot blowup.
//! - Shared system prefixes across concurrent sessions reference the same immutable `CowSlot`
//!   (`ref_count > 1`) with `0.0` cross-branch mutation.
//! - Speculative or guardrail rollback to any unaligned position `p` restores `c = (p / Delta) * Delta`
//!   and replays at most `p - c < Delta` tail tokens while truncating `Paged KV` pages in `O(1)`.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::error::{TesseraError, TesseraResult};

#[derive(Debug, Clone)]
pub struct CowSlot<S: Clone> {
  pub slot_id: usize,
  pub token_pos: usize,
  pub state: S,
  pub ref_count: usize,
}

#[derive(Debug, Clone)]
struct SessionHandle<S: Clone> {
  tokens: Vec<usize>,
  live_state: S,
  checkpoints: BTreeMap<usize, usize>, // token_pos -> slot_id
  paged_kv_pages: usize,
}

#[derive(Debug, Clone)]
pub struct SessionForkReport {
  pub matched_checkpoint_pos: usize,
  pub shared_slot_id: Option<usize>,
  pub uncached_tail_tokens: Vec<usize>,
  pub reused_kv_pages: usize,
}

#[derive(Debug, Clone)]
pub struct RollbackPlan<S: Clone> {
  pub checkpoint_pos: usize,
  pub restored_state: S,
  pub tail_tokens_to_replay: Vec<usize>,
  pub released_private_slots: usize,
  pub truncated_kv_pages: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolAuditStats {
  pub active_sessions: usize,
  pub live_cow_slots: usize,
  pub radix_indexed_prefixes: usize,
  pub checkpoint_interval: usize,
  pub page_size: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Clover35bScalingLedger {
  pub concurrent_sessions: usize,
  pub context_tokens: usize,
  pub shared_prefix_tokens: usize,
  pub checkpoint_interval: usize,
  pub single_gdn_snapshot_mib: f64,
  pub naive_per_token_gdn_gib: f64,
  pub hybrid_cow_gdn_gib: f64,
  pub hybrid_radix_10layer_kv_gib: f64,
  pub hybrid_total_pool_gib: f64,
  pub saving_vs_naive_pct: f64,
}

pub struct HybridRadixStatePool<S: Clone> {
  checkpoint_interval: usize,
  page_size: usize,
  next_slot_id: usize,
  cow_arena: HashMap<usize, CowSlot<S>>,
  radix_prefix_index: HashMap<Vec<usize>, usize>,
  sessions: HashMap<String, SessionHandle<S>>,
}

impl<S: Clone> HybridRadixStatePool<S> {
  pub fn new(checkpoint_interval: usize, page_size: usize) -> TesseraResult<Self> {
    if checkpoint_interval == 0 || page_size == 0 {
      return Err(TesseraError::InvalidInput(
        "checkpoint_interval and page_size must be > 0".to_string(),
      ));
    }
    Ok(Self {
      checkpoint_interval,
      page_size,
      next_slot_id: 1,
      cow_arena: HashMap::new(),
      radix_prefix_index: HashMap::new(),
      sessions: HashMap::new(),
    })
  }

  fn alloc_slot(&mut self, token_pos: usize, state: S) -> usize {
    let slot_id = self.next_slot_id;
    self.next_slot_id += 1;
    self.cow_arena.insert(slot_id, CowSlot { slot_id, token_pos, state, ref_count: 1 });
    slot_id
  }

  fn decrement_slot_ref(&mut self, slot_id: usize) -> bool {
    let mut should_remove = false;
    if let Some(slot) = self.cow_arena.get_mut(&slot_id) {
      slot.ref_count = slot.ref_count.saturating_sub(1);
      if slot.ref_count == 0 {
        should_remove = true;
      }
    }
    if should_remove {
      self.cow_arena.remove(&slot_id);
      self.radix_prefix_index.retain(|_, &mut sid| sid != slot_id);
    }
    should_remove
  }

  /// Creates a session, reusing the longest `Delta`-aligned prefix slot from the Radix index
  /// without copying physical recurrent state.
  pub fn create_or_fork_session(
    &mut self,
    session_id: &str,
    prefix_tokens: &[usize],
    zero_state: S,
  ) -> TesseraResult<SessionForkReport> {
    if self.sessions.contains_key(session_id) {
      return Err(TesseraError::InvalidInput(format!("session {session_id} already exists")));
    }

    let max_aligned = (prefix_tokens.len() / self.checkpoint_interval) * self.checkpoint_interval;
    let mut matched_pos = 0_usize;
    let mut matched_slot_id: Option<usize> = None;

    let mut c = max_aligned;
    while c > 0 {
      if let Some(&sid) = self.radix_prefix_index.get(&prefix_tokens[..c]) {
        matched_pos = c;
        matched_slot_id = Some(sid);
        break;
      }
      c = c.saturating_sub(self.checkpoint_interval);
    }

    let mut checkpoints = BTreeMap::new();
    let live_state = if let Some(sid) = matched_slot_id {
      let mut pos_cursor = self.checkpoint_interval;
      while pos_cursor <= matched_pos {
        if let Some(&anc_sid) = self.radix_prefix_index.get(&prefix_tokens[..pos_cursor])
          && let Some(slot) = self.cow_arena.get_mut(&anc_sid)
        {
          slot.ref_count += 1;
          checkpoints.insert(pos_cursor, anc_sid);
        }
        pos_cursor += self.checkpoint_interval;
      }
      let slot = self.cow_arena.get(&sid).ok_or_else(|| {
        TesseraError::InvariantViolation("matched radix slot missing".to_string())
      })?;
      slot.state.clone()
    } else {
      let root_sid = self.alloc_slot(0, zero_state.clone());
      checkpoints.insert(0, root_sid);
      zero_state
    };

    let reused_kv_pages = matched_pos.div_ceil(self.page_size);
    let handle = SessionHandle {
      tokens: prefix_tokens[..matched_pos].to_vec(),
      live_state,
      checkpoints,
      paged_kv_pages: reused_kv_pages,
    };
    self.sessions.insert(session_id.to_string(), handle);

    Ok(SessionForkReport {
      matched_checkpoint_pos: matched_pos,
      shared_slot_id: matched_slot_id,
      uncached_tail_tokens: prefix_tokens[matched_pos..].to_vec(),
      reused_kv_pages,
    })
  }

  /// Commits a step of tokens along with the updated live state, automatically materializing
  /// a read-only CoW checkpoint whenever the session lands on a `Delta` boundary.
  pub fn commit_tokens(
    &mut self,
    session_id: &str,
    new_tokens: &[usize],
    updated_state: S,
    register_radix: bool,
  ) -> TesseraResult<Option<usize>> {
    let delta = self.checkpoint_interval;
    let page_size = self.page_size;

    let (new_len, full_prefix_if_ckpt) = {
      let handle = self
        .sessions
        .get_mut(session_id)
        .ok_or_else(|| TesseraError::InvalidInput(format!("unknown session {session_id}")))?;
      handle.tokens.extend_from_slice(new_tokens);
      handle.live_state = updated_state.clone();
      let len = handle.tokens.len();
      handle.paged_kv_pages = len.div_ceil(page_size);
      let ckpt_prefix =
        if len > 0 && len.is_multiple_of(delta) { Some(handle.tokens.clone()) } else { None };
      (len, ckpt_prefix)
    };

    if let Some(prefix_key) = full_prefix_if_ckpt {
      let sid = if register_radix {
        if let Some(&existing_sid) = self.radix_prefix_index.get(&prefix_key) {
          if let Some(slot) = self.cow_arena.get_mut(&existing_sid) {
            slot.ref_count += 1;
          }
          existing_sid
        } else {
          let new_sid = self.alloc_slot(new_len, updated_state);
          self.radix_prefix_index.insert(prefix_key, new_sid);
          new_sid
        }
      } else {
        self.alloc_slot(new_len, updated_state)
      };

      let prev_sid_to_drop = self
        .sessions
        .get_mut(session_id)
        .and_then(|handle| handle.checkpoints.insert(new_len, sid));
      if let Some(prev_sid) = prev_sid_to_drop
        && prev_sid != sid
      {
        let _ = self.decrement_slot_ref(prev_sid);
      }
      return Ok(Some(sid));
    }

    Ok(None)
  }

  /// Rolls a session back to any arbitrary (possibly unaligned) `target_pos`, releasing expired
  /// private checkpoints and returning the nearest immutable `Delta` snapshot plus `< Delta`
  /// tail tokens to replay.
  pub fn rollback_to(
    &mut self,
    session_id: &str,
    target_pos: usize,
  ) -> TesseraResult<RollbackPlan<S>> {
    let page_size = self.page_size;
    let (ckpt_pos, ckpt_sid, drop_sids, tail_tokens, truncated_pages) = {
      let handle = self
        .sessions
        .get_mut(session_id)
        .ok_or_else(|| TesseraError::InvalidInput(format!("unknown session {session_id}")))?;
      if target_pos > handle.tokens.len() {
        return Err(TesseraError::InvalidInput(format!(
          "rollback target_pos ({target_pos}) exceeds current length ({})",
          handle.tokens.len()
        )));
      }
      let (&ckpt_pos, &ckpt_sid) =
        handle.checkpoints.range(..=target_pos).next_back().ok_or_else(|| {
          TesseraError::InvariantViolation("no checkpoint <= target_pos".to_string())
        })?;

      let drop_keys: Vec<usize> =
        handle.checkpoints.range((ckpt_pos + 1)..).map(|(&k, _)| k).collect();
      let mut drop_sids = Vec::with_capacity(drop_keys.len());
      for key in drop_keys {
        if let Some(sid) = handle.checkpoints.remove(&key) {
          drop_sids.push(sid);
        }
      }

      let tail_tokens = handle.tokens[ckpt_pos..target_pos].to_vec();
      handle.tokens.truncate(ckpt_pos);
      handle.paged_kv_pages = ckpt_pos.div_ceil(page_size);
      (ckpt_pos, ckpt_sid, drop_sids, tail_tokens, handle.paged_kv_pages)
    };

    let mut released_private_slots = 0_usize;
    for sid in drop_sids {
      if self.decrement_slot_ref(sid) {
        released_private_slots += 1;
      }
    }

    let restored_state = self
      .cow_arena
      .get(&ckpt_sid)
      .ok_or_else(|| TesseraError::InvariantViolation("checkpoint slot missing".to_string()))?
      .state
      .clone();

    if let Some(handle) = self.sessions.get_mut(session_id) {
      handle.live_state = restored_state.clone();
    }

    if tail_tokens.len() >= self.checkpoint_interval {
      return Err(TesseraError::InvariantViolation(format!(
        "tail replay {} >= checkpoint_interval {}",
        tail_tokens.len(),
        self.checkpoint_interval
      )));
    }

    Ok(RollbackPlan {
      checkpoint_pos: ckpt_pos,
      restored_state,
      tail_tokens_to_replay: tail_tokens,
      released_private_slots,
      truncated_kv_pages: truncated_pages,
    })
  }

  #[must_use]
  pub fn slot(&self, slot_id: usize) -> Option<&CowSlot<S>> {
    self.cow_arena.get(&slot_id)
  }

  #[must_use]
  pub fn stats(&self) -> PoolAuditStats {
    PoolAuditStats {
      active_sessions: self.sessions.len(),
      live_cow_slots: self.cow_arena.len(),
      radix_indexed_prefixes: self.radix_prefix_index.len(),
      checkpoint_interval: self.checkpoint_interval,
      page_size: self.page_size,
    }
  }
}

/// Computes the exact `Clover-35B-A3B` (30 GDN layers + 10 Full-Attention layers) memory ledger
/// comparing naive per-token recurrent snapshots vs `Delta = 64` CoW + Radix Paged KV.
#[must_use]
pub fn estimate_clover_35b_ledger(
  concurrent_sessions: usize,
  context_tokens: usize,
  shared_prefix_tokens: usize,
  checkpoint_interval: usize,
) -> Clover35bScalingLedger {
  // 30 GDN layers * 16 heads * 128 * 128 * 4 bytes (FP32) = 30.0 MiB per snapshot
  let single_gdn_snapshot_mib = (30.0 * 16.0 * 128.0 * 128.0 * 4.0) / (1024.0 * 1024.0);
  let naive_per_token_gdn_gib =
    (concurrent_sessions as f64) * (context_tokens as f64) * single_gdn_snapshot_mib / 1024.0;

  let shared_ckpts = shared_prefix_tokens / checkpoint_interval.max(1);
  let private_tokens = context_tokens.saturating_sub(shared_prefix_tokens);
  let private_ckpts_per_session = private_tokens / checkpoint_interval.max(1);
  // Shared slots stored once + private checkpoints per session + 1 live slot per session
  let total_cow_slots = shared_ckpts + concurrent_sessions * (private_ckpts_per_session + 1);
  let hybrid_cow_gdn_gib = (total_cow_slots as f64) * single_gdn_snapshot_mib / 1024.0;

  // 10 Full-Attention layers * 2 (K,V) * 4 kv_heads * 128 head_dim * 2 bytes (BF16) = 20 KiB/tok
  let kv_kib_per_tok = (10.0 * 2.0 * 4.0 * 128.0 * 2.0) / 1024.0;
  let total_kv_tokens = shared_prefix_tokens + concurrent_sessions * private_tokens;
  let hybrid_radix_10layer_kv_gib = (total_kv_tokens as f64) * kv_kib_per_tok / (1024.0 * 1024.0);

  let hybrid_total_pool_gib = hybrid_cow_gdn_gib + hybrid_radix_10layer_kv_gib;
  let saving_vs_naive_pct = if naive_per_token_gdn_gib > 0.0 {
    (1.0 - hybrid_total_pool_gib / naive_per_token_gdn_gib) * 100.0
  } else {
    0.0
  };

  Clover35bScalingLedger {
    concurrent_sessions,
    context_tokens,
    shared_prefix_tokens,
    checkpoint_interval,
    single_gdn_snapshot_mib: (single_gdn_snapshot_mib * 100.0).round() / 100.0,
    naive_per_token_gdn_gib: (naive_per_token_gdn_gib * 1000.0).round() / 1000.0,
    hybrid_cow_gdn_gib: (hybrid_cow_gdn_gib * 1000.0).round() / 1000.0,
    hybrid_radix_10layer_kv_gib: (hybrid_radix_10layer_kv_gib * 1000.0).round() / 1000.0,
    hybrid_total_pool_gib: (hybrid_total_pool_gib * 1000.0).round() / 1000.0,
    saving_vs_naive_pct: (saving_vs_naive_pct * 100.0).round() / 100.0,
  }
}
