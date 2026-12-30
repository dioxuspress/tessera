//! Zero-ML, zero-async pure-Rust primitives for `tessera` v1.0.0.

pub mod coreset;
pub mod cow_pool;
pub mod decoding;
pub mod error;
pub mod fixture;
pub mod parity;
pub mod safetensors_pack;
pub mod sha256;
pub mod staircase;

pub use coreset::{
  CoresetRoutingMeta, CoresetSweepPoint, compute_block_coreset_routing, sweep_coreset_top_p,
};
pub use cow_pool::{
  Clover35bScalingLedger, CowSlot, HybridRadixStatePool, PoolAuditStats, RollbackPlan,
  SessionForkReport, estimate_clover_35b_ledger,
};
pub use decoding::{
  CloverControlConfig, apply_clover_think_and_length_controls, apply_low_confidence_step,
  compute_clover_linear_ramp,
};
pub use error::{TesseraError, TesseraResult};
pub use fixture::{
  GoldenOutputs, LoadedFixture, SerializedWeight, TESSERA_V1_FIXTURE_SHA256, TesseraBridgeConfig,
  TesseraFixture, TestInputs, load_default_locked_fixture, load_fixture_from_bytes,
  load_fixture_from_path, resolve_default_fixture_path, validate_config,
};
pub use parity::{
  ParallelUnmaskPack, ParityReport, assert_parity_under_limit, compare_against_golden,
  count_usize_mismatches, max_abs_diff,
};
pub use safetensors_pack::{
  SafetensorsHeaderReport, decode_f32_view, inspect_safetensors_header,
  pack_weights_to_safetensors_bytes,
};
pub use sha256::{sha256_digest, sha256_hex};
pub use staircase::{StaircaseMask, StaircaseMaskStats, build_bd3lm_staircase_mask};

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_sha256_nist_vectors() {
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(
      sha256_hex(b"abc"),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
  }

  #[test]
  fn test_fixture_sha256_lock_and_tamper_rejection() -> TesseraResult<()> {
    let loaded = load_default_locked_fixture()?;
    assert_eq!(loaded.sha256, TESSERA_V1_FIXTURE_SHA256);
    assert_eq!(loaded.fixture.weights.len(), 29);

    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let st_bytes_repeat = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    assert_eq!(st_bytes, st_bytes_repeat, "SafeTensors packing must be byte-deterministic");
    let report = inspect_safetensors_header(&st_bytes)?;
    assert_eq!(report.tensor_count, 29);
    assert_eq!(report.total_f32_params, 32_619);

    // Reverse red gate: flipping 1 byte of the golden fixture must fail SHA-256 verification.
    let mut tampered = std::fs::read(&loaded.path)?;
    if let Some(first) = tampered.first_mut() {
      *first ^= 0x01;
    }
    let tamper_err = load_fixture_from_bytes(&tampered, Some(TESSERA_V1_FIXTURE_SHA256));
    assert!(tamper_err.is_err(), "tampered fixture must be rejected");
    Ok(())
  }

  #[test]
  fn test_staircase_mask_zero_leakage_and_reverse_gate() -> TesseraResult<()> {
    let mut mask = build_bd3lm_staircase_mask(16, 4)?;
    let stats = mask.verify_zero_leakage()?;
    assert_eq!(stats.clean_to_noisy_leak_count, 0);
    assert_eq!(stats.noisy_to_current_or_future_clean_leak_count, 0);
    assert_eq!(stats.cross_block_noisy_leak_count, 0);
    assert_eq!(stats.m_bc_allowed, 160);
    assert_eq!(stats.m_obc_allowed, 96);
    assert_eq!(stats.m_bd_allowed, 64);

    // Reverse red gate: injecting a single clean->noisy edge must trigger InvariantViolation.
    mask.allowed[mask.seq_len] = true;
    assert!(mask.verify_zero_leakage().is_err(), "clean->noisy leak must fail verification");
    Ok(())
  }

  #[test]
  fn test_block_coreset_identity_lock_and_sweep() -> TesseraResult<()> {
    let logits =
      vec![4.0, 2.5, 0.2, -1.0, 3.8, 2.1, 0.1, -0.5, 3.5, 2.8, -0.3, -1.2, 4.1, 1.9, 0.0, -0.8];
    let r_all = compute_block_coreset_routing(&logits, 4, 4, 4, 2, 1.0)?;
    assert_eq!(r_all.coreset_sizes, vec![4]);
    assert_eq!(r_all.selected_experts.len(), 8);
    assert_eq!(r_all.norm_weights.len(), 8);

    // Minimum coreset safety lock: even tiny top_p retains at least top_k experts.
    let r_tight = compute_block_coreset_routing(&logits, 4, 4, 4, 2, 0.05)?;
    assert_eq!(r_tight.coreset_sizes, vec![2]);

    // Multi-block skewed logits where coreset saves expert HBM reads.
    let sweep_logits = vec![
      // token 0..3 favour experts 0,1; token 3 has a tiny tail activation on expert 2,3
      5.0, 4.5, 0.0, -1.0, -2.0, -2.0, 4.8, 4.2, 0.1, -1.0, -2.0, -2.0, 4.6, 4.1, 0.2, -1.0, -2.0,
      -2.0, 0.5, 0.4, 3.2, 3.0, -1.0, -1.0,
    ];
    let sweep = sweep_coreset_top_p(&sweep_logits, 4, 4, 6, 2, &[1.0, 0.85, 0.50])?;
    assert_eq!(sweep.len(), 3);
    assert!(sweep[2].mean_unique_active_experts <= sweep[0].mean_unique_active_experts);
    Ok(())
  }

  #[test]
  fn test_clover_visible_close_guard_prevents_duplicate_think_end() -> TesseraResult<()> {
    let vocab_size = 8;
    let block_size = 4;
    let think_end_id = 6;
    let eos_id = 7;
    // Uniform base logits except slot 1 already revealed </think>.
    let logits = vec![0.0_f32; block_size * vocab_size];
    let block_tokens = vec![0, think_end_id, 0, 0];
    let positions = vec![6000, 6001, 6002, 6003];

    // Reverse red gate: disabling `check_visible_close_in_block` still boosts </think> on masked slots!
    let unsafe_ctrl = CloverControlConfig {
      mask_id: 0,
      think_end_id,
      eos_id,
      think_end_start: 4096,
      think_end_window: 4096,
      think_end_bias: 10.0,
      length_penalty_start: 8192,
      length_penalty_window: 8192,
      length_penalty: 10.0,
      check_visible_close_in_block: false,
      intra_block_rep_penalty: 1.25,
    };
    let unsafe_adj = apply_clover_think_and_length_controls(
      &logits,
      vocab_size,
      &block_tokens,
      &positions,
      false,
      &unsafe_ctrl,
    )?;
    assert!(
      unsafe_adj[2 * vocab_size + think_end_id] > 4.0,
      "without visible_close guard, masked slot 2 gets spurious </think> boost"
    );

    // Green gate: enabling `check_visible_close_in_block` revokes </think> bias immediately.
    let mut safe_ctrl = unsafe_ctrl;
    safe_ctrl.check_visible_close_in_block = true;
    let safe_adj = apply_clover_think_and_length_controls(
      &logits,
      vocab_size,
      &block_tokens,
      &positions,
      false,
      &safe_ctrl,
    )?;
    assert_eq!(safe_adj[2 * vocab_size + think_end_id], 0.0);
    Ok(())
  }

  #[test]
  fn test_hybrid_cow_pool_shared_prefix_and_unaligned_rollback() -> TesseraResult<()> {
    let mut pool: HybridRadixStatePool<Vec<f32>> = HybridRadixStatePool::new(64, 16)?;
    let shared_prefix: Vec<usize> = (1..=128).collect();

    // Session A populates two shared Delta=64 checkpoints (64 and 128).
    let fork_a = pool.create_or_fork_session("sess-a", &shared_prefix, vec![0.0; 4])?;
    assert_eq!(fork_a.matched_checkpoint_pos, 0);
    let _ = pool.commit_tokens("sess-a", &shared_prefix[..64], vec![1.0, 2.0, 3.0, 4.0], true)?;
    let ckpt128 = pool
      .commit_tokens("sess-a", &shared_prefix[64..128], vec![5.0, 6.0, 7.0, 8.0], true)?
      .ok_or_else(|| TesseraError::InvariantViolation("expected ckpt at 128".to_string()))?;

    // Session B forks on the same 128-token prefix with zero physical duplication.
    let fork_b = pool.create_or_fork_session("sess-b", &shared_prefix, vec![0.0; 4])?;
    assert_eq!(fork_b.matched_checkpoint_pos, 128);
    assert_eq!(fork_b.shared_slot_id, Some(ckpt128));
    assert!(fork_b.uncached_tail_tokens.is_empty());
    assert_eq!(pool.slot(ckpt128).map(|s| s.ref_count), Some(2));

    // Session A advances to pos 280 (creates private checkpoints at 192 & 256), then rolls back to 213.
    let seg_128_192: Vec<usize> = (129..=192).collect();
    let seg_192_256: Vec<usize> = (193..=256).collect();
    let seg_256_280: Vec<usize> = (257..=280).collect();
    let _ = pool.commit_tokens("sess-a", &seg_128_192, vec![9.0, 10.0, 11.0, 12.0], false)?;
    let _ = pool.commit_tokens("sess-a", &seg_192_256, vec![13.0, 14.0, 15.0, 16.0], false)?;
    let _ = pool.commit_tokens("sess-a", &seg_256_280, vec![17.0, 18.0, 19.0, 20.0], false)?;

    let plan = pool.rollback_to("sess-a", 213)?;
    assert_eq!(plan.checkpoint_pos, 192);
    assert_eq!(plan.tail_tokens_to_replay.len(), 21);
    assert_eq!(plan.restored_state, vec![9.0, 10.0, 11.0, 12.0]);
    assert_eq!(plan.released_private_slots, 1);

    // Shared slot 128 must remain completely untouched for Session B.
    assert_eq!(pool.slot(ckpt128).map(|s| s.state.clone()), Some(vec![5.0, 6.0, 7.0, 8.0]));

    let ledger = estimate_clover_35b_ledger(16, 16_384, 12_288, 64);
    assert_eq!(ledger.naive_per_token_gdn_gib, 7680.0);
    assert_eq!(ledger.hybrid_cow_gdn_gib, 36.094);
    assert_eq!(ledger.hybrid_radix_10layer_kv_gib, 1.484);
    assert_eq!(ledger.hybrid_total_pool_gib, 37.578);
    assert_eq!(ledger.saving_vs_naive_pct, 99.51);
    Ok(())
  }
}
