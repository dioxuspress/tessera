//! Tokio asynchronous Copy-on-Write (`CoW`) prefix pool, bounded backpressure channel,
//! concurrency semaphore isolation, and temperature-calibrated `Jev` adaptive remasking gateway.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use serde::Serialize;
use tessera_candle::{CandlePrefixState, CandleTesseraEngine};
use tessera_core::{TesseraError, TesseraResult, TestInputs, max_abs_diff};
use tokio::sync::{Semaphore, mpsc, oneshot};

#[derive(Debug, Clone, Serialize)]
pub struct TokioSchedulerReport {
  pub cow_prefix_slots_allocated: usize,
  pub cow_shared_slot_mutation_err: f32,
  pub clean_req_attempts: u32,
  pub clean_req_jev_score: f32,
  pub hazard_draft_recovered_attempts: u32,
  pub hazard_draft_recovered_jev_score: f32,
  pub corrupted_req_rejected_by_guardrail: bool,
  pub burst_backpressure_dropped_when_full: bool,
}

#[derive(Clone)]
struct CowPrefixEntry {
  prefix_state: CandlePrefixState,
  ref_count: usize,
}

#[derive(Debug)]
pub enum RequestMode {
  NormalParallelDecode,
  PrematureDraftWithAutoRemask { initial_hazard_draft: Vec<usize> },
  UnrecoverableCorruptedStream { corrupted_draft: Vec<usize> },
}

#[derive(Debug)]
pub enum ServingOutcome {
  Accepted { tokens: Vec<usize>, jev_score: f32, attempts: u32 },
  GuardrailRejected { last_jev_score: f32, attempts: u32 },
  BackpressureDropped,
}

struct ServingJob {
  prefix_ids: Vec<usize>,
  mode: RequestMode,
  reply_tx: oneshot::Sender<TesseraResult<ServingOutcome>>,
}

pub async fn run_tokio_hybrid_serving_audit(
  engine: Arc<CandleTesseraEngine>,
  inputs: &TestInputs,
) -> TesseraResult<TokioSchedulerReport> {
  let cow_pool: Arc<RwLock<HashMap<Vec<usize>, CowPrefixEntry>>> =
    Arc::new(RwLock::new(HashMap::new()));

  // 1. Bounded channel microsecond burst backpressure (never unbounded OOM buffering).
  let (bp_tx, mut bp_rx) = mpsc::channel::<u32>(2);
  bp_tx
    .try_send(1)
    .map_err(|e| TesseraError::Backend(format!("bounded queue slot 1 failed: {e}")))?;
  bp_tx
    .try_send(2)
    .map_err(|e| TesseraError::Backend(format!("bounded queue slot 2 failed: {e}")))?;
  let backpressure_triggered = bp_tx.try_send(3).is_err();
  let _ = bp_rx.recv().await;

  // 2. Concurrent worker pool with Semaphore isolation and CoW prefix slot sharing.
  let (job_tx, mut job_rx) = mpsc::channel::<ServingJob>(8);
  let sem = Arc::new(Semaphore::new(2));
  let pool_worker = Arc::clone(&cow_pool);
  let eng_worker = Arc::clone(&engine);

  let worker_handle = tokio::spawn(async move {
    while let Some(job) = job_rx.recv().await {
      let permit_res = Arc::clone(&sem).acquire_owned().await;
      let eng = Arc::clone(&eng_worker);
      let pool = Arc::clone(&pool_worker);
      tokio::spawn(async move {
        let _permit = match permit_res {
          Ok(p) => p,
          Err(e) => {
            let _ = job.reply_tx.send(Err(TesseraError::Backend(format!("semaphore closed: {e}"))));
            return;
          }
        };
        let res = process_single_job(&eng, &pool, job.prefix_ids, job.mode);
        let _ = job.reply_tx.send(res);
      });
    }
  });

  let cfg = engine.config();
  let p0 = inputs.prefix_ids[0..cfg.prefix_len].to_vec();
  let haz0 = inputs.hazard_active_ids[0..cfg.block_size].to_vec();
  let bad0 = inputs.corrupted_active_ids[0..cfg.block_size].to_vec();

  // Request 1: Clean parallel decode (populates CoW slot, accepted in 1 attempt).
  let (tx1, rx1) = oneshot::channel();
  job_tx
    .send(ServingJob {
      prefix_ids: p0.clone(),
      mode: RequestMode::NormalParallelDecode,
      reply_tx: tx1,
    })
    .await
    .map_err(|e| TesseraError::Backend(format!("send req1 failed: {e}")))?;
  let out1 = rx1.await.map_err(|e| TesseraError::Backend(format!("recv req1 failed: {e}")))??;

  // Snapshot immutable CoW prefix state before Request 2 & 3 rollback/remask cycles.
  let snap_before = {
    let guard = cow_pool
      .read()
      .map_err(|_| TesseraError::Backend("cow_pool read lock poisoned".to_string()))?;
    let entry = guard
      .get(&p0)
      .ok_or_else(|| TesseraError::InvariantViolation("missing p0 in cow_pool".to_string()))?;
    entry.prefix_state.s_state_flat_f32()?
  };

  // Request 2: Reuses CoW prefix slot, Jev catches premature hazard draft, rolls back with
  // zero prefix recomputation and tightens tau = 0.96 to self-heal in attempt 2.
  let (tx2, rx2) = oneshot::channel();
  job_tx
    .send(ServingJob {
      prefix_ids: p0.clone(),
      mode: RequestMode::PrematureDraftWithAutoRemask { initial_hazard_draft: haz0 },
      reply_tx: tx2,
    })
    .await
    .map_err(|e| TesseraError::Backend(format!("send req2 failed: {e}")))?;
  let out2 = rx2.await.map_err(|e| TesseraError::Backend(format!("recv req2 failed: {e}")))??;

  // Request 3: Unrecoverable corrupted stream deterministically rejected by Jev guardrail.
  let (tx3, rx3) = oneshot::channel();
  job_tx
    .send(ServingJob {
      prefix_ids: p0.clone(),
      mode: RequestMode::UnrecoverableCorruptedStream { corrupted_draft: bad0 },
      reply_tx: tx3,
    })
    .await
    .map_err(|e| TesseraError::Backend(format!("send req3 failed: {e}")))?;
  let out3 = rx3.await.map_err(|e| TesseraError::Backend(format!("recv req3 failed: {e}")))??;

  drop(job_tx);
  worker_handle.await.map_err(|e| TesseraError::Backend(format!("worker join failed: {e}")))?;

  let (slots_count, cow_mutation_err) = {
    let guard = cow_pool
      .read()
      .map_err(|_| TesseraError::Backend("cow_pool read lock poisoned".to_string()))?;
    let entry = guard
      .get(&p0)
      .ok_or_else(|| TesseraError::InvariantViolation("missing p0 after audit".to_string()))?;
    let snap_after = entry.prefix_state.s_state_flat_f32()?;
    (guard.len(), max_abs_diff(&snap_before, &snap_after)?)
  };

  let (clean_attempts, clean_score) = match out1 {
    ServingOutcome::Accepted { tokens, attempts, jev_score } => {
      if tokens.len() != cfg.block_size {
        return Err(TesseraError::InvariantViolation(
          "unexpected clean token block length".to_string(),
        ));
      }
      (attempts, jev_score)
    }
    other => {
      return Err(TesseraError::InvariantViolation(format!(
        "unexpected outcome for clean req: {other:?}"
      )));
    }
  };

  let (haz_attempts, haz_score) = match out2 {
    ServingOutcome::Accepted { tokens, attempts, jev_score } => {
      if tokens.len() != cfg.block_size {
        return Err(TesseraError::InvariantViolation(
          "unexpected recovered token block length".to_string(),
        ));
      }
      (attempts, jev_score)
    }
    other => {
      return Err(TesseraError::InvariantViolation(format!(
        "unexpected outcome for auto-remask req: {other:?}"
      )));
    }
  };

  let bad_rejected = match out3 {
    ServingOutcome::GuardrailRejected { last_jev_score, attempts } => {
      last_jev_score < cfg.guardrail_min_jev_score && attempts == 2
    }
    _ => false,
  };

  if !backpressure_triggered
    || slots_count != 1
    || cow_mutation_err != 0.0
    || clean_attempts != 1
    || haz_attempts != 2
    || !bad_rejected
  {
    return Err(TesseraError::InvariantViolation(
      "Tokio serving state-machine audit failed invariant checks".to_string(),
    ));
  }

  Ok(TokioSchedulerReport {
    cow_prefix_slots_allocated: slots_count,
    cow_shared_slot_mutation_err: cow_mutation_err,
    clean_req_attempts: clean_attempts,
    clean_req_jev_score: clean_score,
    hazard_draft_recovered_attempts: haz_attempts,
    hazard_draft_recovered_jev_score: haz_score,
    corrupted_req_rejected_by_guardrail: bad_rejected,
    burst_backpressure_dropped_when_full: backpressure_triggered,
  })
}

fn process_single_job(
  engine: &CandleTesseraEngine,
  cow_pool: &Arc<RwLock<HashMap<Vec<usize>, CowPrefixEntry>>>,
  prefix_ids: Vec<usize>,
  mode: RequestMode,
) -> TesseraResult<ServingOutcome> {
  let maybe_cached = {
    let mut wguard = cow_pool
      .write()
      .map_err(|_| TesseraError::Backend("cow_pool write lock poisoned".to_string()))?;
    if let Some(entry) = wguard.get_mut(&prefix_ids) {
      entry.ref_count += 1;
      Some(entry.prefix_state.clone())
    } else {
      None
    }
  };

  let pre_state = match maybe_cached {
    Some(st) => st,
    None => {
      let (_, computed) = engine.prefill_prefix(&prefix_ids, 1, 1.0)?;
      let mut wguard = cow_pool
        .write()
        .map_err(|_| TesseraError::Backend("cow_pool write lock poisoned".to_string()))?;
      wguard.insert(prefix_ids, CowPrefixEntry { prefix_state: computed.clone(), ref_count: 1 });
      computed
    }
  };

  let cfg = engine.config();
  let min_score = cfg.guardrail_min_jev_score;
  match mode {
    RequestMode::NormalParallelDecode => {
      let unm = engine.parallel_unmask(&pre_state, 1, cfg.decode_tau)?;
      let sc = *unm
        .final_jev_scores
        .first()
        .ok_or_else(|| TesseraError::InvariantViolation("missing jev score".to_string()))?;
      if sc >= min_score {
        Ok(ServingOutcome::Accepted { tokens: unm.tokens, jev_score: sc, attempts: 1 })
      } else {
        Ok(ServingOutcome::GuardrailRejected { last_jev_score: sc, attempts: 1 })
      }
    }
    RequestMode::PrematureDraftWithAutoRemask { initial_hazard_draft } => {
      let dec1 = engine.decode_active_block(&initial_hazard_draft, 1, &pre_state, 1.0)?;
      let sc1 = *dec1
        .jev_scores_flat_f32()?
        .first()
        .ok_or_else(|| TesseraError::InvariantViolation("missing attempt-1 score".to_string()))?;
      if sc1 >= min_score {
        return Ok(ServingOutcome::Accepted {
          tokens: initial_hazard_draft,
          jev_score: sc1,
          attempts: 1,
        });
      }
      // Jev score below guardrail threshold: roll back to immutable CoW pre_state and tighten tau=0.96.
      let unm2 = engine.parallel_unmask(&pre_state, 1, 0.96)?;
      let sc2 = *unm2
        .final_jev_scores
        .first()
        .ok_or_else(|| TesseraError::InvariantViolation("missing attempt-2 score".to_string()))?;
      if sc2 >= min_score {
        Ok(ServingOutcome::Accepted { tokens: unm2.tokens, jev_score: sc2, attempts: 2 })
      } else {
        Ok(ServingOutcome::GuardrailRejected { last_jev_score: sc2, attempts: 2 })
      }
    }
    RequestMode::UnrecoverableCorruptedStream { corrupted_draft } => {
      let mut last_sc = 0.0_f32;
      for _attempt in 1..=2 {
        let dec = engine.decode_active_block(&corrupted_draft, 1, &pre_state, 1.0)?;
        last_sc = *dec
          .jev_scores_flat_f32()?
          .first()
          .ok_or_else(|| TesseraError::InvariantViolation("missing corrupted score".to_string()))?;
        if last_sc >= min_score {
          return Ok(ServingOutcome::Accepted {
            tokens: corrupted_draft,
            jev_score: last_sc,
            attempts: 1,
          });
        }
      }
      let _ = ServingOutcome::BackpressureDropped;
      Ok(ServingOutcome::GuardrailRejected { last_jev_score: last_sc, attempts: 2 })
    }
  }
}
