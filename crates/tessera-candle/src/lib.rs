//! Isolated Candle 0.11 hybrid Block-Diffusion inference backend for `tessera` v1.0.0.
//!
//! Strictly depends only on `tessera-core`, `candle-core`, `candle-nn`, and `safetensors`
//! (zero `burn`, zero `tokio`).

use candle_core::{D, DType, Device as CandleDevice, Tensor as CandleTensor};
use candle_nn::ops as candle_ops;
use safetensors::tensor::SafeTensors;
use tessera_core::{
  GoldenOutputs, ParallelUnmaskPack, TesseraBridgeConfig, TesseraError, TesseraResult, TestInputs,
  apply_low_confidence_step, compute_block_coreset_routing, decode_f32_view, max_abs_diff,
};

fn candle_err(err: candle_core::Error) -> TesseraError {
  TesseraError::Backend(format!("candle error: {err}"))
}

#[derive(Clone)]
pub struct CandlePrefixState {
  pub s_state: CandleTensor,
  pub left_conv_cache: CandleTensor,
}

impl CandlePrefixState {
  pub fn s_state_flat_f32(&self) -> TesseraResult<Vec<f32>> {
    self.s_state.flatten_all().map_err(candle_err)?.to_vec1::<f32>().map_err(candle_err)
  }

  pub fn left_conv_cache_flat_f32(&self) -> TesseraResult<Vec<f32>> {
    self.left_conv_cache.flatten_all().map_err(candle_err)?.to_vec1::<f32>().map_err(candle_err)
  }
}

pub struct CandleDecodeOutput {
  pub logits: CandleTensor,
  pub coreset_selected_experts: Vec<usize>,
  pub coreset_routing_weights: Vec<f32>,
  pub coreset_sizes: Vec<usize>,
  pub jev_logits: CandleTensor,
  pub jev_probs: CandleTensor,
  pub jev_scores: CandleTensor,
}

impl CandleDecodeOutput {
  pub fn logits_flat_f32(&self) -> TesseraResult<Vec<f32>> {
    self.logits.flatten_all().map_err(candle_err)?.to_vec1::<f32>().map_err(candle_err)
  }

  pub fn jev_scores_flat_f32(&self) -> TesseraResult<Vec<f32>> {
    self.jev_scores.flatten_all().map_err(candle_err)?.to_vec1::<f32>().map_err(candle_err)
  }
}

pub struct CandleTesseraEngine {
  device: CandleDevice,
  cfg: TesseraBridgeConfig,
  tok_emb: CandleTensor,
  norm_gdn: CandleTensor,
  qkv_proj: CandleTensor,
  left_conv: CandleTensor,
  right_conv: CandleTensor,
  a_proj: CandleTensor,
  b_proj: CandleTensor,
  a_log: CandleTensor,
  dt_bias: CandleTensor,
  g_proj: CandleTensor,
  norm_out: CandleTensor,
  o_proj: CandleTensor,
  norm_moe: CandleTensor,
  router: CandleTensor,
  experts_gate: CandleTensor,
  experts_up: CandleTensor,
  experts_down: CandleTensor,
  experts_lora_a: CandleTensor,
  experts_lora_b: CandleTensor,
  shared_gate_proj: CandleTensor,
  shared_w_gate: CandleTensor,
  shared_w_up: CandleTensor,
  shared_w_down: CandleTensor,
  norm_final: CandleTensor,
  lm_head: CandleTensor,
  jev_w1: CandleTensor,
  jev_b1: CandleTensor,
  jev_w2: CandleTensor,
  jev_b2: CandleTensor,
}

impl CandleTesseraEngine {
  pub fn from_safetensors_bytes(st_bytes: &[u8], cfg: &TesseraBridgeConfig) -> TesseraResult<Self> {
    let device = CandleDevice::Cpu;
    let st = SafeTensors::deserialize(st_bytes)?;
    let d = cfg.d_model;
    let h = cfg.num_heads;
    let e = cfg.num_experts;
    let f = cfg.d_ff;
    let r = cfg.lora_r;

    let load = |name: &str, shape: &[usize]| -> TesseraResult<CandleTensor> {
      let len: usize = shape.iter().copied().product();
      let data = decode_f32_view(&st, name, len)?;
      CandleTensor::from_vec(data, shape, &device).map_err(candle_err)
    };

    Ok(Self {
      device: device.clone(),
      cfg: cfg.clone(),
      tok_emb: load("tok_emb.weight", &[cfg.vocab_size, d])?,
      norm_gdn: load("norm_gdn.weight", &[d])?,
      qkv_proj: load("qkv_proj.weight", &[3 * d, d])?,
      left_conv: load("left_conv.weight", &[3 * d, cfg.conv_k])?,
      right_conv: load("right_conv.weight", &[d, cfg.right_conv_k])?,
      a_proj: load("a_proj.weight", &[h, d])?,
      b_proj: load("b_proj.weight", &[h, d])?,
      a_log: load("a_log", &[h])?,
      dt_bias: load("dt_bias", &[h])?,
      g_proj: load("g_proj.weight", &[d, d])?,
      norm_out: load("norm_out.weight", &[d])?,
      o_proj: load("o_proj.weight", &[d, d])?,
      norm_moe: load("norm_moe.weight", &[d])?,
      router: load("router.weight", &[e, d])?,
      experts_gate: load("experts_gate.weight", &[e, f, d])?,
      experts_up: load("experts_up.weight", &[e, f, d])?,
      experts_down: load("experts_down.weight", &[e, d, f])?,
      experts_lora_a: load("experts_lora_a.weight", &[e, r, d])?,
      experts_lora_b: load("experts_lora_b.weight", &[e, d, r])?,
      shared_gate_proj: load("shared_gate_proj.weight", &[1, d])?,
      shared_w_gate: load("shared_w_gate.weight", &[f, d])?,
      shared_w_up: load("shared_w_up.weight", &[f, d])?,
      shared_w_down: load("shared_w_down.weight", &[d, f])?,
      norm_final: load("norm_final.weight", &[d])?,
      lm_head: load("lm_head.weight", &[cfg.vocab_size, d])?,
      jev_w1: load("jev_proj1.weight", &[16, d])?,
      jev_b1: load("jev_proj1.bias", &[16])?,
      jev_w2: load("jev_proj2.weight", &[cfg.num_jev_grades, 16])?,
      jev_b2: load("jev_proj2.bias", &[cfg.num_jev_grades])?,
    })
  }

  #[must_use]
  pub fn config(&self) -> &TesseraBridgeConfig {
    &self.cfg
  }

  fn rms_norm(&self, x: &CandleTensor, w: &CandleTensor) -> TesseraResult<CandleTensor> {
    let mean_sq = x.sqr().map_err(candle_err)?.mean_keepdim(D::Minus1).map_err(candle_err)?;
    let rms = (mean_sq + self.cfg.norm_eps).map_err(candle_err)?.sqrt().map_err(candle_err)?;
    x.broadcast_div(&rms).map_err(candle_err)?.broadcast_mul(w).map_err(candle_err)
  }

  fn linear_3d(x: &CandleTensor, w: &CandleTensor) -> TesseraResult<CandleTensor> {
    let (b, l, d_in) = x.dims3().map_err(candle_err)?;
    let (d_out, _) = w.dims2().map_err(candle_err)?;
    let flat = x.reshape((b * l, d_in)).map_err(candle_err)?;
    flat
      .matmul(&w.t().map_err(candle_err)?)
      .map_err(candle_err)?
      .reshape((b, l, d_out))
      .map_err(candle_err)
  }

  /// Exact PyTorch `F.normalize(x, p=2.0, dim=-1, eps=1e-6)`:
  /// divides by `max(||x||_2, eps)` instead of `sqrt(||x||_2^2 + eps)`.
  fn l2_norm_last(x: &CandleTensor) -> TesseraResult<CandleTensor> {
    let norm = x
      .sqr()
      .map_err(candle_err)?
      .sum_keepdim(D::Minus1)
      .map_err(candle_err)?
      .sqrt()
      .map_err(candle_err)?;
    let eps_t = (norm.zeros_like().map_err(candle_err)? + 1.0e-6).map_err(candle_err)?;
    let denom = norm.maximum(&eps_t).map_err(candle_err)?;
    x.broadcast_div(&denom).map_err(candle_err)
  }

  fn softplus(x: &CandleTensor) -> TesseraResult<CandleTensor> {
    let exp_x = x.clamp(-20.0_f32, 20.0_f32).map_err(candle_err)?.exp().map_err(candle_err)?;
    (exp_x + 1.0).map_err(candle_err)?.log().map_err(candle_err)
  }

  fn embed_tokens(&self, ids: &[usize], bsz: usize, seq_len: usize) -> TesseraResult<CandleTensor> {
    if ids.len() != bsz * seq_len {
      return Err(TesseraError::ShapeMismatch(format!(
        "token slice len {} != bsz * seq_len ({})",
        ids.len(),
        bsz * seq_len
      )));
    }
    let mut ids_u32 = Vec::with_capacity(ids.len());
    for &tok in ids {
      if tok >= self.cfg.vocab_size {
        return Err(TesseraError::InvalidInput(format!("token id {tok} out of vocab range")));
      }
      ids_u32.push(u32::try_from(tok)?);
    }
    let idx =
      CandleTensor::from_vec(ids_u32, (bsz * seq_len,), &self.device).map_err(candle_err)?;
    self
      .tok_emb
      .index_select(&idx, 0)
      .map_err(candle_err)?
      .reshape((bsz, seq_len, self.cfg.d_model))
      .map_err(candle_err)
  }

  fn gdn_segment(
    &self,
    x_seg: &CandleTensor,
    s_init: &CandleTensor,
    left_cache: &CandleTensor,
    enable_right_conv: bool,
  ) -> TesseraResult<(CandleTensor, CandleTensor, CandleTensor)> {
    let (bsz, seg_len, d_mod) = x_seg.dims3().map_err(candle_err)?;
    let h_num = self.cfg.num_heads;
    let d_h = self.cfg.head_dim;

    let x_n = self.rms_norm(x_seg, &self.norm_gdn)?;
    let u_raw = Self::linear_3d(&x_n, &self.qkv_proj)?;
    let cache_t = left_cache.transpose(1, 2).map_err(candle_err)?;
    let u_cat = CandleTensor::cat(&[&cache_t, &u_raw], 1).map_err(candle_err)?;
    let next_cache = u_cat
      .narrow(1, seg_len, self.cfg.conv_k - 1)
      .map_err(candle_err)?
      .transpose(1, 2)
      .map_err(candle_err)?
      .contiguous()
      .map_err(candle_err)?;

    let mut u_conv = u_raw.zeros_like().map_err(candle_err)?;
    for tau in 0..self.cfg.conv_k {
      let w_tau = self
        .left_conv
        .narrow(1, tau, 1)
        .map_err(candle_err)?
        .reshape((1, 1, 3 * d_mod))
        .map_err(candle_err)?;
      let slice = u_cat.narrow(1, tau, seg_len).map_err(candle_err)?;
      u_conv = (u_conv + slice.broadcast_mul(&w_tau).map_err(candle_err)?).map_err(candle_err)?;
    }

    let q_c = u_conv.narrow(2, 0, d_mod).map_err(candle_err)?;
    let k_c = u_conv.narrow(2, d_mod, d_mod).map_err(candle_err)?;
    let v_c = u_conv.narrow(2, 2 * d_mod, d_mod).map_err(candle_err)?;

    let q_seq = Self::l2_norm_last(
      &candle_ops::silu(&q_c)
        .map_err(candle_err)?
        .reshape((bsz, seg_len, h_num, d_h))
        .map_err(candle_err)?,
    )?;
    let k_seq = Self::l2_norm_last(
      &candle_ops::silu(&k_c)
        .map_err(candle_err)?
        .reshape((bsz, seg_len, h_num, d_h))
        .map_err(candle_err)?,
    )?;
    let mut v_base = candle_ops::silu(&v_c).map_err(candle_err)?;

    if enable_right_conv {
      let v_raw = u_raw.narrow(2, 2 * d_mod, d_mod).map_err(candle_err)?;
      let r_zeros =
        CandleTensor::zeros((bsz, self.cfg.right_conv_k - 1, d_mod), DType::F32, &self.device)
          .map_err(candle_err)?;
      let v_rpad = CandleTensor::cat(&[&v_raw, &r_zeros], 1).map_err(candle_err)?;
      let mut r_sum = v_raw.zeros_like().map_err(candle_err)?;
      for tau in 0..self.cfg.right_conv_k {
        let wr_tau = self
          .right_conv
          .narrow(1, tau, 1)
          .map_err(candle_err)?
          .reshape((1, 1, d_mod))
          .map_err(candle_err)?;
        let slice = v_rpad.narrow(1, tau, seg_len).map_err(candle_err)?;
        r_sum = (r_sum + slice.broadcast_mul(&wr_tau).map_err(candle_err)?).map_err(candle_err)?;
      }
      v_base = (v_base + r_sum).map_err(candle_err)?;
    }
    let v_seq = v_base.reshape((bsz, seg_len, h_num, d_h)).map_err(candle_err)?;

    // FP32 log-decay guard: alpha = exp(-exp(a_log) * softplus(a_proj(x_n) + dt_bias))
    let a_lin = Self::linear_3d(&x_n, &self.a_proj)?
      .broadcast_add(&self.dt_bias.reshape((1, 1, h_num)).map_err(candle_err)?)
      .map_err(candle_err)?;
    let a_rate =
      self.a_log.exp().map_err(candle_err)?.reshape((1, 1, h_num)).map_err(candle_err)?;
    let alpha_seq = Self::softplus(&a_lin)?
      .broadcast_mul(&a_rate)
      .map_err(candle_err)?
      .neg()
      .map_err(candle_err)?
      .exp()
      .map_err(candle_err)?;
    let beta_seq =
      candle_ops::sigmoid(&Self::linear_3d(&x_n, &self.b_proj)?).map_err(candle_err)?;

    let mut s_cur = s_init.clone();
    let mut outs = Vec::with_capacity(seg_len);
    for t in 0..seg_len {
      let alpha_t = alpha_seq
        .narrow(1, t, 1)
        .map_err(candle_err)?
        .reshape((bsz, h_num, 1, 1))
        .map_err(candle_err)?;
      let beta_t = beta_seq
        .narrow(1, t, 1)
        .map_err(candle_err)?
        .reshape((bsz, h_num, 1))
        .map_err(candle_err)?;
      let q_t = q_seq
        .narrow(1, t, 1)
        .map_err(candle_err)?
        .reshape((bsz, h_num, d_h))
        .map_err(candle_err)?;
      let k_t = k_seq
        .narrow(1, t, 1)
        .map_err(candle_err)?
        .reshape((bsz, h_num, d_h))
        .map_err(candle_err)?;
      let v_t = v_seq
        .narrow(1, t, 1)
        .map_err(candle_err)?
        .reshape((bsz, h_num, d_h))
        .map_err(candle_err)?;

      let s_dec = s_cur.broadcast_mul(&alpha_t).map_err(candle_err)?;
      let mem = s_dec
        .matmul(&k_t.unsqueeze(3).map_err(candle_err)?)
        .map_err(candle_err)?
        .squeeze(3)
        .map_err(candle_err)?;
      let delta = (v_t - mem).map_err(candle_err)?.broadcast_mul(&beta_t).map_err(candle_err)?;
      let outer = delta
        .unsqueeze(3)
        .map_err(candle_err)?
        .matmul(&k_t.unsqueeze(2).map_err(candle_err)?)
        .map_err(candle_err)?;
      s_cur = (s_dec + outer).map_err(candle_err)?;
      let o_t = s_cur
        .matmul(&q_t.unsqueeze(3).map_err(candle_err)?)
        .map_err(candle_err)?
        .squeeze(3)
        .map_err(candle_err)?
        .reshape((bsz, 1, d_mod))
        .map_err(candle_err)?;
      outs.push(o_t);
    }

    let o_ref: Vec<&CandleTensor> = outs.iter().collect();
    let o_stack = CandleTensor::cat(&o_ref, 1).map_err(candle_err)?;
    let gated = self
      .rms_norm(&o_stack, &self.norm_out)?
      .mul(&candle_ops::silu(&Self::linear_3d(&x_n, &self.g_proj)?).map_err(candle_err)?)
      .map_err(candle_err)?;
    let h_out = (x_seg + Self::linear_3d(&gated, &self.o_proj)?).map_err(candle_err)?;
    Ok((h_out, s_cur, next_cache))
  }

  fn moe_coreset_forward(
    &self,
    h_in: &CandleTensor,
    lora_scale: f32,
  ) -> TesseraResult<(CandleTensor, tessera_core::CoresetRoutingMeta)> {
    let (bsz, seq_len, d_mod) = h_in.dims3().map_err(candle_err)?;
    let total_toks = bsz * seq_len;
    let h_n = self.rms_norm(h_in, &self.norm_moe)?;
    let flat_z = h_n.reshape((total_toks, d_mod)).map_err(candle_err)?;
    let r_logits = flat_z.matmul(&self.router.t().map_err(candle_err)?).map_err(candle_err)?;
    let r_logits_vec =
      r_logits.flatten_all().map_err(candle_err)?.to_vec1::<f32>().map_err(candle_err)?;

    let routing = compute_block_coreset_routing(
      &r_logits_vec,
      total_toks,
      self.cfg.block_size,
      self.cfg.num_experts,
      self.cfg.top_k,
      self.cfg.coreset_top_p,
    )?;

    let z_3d = flat_z.unsqueeze(1).map_err(candle_err)?;
    let lora_factor = (lora_scale * (self.cfg.lora_alpha / (self.cfg.lora_r as f32))) as f64;
    let mut routed_out = flat_z.zeros_like().map_err(candle_err)?;

    for k_slot in 0..self.cfg.top_k {
      let mut e_ids_u32 = Vec::with_capacity(total_toks);
      let mut wk_vec = Vec::with_capacity(total_toks);
      for tok in 0..total_toks {
        e_ids_u32.push(u32::try_from(routing.selected_experts[tok * self.cfg.top_k + k_slot])?);
        wk_vec.push(routing.norm_weights[tok * self.cfg.top_k + k_slot]);
      }
      let idx_t =
        CandleTensor::from_vec(e_ids_u32, (total_toks,), &self.device).map_err(candle_err)?;
      let wk_t =
        CandleTensor::from_vec(wk_vec, (total_toks, 1), &self.device).map_err(candle_err)?;

      let wg = self
        .experts_gate
        .index_select(&idx_t, 0)
        .map_err(candle_err)?
        .transpose(1, 2)
        .map_err(candle_err)?;
      let wu = self
        .experts_up
        .index_select(&idx_t, 0)
        .map_err(candle_err)?
        .transpose(1, 2)
        .map_err(candle_err)?;
      let wd = self
        .experts_down
        .index_select(&idx_t, 0)
        .map_err(candle_err)?
        .transpose(1, 2)
        .map_err(candle_err)?;

      let gate_act =
        candle_ops::silu(&z_3d.matmul(&wg).map_err(candle_err)?).map_err(candle_err)?;
      let up_act = z_3d.matmul(&wu).map_err(candle_err)?;
      let mut swiglu = (gate_act * up_act)
        .map_err(candle_err)?
        .matmul(&wd)
        .map_err(candle_err)?
        .squeeze(1)
        .map_err(candle_err)?;

      if lora_factor.abs() > 0.0 {
        let la = self
          .experts_lora_a
          .index_select(&idx_t, 0)
          .map_err(candle_err)?
          .transpose(1, 2)
          .map_err(candle_err)?;
        let lb = self
          .experts_lora_b
          .index_select(&idx_t, 0)
          .map_err(candle_err)?
          .transpose(1, 2)
          .map_err(candle_err)?;
        let delta = (z_3d
          .matmul(&la)
          .map_err(candle_err)?
          .matmul(&lb)
          .map_err(candle_err)?
          .squeeze(1)
          .map_err(candle_err)?
          * lora_factor)
          .map_err(candle_err)?;
        swiglu = (swiglu + delta).map_err(candle_err)?;
      }
      routed_out =
        (routed_out + swiglu.broadcast_mul(&wk_t).map_err(candle_err)?).map_err(candle_err)?;
    }

    let sh_gate = candle_ops::sigmoid(
      &flat_z.matmul(&self.shared_gate_proj.t().map_err(candle_err)?).map_err(candle_err)?,
    )
    .map_err(candle_err)?;
    let sh_ffn = (candle_ops::silu(
      &flat_z.matmul(&self.shared_w_gate.t().map_err(candle_err)?).map_err(candle_err)?,
    )
    .map_err(candle_err)?
      * flat_z.matmul(&self.shared_w_up.t().map_err(candle_err)?).map_err(candle_err)?)
    .map_err(candle_err)?
    .matmul(&self.shared_w_down.t().map_err(candle_err)?)
    .map_err(candle_err)?;
    let moe_total = (routed_out + sh_ffn.broadcast_mul(&sh_gate).map_err(candle_err)?)
      .map_err(candle_err)?
      .reshape((bsz, seq_len, d_mod))
      .map_err(candle_err)?;
    Ok(((h_in + moe_total).map_err(candle_err)?, routing))
  }

  pub fn prefill_prefix(
    &self,
    prefix_ids: &[usize],
    bsz: usize,
    lora_scale: f32,
  ) -> TesseraResult<(CandleTensor, CandlePrefixState)> {
    let x_pre = self.embed_tokens(prefix_ids, bsz, self.cfg.prefix_len)?;
    let s0 = CandleTensor::zeros(
      (bsz, self.cfg.num_heads, self.cfg.head_dim, self.cfg.head_dim),
      DType::F32,
      &self.device,
    )
    .map_err(candle_err)?;
    let c0 = CandleTensor::zeros(
      (bsz, 3 * self.cfg.d_model, self.cfg.conv_k - 1),
      DType::F32,
      &self.device,
    )
    .map_err(candle_err)?;
    let (h1, s_pre, c_pre) = self.gdn_segment(&x_pre, &s0, &c0, false)?;
    let (h2, _) = self.moe_coreset_forward(&h1, lora_scale)?;
    let h_fin = self.rms_norm(&h2, &self.norm_final)?;
    let logits = Self::linear_3d(&h_fin, &self.lm_head)?;
    Ok((logits, CandlePrefixState { s_state: s_pre, left_conv_cache: c_pre }))
  }

  pub fn decode_active_block(
    &self,
    active_ids: &[usize],
    bsz: usize,
    prefix_state: &CandlePrefixState,
    lora_scale: f32,
  ) -> TesseraResult<CandleDecodeOutput> {
    let x_act = self.embed_tokens(active_ids, bsz, self.cfg.block_size)?;
    let (h1, _, _) =
      self.gdn_segment(&x_act, &prefix_state.s_state, &prefix_state.left_conv_cache, true)?;
    let (h2, routing) = self.moe_coreset_forward(&h1, lora_scale)?;
    let h_fin = self.rms_norm(&h2, &self.norm_final)?;
    let logits = Self::linear_3d(&h_fin, &self.lm_head)?;

    let pooled = h_fin.mean(1).map_err(candle_err)?;
    let jev_h = candle_ops::silu(
      &pooled
        .matmul(&self.jev_w1.t().map_err(candle_err)?)
        .map_err(candle_err)?
        .broadcast_add(&self.jev_b1)
        .map_err(candle_err)?,
    )
    .map_err(candle_err)?;
    let jev_logits = jev_h
      .matmul(&self.jev_w2.t().map_err(candle_err)?)
      .map_err(candle_err)?
      .broadcast_add(&self.jev_b2)
      .map_err(candle_err)?;
    let scaled =
      (&jev_logits / (self.cfg.calibrated_temperature_t_star as f64)).map_err(candle_err)?;
    let jev_probs = candle_ops::softmax_last_dim(&scaled).map_err(candle_err)?;
    let grades =
      CandleTensor::from_vec(vec![0.0_f32, 1.0, 2.0], (1, 3), &self.device).map_err(candle_err)?;
    let jev_scores =
      jev_probs.broadcast_mul(&grades).map_err(candle_err)?.sum(D::Minus1).map_err(candle_err)?;

    Ok(CandleDecodeOutput {
      logits,
      coreset_selected_experts: routing.selected_experts,
      coreset_routing_weights: routing.norm_weights,
      coreset_sizes: routing.coreset_sizes,
      jev_logits,
      jev_probs,
      jev_scores,
    })
  }

  pub fn parallel_unmask(
    &self,
    prefix_state: &CandlePrefixState,
    bsz: usize,
    tau: f32,
  ) -> TesseraResult<ParallelUnmaskPack> {
    let b_len = self.cfg.block_size;
    let mut canvas = vec![self.cfg.mask_token_id; bsz * b_len];
    let mut steps_taken = vec![0_usize; bsz];
    let mut step0_logits: Option<Vec<f32>> = None;

    for _ in 0..b_len {
      if !canvas.contains(&self.cfg.mask_token_id) {
        break;
      }
      let dec = self.decode_active_block(&canvas, bsz, prefix_state, 1.0)?;
      let logits_vec = dec.logits_flat_f32()?;
      if step0_logits.is_none() {
        step0_logits = Some(logits_vec.clone());
      }
      let cont =
        apply_low_confidence_step(&mut canvas, &mut steps_taken, &logits_vec, bsz, &self.cfg, tau)?;
      if !cont {
        break;
      }
    }

    let step0 = step0_logits
      .ok_or_else(|| TesseraError::InvariantViolation("step0_logits never captured".to_string()))?;
    let final_dec = self.decode_active_block(&canvas, bsz, prefix_state, 1.0)?;
    let final_scores = final_dec.jev_scores_flat_f32()?;
    Ok(ParallelUnmaskPack {
      tokens: canvas,
      steps_per_sample: steps_taken,
      step0_logits: step0,
      final_jev_scores: final_scores,
    })
  }

  pub fn run_full_suite(&self, inputs: &TestInputs) -> TesseraResult<(GoldenOutputs, f32)> {
    let bsz = inputs.batch_size;
    let (_, pre_state) = self.prefill_prefix(&inputs.prefix_ids, bsz, 1.0)?;
    let inc_clean = self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state, 1.0)?;
    let (_, pre_state_2) = self.prefill_prefix(&inputs.prefix_ids, bsz, 1.0)?;
    let full_stage_clean =
      self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state_2, 1.0)?;

    let inc_logits = inc_clean.logits_flat_f32()?;
    let full_logits = full_stage_clean.logits_flat_f32()?;
    let cache_vs_full_err = max_abs_diff(&inc_logits, &full_logits)?;
    let jev_clean_scores = inc_clean.jev_scores_flat_f32()?;

    let nolora = self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state, 0.0)?;
    let haz = self.decode_active_block(&inputs.hazard_active_ids, bsz, &pre_state, 1.0)?;
    let bad = self.decode_active_block(&inputs.corrupted_active_ids, bsz, &pre_state, 1.0)?;
    let unm = self.parallel_unmask(&pre_state, bsz, self.cfg.decode_tau)?;

    Ok((
      GoldenOutputs {
        s_prefix_state: pre_state.s_state_flat_f32()?,
        left_conv_cache: pre_state.left_conv_cache_flat_f32()?,
        clean_active_logits: inc_logits,
        nolora_active_logits: nolora.logits_flat_f32()?,
        coreset_selected_experts: inc_clean.coreset_selected_experts,
        coreset_routing_weights: inc_clean.coreset_routing_weights,
        coreset_sizes: inc_clean.coreset_sizes,
        step0_masked_logits: unm.step0_logits,
        parallel_unmasked_tokens: unm.tokens,
        parallel_steps_per_sample: unm.steps_per_sample,
        jev_clean_logits: inc_clean
          .jev_logits
          .flatten_all()
          .map_err(candle_err)?
          .to_vec1::<f32>()
          .map_err(candle_err)?,
        jev_clean_probs: inc_clean
          .jev_probs
          .flatten_all()
          .map_err(candle_err)?
          .to_vec1::<f32>()
          .map_err(candle_err)?,
        jev_clean_scores,
        jev_hazard_scores: haz.jev_scores_flat_f32()?,
        jev_corrupted_scores: bad.jev_scores_flat_f32()?,
      },
      cache_vs_full_err,
    ))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use tessera_core::{
    assert_parity_under_limit, compare_against_golden, load_default_locked_fixture,
    pack_weights_to_safetensors_bytes,
  };

  #[test]
  fn test_candle_golden_parity_and_zero_cache_drift() -> TesseraResult<()> {
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let engine = CandleTesseraEngine::from_safetensors_bytes(&st_bytes, &loaded.fixture.config)?;

    let (out, cache_err) = engine.run_full_suite(&loaded.fixture.test_inputs)?;
    let parity = compare_against_golden(&out, &loaded.fixture.pytorch_golden_outputs)?;
    assert_parity_under_limit("Candle-0.11.0", &parity, 1.0e-5)?;
    assert_eq!(cache_err, 0.0, "prefix incremental cache must match full forward bit-for-bit");

    // Hot-swap Expert-LoRA toggle must genuinely change active logits when lora_scale drops to 0.
    let lora_vs_base = max_abs_diff(&out.clean_active_logits, &out.nolora_active_logits)?;
    assert!(lora_vs_base > 0.05, "hot-swappable Expert-LoRA delta should be measurable");
    Ok(())
  }

  #[test]
  fn test_candle_rejects_corrupted_safetensors_bytes() -> TesseraResult<()> {
    let loaded = load_default_locked_fixture()?;
    let res =
      CandleTesseraEngine::from_safetensors_bytes(b"not-safetensors", &loaded.fixture.config);
    assert!(res.is_err());
    Ok(())
  }
}
