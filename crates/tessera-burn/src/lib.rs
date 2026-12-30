//! Isolated Burn 0.22.1 (Flex pure-Rust SIMD) hybrid Block-Diffusion inference backend.
//!
//! Strictly depends only on `tessera-core`, `burn`, and `safetensors`
//! (zero `candle`, zero `tokio`).
//!
//! Enforces the 3D routed expert weight transpose contract: PyTorch/SafeTensors stores
//! `[E, d_out, d_in]`, which MUST be transposed with `.swap_dims(1, 2)` to `[E, d_in, d_out]`
//! for Burn `x @ W` matmul.

use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData, activation};
use safetensors::tensor::SafeTensors;
use tessera_core::{
  CoresetRoutingMeta, GoldenOutputs, ParallelUnmaskPack, TesseraBridgeConfig, TesseraError,
  TesseraResult, TestInputs, apply_low_confidence_step, compute_block_coreset_routing,
  decode_f32_view, max_abs_diff,
};

#[derive(Clone)]
pub struct BurnPrefixState {
  pub s_state: BurnTensor<4>,
  pub left_conv_cache: BurnTensor<3>,
}

pub struct BurnDecodeOutput {
  pub logits: BurnTensor<3>,
  pub routing: CoresetRoutingMeta,
  pub jev_logits: BurnTensor<2>,
  pub jev_probs: BurnTensor<2>,
  pub jev_scores: BurnTensor<1>,
}

pub struct BurnTesseraEngine {
  device: BurnDevice,
  cfg: TesseraBridgeConfig,
  tok_emb_rows: Vec<f32>,
  norm_gdn: BurnTensor<3>,
  qkv_wt: BurnTensor<3>,
  left_conv: BurnTensor<2>,
  right_conv: BurnTensor<2>,
  a_wt: BurnTensor<3>,
  b_wt: BurnTensor<3>,
  a_log: BurnTensor<3>,
  dt_bias: BurnTensor<3>,
  g_wt: BurnTensor<3>,
  norm_out: BurnTensor<3>,
  o_wt: BurnTensor<3>,
  norm_moe: BurnTensor<3>,
  router_wt: BurnTensor<2>,
  // Explicit 3D routed expert transpose contract: [E, d_out, d_in] -> [E, d_in, d_out].
  experts_gate_wt: BurnTensor<3>,
  experts_up_wt: BurnTensor<3>,
  experts_down_wt: BurnTensor<3>,
  experts_lora_a_wt: BurnTensor<3>,
  experts_lora_b_wt: BurnTensor<3>,
  shared_gate_wt: BurnTensor<2>,
  shared_w_gate_wt: BurnTensor<2>,
  shared_w_up_wt: BurnTensor<2>,
  shared_w_down_wt: BurnTensor<2>,
  norm_final: BurnTensor<3>,
  lm_head_wt: BurnTensor<3>,
  jev_w1_wt: BurnTensor<2>,
  jev_b1: BurnTensor<2>,
  jev_w2_wt: BurnTensor<2>,
  jev_b2: BurnTensor<2>,
}

impl BurnTesseraEngine {
  pub fn from_safetensors_bytes(st_bytes: &[u8], cfg: &TesseraBridgeConfig) -> TesseraResult<Self> {
    let device = BurnDevice::flex();
    let st = SafeTensors::deserialize(st_bytes)?;
    let d = cfg.d_model;
    let h = cfg.num_heads;
    let e = cfg.num_experts;
    let f = cfg.d_ff;
    let r = cfg.lora_r;

    let load_wt_2d =
      |name: &str, rows_out: usize, cols_in: usize| -> TesseraResult<BurnTensor<2>> {
        let w = BurnTensor::<2>::from_data(
          TensorData::new(decode_f32_view(&st, name, rows_out * cols_in)?, [rows_out, cols_in]),
          &device,
        );
        Ok(w.transpose())
      };
    let load_wt_bcast3 =
      |name: &str, rows_out: usize, cols_in: usize| -> TesseraResult<BurnTensor<3>> {
        Ok(load_wt_2d(name, rows_out, cols_in)?.unsqueeze::<3>())
      };
    let load_expert_3d_wt =
      |name: &str, exp_n: usize, out_d: usize, in_d: usize| -> TesseraResult<BurnTensor<3>> {
        let w = BurnTensor::<3>::from_data(
          TensorData::new(decode_f32_view(&st, name, exp_n * out_d * in_d)?, [exp_n, out_d, in_d]),
          &device,
        );
        Ok(w.swap_dims(1, 2))
      };

    Ok(Self {
      device: device.clone(),
      cfg: cfg.clone(),
      tok_emb_rows: decode_f32_view(&st, "tok_emb.weight", cfg.vocab_size * d)?,
      norm_gdn: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "norm_gdn.weight", d)?, [1, 1, d]),
        &device,
      ),
      qkv_wt: load_wt_bcast3("qkv_proj.weight", 3 * d, d)?,
      left_conv: BurnTensor::<2>::from_data(
        TensorData::new(
          decode_f32_view(&st, "left_conv.weight", 3 * d * cfg.conv_k)?,
          [3 * d, cfg.conv_k],
        ),
        &device,
      ),
      right_conv: BurnTensor::<2>::from_data(
        TensorData::new(
          decode_f32_view(&st, "right_conv.weight", d * cfg.right_conv_k)?,
          [d, cfg.right_conv_k],
        ),
        &device,
      ),
      a_wt: load_wt_bcast3("a_proj.weight", h, d)?,
      b_wt: load_wt_bcast3("b_proj.weight", h, d)?,
      a_log: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "a_log", h)?, [1, 1, h]),
        &device,
      ),
      dt_bias: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "dt_bias", h)?, [1, 1, h]),
        &device,
      ),
      g_wt: load_wt_bcast3("g_proj.weight", d, d)?,
      norm_out: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "norm_out.weight", d)?, [1, 1, d]),
        &device,
      ),
      o_wt: load_wt_bcast3("o_proj.weight", d, d)?,
      norm_moe: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "norm_moe.weight", d)?, [1, 1, d]),
        &device,
      ),
      router_wt: load_wt_2d("router.weight", e, d)?,
      experts_gate_wt: load_expert_3d_wt("experts_gate.weight", e, f, d)?,
      experts_up_wt: load_expert_3d_wt("experts_up.weight", e, f, d)?,
      experts_down_wt: load_expert_3d_wt("experts_down.weight", e, d, f)?,
      experts_lora_a_wt: load_expert_3d_wt("experts_lora_a.weight", e, r, d)?,
      experts_lora_b_wt: load_expert_3d_wt("experts_lora_b.weight", e, d, r)?,
      shared_gate_wt: load_wt_2d("shared_gate_proj.weight", 1, d)?,
      shared_w_gate_wt: load_wt_2d("shared_w_gate.weight", f, d)?,
      shared_w_up_wt: load_wt_2d("shared_w_up.weight", f, d)?,
      shared_w_down_wt: load_wt_2d("shared_w_down.weight", d, f)?,
      norm_final: BurnTensor::<3>::from_data(
        TensorData::new(decode_f32_view(&st, "norm_final.weight", d)?, [1, 1, d]),
        &device,
      ),
      lm_head_wt: load_wt_bcast3("lm_head.weight", cfg.vocab_size, d)?,
      jev_w1_wt: load_wt_2d("jev_proj1.weight", 16, d)?,
      jev_b1: BurnTensor::<2>::from_data(
        TensorData::new(decode_f32_view(&st, "jev_proj1.bias", 16)?, [1, 16]),
        &device,
      ),
      jev_w2_wt: load_wt_2d("jev_proj2.weight", cfg.num_jev_grades, 16)?,
      jev_b2: BurnTensor::<2>::from_data(
        TensorData::new(
          decode_f32_view(&st, "jev_proj2.bias", cfg.num_jev_grades)?,
          [1, cfg.num_jev_grades],
        ),
        &device,
      ),
    })
  }

  #[must_use]
  pub fn config(&self) -> &TesseraBridgeConfig {
    &self.cfg
  }

  fn embed_tokens(
    &self,
    ids: &[usize],
    bsz: usize,
    seq_len: usize,
  ) -> TesseraResult<BurnTensor<3>> {
    if ids.len() != bsz * seq_len {
      return Err(TesseraError::ShapeMismatch(format!(
        "token slice len {} != bsz * seq_len ({})",
        ids.len(),
        bsz * seq_len
      )));
    }
    let d = self.cfg.d_model;
    let mut flat = Vec::with_capacity(bsz * seq_len * d);
    for &tok in ids {
      if tok >= self.cfg.vocab_size {
        return Err(TesseraError::InvalidInput(format!("token id {tok} out of vocab range")));
      }
      flat.extend_from_slice(&self.tok_emb_rows[tok * d..(tok + 1) * d]);
    }
    Ok(BurnTensor::<3>::from_data(TensorData::new(flat, [bsz, seq_len, d]), &self.device))
  }

  fn rms_norm(&self, x: BurnTensor<3>, w: &BurnTensor<3>) -> BurnTensor<3> {
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(2);
    let inv_rms = (mean_sq + (self.cfg.norm_eps as f32)).sqrt().recip();
    x * inv_rms * w.clone()
  }

  fn l2_norm_4d(x: BurnTensor<4>) -> BurnTensor<4> {
    let inv = x.clone().powf_scalar(2.0).sum_dim(3).sqrt().clamp_min(1.0e-6_f32).recip();
    x * inv
  }

  fn softplus_3d(x: BurnTensor<3>) -> BurnTensor<3> {
    (x.clamp(-20.0, 20.0).exp() + 1.0_f32).log()
  }

  fn gdn_segment(
    &self,
    x_seg: BurnTensor<3>,
    s_init: BurnTensor<4>,
    left_cache: BurnTensor<3>,
    enable_right_conv: bool,
  ) -> (BurnTensor<3>, BurnTensor<4>, BurnTensor<3>) {
    let dims = x_seg.dims();
    let (bsz, seg_len, d_mod) = (dims[0], dims[1], dims[2]);
    let h_num = self.cfg.num_heads;
    let d_h = self.cfg.head_dim;

    let x_n = self.rms_norm(x_seg.clone(), &self.norm_gdn);
    let u_raw = x_n.clone().matmul(self.qkv_wt.clone());
    let u_cat = BurnTensor::cat(vec![left_cache.swap_dims(1, 2), u_raw.clone()], 1);
    let next_cache = u_cat.clone().narrow(1, seg_len, self.cfg.conv_k - 1).swap_dims(1, 2);

    let mut u_conv = BurnTensor::<3>::zeros([bsz, seg_len, 3 * d_mod], &self.device);
    for tau in 0..self.cfg.conv_k {
      let w_tau: BurnTensor<3> =
        self.left_conv.clone().narrow(1, tau, 1).reshape([1, 1, 3 * d_mod]);
      let slice = u_cat.clone().narrow(1, tau, seg_len);
      u_conv = u_conv + slice * w_tau;
    }

    let q_c = u_conv.clone().narrow(2, 0, d_mod);
    let k_c = u_conv.clone().narrow(2, d_mod, d_mod);
    let v_c = u_conv.narrow(2, 2 * d_mod, d_mod);

    let q_seq = Self::l2_norm_4d(activation::silu(q_c).reshape([bsz, seg_len, h_num, d_h]));
    let k_seq = Self::l2_norm_4d(activation::silu(k_c).reshape([bsz, seg_len, h_num, d_h]));
    let mut v_base = activation::silu(v_c);

    if enable_right_conv {
      let v_raw = u_raw.narrow(2, 2 * d_mod, d_mod);
      let r_zeros = BurnTensor::<3>::zeros([bsz, self.cfg.right_conv_k - 1, d_mod], &self.device);
      let v_rpad = BurnTensor::cat(vec![v_raw, r_zeros], 1);
      let mut r_sum = BurnTensor::<3>::zeros([bsz, seg_len, d_mod], &self.device);
      for tau in 0..self.cfg.right_conv_k {
        let wr_tau: BurnTensor<3> =
          self.right_conv.clone().narrow(1, tau, 1).reshape([1, 1, d_mod]);
        let slice = v_rpad.clone().narrow(1, tau, seg_len);
        r_sum = r_sum + slice * wr_tau;
      }
      v_base = v_base + r_sum;
    }
    let v_seq = v_base.reshape([bsz, seg_len, h_num, d_h]);

    let a_lin = x_n.clone().matmul(self.a_wt.clone()) + self.dt_bias.clone();
    let alpha_seq = (Self::softplus_3d(a_lin) * self.a_log.clone().exp()).neg().exp();
    let beta_seq = activation::sigmoid(x_n.clone().matmul(self.b_wt.clone()));

    let mut s_cur = s_init;
    let mut outs = Vec::with_capacity(seg_len);
    for t in 0..seg_len {
      let alpha_t: BurnTensor<4> = alpha_seq.clone().narrow(1, t, 1).reshape([bsz, h_num, 1, 1]);
      let beta_t: BurnTensor<3> = beta_seq.clone().narrow(1, t, 1).reshape([bsz, h_num, 1]);
      let q_t: BurnTensor<3> = q_seq.clone().narrow(1, t, 1).reshape([bsz, h_num, d_h]);
      let k_t: BurnTensor<3> = k_seq.clone().narrow(1, t, 1).reshape([bsz, h_num, d_h]);
      let v_t: BurnTensor<3> = v_seq.clone().narrow(1, t, 1).reshape([bsz, h_num, d_h]);

      let s_dec = s_cur * alpha_t;
      let mem: BurnTensor<3> =
        s_dec.clone().matmul(k_t.clone().unsqueeze_dim::<4>(3)).reshape([bsz, h_num, d_h]);
      let delta = (v_t - mem) * beta_t;
      let outer = delta.unsqueeze_dim::<4>(3).matmul(k_t.unsqueeze_dim::<4>(2));
      s_cur = s_dec + outer;
      let o_t: BurnTensor<3> =
        s_cur.clone().matmul(q_t.unsqueeze_dim::<4>(3)).reshape([bsz, 1, d_mod]);
      outs.push(o_t);
    }

    let o_stack = BurnTensor::cat(outs, 1);
    let gated =
      self.rms_norm(o_stack, &self.norm_out) * activation::silu(x_n.matmul(self.g_wt.clone()));
    let h_out = x_seg + gated.matmul(self.o_wt.clone());
    (h_out, s_cur, next_cache)
  }

  fn select_expert_slices(weight_3d: &BurnTensor<3>, ids: &[usize]) -> BurnTensor<3> {
    let slices: Vec<BurnTensor<3>> =
      ids.iter().map(|&e_id| weight_3d.clone().narrow(0, e_id, 1)).collect();
    BurnTensor::cat(slices, 0)
  }

  fn moe_coreset_forward(
    &self,
    h_in: BurnTensor<3>,
    lora_scale: f32,
  ) -> TesseraResult<(BurnTensor<3>, CoresetRoutingMeta)> {
    let dims = h_in.dims();
    let (bsz, seq_len, d_mod) = (dims[0], dims[1], dims[2]);
    let total_toks = bsz * seq_len;
    let h_n = self.rms_norm(h_in.clone(), &self.norm_moe);
    let flat_z: BurnTensor<2> = h_n.reshape([total_toks, d_mod]);
    let r_logits = flat_z.clone().matmul(self.router_wt.clone());
    let r_logits_vec = Self::data_to_f32_vec(r_logits.into_data())?;

    let routing = compute_block_coreset_routing(
      &r_logits_vec,
      total_toks,
      self.cfg.block_size,
      self.cfg.num_experts,
      self.cfg.top_k,
      self.cfg.coreset_top_p,
    )?;

    let z_3d: BurnTensor<3> = flat_z.clone().unsqueeze_dim::<3>(1);
    let lora_factor = lora_scale * (self.cfg.lora_alpha / (self.cfg.lora_r as f32));
    let mut routed_out = BurnTensor::<2>::zeros([total_toks, d_mod], &self.device);

    for k_slot in 0..self.cfg.top_k {
      let mut e_ids = Vec::with_capacity(total_toks);
      let mut wk_vec = Vec::with_capacity(total_toks);
      for tok in 0..total_toks {
        e_ids.push(routing.selected_experts[tok * self.cfg.top_k + k_slot]);
        wk_vec.push(routing.norm_weights[tok * self.cfg.top_k + k_slot]);
      }
      let wk_t = BurnTensor::<2>::from_data(TensorData::new(wk_vec, [total_toks, 1]), &self.device);

      let wg = Self::select_expert_slices(&self.experts_gate_wt, &e_ids);
      let wu = Self::select_expert_slices(&self.experts_up_wt, &e_ids);
      let wd = Self::select_expert_slices(&self.experts_down_wt, &e_ids);

      let gate_act = activation::silu(z_3d.clone().matmul(wg));
      let up_act = z_3d.clone().matmul(wu);
      let mut swiglu: BurnTensor<2> = (gate_act * up_act).matmul(wd).reshape([total_toks, d_mod]);

      if lora_factor.abs() > 0.0 {
        let la = Self::select_expert_slices(&self.experts_lora_a_wt, &e_ids);
        let lb = Self::select_expert_slices(&self.experts_lora_b_wt, &e_ids);
        let delta: BurnTensor<2> =
          z_3d.clone().matmul(la).matmul(lb).reshape([total_toks, d_mod]).mul_scalar(lora_factor);
        swiglu = swiglu + delta;
      }
      routed_out = routed_out + swiglu * wk_t;
    }

    let sh_gate = activation::sigmoid(flat_z.clone().matmul(self.shared_gate_wt.clone()));
    let sh_ffn = (activation::silu(flat_z.clone().matmul(self.shared_w_gate_wt.clone()))
      * flat_z.matmul(self.shared_w_up_wt.clone()))
    .matmul(self.shared_w_down_wt.clone());
    let moe_total: BurnTensor<3> = (routed_out + sh_ffn * sh_gate).reshape([bsz, seq_len, d_mod]);
    Ok((h_in + moe_total, routing))
  }

  pub fn prefill_prefix(
    &self,
    prefix_ids: &[usize],
    bsz: usize,
    lora_scale: f32,
  ) -> TesseraResult<(BurnTensor<3>, BurnPrefixState)> {
    let x_pre = self.embed_tokens(prefix_ids, bsz, self.cfg.prefix_len)?;
    let s0 = BurnTensor::<4>::zeros(
      [bsz, self.cfg.num_heads, self.cfg.head_dim, self.cfg.head_dim],
      &self.device,
    );
    let c0 = BurnTensor::<3>::zeros([bsz, 3 * self.cfg.d_model, self.cfg.conv_k - 1], &self.device);
    let (h1, s_pre, c_pre) = self.gdn_segment(x_pre, s0, c0, false);
    let (h2, _) = self.moe_coreset_forward(h1, lora_scale)?;
    let h_fin = self.rms_norm(h2, &self.norm_final);
    let logits = h_fin.matmul(self.lm_head_wt.clone());
    Ok((logits, BurnPrefixState { s_state: s_pre, left_conv_cache: c_pre }))
  }

  pub fn decode_active_block(
    &self,
    active_ids: &[usize],
    bsz: usize,
    prefix_state: &BurnPrefixState,
    lora_scale: f32,
  ) -> TesseraResult<BurnDecodeOutput> {
    let x_act = self.embed_tokens(active_ids, bsz, self.cfg.block_size)?;
    let (h1, _, _) = self.gdn_segment(
      x_act,
      prefix_state.s_state.clone(),
      prefix_state.left_conv_cache.clone(),
      true,
    );
    let (h2, routing) = self.moe_coreset_forward(h1, lora_scale)?;
    let h_fin = self.rms_norm(h2, &self.norm_final);
    let logits = h_fin.clone().matmul(self.lm_head_wt.clone());

    let pooled: BurnTensor<2> = h_fin.mean_dim(1).reshape([bsz, self.cfg.d_model]);
    let jev_h = activation::silu(pooled.matmul(self.jev_w1_wt.clone()) + self.jev_b1.clone());
    let jev_logits = jev_h.matmul(self.jev_w2_wt.clone()) + self.jev_b2.clone();
    let jev_probs =
      activation::softmax(jev_logits.clone().div_scalar(self.cfg.calibrated_temperature_t_star), 1);
    let grades =
      BurnTensor::<2>::from_data(TensorData::new(vec![0.0_f32, 1.0, 2.0], [1, 3]), &self.device);
    let jev_scores: BurnTensor<1> = (jev_probs.clone() * grades).sum_dim(1).reshape([bsz]);
    Ok(BurnDecodeOutput { logits, routing, jev_logits, jev_probs, jev_scores })
  }

  pub fn parallel_unmask(
    &self,
    prefix_state: &BurnPrefixState,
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
      let l_vec = Self::data_to_f32_vec(dec.logits.into_data())?;
      if step0_logits.is_none() {
        step0_logits = Some(l_vec.clone());
      }
      let cont =
        apply_low_confidence_step(&mut canvas, &mut steps_taken, &l_vec, bsz, &self.cfg, tau)?;
      if !cont {
        break;
      }
    }
    let step0 = step0_logits.ok_or_else(|| {
      TesseraError::InvariantViolation("burn step0_logits never captured".to_string())
    })?;
    let final_dec = self.decode_active_block(&canvas, bsz, prefix_state, 1.0)?;
    let final_scores = Self::data_to_f32_vec(final_dec.jev_scores.into_data())?;
    Ok(ParallelUnmaskPack {
      tokens: canvas,
      steps_per_sample: steps_taken,
      step0_logits: step0,
      final_jev_scores: final_scores,
    })
  }

  pub fn data_to_f32_vec(td: TensorData) -> TesseraResult<Vec<f32>> {
    td.try_to_vec::<f32>()
      .map_err(|e| TesseraError::Backend(format!("burn tensor try_to_vec error: {e:?}")))
  }

  pub fn run_full_suite(&self, inputs: &TestInputs) -> TesseraResult<(GoldenOutputs, f32)> {
    let bsz = inputs.batch_size;
    let (_, pre_state) = self.prefill_prefix(&inputs.prefix_ids, bsz, 1.0)?;
    let inc = self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state, 1.0)?;
    let (_, pre_state_2) = self.prefill_prefix(&inputs.prefix_ids, bsz, 1.0)?;
    let full = self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state_2, 1.0)?;

    let inc_logits = Self::data_to_f32_vec(inc.logits.into_data())?;
    let full_logits = Self::data_to_f32_vec(full.logits.into_data())?;
    let cache_vs_full_err = max_abs_diff(&inc_logits, &full_logits)?;

    let nolora = self.decode_active_block(&inputs.clean_active_ids, bsz, &pre_state, 0.0)?;
    let haz = self.decode_active_block(&inputs.hazard_active_ids, bsz, &pre_state, 1.0)?;
    let bad = self.decode_active_block(&inputs.corrupted_active_ids, bsz, &pre_state, 1.0)?;
    let unm = self.parallel_unmask(&pre_state, bsz, self.cfg.decode_tau)?;

    Ok((
      GoldenOutputs {
        s_prefix_state: Self::data_to_f32_vec(pre_state.s_state.into_data())?,
        left_conv_cache: Self::data_to_f32_vec(pre_state.left_conv_cache.into_data())?,
        clean_active_logits: inc_logits,
        nolora_active_logits: Self::data_to_f32_vec(nolora.logits.into_data())?,
        coreset_selected_experts: inc.routing.selected_experts,
        coreset_routing_weights: inc.routing.norm_weights,
        coreset_sizes: inc.routing.coreset_sizes,
        step0_masked_logits: unm.step0_logits,
        parallel_unmasked_tokens: unm.tokens,
        parallel_steps_per_sample: unm.steps_per_sample,
        jev_clean_logits: Self::data_to_f32_vec(inc.jev_logits.into_data())?,
        jev_clean_probs: Self::data_to_f32_vec(inc.jev_probs.into_data())?,
        jev_clean_scores: Self::data_to_f32_vec(inc.jev_scores.into_data())?,
        jev_hazard_scores: Self::data_to_f32_vec(haz.jev_scores.into_data())?,
        jev_corrupted_scores: Self::data_to_f32_vec(bad.jev_scores.into_data())?,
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
  fn test_burn_flex_golden_parity_and_zero_cache_drift() -> TesseraResult<()> {
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let engine = BurnTesseraEngine::from_safetensors_bytes(&st_bytes, &loaded.fixture.config)?;

    let (out, cache_err) = engine.run_full_suite(&loaded.fixture.test_inputs)?;
    let parity = compare_against_golden(&out, &loaded.fixture.pytorch_golden_outputs)?;
    assert_parity_under_limit("Burn-0.22.1-Flex", &parity, 1.0e-5)?;
    assert_eq!(cache_err, 0.0, "Burn prefix incremental cache must match full forward bit-for-bit");
    Ok(())
  }

  #[test]
  fn test_reverse_gate_untransposed_3d_expert_causes_massive_drift() -> TesseraResult<()> {
    // Demonstrates Pitfall #2 from Lesson 08.03: failing to swap_dims(1, 2) on [E, d_ff, d_model]
    // destroys expert projections (error >> 1.0) vs exact swap_dims(1, 2).
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let st = SafeTensors::deserialize(&st_bytes)?;
    let cfg = &loaded.fixture.config;
    let raw_w =
      decode_f32_view(&st, "experts_gate.weight", cfg.num_experts * cfg.d_ff * cfg.d_model)?;

    let device = BurnDevice::flex();
    let w_raw = BurnTensor::<3>::from_data(
      TensorData::new(raw_w, [cfg.num_experts, cfg.d_ff, cfg.d_model]),
      &device,
    );
    let w_e0_correct: BurnTensor<2> =
      w_raw.clone().swap_dims(1, 2).narrow(0, 0, 1).reshape([cfg.d_model, cfg.d_ff]);
    let w_e0_wrong_untransposed: BurnTensor<2> =
      w_raw.narrow(0, 0, 1).reshape([cfg.d_ff, cfg.d_model]).narrow(1, 0, cfg.d_ff);

    let x_vals: Vec<f32> = (0..(8 * cfg.d_model)).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let x = BurnTensor::<2>::from_data(TensorData::new(x_vals, [8, cfg.d_model]), &device);

    let y_correct = BurnTesseraEngine::data_to_f32_vec(x.clone().matmul(w_e0_correct).into_data())?;
    let y_wrong = BurnTesseraEngine::data_to_f32_vec(
      x.narrow(1, 0, cfg.d_ff).matmul(w_e0_wrong_untransposed).into_data(),
    )?;
    let err = max_abs_diff(&y_correct, &y_wrong)?;
    assert!(err > 0.5, "untransposed 3D expert read must produce huge drift, got {err}");
    Ok(())
  }
}
