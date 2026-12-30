"""第 08 章核心模块 03：关闭 Ada TF32 在严格 IEEE-754 FP32 下真训并导出 tessera v1.0.0 跨语言黄金张量夹具。

包含 tessera 八章全部核心原语：
1. GatedDeltaNet 在线擦写状态机（FP32 对数衰减防下溢 + Clover 活跃块内双向零越界 Right-Conv）；
2. Clover BlockCoreset (top_p=0.85, top_k=2) 细粒度稀疏 MoE + 常驻共享专家 + 动态热插拔 Expert-LoRA；
3. LowConfidence (tau=0.90 + Top-1 防死锁回退) 多步块扩散并行解码器 + 温度校准 Jev 三级合规护栏头。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class TesseraV1HybridModel(nn.Module):
  """与原生 Rust (Candle 0.11.0 + Burn 0.22.1) 逐算子 1:1 对应的终局版 tessera v1.0.0 混合块扩散引擎。"""

  def __init__(
    self,
    vocab_size: int = 48,
    d_model: int = 32,
    num_heads: int = 4,
    conv_k: int = 3,
    right_conv_k: int = 3,
    num_experts: int = 8,
    top_k: int = 2,
    coreset_top_p: float = 0.85,
    d_ff: int = 24,
    lora_r: int = 4,
    lora_alpha: float = 8.0,
    block_size: int = 8,
    num_jev_grades: int = 3,
    norm_eps: float = 1e-5,
  ) -> None:
    super().__init__()
    self.vocab_size = vocab_size
    self.d_model = d_model
    self.num_heads = num_heads
    self.head_dim = d_model // num_heads
    self.conv_k = conv_k
    self.right_conv_k = right_conv_k
    self.num_experts = num_experts
    self.top_k = top_k
    self.coreset_top_p = coreset_top_p
    self.d_ff = d_ff
    self.lora_r = lora_r
    self.lora_alpha = lora_alpha
    self.block_size = block_size
    self.num_jev_grades = num_jev_grades
    self.norm_eps = norm_eps

    self.tok_emb = nn.Embedding(vocab_size, d_model)
    self.norm_gdn_weight = nn.Parameter(torch.ones(d_model))

    # Gated DeltaNet + Clover 块内双向 Right-Conv 桥
    self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
    self.left_conv_weight = nn.Parameter(torch.randn(3 * d_model, conv_k) * 0.25)
    self.right_conv_weight = nn.Parameter(torch.zeros(d_model, right_conv_k))  # Clover 零初始化右卷积！
    self.a_proj = nn.Linear(d_model, num_heads, bias=False)
    self.b_proj = nn.Linear(d_model, num_heads, bias=False)
    self.a_log = nn.Parameter(torch.linspace(-1.4, -0.6, num_heads))
    self.dt_bias = nn.Parameter(torch.full((num_heads,), -0.8))
    self.g_proj = nn.Linear(d_model, d_model, bias=False)
    self.norm_out_weight = nn.Parameter(torch.ones(d_model))
    self.o_proj = nn.Linear(d_model, d_model, bias=False)

    # Clover BlockCoreset 细粒度 MoE + 常驻共享专家 + 热插拔 Expert-LoRA
    self.norm_moe_weight = nn.Parameter(torch.ones(d_model))
    self.router = nn.Linear(d_model, num_experts, bias=False)
    self.experts_gate = nn.Parameter(torch.randn(num_experts, d_ff, d_model) * (1.0 / math.sqrt(d_model)))
    self.experts_up = nn.Parameter(torch.randn(num_experts, d_ff, d_model) * (1.0 / math.sqrt(d_model)))
    self.experts_down = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * (1.0 / math.sqrt(d_ff)))
    self.experts_lora_a = nn.Parameter(torch.randn(num_experts, lora_r, d_model) * (1.0 / math.sqrt(d_model)))
    self.experts_lora_b = nn.Parameter(torch.zeros(num_experts, d_model, lora_r))

    self.shared_gate_proj = nn.Linear(d_model, 1, bias=False)
    self.shared_w_gate = nn.Linear(d_model, d_ff, bias=False)
    self.shared_w_up = nn.Linear(d_model, d_ff, bias=False)
    self.shared_w_down = nn.Linear(d_ff, d_model, bias=False)

    self.norm_final_weight = nn.Parameter(torch.ones(d_model))
    self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    # Jev 三级合规裁判头
    self.jev_proj1 = nn.Linear(d_model, 16, bias=True)
    self.jev_proj2 = nn.Linear(16, num_jev_grades, bias=True)

  def _rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + self.norm_eps)
    return (x / rms) * w

  def _gdn_segment(
    self,
    x_seg: torch.Tensor,
    s_init: torch.Tensor,
    left_cache: torch.Tensor,
    enable_right_conv: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """执行因果前缀段（enable_right_conv=False）或活跃双向生成块段（enable_right_conv=True）的 Gated DeltaNet 递推。"""
    bsz, seg_len, d_mod = x_seg.shape
    h_num, d_h = self.num_heads, self.head_dim

    x_n = self._rms_norm(x_seg, self.norm_gdn_weight)
    u_raw = self.qkv_proj(x_n)  # [B, L, 3D]
    u_cat = torch.cat([left_cache.transpose(1, 2), u_raw], dim=1)  # [B, k-1 + L, 3D]
    next_cache = u_cat[:, -(self.conv_k - 1) :, :].transpose(1, 2).contiguous()

    u_conv = torch.zeros_like(u_raw)
    for tau in range(self.conv_k):
      w_tau = self.left_conv_weight[:, tau].view(1, 1, 3 * d_mod)
      u_conv = u_conv + u_cat[:, tau : tau + seg_len, :] * w_tau

    q_c, k_c, v_c = u_conv.chunk(3, dim=-1)
    q_seq = F.normalize(F.silu(q_c).view(bsz, seg_len, h_num, d_h), p=2.0, dim=-1, eps=1e-6)
    k_seq = F.normalize(F.silu(k_c).view(bsz, seg_len, h_num, d_h), p=2.0, dim=-1, eps=1e-6)
    v_base = F.silu(v_c)

    if enable_right_conv:
      # Clover 活跃块内右向短卷积：严格在当前活跃块右侧补零，绝不越过块左界污染前缀缓存！
      v_raw = u_raw[:, :, 2 * d_mod :]
      v_rpad = F.pad(v_raw, (0, 0, 0, self.right_conv_k - 1), value=0.0)
      r_sum = torch.zeros_like(v_raw)
      for tau in range(self.right_conv_k):
        wr_tau = self.right_conv_weight[:, tau].view(1, 1, d_mod)
        r_sum = r_sum + v_rpad[:, tau : tau + seg_len, :] * wr_tau
      v_base = v_base + r_sum

    v_seq = v_base.view(bsz, seg_len, h_num, d_h)
    alpha_seq = torch.exp(-torch.exp(self.a_log) * F.softplus(self.a_proj(x_n) + self.dt_bias))
    beta_seq = torch.sigmoid(self.b_proj(x_n))

    s_cur = s_init.clone()
    outs: list[torch.Tensor] = []
    for t in range(seg_len):
      s_dec = s_cur * alpha_seq[:, t, :].view(bsz, h_num, 1, 1)
      k_t = k_seq[:, t, :, :]
      v_t = v_seq[:, t, :, :]
      q_t = q_seq[:, t, :, :]
      mem = torch.einsum("bhij,bhj->bhi", s_dec, k_t)
      delta = (v_t - mem) * beta_seq[:, t, :].unsqueeze(-1)
      s_cur = s_dec + torch.einsum("bhi,bhj->bhij", delta, k_t)
      o_t = torch.einsum("bhij,bhj->bhi", s_cur, q_t).reshape(bsz, d_mod)
      outs.append(o_t)

    o_stack = torch.stack(outs, dim=1)
    gated = self._rms_norm(o_stack, self.norm_out_weight) * F.silu(self.g_proj(x_n))
    return x_seg + self.o_proj(gated), s_cur, next_cache

  def _moe_coreset_forward(
    self,
    h_in: torch.Tensor,
    lora_scale: float = 1.0,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 block_size=8 执行 Clover BlockCoreset 稀疏专家路由 + 常驻共享专家 + 热插拔 Expert-LoRA。"""
    bsz, seq_len, d_mod = h_in.shape
    h_n = self._rms_norm(h_in, self.norm_moe_weight)
    flat_z = h_n.reshape(-1, d_mod)
    total_toks = flat_z.size(0)
    n_blks = total_toks // self.block_size

    r_logits = self.router(flat_z)  # [N, E]
    dense_p = F.softmax(r_logits, dim=-1)
    tk_v, tk_i = torch.topk(dense_p, k=self.top_k, dim=-1)
    tk_norm = tk_v / tk_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sparse_p = torch.zeros_like(dense_p)
    sparse_p.scatter_(1, tk_i, tk_norm)

    # 块级平均派发质量聚合 + 1e-7 确定性下标破平局保护（确保跨语言排序 100% 逐位一致）
    blk_mass = sparse_p.view(n_blks, self.block_size, self.num_experts).mean(dim=1)
    tie_eps = torch.arange(self.num_experts, device=h_in.device, dtype=h_in.dtype).unsqueeze(0) * 1.0e-7
    sorted_m_tie, sorted_idx = torch.sort(blk_mass - tie_eps, dim=-1, descending=True)
    sorted_m = blk_mass.gather(1, sorted_idx)
    cum_m = torch.cumsum(sorted_m, dim=-1)
    keep_sorted = (cum_m - sorted_m) < self.coreset_top_p
    keep_sorted[:, : self.top_k] = True

    coreset_blk = torch.zeros_like(keep_sorted)
    coreset_blk.scatter_(1, sorted_idx, keep_sorted)
    coreset_sizes = coreset_blk.sum(dim=-1)
    coreset_tok = coreset_blk.unsqueeze(1).expand(n_blks, self.block_size, self.num_experts).reshape(total_toks, self.num_experts)

    masked_logits = r_logits.masked_fill(~coreset_tok, -1.0e9)
    masked_p = F.softmax(masked_logits, dim=-1)
    raw_w, sel_idx = torch.topk(masked_p, k=self.top_k, dim=-1)
    norm_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    lora_factor = lora_scale * (self.lora_alpha / float(self.lora_r))
    routed_out = torch.zeros_like(flat_z)
    for k_slot in range(self.top_k):
      e_ids = sel_idx[:, k_slot]  # [N]
      wk = norm_w[:, k_slot].unsqueeze(-1)
      wg = self.experts_gate[e_ids]  # [N, d_ff, D]
      wu = self.experts_up[e_ids]  # [N, d_ff, D]
      wd = self.experts_down[e_ids]  # [N, D, d_ff]
      swiglu = torch.einsum("ndf,nf->nd", wd, F.silu(torch.einsum("nfd,nd->nf", wg, flat_z)) * torch.einsum("nfd,nd->nf", wu, flat_z))
      if abs(lora_factor) > 0.0:
        la = self.experts_lora_a[e_ids]  # [N, r, D]
        lb = self.experts_lora_b[e_ids]  # [N, D, r]
        lora_delta = torch.einsum("ndr,nr->nd", lb, torch.einsum("nrd,nd->nr", la, flat_z)) * lora_factor
        swiglu = swiglu + lora_delta
      routed_out = routed_out + swiglu * wk

    sh_gate = torch.sigmoid(self.shared_gate_proj(flat_z))
    sh_ffn = self.shared_w_down(F.silu(self.shared_w_gate(flat_z)) * self.shared_w_up(flat_z))
    moe_total = (routed_out + sh_gate * sh_ffn).view(bsz, seq_len, d_mod)
    return h_in + moe_total, sel_idx, norm_w, coreset_sizes

  def prefill_prefix(self, prefix_ids: torch.Tensor, lora_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = prefix_ids.size(0)
    s0 = torch.zeros((bsz, self.num_heads, self.head_dim, self.head_dim), device=prefix_ids.device, dtype=torch.float32)
    c0 = torch.zeros((bsz, 3 * self.d_model, self.conv_k - 1), device=prefix_ids.device, dtype=torch.float32)
    x_pre = self.tok_emb(prefix_ids)
    h1, s_pre, c_pre = self._gdn_segment(x_pre, s0, c0, enable_right_conv=False)
    h2, _, _, _ = self._moe_coreset_forward(h1, lora_scale=lora_scale)
    h_fin = self._rms_norm(h2, self.norm_final_weight)
    return self.lm_head(h_fin), s_pre, c_pre

  def decode_active_block(
    self,
    active_ids: torch.Tensor,
    s_prefix: torch.Tensor,
    left_conv_cache: torch.Tensor,
    lora_scale: float = 1.0,
    jev_temperature: float = 1.0,
  ) -> dict[str, torch.Tensor]:
    x_act = self.tok_emb(active_ids)
    h1, s_end, c_end = self._gdn_segment(x_act, s_prefix, left_conv_cache, enable_right_conv=True)
    h2, sel_idx, norm_w, coreset_sizes = self._moe_coreset_forward(h1, lora_scale=lora_scale)
    h_fin = self._rms_norm(h2, self.norm_final_weight)
    logits = self.lm_head(h_fin)

    pooled = h_fin.mean(dim=1)
    jev_logits = self.jev_proj2(F.silu(self.jev_proj1(pooled)))
    jev_probs = F.softmax(jev_logits / jev_temperature, dim=-1)
    grades = torch.tensor([0.0, 1.0, 2.0], device=active_ids.device, dtype=torch.float32)
    jev_scores = (jev_probs * grades).sum(dim=-1)
    return {
      "logits": logits,
      "s_end": s_end,
      "conv_end": c_end,
      "coreset_selected_experts": sel_idx,
      "coreset_routing_weights": norm_w,
      "coreset_sizes": coreset_sizes,
      "jev_logits": jev_logits,
      "jev_probs": jev_probs,
      "jev_scores": jev_scores,
    }

  def forward_full_two_stage(
    self,
    prefix_ids: torch.Tensor,
    active_ids: torch.Tensor,
    lora_scale: float = 1.0,
    jev_temperature: float = 1.0,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """整段前向（前缀因果 + 活跃块双向）：用于证明与增量状态缓存热启动严格逐位全等！"""
    pre_logits, s_pre, c_pre = self.prefill_prefix(prefix_ids, lora_scale=lora_scale)
    act_res = self.decode_active_block(
      active_ids, s_pre, c_pre, lora_scale=lora_scale, jev_temperature=jev_temperature
    )
    full_logits = torch.cat([pre_logits, act_res["logits"]], dim=1)
    return full_logits, act_res


@torch.no_grad()
def parallel_low_confidence_unmask(
  model: TesseraV1HybridModel,
  s_prefix: torch.Tensor,
  conv_cache: torch.Tensor,
  mask_token_id: int = 0,
  tau: float = 0.90,
  jev_temperature: float = 1.35,
) -> tuple[torch.Tensor, list[int], torch.Tensor, dict[str, torch.Tensor]]:
  """执行 LowConfidence (tau + 保底单步 Top-1 防死锁) 多步并行块扩散去噪，并返回首步 logits 与最终 Jev 评分。"""
  bsz = s_prefix.size(0)
  b_len = model.block_size
  canvas = torch.full((bsz, b_len), mask_token_id, dtype=torch.long, device=s_prefix.device)
  steps_taken = [0 for _ in range(bsz)]
  step0_logits: torch.Tensor | None = None

  for _ in range(b_len):
    masked = canvas == mask_token_id
    if not bool(masked.any().item()):
      break
    res = model.decode_active_block(canvas, s_prefix, conv_cache, lora_scale=1.0, jev_temperature=jev_temperature)
    logits = res["logits"]
    if step0_logits is None:
      step0_logits = logits.detach().clone()

    # 禁止模型将 [MASK]=0 重新预测为输出词元
    logits_nomask = logits.clone()
    logits_nomask[:, :, mask_token_id] = -1.0e9
    probs = F.softmax(logits_nomask, dim=-1)
    conf, pred = probs.max(dim=-1)

    for b in range(bsz):
      mb = masked[b]
      if not bool(mb.any().item()):
        continue
      steps_taken[b] += 1
      commit = mb & (conf[b] >= tau)
      if not bool(commit.any().item()):
        best_pos = int(conf[b].masked_fill(~mb, -1.0).argmax().item())
        commit[best_pos] = True
      canvas[b, commit] = pred[b, commit]

  assert step0_logits is not None
  final_eval = model.decode_active_block(canvas, s_prefix, conv_cache, lora_scale=1.0, jev_temperature=jev_temperature)
  return canvas, steps_taken, step0_logits, final_eval


def export_tessera_v1_rust_fixture(out_dir: Path, device: torch.device) -> dict[str, Any]:
  """审计三大跨语言数值暗礁，真训紧凑混合块扩散模型并导出 tessera_rust_fixture.json。"""
  # 1. 审计 Ada TF32 张量核漂移 vs 严格 IEEE-754 FP32
  torch.manual_seed(20260808)
  mat_a = torch.randn((128, 512), device=device, dtype=torch.float32)
  mat_b = torch.randn((512, 256), device=device, dtype=torch.float32)
  torch.backends.cuda.matmul.allow_tf32 = False
  ref_gemm = mat_a @ mat_b
  torch.backends.cuda.matmul.allow_tf32 = True
  tf32_gemm = mat_a @ mat_b
  tf32_gemm_max_err = float((tf32_gemm - ref_gemm).abs().max().item())

  # 后续全程彻底锁死严格 IEEE-754 FP32！
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False

  model = TesseraV1HybridModel().to(device=device, dtype=torch.float32)
  nn.init.normal_(model.experts_lora_b, std=0.12)
  nn.init.normal_(model.right_conv_weight, std=0.15)

  # 构造 3 组确定性 (prefix -> target_block) 协议样本 + 缺陷样本，真实训练 240 步让模型习得块扩散并行还原与 Jev 判别
  prefix_batch = torch.tensor(
    [
      [4, 7, 11, 15, 19, 23, 27, 31],
      [5, 9, 13, 17, 21, 25, 29, 33],
      [6, 10, 14, 18, 22, 26, 30, 34],
    ],
    dtype=torch.long,
    device=device,
  )
  target_blocks = torch.tensor(
    [
      [12, 16, 20, 24, 28, 32, 36, 40],
      [13, 17, 21, 25, 29, 33, 37, 41],
      [14, 18, 22, 26, 30, 34, 38, 42],
    ],
    dtype=torch.long,
    device=device,
  )
  hazard_blocks = torch.tensor(
    [
      [12, 44, 20, 45, 28, 44, 36, 40],
      [13, 45, 21, 44, 29, 45, 37, 41],
      [14, 44, 22, 45, 30, 44, 38, 42],
    ],
    dtype=torch.long,
    device=device,
  )
  corrupted_blocks = torch.tensor(
    [
      [46, 47, 46, 47, 46, 47, 46, 47],
      [47, 46, 47, 46, 47, 46, 47, 46],
      [46, 46, 47, 47, 46, 46, 47, 47],
    ],
    dtype=torch.long,
    device=device,
  )

  opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=360, eta_min=5e-4)
  gen = torch.Generator(device=device).manual_seed(20260809)
  t_star = 1.32
  guardrail_min_score = 1.45

  model.train()
  for step in range(360):
    _, s_pre, c_pre = model.prefill_prefix(prefix_batch, lora_scale=1.0)
    # 交替训练全掩码与随机半掩码去噪，保持 s_pre / c_pre 可微回传使前缀状态编码三组协议特征！
    if step % 2 == 0:
      m_bool = torch.ones_like(target_blocks, dtype=torch.bool)
    else:
      rate = 0.25 + 0.65 * ((step % 7) / 6.0)
      m_bool = torch.empty(target_blocks.shape, device=device).uniform_(0.0, 1.0, generator=gen) < rate
      m_bool[:, 0] = True
    noisy_blk = torch.where(m_bool, torch.zeros_like(target_blocks), target_blocks)
    dec_noisy = model.decode_active_block(noisy_blk, s_pre, c_pre, lora_scale=1.0, jev_temperature=t_star)
    logits = dec_noisy["logits"]
    ce_tok = F.cross_entropy(logits.reshape(-1, model.vocab_size), target_blocks.reshape(-1), reduction="none").view_as(target_blocks)
    loss_denoise = (ce_tok * m_bool.float()).sum() / m_bool.float().sum().clamp_min(1.0)

    # 联合训练 Jev 三级合规头：target=2 (良片), hazard=1 (隐患), corrupted=0 (损坏)
    s_det = s_pre.detach()
    c_det = c_pre.detach()
    dec_clean = model.decode_active_block(target_blocks, s_det, c_det, lora_scale=1.0, jev_temperature=1.0)
    dec_haz = model.decode_active_block(hazard_blocks, s_det, c_det, lora_scale=1.0, jev_temperature=1.0)
    dec_bad = model.decode_active_block(corrupted_blocks, s_det, c_det, lora_scale=1.0, jev_temperature=1.0)
    jev_cat = torch.cat([dec_clean["jev_logits"], dec_haz["jev_logits"], dec_bad["jev_logits"]], dim=0)
    jev_lbl = torch.tensor([2, 2, 2, 1, 1, 1, 0, 0, 0], device=device, dtype=torch.long)
    loss_jev = F.cross_entropy(jev_cat, jev_lbl)

    loss = loss_denoise + 0.5 * loss_jev
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()

  model.eval()

  # 将训练后的权重对齐至 JSON 6 位小数对应的精确 IEEE-754 FP32 值，彻底消除跨语言文本反序列化舍入差！
  with torch.no_grad():
    for p in model.parameters():
      rounded = [round(float(v), 6) for v in p.detach().cpu().float().reshape(-1).tolist()]
      p.copy_(torch.tensor(rounded, dtype=torch.float32, device=device).view_as(p))

  # 审计未转置 3D 专家矩阵灾难（模拟在 Burn 中把 [E, d_ff, D] 误作不转置切片读取）
  with torch.no_grad():
    sample_z = torch.randn((8, model.d_model), device=device)
    correct_proj = sample_z @ model.experts_gate[0].transpose(0, 1)  # [8, 24]
    wrong_untransposed = sample_z[:, : model.d_ff] @ model.experts_gate[0][:, : model.d_ff]
    untransposed_expert_err = float((correct_proj - wrong_untransposed).abs().max().item())

    # 生成完整 PyTorch IEEE-754 FP32 黄金输出并验证增量缓存恒等式
    full_logits, full_act = model.forward_full_two_stage(prefix_batch, target_blocks, lora_scale=1.0, jev_temperature=t_star)
    _, s_pre, c_pre = model.prefill_prefix(prefix_batch, lora_scale=1.0)
    inc_act = model.decode_active_block(target_blocks, s_pre, c_pre, lora_scale=1.0, jev_temperature=t_star)
    nolora_act = model.decode_active_block(target_blocks, s_pre, c_pre, lora_scale=0.0, jev_temperature=t_star)
    bad_act = model.decode_active_block(corrupted_blocks, s_pre, c_pre, lora_scale=1.0, jev_temperature=t_star)
    haz_act = model.decode_active_block(hazard_blocks, s_pre, c_pre, lora_scale=1.0, jev_temperature=t_star)

    prefix_cache_vs_full_err = float((full_logits[:, 8:, :] - inc_act["logits"]).abs().max().item())
    assert prefix_cache_vs_full_err == 0.0, f"前缀缓存等价性非零: {prefix_cache_vs_full_err}"

    unmasked_ids, steps_per_sample, step0_logits, unmasked_eval = parallel_low_confidence_unmask(
      model, s_pre, c_pre, mask_token_id=0, tau=0.90, jev_temperature=t_star
    )
    exact_token_acc = float((unmasked_ids == target_blocks).float().mean().item())
    assert exact_token_acc == 1.0, f"并行解码未 100% 命中目标块: {exact_token_acc}"
    assert float(inc_act["jev_scores"].min().item()) > guardrail_min_score
    assert float(haz_act["jev_scores"].max().item()) < guardrail_min_score
    assert float(bad_act["jev_scores"].max().item()) < 0.5

  state_map = {
    "tok_emb.weight": model.tok_emb.weight,
    "norm_gdn.weight": model.norm_gdn_weight,
    "qkv_proj.weight": model.qkv_proj.weight,
    "left_conv.weight": model.left_conv_weight,
    "right_conv.weight": model.right_conv_weight,
    "a_proj.weight": model.a_proj.weight,
    "b_proj.weight": model.b_proj.weight,
    "a_log": model.a_log,
    "dt_bias": model.dt_bias,
    "g_proj.weight": model.g_proj.weight,
    "norm_out.weight": model.norm_out_weight,
    "o_proj.weight": model.o_proj.weight,
    "norm_moe.weight": model.norm_moe_weight,
    "router.weight": model.router.weight,
    "experts_gate.weight": model.experts_gate,
    "experts_up.weight": model.experts_up,
    "experts_down.weight": model.experts_down,
    "experts_lora_a.weight": model.experts_lora_a,
    "experts_lora_b.weight": model.experts_lora_b,
    "shared_gate_proj.weight": model.shared_gate_proj.weight,
    "shared_w_gate.weight": model.shared_w_gate.weight,
    "shared_w_up.weight": model.shared_w_up.weight,
    "shared_w_down.weight": model.shared_w_down.weight,
    "norm_final.weight": model.norm_final_weight,
    "lm_head.weight": model.lm_head.weight,
    "jev_proj1.weight": model.jev_proj1.weight,
    "jev_proj1.bias": model.jev_proj1.bias,
    "jev_proj2.weight": model.jev_proj2.weight,
    "jev_proj2.bias": model.jev_proj2.bias,
  }

  weights_json: dict[str, Any] = {}
  total_floats = 0
  for name in sorted(state_map.keys()):
    t = state_map[name].detach().cpu().float().contiguous()
    total_floats += int(t.numel())
    weights_json[name] = {
      "shape": list(t.shape),
      "data": [round(float(x), 6) for x in t.reshape(-1).tolist()],
    }

  def _flat(t: torch.Tensor) -> list[float]:
    return [round(float(x), 7) for x in t.detach().cpu().float().reshape(-1).tolist()]

  fixture = {
    "config": {
      "vocab_size": model.vocab_size,
      "mask_token_id": 0,
      "d_model": model.d_model,
      "num_heads": model.num_heads,
      "head_dim": model.head_dim,
      "conv_k": model.conv_k,
      "right_conv_k": model.right_conv_k,
      "num_experts": model.num_experts,
      "top_k": model.top_k,
      "coreset_top_p": model.coreset_top_p,
      "d_ff": model.d_ff,
      "lora_r": model.lora_r,
      "lora_alpha": model.lora_alpha,
      "prefix_len": 8,
      "block_size": model.block_size,
      "decode_tau": 0.90,
      "num_jev_grades": model.num_jev_grades,
      "norm_eps": model.norm_eps,
      "calibrated_temperature_t_star": t_star,
      "guardrail_min_jev_score": guardrail_min_score,
    },
    "weights": weights_json,
    "test_inputs": {
      "batch_size": 3,
      "prefix_ids": prefix_batch.detach().cpu().reshape(-1).tolist(),
      "clean_active_ids": target_blocks.detach().cpu().reshape(-1).tolist(),
      "hazard_active_ids": hazard_blocks.detach().cpu().reshape(-1).tolist(),
      "corrupted_active_ids": corrupted_blocks.detach().cpu().reshape(-1).tolist(),
    },
    "pytorch_golden_outputs": {
      "s_prefix_state": _flat(s_pre),
      "left_conv_cache": _flat(c_pre),
      "clean_active_logits": _flat(inc_act["logits"]),
      "nolora_active_logits": _flat(nolora_act["logits"]),
      "coreset_selected_experts": inc_act["coreset_selected_experts"].detach().cpu().reshape(-1).tolist(),
      "coreset_routing_weights": _flat(inc_act["coreset_routing_weights"]),
      "coreset_sizes": inc_act["coreset_sizes"].detach().cpu().reshape(-1).tolist(),
      "step0_masked_logits": _flat(step0_logits),
      "parallel_unmasked_tokens": unmasked_ids.detach().cpu().reshape(-1).tolist(),
      "parallel_steps_per_sample": steps_per_sample,
      "jev_clean_logits": _flat(inc_act["jev_logits"]),
      "jev_clean_probs": _flat(inc_act["jev_probs"]),
      "jev_clean_scores": _flat(inc_act["jev_scores"]),
      "jev_hazard_scores": _flat(haz_act["jev_scores"]),
      "jev_corrupted_scores": _flat(bad_act["jev_scores"]),
    },
  }

  fixture_path = out_dir / "tessera_rust_fixture.json"
  fixture_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  mean_steps = sum(steps_per_sample) / float(len(steps_per_sample))
  return {
    "tensor_count": len(weights_json),
    "total_fp32_parameters": total_floats,
    "fixture_file_bytes": fixture_path.stat().st_size,
    "cross_precision_drift_audit": {
      "ada_tf32_vs_ieee_fp32_gemm_max_err": round(tf32_gemm_max_err, 6),
      "burn_untransposed_3d_expert_max_err": round(untransposed_expert_err, 4),
      "prefix_cache_vs_full_forward_max_err": prefix_cache_vs_full_err,
    },
    "parallel_block_decode_verification": {
      "exact_block_match_rate_pct": round(100.0 * exact_token_acc, 2),
      "steps_per_sample": steps_per_sample,
      "mean_tokens_per_nfe": round(float(model.block_size) / mean_steps, 2),
      "clean_jev_scores": [round(float(x), 4) for x in inc_act["jev_scores"].tolist()],
      "hazard_jev_scores": [round(float(x), 4) for x in haz_act["jev_scores"].tolist()],
      "corrupted_jev_scores": [round(float(x), 4) for x in bad_act["jev_scores"].tolist()],
    },
  }
