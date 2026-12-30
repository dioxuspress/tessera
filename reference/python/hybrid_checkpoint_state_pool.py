"""第 08 章核心模块 01：混合递推状态 + Paged KV 内存池（Periodic Checkpointing + Copy-on-Write Radix Arena）实测。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaNetHybridBlock(nn.Module):
  """真实 GPU 混合序列块：含 Gated DeltaNet 不可逆递推状态矩阵 S_t 与标准因果全注意力 Paged KV 接口。"""

  def __init__(self, d_model: int = 256, num_heads: int = 4, conv_k: int = 3) -> None:
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.head_dim = d_model // num_heads
    self.conv_k = conv_k

    # Gated DeltaNet 参数
    self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
    self.conv_weight = nn.Parameter(torch.randn(3 * d_model, conv_k) * (1.0 / math.sqrt(conv_k)))
    self.a_proj = nn.Linear(d_model, num_heads, bias=False)
    self.b_proj = nn.Linear(d_model, num_heads, bias=False)
    self.a_log = nn.Parameter(torch.linspace(-1.5, -0.5, num_heads))
    self.dt_bias = nn.Parameter(torch.full((num_heads,), -1.0))
    self.o_proj = nn.Linear(d_model, d_model, bias=False)

    # 全注意力层参数（代表 3:1 混合架构中的每第 4 层全注意力层）
    self.attn_q = nn.Linear(d_model, d_model, bias=False)
    self.attn_k = nn.Linear(d_model, d_model, bias=False)
    self.attn_v = nn.Linear(d_model, d_model, bias=False)
    self.attn_o = nn.Linear(d_model, d_model, bias=False)

  @torch.no_grad()
  def step_tokens(
    self,
    x_seq: torch.Tensor,
    s_state: torch.Tensor,
    conv_cache: torch.Tensor,
    kv_history: tuple[torch.Tensor, torch.Tensor] | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """从给定 (s_state, conv_cache, kv_history) 推进任意长度 L 的词元流，返回新激活与更新后的混合状态。

    x_seq: [L, D], s_state: [H, d_h, d_h], conv_cache: [3D, k-1]
    """
    seq_len = x_seq.size(0)
    h_num = self.num_heads
    d_h = self.head_dim

    u_raw = self.qkv_proj(x_seq)  # [L, 3D]
    u_cat = torch.cat([conv_cache.transpose(0, 1), u_raw], dim=0)  # [k-1 + L, 3D]
    new_conv_cache = u_cat[-(self.conv_k - 1) :, :].transpose(0, 1).contiguous()

    # 精确因果深度卷积
    u_conv = torch.zeros_like(u_raw)
    for tau in range(self.conv_k):
      w_tau = self.conv_weight[:, tau].unsqueeze(0)
      u_conv = u_conv + u_cat[tau : tau + seq_len, :] * w_tau

    q_all, k_all, v_all = u_conv.chunk(3, dim=-1)
    q_all = F.normalize(F.silu(q_all).view(seq_len, h_num, d_h).float(), p=2.0, dim=-1, eps=1e-6)
    k_all = F.normalize(F.silu(k_all).view(seq_len, h_num, d_h).float(), p=2.0, dim=-1, eps=1e-6)
    v_all = F.silu(v_all).view(seq_len, h_num, d_h).float()

    alpha_all = torch.exp(-torch.exp(self.a_log.float()) * F.softplus(self.a_proj(x_seq).float() + self.dt_bias.float()))
    beta_all = torch.sigmoid(self.b_proj(x_seq).float())

    s_cur = s_state.float().clone()
    gdn_outs: list[torch.Tensor] = []
    for t in range(seq_len):
      s_dec = s_cur * alpha_all[t].view(h_num, 1, 1)
      k_t = k_all[t]  # [H, d_h]
      v_t = v_all[t]  # [H, d_h]
      q_t = q_all[t]  # [H, d_h]
      mem = torch.einsum("hij,hj->hi", s_dec, k_t)
      delta = (v_t - mem) * beta_all[t].unsqueeze(-1)
      s_cur = s_dec + torch.einsum("hi,hj->hij", delta, k_t)
      o_t = torch.einsum("hij,hj->hi", s_cur, q_t).reshape(self.d_model)
      gdn_outs.append(o_t)

    h_mid = x_seq + self.o_proj(torch.stack(gdn_outs, dim=0).to(x_seq.dtype))

    # 全注意力层追加 KV 并执行因果注意力
    q_a = self.attn_q(h_mid).view(seq_len, h_num, d_h).transpose(0, 1)  # [H, L, d_h]
    k_new = self.attn_k(h_mid).view(seq_len, h_num, d_h).transpose(0, 1)
    v_new = self.attn_v(h_mid).view(seq_len, h_num, d_h).transpose(0, 1)
    if kv_history is not None and kv_history[0].size(1) > 0:
      k_cat = torch.cat([kv_history[0], k_new], dim=1)
      v_cat = torch.cat([kv_history[1], v_new], dim=1)
    else:
      k_cat, v_cat = k_new, v_new

    hist_len = k_cat.size(1) - seq_len
    scores = torch.matmul(q_a.float(), k_cat.float().transpose(-1, -2)) / math.sqrt(float(d_h))
    q_pos = torch.arange(hist_len, hist_len + seq_len, device=x_seq.device).unsqueeze(1)
    k_pos = torch.arange(k_cat.size(1), device=x_seq.device).unsqueeze(0)
    scores.masked_fill_(k_pos > q_pos, -1.0e9)
    attn_probs = F.softmax(scores, dim=-1).to(x_seq.dtype)
    attn_out = torch.matmul(attn_probs, v_cat).transpose(0, 1).contiguous().view(seq_len, self.d_model)
    y_out = h_mid + self.attn_o(attn_out)
    return y_out, s_cur, new_conv_cache, (k_cat, v_cat)


@dataclass
class CowRecurrentSlot:
  """写时复制（Copy-on-Write）线性递推状态槽：多路会话共享同一前缀快照时 ref_count > 1，仅在写入时克隆物理显存。"""

  slot_id: int
  token_pos: int
  s_state: torch.Tensor
  conv_cache: torch.Tensor
  ref_count: int = 1


@dataclass
class SessionHybridHandle:
  session_id: str
  tokens: list[int] = field(default_factory=list)
  live_s: torch.Tensor | None = None
  live_conv: torch.Tensor | None = None
  checkpoints: dict[int, int] = field(default_factory=dict)  # pos -> slot_id
  paged_k_blocks: list[torch.Tensor] = field(default_factory=list)
  paged_v_blocks: list[torch.Tensor] = field(default_factory=list)


class HybridRadixStatePool:
  """75 行核心原语：统一管理不可逆 Gated DeltaNet 递推矩阵（周期检查点 + CoW 引用计数）与 Paged KV 块的混合内存池。

  为什么混合架构不能直接照搬纯全注意力 RadixAttention？
  全注意力 KV 按词元追加，投机回滚只需回退长度指针；但 Gated DeltaNet 原地覆写 S_t，当遗忘门 alpha_t -> 0 或 beta_t = 1 时不可求逆！
  若每词元存快照，显存膨胀 64 倍；若只存末态，每次投机拒绝或多轮分支都要从第 0 词重算。
  解法：按块对齐间隔 Delta=64 写入 CoW 检查点槽位，任意偏移 p 回滚只需定位 c = (p // Delta) * Delta 并重放 < Delta 词元！
  """

  def __init__(
    self,
    block_model: GatedDeltaNetHybridBlock,
    vocab_emb: nn.Embedding,
    checkpoint_interval: int = 64,
    page_size: int = 16,
  ) -> None:
    self.model = block_model
    self.emb = vocab_emb
    self.delta = checkpoint_interval
    self.page_size = page_size
    self.device = vocab_emb.weight.device
    self.cow_arena: dict[int, CowRecurrentSlot] = {}
    self.radix_prefix_index: dict[tuple[int, ...], tuple[int, list[torch.Tensor], list[torch.Tensor]]] = {}
    self.sessions: dict[str, SessionHybridHandle] = {}
    self._next_slot_id = 1

  def _alloc_cow_slot(self, pos: int, s_state: torch.Tensor, conv_cache: torch.Tensor) -> int:
    sid = self._next_slot_id
    self._next_slot_id += 1
    self.cow_arena[sid] = CowRecurrentSlot(
      slot_id=sid,
      token_pos=pos,
      s_state=s_state.detach().clone(),
      conv_cache=conv_cache.detach().clone(),
      ref_count=1,
    )
    return sid

  def create_or_fork_session(self, session_id: str, prefix_tokens: list[int]) -> tuple[int, int]:
    """创建新会话：自动在 Radix 前缀索引中查找最长对齐检查点，零拷贝复用 CoW 递推槽位与只读 Paged KV 页！"""
    h_num, d_h = self.model.num_heads, self.model.head_dim
    d_mod, conv_k = self.model.d_model, self.model.conv_k
    best_c = 0
    matched_slot: int | None = None
    shared_k_pages: list[torch.Tensor] = []
    shared_v_pages: list[torch.Tensor] = []

    max_aligned = (len(prefix_tokens) // self.delta) * self.delta
    for c in range(max_aligned, 0, -self.delta):
      key = tuple(prefix_tokens[:c])
      if key in self.radix_prefix_index:
        best_c, matched_slot, shared_k_pages, shared_v_pages = (
          c,
          self.radix_prefix_index[key][0],
          list(self.radix_prefix_index[key][1]),
          list(self.radix_prefix_index[key][2]),
        )
        self.cow_arena[matched_slot].ref_count += 1
        break

    handle = SessionHybridHandle(session_id=session_id)
    if matched_slot is not None:
      slot = self.cow_arena[matched_slot]
      # CoW 读共享：初始化 live 状态时克隆当前会话私有工作副本，原快照槽位保持只读零篡改
      handle.live_s = slot.s_state.clone()
      handle.live_conv = slot.conv_cache.clone()
      handle.tokens = list(prefix_tokens[:best_c])
      handle.checkpoints[best_c] = matched_slot
      handle.paged_k_blocks = shared_k_pages
      handle.paged_v_blocks = shared_v_pages
    else:
      zero_s = torch.zeros((h_num, d_h, d_h), device=self.device, dtype=torch.float32)
      zero_c = torch.zeros((3 * d_mod, conv_k - 1), device=self.device, dtype=self.emb.weight.dtype)
      sid0 = self._alloc_cow_slot(0, zero_s, zero_c)
      handle.live_s = zero_s.clone()
      handle.live_conv = zero_c.clone()
      handle.checkpoints[0] = sid0

    self.sessions[session_id] = handle
    replayed = len(prefix_tokens) - best_c
    if replayed > 0:
      self.append_tokens(session_id, prefix_tokens[best_c:])
    return best_c, replayed

  def _gather_kv(self, handle: SessionHybridHandle, upto_len: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if upto_len == 0 or not handle.paged_k_blocks:
      return None
    k_cat = torch.cat(handle.paged_k_blocks, dim=1)[:, :upto_len, :]
    v_cat = torch.cat(handle.paged_v_blocks, dim=1)[:, :upto_len, :]
    return k_cat, v_cat

  def _store_kv(self, handle: SessionHybridHandle, k_full: torch.Tensor, v_full: torch.Tensor, shared_prefix_pages: int) -> None:
    total_len = k_full.size(1)
    num_pages = (total_len + self.page_size - 1) // self.page_size
    new_k_pages = list(handle.paged_k_blocks[:shared_prefix_pages])
    new_v_pages = list(handle.paged_v_blocks[:shared_prefix_pages])
    for p in range(shared_prefix_pages, num_pages):
      st = p * self.page_size
      ed = min(total_len, st + self.page_size)
      new_k_pages.append(k_full[:, st:ed, :].contiguous())
      new_v_pages.append(v_full[:, st:ed, :].contiguous())
    handle.paged_k_blocks = new_k_pages
    handle.paged_v_blocks = new_v_pages

  def append_tokens(self, session_id: str, new_tokens: list[int]) -> torch.Tensor:
    """推进新词元并在跨越每个 Delta=64 边界时自动登记 CoW 递推状态检查点与 Radix 索引。"""
    handle = self.sessions[session_id]
    assert handle.live_s is not None and handle.live_conv is not None
    outputs: list[torch.Tensor] = []
    idx = 0
    while idx < len(new_tokens):
      cur_pos = len(handle.tokens)
      next_boundary = ((cur_pos // self.delta) + 1) * self.delta
      step_n = min(len(new_tokens) - idx, next_boundary - cur_pos)
      chunk_toks = new_tokens[idx : idx + step_n]
      x_chunk = self.emb(torch.tensor(chunk_toks, dtype=torch.long, device=self.device))
      kv_hist = self._gather_kv(handle, cur_pos)
      shared_pages = cur_pos // self.page_size

      y_chunk, s_next, c_next, (k_full, v_full) = self.model.step_tokens(
        x_chunk, handle.live_s, handle.live_conv, kv_hist
      )
      handle.live_s = s_next
      handle.live_conv = c_next
      handle.tokens.extend(chunk_toks)
      self._store_kv(handle, k_full, v_full, shared_pages)
      outputs.append(y_chunk)

      new_pos = len(handle.tokens)
      if new_pos % self.delta == 0:
        sid = self._alloc_cow_slot(new_pos, handle.live_s, handle.live_conv)
        handle.checkpoints[new_pos] = sid
        prefix_key = tuple(handle.tokens[:new_pos])
        if prefix_key not in self.radix_prefix_index:
          n_pages = new_pos // self.page_size
          self.radix_prefix_index[prefix_key] = (
            sid,
            list(handle.paged_k_blocks[:n_pages]),
            list(handle.paged_v_blocks[:n_pages]),
          )
      idx += step_n
    return torch.cat(outputs, dim=0)

  def rollback_speculative(self, session_id: str, target_pos: int) -> int:
    """投机拒绝或块重采样回滚：跳回 <= target_pos 的最近 CoW 检查点并重放极短尾段 (< Delta 词元)！"""
    handle = self.sessions[session_id]
    if target_pos > len(handle.tokens):
      raise ValueError("回滚目标位置超出当前序列长度！")
    ckpt_pos = max(c for c in handle.checkpoints if c <= target_pos)
    for c_drop in [c for c in list(handle.checkpoints.keys()) if c > target_pos]:
      sid_drop = handle.checkpoints.pop(c_drop)
      self.cow_arena[sid_drop].ref_count -= 1
      if self.cow_arena[sid_drop].ref_count <= 0:
        del self.cow_arena[sid_drop]

    slot = self.cow_arena[handle.checkpoints[ckpt_pos]]
    handle.live_s = slot.s_state.clone()
    handle.live_conv = slot.conv_cache.clone()
    tail_tokens = list(handle.tokens[ckpt_pos:target_pos])
    handle.tokens = list(handle.tokens[:ckpt_pos])
    keep_pages = (ckpt_pos + self.page_size - 1) // self.page_size
    handle.paged_k_blocks = handle.paged_k_blocks[:keep_pages]
    handle.paged_v_blocks = handle.paged_v_blocks[:keep_pages]

    if tail_tokens:
      self.append_tokens(session_id, tail_tokens)
    return len(tail_tokens)

  def total_recurrent_pool_bytes(self) -> int:
    total = 0
    for slot in self.cow_arena.values():
      total += slot.s_state.numel() * slot.s_state.element_size()
      total += slot.conv_cache.numel() * slot.conv_cache.element_size()
    return total


def run_hybrid_state_pool_benchmark(device: torch.device) -> dict[str, Any]:
  """在云端 L4 上核验：
  1. 任意非对齐位置投机回滚与 CoW 多路分支 vs 从第 0 词全量重算的严格零漂移等价性；
  2. 16 并发多轮 Agent 会话（共享系统前缀 + 投机回滚）下的显存节省比与回滚延迟提速比；
  3. Clover-35B-A3B（30 层 GDN + 10 层 Full-Attn）在 16K 上下文下的精确混合内存池账本。
  """
  prev_tf32 = torch.backends.cuda.matmul.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = False
  try:
    torch.manual_seed(20260801)
    d_model = 256
    vocab_size = 512
    emb = nn.Embedding(vocab_size, d_model, device=device, dtype=torch.float32)
    block = GatedDeltaNetHybridBlock(d_model=d_model, num_heads=4, conv_k=3).to(device=device, dtype=torch.float32)
    pool = HybridRadixStatePool(block, emb, checkpoint_interval=64, page_size=16)

    # 1. 严格数学不变量校验：分支隔离 + 非对齐位置回滚 (280 -> 213) + 续写 32 词元 == 全量重算 (0..245)
    gen = torch.Generator(device="cpu").manual_seed(20260802)
    base_seq = torch.randint(1, vocab_size, (256,), generator=gen).tolist()
    draft_24 = torch.randint(1, vocab_size, (24,), generator=gen).tolist()
    accepted_continuation = torch.randint(1, vocab_size, (32,), generator=gen).tolist()

    pool.create_or_fork_session("sess_main", base_seq)
    # 在 pos=192 分叉子会话 sess_branch，检验主会话回滚与写入绝不污染共享 CoW 快照
    hit_c, branch_replay = pool.create_or_fork_session("sess_branch", base_seq[:192])
    branch_s_before = pool.sessions["sess_branch"].live_s.detach().clone()

    # 主会话投机推进到 280，随后裁判拒绝最后 67 个草稿词，强制回滚至非对齐位置 213（最近检查点 c=192，仅重放 21 词！）
    pool.append_tokens("sess_main", draft_24)
    replayed_count = pool.rollback_speculative("sess_main", target_pos=213)
    y_after_rollback = pool.append_tokens("sess_main", accepted_continuation)
    s_rolled = pool.sessions["sess_main"].live_s.detach().clone()
    branch_cow_mutation_err = float((pool.sessions["sess_branch"].live_s - branch_s_before).abs().max().item())

    # 对照基准：从第 0 词全量一步重算完整有效序列 base_seq[:213] + accepted_continuation
    gold_tokens = base_seq[:213] + accepted_continuation
    x_gold = emb(torch.tensor(gold_tokens, dtype=torch.long, device=device))
    zero_s = torch.zeros((4, 64, 64), device=device, dtype=torch.float32)
    zero_c = torch.zeros((3 * d_model, 2), device=device, dtype=torch.float32)
    y_gold, s_gold, _, _ = block.step_tokens(x_gold, zero_s, zero_c, None)

    rollback_state_max_err = float((s_rolled - s_gold).abs().max().item())
    rollback_output_max_err = float((y_after_rollback - y_gold[-32:]).abs().max().item())
    assert hit_c == 192 and branch_replay == 0
    assert replayed_count == 21
    assert branch_cow_mutation_err == 0.0, f"CoW 隔离被破坏: {branch_cow_mutation_err}"
    assert rollback_state_max_err < 1e-5, f"回滚状态漂移超标: {rollback_state_max_err}"
    assert rollback_output_max_err < 1e-5, f"回滚输出漂移超标: {rollback_output_max_err}"
  finally:
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

  # 2. L4 真实 16 并发多轮会话延迟与显存压测（每会话 1,536 词共享系统仓库前缀 + 512 词私有对话 = 2,048 词，执行 16 次投机回滚）
  bench_emb = nn.Embedding(vocab_size, d_model, device=device, dtype=torch.bfloat16)
  bench_blk = GatedDeltaNetHybridBlock(d_model=d_model, num_heads=4, conv_k=3).to(device=device, dtype=torch.bfloat16)
  bench_pool = HybridRadixStatePool(bench_blk, bench_emb, checkpoint_interval=64, page_size=16)

  shared_sys = torch.randint(1, vocab_size, (1536,), generator=gen).tolist()
  num_sessions = 16
  for s_idx in range(num_sessions):
    priv = torch.randint(1, vocab_size, (512,), generator=gen).tolist()
    bench_pool.create_or_fork_session(f"agent_{s_idx}", shared_sys + priv)

  # 预热
  _ = bench_pool.rollback_speculative("agent_0", target_pos=2030)
  _ = bench_pool.append_tokens("agent_0", shared_sys[:18])
  torch.cuda.synchronize(device)

  # 实测 A：HybridRadixStatePool (Delta=64 CoW) 16 路非对齐投机回滚恢复延迟 (pos 2048 -> 2029，每路仅重放 45 词)
  t0 = time.perf_counter()
  for s_idx in range(num_sessions):
    bench_pool.rollback_speculative(f"agent_{s_idx}", target_pos=2029)
  torch.cuda.synchronize(device)
  cow_rollback_16sess_ms = (time.perf_counter() - t0) * 1000.0

  # 实测 B：仅保留末态时从 Token 0 全量重算 16 路 2,029 词元的恢复延迟
  zero_s_bf = torch.zeros((4, 64, 64), device=device, dtype=torch.float32)
  zero_c_bf = torch.zeros((3 * d_model, 2), device=device, dtype=torch.bfloat16)
  t1 = time.perf_counter()
  for s_idx in range(num_sessions):
    toks = bench_pool.sessions[f"agent_{s_idx}"].tokens
    x_full = bench_emb(torch.tensor(toks, dtype=torch.long, device=device))
    _ = bench_blk.step_tokens(x_full, zero_s_bf, zero_c_bf, None)
  torch.cuda.synchronize(device)
  recompute_from_zero_16sess_ms = (time.perf_counter() - t1) * 1000.0

  cow_recurrent_bytes = bench_pool.total_recurrent_pool_bytes()
  single_slot_bytes = (4 * 64 * 64 * 4) + (3 * d_model * 2 * 2)
  naive_per_token_16sess_bytes = num_sessions * 2048 * single_slot_bytes

  # 3. 旗舰整机精确投影：Clover-35B-A3B（30 层 GDN [H=16, dv=128, dk=128 FP32] + 10 层 GQA [H_kv=4, dh=128 BF16]）
  # 16 并发会话 × 16,384 上下文（其中 12,288 为多轮/仓库级 Radix 共享前缀，4,096 为会话私有后缀）
  clover_gdn_layers = 30
  clover_attn_layers = 10
  clover_single_gdn_state_bytes = clover_gdn_layers * 16 * 128 * 128 * 4  # 31.457 MB / snapshot
  clover_per_tok_attn_kv_bytes = clover_attn_layers * 2 * 4 * 128 * 2  # 20,480 B / token

  clover_naive_per_tok_gib = (num_sessions * 16384 * clover_single_gdn_state_bytes) / float(1024**3)
  # Delta=64 CoW + Radix 共享：12,288 共享前缀仅存 192 个共享槽，16 路 4,096 私有后缀存 16*64=1,024 个槽 + 16 个活跃槽
  clover_cow_slots = (12288 // 64) + num_sessions * (4096 // 64) + num_sessions
  clover_cow_gdn_gib = (clover_cow_slots * clover_single_gdn_state_bytes) / float(1024**3)
  clover_radix_kv_tokens = 12288 + num_sessions * 4096
  clover_radix_kv_gib = (clover_radix_kv_tokens * clover_per_tok_attn_kv_bytes) / float(1024**3)
  pure_40layer_full_attn_no_radix_gib = (
    num_sessions * 16384 * (40 * 2 * 4 * 128 * 2)
  ) / float(1024**3)

  return {
    "mathematical_rollback_invariants": {
      "checkpoint_interval_delta": 64,
      "page_size": 16,
      "radix_fork_hit_pos": hit_c,
      "arbitrary_rollback_target_pos": 213,
      "tokens_replayed_from_nearest_checkpoint": replayed_count,
      "branch_cow_isolation_mutation_err": branch_cow_mutation_err,
      "fp32_rollback_state_max_abs_err": round(rollback_state_max_err, 9),
      "fp32_rollback_output_max_abs_err": round(rollback_output_max_err, 9),
    },
    "l4_16session_2048ctx_benchmark": {
      "num_concurrent_sessions": num_sessions,
      "shared_system_prefix_tokens": 1536,
      "private_turn_tokens": 512,
      "cow_arena_total_slots": len(bench_pool.cow_arena),
      "naive_per_token_recurrent_mib": round(naive_per_token_16sess_bytes / float(1024 * 1024), 2),
      "hybrid_cow_delta64_recurrent_mib": round(cow_recurrent_bytes / float(1024 * 1024), 2),
      "recurrent_memory_saving_pct": round(100.0 * (1.0 - cow_recurrent_bytes / float(naive_per_token_16sess_bytes)), 2),
      "recompute_from_zero_16sess_ms": round(recompute_from_zero_16sess_ms, 2),
      "cow_delta64_rollback_16sess_ms": round(cow_rollback_16sess_ms, 2),
      "rollback_recovery_speedup_x": round(recompute_from_zero_16sess_ms / max(0.01, cow_rollback_16sess_ms), 2),
    },
    "clover_35b_16session_16k_scaling_ledger": {
      "naive_per_token_gdn_snapshots_gib": round(clover_naive_per_tok_gib, 2),
      "pure_40layer_full_attn_unshared_kv_gib": round(pure_40layer_full_attn_no_radix_gib, 2),
      "hybrid_cow_delta64_gdn_pool_gib": round(clover_cow_gdn_gib, 3),
      "hybrid_radix_10layer_paged_kv_gib": round(clover_radix_kv_gib, 3),
      "hybrid_total_pool_gib": round(clover_cow_gdn_gib + clover_radix_kv_gib, 3),
      "saving_vs_naive_per_token_pct": round(
        100.0 * (1.0 - (clover_cow_gdn_gib + clover_radix_kv_gib) / clover_naive_per_tok_gib), 2
      ),
    },
  }
