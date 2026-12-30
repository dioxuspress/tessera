#!/usr/bin/env python3
"""Zero-dependency offline benchmark & verification runner for `tessera` v1.0.0.

Builds `tessera` in debug or release profile, verifies the NVIDIA L4 IEEE-754 FP32 golden
fixture SHA-256 lock and all Candle 0.11 + Burn 0.22.1 Flex + Tokio CoW serving invariants,
captures stripped Release binary size and subsystem microbenchmarks, and optionally writes
`benchmarks/offline_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "benchmarks" / "offline_metrics.json"


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
  return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def get_rustc_version() -> str:
  res = run_cmd(["rustc", "--version"], ROOT)
  return res.stdout.strip() if res.returncode == 0 else "unknown"


def resolve_binary_path(profile: str) -> Path:
  meta = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], ROOT)
  if meta.returncode != 0:
    raise RuntimeError(f"cargo metadata failed: {meta.stderr}")
  target_dir = Path(json.loads(meta.stdout)["target_directory"])
  subdir = "release" if profile == "release" else "debug"
  exe = "tessera.exe" if os.name == "nt" else "tessera"
  return target_dir / subdir / exe


def main() -> int:
  parser = argparse.ArgumentParser(description="Run tessera offline benchmark & parity suite.")
  parser.add_argument(
    "--profile",
    choices=("debug", "release"),
    default="release",
    help="Cargo build profile (default: release).",
  )
  parser.add_argument(
    "--verify-only",
    action="store_true",
    help="Run fast CI verification without updating benchmarks/offline_metrics.json.",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument(
    "--output",
    type=Path,
    default=LEDGER_PATH,
    help="Ledger JSON output path (ignored when --verify-only is set).",
  )
  args = parser.parse_args()

  build_cmd = ["cargo", "build", "-p", "tessera", "--bin", "tessera"]
  if args.profile == "release":
    build_cmd.append("--release")

  t_build = time.monotonic()
  build_res = run_cmd(build_cmd, ROOT)
  build_secs = time.monotonic() - t_build
  if build_res.returncode != 0:
    sys.stderr.write(build_res.stdout)
    sys.stderr.write(build_res.stderr)
    return build_res.returncode

  bin_path = resolve_binary_path(args.profile)
  binary_bytes = bin_path.stat().st_size

  bench_cmd = [str(bin_path), "bench", "--json"]
  if args.verify_only:
    bench_cmd.append("--verify-only")
  if args.iterations is not None:
    bench_cmd.extend(["--iterations", str(args.iterations)])

  t_run = time.monotonic()
  bench_res = run_cmd(bench_cmd, ROOT)
  run_secs = time.monotonic() - t_run
  if bench_res.returncode != 0:
    sys.stderr.write(bench_res.stdout)
    sys.stderr.write(bench_res.stderr)
    return bench_res.returncode

  metrics = json.loads(bench_res.stdout)
  gp = metrics["golden_parity"]
  cp = gp["candle_parity"]
  bp = gp["burn_flex_parity"]
  ts = gp["tokio_serving_audit"]

  assert metrics["all_gates_passed"] is True, "Benchmark gate failed"
  assert gp["fixture_sha256_matches_l4_lock"] is True, "Fixture SHA-256 lock mismatch"
  assert gp["safetensors"]["tensor_count"] == 29
  assert gp["safetensors"]["total_f32_params"] == 32619
  assert gp["candle_prefix_cache_vs_full_err"] == 0.0
  assert gp["burn_prefix_cache_vs_full_err"] == 0.0

  for eng_name, rep in (("candle", cp), ("burn_flex", bp)):
    assert rep["s_prefix_state_max_abs_err"] < 1e-5, f"{eng_name} s_prefix_state drifted"
    assert rep["clean_active_logits_max_abs_err"] < 1e-5, f"{eng_name} clean_active_logits drifted"
    assert rep["nolora_active_logits_max_abs_err"] < 1e-5, f"{eng_name} nolora drifted"
    assert rep["step0_masked_logits_max_abs_err"] < 1e-5, f"{eng_name} step0 drifted"
    assert rep["coreset_exact_index_mismatches"] == 0, f"{eng_name} coreset index mismatch"
    assert rep["parallel_unmask_token_mismatches"] == 0, f"{eng_name} parallel unmask mismatch"
    assert rep["parallel_steps_mismatches"] == 0, f"{eng_name} parallel steps mismatch"
    assert rep["jev_scores_max_abs_err"] < 1e-5, f"{eng_name} jev scores drifted"

  assert ts["cow_prefix_slots_allocated"] == 1
  assert ts["cow_shared_slot_mutation_err"] == 0.0
  assert ts["clean_req_attempts"] == 1
  assert ts["hazard_draft_recovered_attempts"] == 2
  assert ts["corrupted_req_rejected_by_guardrail"] is True
  assert ts["burst_backpressure_dropped_when_full"] is True

  envelope = {
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "profile": args.profile,
    "rustc": get_rustc_version(),
    "platform": f"{platform.system()} {platform.machine()}",
    "cpu_count": os.cpu_count() or 1,
    "binary_bytes": binary_bytes,
    "binary_mib": round(binary_bytes / (1024.0 * 1024.0), 2),
    "build_elapsed_s": round(build_secs, 2),
    "suite_wall_s": round(run_secs, 2),
    "metrics": metrics,
  }

  print(
    f"[tessera-bench:{args.profile}] PASS in {run_secs:.2f}s | "
    f"bin={envelope['binary_mib']} MiB | "
    f"CandleDecode={metrics['candle_decode_batch3_active_block']['mean_us']:.2f}us | "
    f"BurnFlexDecode={metrics['burn_flex_decode_batch3_active_block']['mean_us']:.2f}us | "
    f"Coreset={metrics['coreset_routing_24tok_8exp']['mean_us']:.2f}us | "
    f"Staircase256={metrics['staircase_mask_256x256_verify']['mean_us']:.2f}us | "
    f"CowPool16={metrics['cow_pool_16sess_fork_and_rollback']['mean_us']:.2f}us | "
    f"TokioAudit={metrics['tokio_cow_serving_audit_3req_and_bp']['mean_us']:.2f}us"
  )

  if not args.verify_only:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    print(f"Wrote ledger to {args.output}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
