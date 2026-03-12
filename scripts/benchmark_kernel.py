"""
Benchmark sequential vs parallel scan throughput, and full model forward pass.

Runs on CPU/MPS — no GPU or Triton required.

Usage:
    uv run scripts/benchmark_kernel.py
"""

import time
import torch
from quaternion_llm.primitives import normalize_quat
from quaternion_llm.scan import quaternion_scan_sequential, quaternion_scan_parallel
from quaternion_llm.model import QLLM, CONFIGS


def benchmark_fn(fn, *args, n_warmup=3, n_runs=10):
    for _ in range(n_warmup):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn(*args)
    elapsed = (time.perf_counter() - t0) / n_runs
    return elapsed


def benchmark_scan():
    print("=" * 60)
    print("Scan throughput: sequential vs parallel")
    print("=" * 60)
    print(f"{'seq_len':>10}  {'K':>6}  {'sequential':>14}  {'parallel':>14}  {'speedup':>8}")
    print("-" * 60)

    for seq_len in [64, 256, 512, 1024, 2048, 4096]:
        K = 64
        B = 4
        R = normalize_quat(torch.randn(B, seq_len, K, 4))
        q = normalize_quat(torch.randn(B, seq_len, K, 4))
        s0 = normalize_quat(torch.randn(B, K, 4))

        t_seq = benchmark_fn(quaternion_scan_sequential, R, q, s0)
        t_par = benchmark_fn(quaternion_scan_parallel, R, q, s0)
        speedup = t_seq / t_par

        tokens = B * seq_len
        print(
            f"{seq_len:>10,}  {K:>6}  "
            f"{t_seq*1000:>12.2f}ms  {t_par*1000:>12.2f}ms  {speedup:>7.2f}x"
        )


def benchmark_model():
    print("\n" + "=" * 60)
    print("Model forward pass throughput")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}\n")

    for size in ["tiny", "small"]:
        cfg = CONFIGS[size]
        model = QLLM(cfg).to(device).eval()

        B, T = 4, min(cfg.max_seq_len, 512)
        idx = torch.randint(0, cfg.vocab_size, (B, T), device=device)

        with torch.no_grad():
            t = benchmark_fn(model, idx)

        tokens_per_sec = B * T / t
        print(f"  {size:10s}: {tokens_per_sec:>10,.0f} tok/s  ({t*1000:.1f}ms/batch)")


if __name__ == "__main__":
    benchmark_scan()
    benchmark_model()
