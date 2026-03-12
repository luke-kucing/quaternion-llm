"""
Dilution horizon diagnostic.

Measures how much information from a token at position 0 survives in the
recurrent state at position T, as a function of T.

This directly tests the architectural claim: Q-LLM loses information only
through rotational interference (slow), whereas a standard SSM loses it
through eigenvalue magnitude decay (fast, exponential).

Method:
    1. Inject a fixed signal quaternion s0 at t=0
    2. Run the recurrence forward T steps with random rotation/token quaternions
    3. Measure retention as the cosine similarity between the final state
       and what the state would be with identity rotations (i.e., how much
       of s0's orientation survives)
    4. Compare against an SSM baseline where state decays as lambda^T

Usage:
    uv run eval/retention.py
    uv run eval/retention.py --seq_len 4096 --trials 500
"""

import argparse
import math
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from quaternion_llm.primitives import normalize_quat, hamilton_product
from quaternion_llm.scan import quaternion_scan_sequential


# ---------------------------------------------------------------------------
# Q-LLM retention
# ---------------------------------------------------------------------------

def measure_qllm_retention(
    seq_len: int,
    K: int = 64,
    n_trials: int = 200,
    seed: int = 0,
) -> torch.Tensor:
    """
    Returns retention[t] = mean cosine similarity between the state at step t
    and the reference state (s0 propagated with identity rotations).

    Retention = 1.0 means s0's orientation is perfectly preserved.
    Retention = 0.0 means the state is orthogonal to s0 (fully scrambled).
    """
    torch.manual_seed(seed)
    retention = torch.zeros(seq_len)

    for _ in range(n_trials):
        # Random unit quaternions for rotations and tokens
        R = normalize_quat(torch.randn(1, seq_len, K, 4))
        q = normalize_quat(torch.randn(1, seq_len, K, 4))
        s0 = normalize_quat(torch.randn(1, K, 4))

        # Actual states under random rotations
        states = quaternion_scan_sequential(R, q, s0)  # (1, T, K, 4)

        # Reference: what the state would be with identity R (only q contributes)
        identity_R = torch.zeros(1, seq_len, K, 4)
        identity_R[..., 0] = 1.0
        ref_states = quaternion_scan_sequential(identity_R, q, s0)  # (1, T, K, 4)

        # Cosine similarity between actual and reference at each timestep
        # Both are unit quaternions so dot product = cosine similarity
        cos_sim = (states * ref_states).sum(dim=-1).abs()  # (1, T, K)
        retention += cos_sim.mean(dim=(0, 2))  # average over batch and K

    return retention / n_trials


# ---------------------------------------------------------------------------
# SSM baseline retention (exponential decay)
# ---------------------------------------------------------------------------

def measure_ssm_retention(seq_len: int, decay: float = 0.99) -> torch.Tensor:
    """
    Standard SSM state retention under eigenvalue magnitude decay.

    For a scalar SSM h_t = lambda * h_{t-1} + input_t, the contribution of
    h_0 to h_t decays as |lambda|^t. This is the baseline to beat.

    decay=0.99 is a typical "slow lane" SSM eigenvalue (LRU/Mamba style).
    decay=0.9 is a typical "fast lane" eigenvalue.
    """
    t = torch.arange(seq_len, dtype=torch.float32)
    return decay ** t


# ---------------------------------------------------------------------------
# Dilution horizon
# ---------------------------------------------------------------------------

def dilution_horizon(retention: torch.Tensor, threshold: float = 0.5) -> int:
    """
    Returns the first timestep T where retention drops below `threshold`.
    Returns seq_len if retention never drops that low.
    """
    below = (retention < threshold).nonzero()
    if len(below) == 0:
        return len(retention)
    return below[0].item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(seq_len: int = 2048, trials: int = 200, K: int = 64):
    print("=" * 60)
    print("Dilution Horizon Diagnostic")
    print("=" * 60)
    print(f"\n  seq_len={seq_len}, trials={trials}, K={K}")
    print("\n  Computing Q-LLM retention curve...")

    qllm = measure_qllm_retention(seq_len, K=K, n_trials=trials)

    ssm_slow = measure_ssm_retention(seq_len, decay=0.999)
    ssm_mid  = measure_ssm_retention(seq_len, decay=0.99)
    ssm_fast = measure_ssm_retention(seq_len, decay=0.9)

    print("\n  Retention at key horizons:")
    print(f"  {'Horizon':>10}  {'Q-LLM':>10}  {'SSM 0.999':>10}  {'SSM 0.99':>10}  {'SSM 0.9':>10}")
    print("  " + "-" * 56)

    for t in [1, 10, 50, 100, 256, 512, 1024, min(2048, seq_len - 1)]:
        if t >= seq_len:
            continue
        print(
            f"  {t:>10}  {qllm[t].item():>10.4f}"
            f"  {ssm_slow[t].item():>10.4f}"
            f"  {ssm_mid[t].item():>10.4f}"
            f"  {ssm_fast[t].item():>10.4f}"
        )

    print("\n  Dilution horizons (retention drops below 0.5):")
    print(f"  Q-LLM:    {dilution_horizon(qllm, 0.5):>6} tokens")
    print(f"  SSM 0.999:{dilution_horizon(ssm_slow, 0.5):>6} tokens")
    print(f"  SSM 0.99: {dilution_horizon(ssm_mid, 0.5):>6} tokens")
    print(f"  SSM 0.9:  {dilution_horizon(ssm_fast, 0.5):>6} tokens")

    # Final retention at end of sequence
    print(f"\n  Retention at t={seq_len-1}:")
    print(f"  Q-LLM:    {qllm[-1].item():.6f}")
    print(f"  SSM 0.999:{ssm_slow[-1].item():.6f}")
    print(f"  SSM 0.99: {ssm_mid[-1].item():.6f}")
    print(f"  SSM 0.9:  {ssm_fast[-1].item():.6f}")

    return qllm, ssm_slow, ssm_mid, ssm_fast


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--trials",  type=int, default=200)
    parser.add_argument("--K",       type=int, default=64)
    args = parser.parse_args()
    run(args.seq_len, args.trials, args.K)
