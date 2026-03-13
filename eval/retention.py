"""
Dilution horizon diagnostic.

Measures whether a sentinel token's specific quaternion signature can be
recovered from the recurrent state T steps later — the needle-in-a-haystack
test for Q-LLM's core claim.

Method:
    1. Run a sequence with a sentinel token at position 0
    2. At each position t, measure ⟨state_t, s_sentinel⟩² — how much of
       the sentinel's specific orientation survives in the state
    3. Run the same sequence with the sentinel replaced by a random token
       to get the noise floor
    4. Signal = sentinel_retention - noise_floor
    5. Compare against exponential SSM decay baselines

The claim: Q-LLM loses the sentinel only through rotational interference
(tokens actively overwriting the state), not through the passage of time.
A long sequence of "boring" tokens should leave the sentinel mostly intact.

Usage:
    uv run eval/retention.py
    uv run eval/retention.py --seq_len 4096 --trials 500
"""

import argparse
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from quaternion_llm.primitives import normalize_quat
from quaternion_llm.scan import quaternion_scan_sequential


def measure_sentinel_retention(
    seq_len: int,
    K: int = 64,
    n_trials: int = 200,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (signal, noise) each of shape (seq_len,).

    signal[t] = mean ⟨state_t, s_sentinel⟩² when sentinel is at position 0
    noise[t]  = mean ⟨state_t, s_random⟩²   when position 0 has a random token

    signal - noise is the recoverable sentinel information at each step.
    """
    torch.manual_seed(seed)
    signal = torch.zeros(seq_len)
    noise  = torch.zeros(seq_len)

    for _ in range(n_trials):
        # Shared rotation sequence — same context pressure for both runs
        R = normalize_quat(torch.randn(1, seq_len, K, 4))

        # Sentinel token: a fixed specific quaternion
        s_sentinel = normalize_quat(torch.randn(1, K, 4))

        # Sentinel run: position 0 is the sentinel
        q_signal = normalize_quat(torch.randn(1, seq_len, K, 4))
        q_signal[:, 0] = s_sentinel
        states_signal = quaternion_scan_sequential(R, q_signal, s_sentinel)

        # Noise run: position 0 is a different random token
        q_noise = normalize_quat(torch.randn(1, seq_len, K, 4))
        states_noise = quaternion_scan_sequential(R, q_noise, s_sentinel)

        # How much does the sentinel's orientation appear in each state?
        # ⟨state_t, s_sentinel⟩² in [0, 1]
        sig = (states_signal * s_sentinel.unsqueeze(1)).sum(dim=-1).square()  # (1, T, K)
        noi = (states_noise  * s_sentinel.unsqueeze(1)).sum(dim=-1).square()  # (1, T, K)

        signal += sig.mean(dim=(0, 2))
        noise  += noi.mean(dim=(0, 2))

    return signal / n_trials, noise / n_trials


def measure_ssm_retention(seq_len: int, decay: float) -> torch.Tensor:
    t = torch.arange(seq_len, dtype=torch.float32)
    return decay ** t


def dilution_horizon(snr: torch.Tensor, threshold: float = 0.1) -> int:
    """First t where signal-over-noise drops below threshold."""
    below = (snr < threshold).nonzero()
    if len(below) == 0:
        return len(snr)
    return below[0].item()


def run(seq_len: int = 2048, trials: int = 200, K: int = 64):
    print("=" * 60)
    print("Dilution Horizon Diagnostic")
    print("=" * 60)
    print(f"\n  seq_len={seq_len}, trials={trials}, K={K}")
    print("\n  Computing sentinel retention curve...")

    signal, noise = measure_sentinel_retention(seq_len, K=K, n_trials=trials)
    snr = signal - noise  # recoverable sentinel signal above noise floor

    ssm_slow = measure_ssm_retention(seq_len, decay=0.999)
    ssm_mid  = measure_ssm_retention(seq_len, decay=0.99)
    ssm_fast = measure_ssm_retention(seq_len, decay=0.9)

    print("\n  Sentinel signal (above noise floor) vs SSM decay:")
    print(f"  {'t':>8}  {'signal':>8}  {'noise':>8}  {'SNR':>8}  {'SSM.999':>8}  {'SSM.99':>8}  {'SSM.9':>8}")
    print("  " + "-" * 66)

    for t in [0, 1, 10, 50, 100, 256, 512, 1024, min(2047, seq_len - 1)]:
        if t >= seq_len:
            continue
        print(
            f"  {t:>8}  {signal[t].item():>8.4f}  {noise[t].item():>8.4f}  {snr[t].item():>8.4f}"
            f"  {ssm_slow[t].item():>8.4f}  {ssm_mid[t].item():>8.4f}  {ssm_fast[t].item():>8.4f}"
        )

    print("\n  Dilution horizons (SNR drops below 0.1):")
    print(f"  Q-LLM:     {dilution_horizon(snr, 0.1):>6} tokens")
    print(f"  SSM 0.999: {dilution_horizon(ssm_slow, 0.1):>6} tokens")
    print(f"  SSM 0.99:  {dilution_horizon(ssm_mid, 0.1):>6} tokens")
    print(f"  SSM 0.9:   {dilution_horizon(ssm_fast, 0.1):>6} tokens")

    print(f"\n  SNR at t={seq_len - 1}: {snr[-1].item():.6f}")
    print(f"  (positive = sentinel still recoverable above noise floor)")

    return signal, noise, ssm_slow, ssm_mid, ssm_fast


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--trials",  type=int, default=200)
    parser.add_argument("--K",       type=int, default=64)
    args = parser.parse_args()
    run(args.seq_len, args.trials, args.K)
