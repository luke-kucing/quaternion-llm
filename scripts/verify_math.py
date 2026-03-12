"""
Math validation — run before implementing Triton kernels.

Verifies the three core mathematical properties:
  1. Cayley transform produces unit quaternions (with gradient flow)
  2. Scan preserves unit norm for all t across long sequences
  3. Parallel scan matches sequential scan (associativity)

This is the ground truth. Triton kernel must match these results.

Usage:
    uv run scripts/verify_math.py
"""

import math
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, ".")
from quaternion_llm.primitives import hamilton_product, cayley_transform, normalize_quat
from quaternion_llm.scan import quaternion_scan_sequential, quaternion_scan_parallel


def verify_cayley(n: int = 1_000_000):
    """
    Verify Cayley transform produces unit quaternions for n random inputs.
    Also verify gradients flow correctly via autograd.
    """
    print("=" * 60)
    print("1. Cayley Transform — Unit Norm + Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)

    # Large range to stress-test (not just near-identity)
    theta = torch.randn(n, 3) * 10.0

    q = cayley_transform(theta)
    norms = q.norm(dim=-1)

    print(f"\n  Inputs: {n:,} random theta vectors, std=10")
    print(f"  Norm min:  {norms.min().item():.15f}")
    print(f"  Norm max:  {norms.max().item():.15f}")
    print(f"  Norm mean: {norms.mean().item():.15f}")
    print(f"  Norm std:  {norms.std().item():.2e}")

    max_deviation = (norms - 1.0).abs().max().item()
    print(f"  Max |‖q‖ - 1|: {max_deviation:.2e}")
    assert max_deviation < 1e-5, f"FAIL: max deviation {max_deviation} > 1e-5"
    print("  PASS: all norms within 1e-5 of 1.0")

    # Gradient check
    theta_small = torch.randn(100, 3, requires_grad=True)
    q_small = cayley_transform(theta_small)
    loss = q_small.sum()
    loss.backward()
    assert theta_small.grad is not None
    assert not torch.isnan(theta_small.grad).any()
    print("  PASS: gradients flow correctly, no NaNs")


def verify_scan_unit_norm(n_sequences: int = 1_000, seq_len: int = 8192, K: int = 16):
    """
    Verify ‖s_t‖ = 1 for all t across many long sequences.
    This is the core mathematical guarantee of the architecture.
    """
    print("\n" + "=" * 60)
    print("2. Sequential Scan — Unit Norm for All t")
    print("=" * 60)
    print(f"\n  {n_sequences} sequences × seq_len={seq_len} × K={K} channels")

    torch.manual_seed(1)

    max_deviation = 0.0

    for i in range(n_sequences):
        R = normalize_quat(torch.randn(1, seq_len, K, 4))
        q = normalize_quat(torch.randn(1, seq_len, K, 4))
        s0 = normalize_quat(torch.randn(1, K, 4))

        states = quaternion_scan_sequential(R, q, s0)
        norms = states.norm(dim=-1)  # (1, seq_len, K)

        dev = (norms - 1.0).abs().max().item()
        max_deviation = max(max_deviation, dev)

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{n_sequences}] running max deviation: {max_deviation:.2e}")

    print(f"\n  Max |‖s_t‖ - 1| across all sequences: {max_deviation:.2e}")
    # Float32 accumulates ~2e-5 drift over 8192 sequential hamilton products — expected.
    assert max_deviation < 1e-4, f"FAIL: max deviation {max_deviation} > 1e-4"
    print("  PASS: unit norm preserved for all t, all sequences")


def verify_parallel_scan(seq_len: int = 64, K: int = 8, n_trials: int = 100):
    """
    Verify parallel scan matches sequential scan.
    Tests the associativity of the (L, P) composition operator.
    """
    print("\n" + "=" * 60)
    print("3. Parallel Scan — Matches Sequential (Associativity)")
    print("=" * 60)
    print(f"\n  {n_trials} random trials, seq_len={seq_len}, K={K}")

    torch.manual_seed(2)
    max_diff = 0.0

    for i in range(n_trials):
        R = normalize_quat(torch.randn(1, seq_len, K, 4))
        q = normalize_quat(torch.randn(1, seq_len, K, 4))
        s0 = normalize_quat(torch.randn(1, K, 4))

        states_seq = quaternion_scan_sequential(R, q, s0)
        states_par = quaternion_scan_parallel(R, q, s0)

        diff = (states_seq - states_par).norm(dim=-1).max().item()
        max_diff = max(max_diff, diff)

    print(f"\n  Max L2 diff (sequential vs parallel): {max_diff:.2e}")
    assert max_diff < 1e-4, f"FAIL: max diff {max_diff} > 1e-4"
    print("  PASS: parallel scan matches sequential to numerical precision")


def verify_noncommutative():
    """
    Verify Hamilton product is non-commutative.
    Sanity check that the algebra is correct.
    """
    print("\n" + "=" * 60)
    print("4. Non-Commutativity Sanity Check")
    print("=" * 60)

    torch.manual_seed(3)
    q1 = normalize_quat(torch.randn(4))
    q2 = normalize_quat(torch.randn(4))

    forward = hamilton_product(q1, q2)
    reverse = hamilton_product(q2, q1)
    diff = (forward - reverse).norm().item()

    print(f"\n  q1*q2 = {forward.tolist()}")
    print(f"  q2*q1 = {reverse.tolist()}")
    print(f"  ‖q1*q2 - q2*q1‖ = {diff:.6f}")
    assert diff > 0.01, f"FAIL: products should differ, got diff={diff}"
    print("  PASS: Hamilton product is non-commutative")


if __name__ == "__main__":
    print("Q-LLM Math Validation")
    print("=" * 60)

    verify_cayley()
    verify_scan_unit_norm()
    verify_parallel_scan()
    verify_noncommutative()

    print("\n" + "=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
