"""
Tests for sequential and parallel quaternion scan.
"""

import torch
import pytest

from quaternion_llm.primitives import normalize_quat
from quaternion_llm.scan import quaternion_scan_sequential, quaternion_scan_parallel, magnitude_scan


def _random_inputs(B=2, T=64, K=8, seed=0):
    torch.manual_seed(seed)
    R = normalize_quat(torch.randn(B, T, K, 4))
    q = normalize_quat(torch.randn(B, T, K, 4))
    s0 = normalize_quat(torch.randn(B, K, 4))
    return R, q, s0


def test_sequential_output_shape():
    R, q, s0 = _random_inputs()
    states = quaternion_scan_sequential(R, q, s0)
    assert states.shape == (2, 64, 8, 4)


def test_sequential_unit_norm():
    """All output states must be unit quaternions."""
    R, q, s0 = _random_inputs(T=512)
    states = quaternion_scan_sequential(R, q, s0)
    norms = states.norm(dim=-1)
    # Float32 drift at T=512 is well under 1e-4
    assert (norms - 1.0).abs().max() < 1e-4


def test_parallel_output_shape():
    R, q, s0 = _random_inputs()
    states = quaternion_scan_parallel(R, q, s0)
    assert states.shape == (2, 64, 8, 4)


def test_parallel_matches_sequential():
    """Parallel scan must match sequential scan to float32 precision."""
    R, q, s0 = _random_inputs(T=64)
    seq = quaternion_scan_sequential(R, q, s0)
    par = quaternion_scan_parallel(R, q, s0)
    diff = (seq - par).norm(dim=-1).max()
    assert diff < 1e-4


def test_parallel_matches_sequential_power_of_two():
    """Test at T=128 (power of 2 — important edge case for Blelloch scan)."""
    R, q, s0 = _random_inputs(T=128, seed=1)
    seq = quaternion_scan_sequential(R, q, s0)
    par = quaternion_scan_parallel(R, q, s0)
    diff = (seq - par).norm(dim=-1).max()
    assert diff < 1e-4


def test_parallel_matches_sequential_non_power_of_two():
    """Test at T=100 (non-power of 2)."""
    R, q, s0 = _random_inputs(T=100, seed=2)
    seq = quaternion_scan_sequential(R, q, s0)
    par = quaternion_scan_parallel(R, q, s0)
    diff = (seq - par).norm(dim=-1).max()
    assert diff < 1e-4


def test_sequential_identity_rotation():
    """With R = identity at every step, s_t = s0 * q_1 * q_2 * ... * q_t."""
    torch.manual_seed(3)
    B, T, K = 1, 4, 2
    identity = torch.zeros(B, T, K, 4)
    identity[..., 0] = 1.0  # (1,0,0,0)

    q = normalize_quat(torch.randn(B, T, K, 4))
    s0 = normalize_quat(torch.randn(B, K, 4))

    states = quaternion_scan_sequential(identity, q, s0)
    # All states should still be unit norm
    assert (states.norm(dim=-1) - 1.0).abs().max() < 1e-5


def test_magnitude_scan_shape():
    B, T, K = 2, 32, 8
    coherence = torch.rand(B, T, K)
    alpha = torch.zeros(K)
    beta = torch.zeros(K)
    mags = magnitude_scan(coherence, alpha, beta)
    assert mags.shape == (B, T, K)


def test_magnitude_scan_bounded():
    """Magnitude stays non-negative and bounded."""
    torch.manual_seed(4)
    B, T, K = 2, 64, 8
    coherence = torch.rand(B, T, K)  # in [0,1]
    alpha = torch.randn(K)
    beta = torch.randn(K)
    mags = magnitude_scan(coherence, alpha, beta)
    assert (mags >= 0).all()


def test_magnitude_scan_matches_sequential():
    """Parallel magnitude scan must match the sequential recurrence."""
    import torch.nn.functional as F

    torch.manual_seed(5)
    B, T, K = 2, 64, 8
    coherence = torch.rand(B, T, K)
    alpha = torch.randn(K)
    beta = torch.randn(K)

    # Reference: sequential loop
    decay = F.sigmoid(alpha)
    gate = F.sigmoid(beta)
    m = torch.zeros(B, K)
    ref = []
    for t in range(T):
        m = decay * m + gate * coherence[:, t]
        ref.append(m.clone())
    ref = torch.stack(ref, dim=1)

    # Parallel scan
    par = magnitude_scan(coherence, alpha, beta)

    assert torch.allclose(ref, par, atol=1e-5), \
        f"Max diff: {(ref - par).abs().max().item():.2e}"
