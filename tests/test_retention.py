"""
Tests for eval/retention.py — dilution horizon diagnostic.
"""

import torch
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.retention import measure_sentinel_retention, measure_ssm_retention, dilution_horizon


def test_sentinel_retention_shape():
    signal, noise = measure_sentinel_retention(seq_len=32, K=8, n_trials=5)
    assert signal.shape == (32,)
    assert noise.shape == (32,)


def test_sentinel_retention_bounded():
    """Signal and noise values are squared dot products — must be in [0, 1]."""
    signal, noise = measure_sentinel_retention(seq_len=64, K=8, n_trials=10)
    assert (signal >= 0).all()
    assert (signal <= 1.0 + 1e-5).all()
    assert (noise >= 0).all()
    assert (noise <= 1.0 + 1e-5).all()


def test_sentinel_snr_nonnegative_on_average():
    """
    SNR (signal - noise) should be non-negative on average across positions.
    With enough trials the sentinel run should slightly exceed the noise run.
    """
    signal, noise = measure_sentinel_retention(seq_len=64, K=16, n_trials=100)
    mean_snr = (signal - noise).mean().item()
    # Allow a small negative tolerance due to statistical noise with few trials
    assert mean_snr > -0.05, f"Mean SNR ({mean_snr:.4f}) unexpectedly negative"


def test_ssm_retention_shape():
    ret = measure_ssm_retention(seq_len=64, decay=0.99)
    assert ret.shape == (64,)


def test_ssm_retention_decays():
    """SSM retention must be strictly decreasing."""
    ret = measure_ssm_retention(seq_len=100, decay=0.99)
    assert (ret[1:] < ret[:-1]).all()


def test_ssm_retention_exact():
    """SSM retention at t should equal decay^t."""
    ret = measure_ssm_retention(seq_len=10, decay=0.9)
    for t in range(10):
        assert abs(ret[t].item() - 0.9 ** t) < 1e-5


def test_dilution_horizon_found():
    ret = measure_ssm_retention(seq_len=1000, decay=0.99)
    h = dilution_horizon(ret, threshold=0.1)
    # 0.99^t = 0.1 -> t = log(0.1)/log(0.99) ≈ 229
    assert 200 < h < 260


def test_dilution_horizon_not_found():
    """Returns seq_len when SNR never drops below threshold."""
    snr = torch.ones(100) * 0.5
    assert dilution_horizon(snr, threshold=0.1) == 100
