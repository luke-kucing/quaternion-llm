"""
Tests for eval/retention.py — dilution horizon diagnostic.
"""

import torch
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.retention import measure_qllm_retention, measure_ssm_retention, dilution_horizon


def test_qllm_retention_shape():
    ret = measure_qllm_retention(seq_len=32, K=8, n_trials=5)
    assert ret.shape == (32,)


def test_qllm_retention_bounded():
    """Retention values must be in [0, 1] — they are cosine similarities."""
    ret = measure_qllm_retention(seq_len=64, K=8, n_trials=10)
    assert (ret >= 0).all()
    assert (ret <= 1.0 + 1e-5).all()


def test_qllm_retention_nonzero():
    """Retention should be positive — state retains some orientation information."""
    ret = measure_qllm_retention(seq_len=32, K=16, n_trials=20)
    assert ret.mean().item() > 0.0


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
    h = dilution_horizon(ret, threshold=0.5)
    # 0.99^t = 0.5 -> t = log(0.5)/log(0.99) ≈ 69
    assert 60 < h < 80


def test_dilution_horizon_not_found():
    """Returns seq_len when retention never drops below threshold."""
    ret = torch.ones(100)
    assert dilution_horizon(ret, threshold=0.5) == 100


def test_qllm_slower_decay_than_ssm():
    """
    The core architectural claim: Q-LLM retains information longer than
    a standard SSM with typical eigenvalue decay.

    We compare against SSM with decay=0.99 (a common 'slow lane' value).
    At T=256, Q-LLM should retain more than the SSM.
    """
    seq_len = 512
    qllm = measure_qllm_retention(seq_len=seq_len, K=32, n_trials=50)
    ssm = measure_ssm_retention(seq_len=seq_len, decay=0.99)

    # At T=256, Q-LLM should retain significantly more than SSM 0.99
    assert qllm[256].item() > ssm[256].item(), (
        f"Q-LLM retention at t=256 ({qllm[256].item():.4f}) should exceed "
        f"SSM 0.99 retention ({ssm[256].item():.4f})"
    )
