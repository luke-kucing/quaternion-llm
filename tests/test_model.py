"""
Tests for QLLMLayer and QLLM model: shapes, forward pass, gradient flow.
"""

import torch
import pytest

from quaternion_llm.layer import QLLMLayer
from quaternion_llm.model import QLLM, QLLMConfig


# Tiny config for fast CPU tests
TINY = QLLMConfig(
    vocab_size=256,
    d_model=64,
    n_channels=16,
    n_layers=2,
    max_seq_len=128,
)


def test_layer_output_shape():
    layer = QLLMLayer(d_model=64, n_channels=16, n_layers=2)
    x = torch.randn(2, 32, 64)
    out = layer(x)
    assert out.shape == (2, 32, 64)


def test_layer_residual_connection():
    """Output should differ from input (not a passthrough) but be same shape."""
    layer = QLLMLayer(d_model=64, n_channels=16, n_layers=2)
    x = torch.randn(2, 32, 64)
    out = layer(x)
    assert out.shape == x.shape
    assert not torch.allclose(out, x)


def test_layer_gradient_flow():
    """Gradients must flow all the way back to input."""
    layer = QLLMLayer(d_model=64, n_channels=16, n_layers=2)
    x = torch.randn(2, 16, 64, requires_grad=True)
    out = layer(x)
    out.sum().backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_layer_no_nan():
    """No NaNs in forward pass with random inputs."""
    torch.manual_seed(0)
    layer = QLLMLayer(d_model=64, n_channels=16, n_layers=2)
    x = torch.randn(2, 32, 64)
    out = layer(x)
    assert not torch.isnan(out).any()


def test_model_forward_shape():
    model = QLLM(TINY)
    idx = torch.randint(0, TINY.vocab_size, (2, 32))
    logits, loss = model(idx)
    assert logits.shape == (2, 32, TINY.vocab_size)
    assert loss is None


def test_model_forward_with_loss():
    model = QLLM(TINY)
    idx = torch.randint(0, TINY.vocab_size, (2, 32))
    targets = torch.randint(0, TINY.vocab_size, (2, 32))
    logits, loss = model(idx, targets)
    assert loss is not None
    assert loss.shape == ()
    assert not torch.isnan(loss)


def test_model_loss_decreases():
    """Loss should decrease when overfitting a single batch."""
    torch.manual_seed(42)
    model = QLLM(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    idx = torch.randint(0, TINY.vocab_size, (2, 32))
    targets = torch.randint(0, TINY.vocab_size, (2, 32))

    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        _, loss = model(idx, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_model_seq_len_limit():
    """Should raise on sequences longer than max_seq_len."""
    model = QLLM(TINY)
    idx = torch.randint(0, TINY.vocab_size, (1, TINY.max_seq_len + 1))
    with pytest.raises(AssertionError):
        model(idx)


def test_model_weight_tying():
    """Embedding and head weights must be the same tensor."""
    model = QLLM(TINY)
    assert model.head.weight is model.embedding.weight


def test_model_gradient_flow():
    """Gradients flow through all layers back to embedding."""
    model = QLLM(TINY)
    idx = torch.randint(0, TINY.vocab_size, (2, 16))
    targets = torch.randint(0, TINY.vocab_size, (2, 16))
    _, loss = model(idx, targets)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
