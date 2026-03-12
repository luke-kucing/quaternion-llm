"""
Tests for quaternion primitives: hamilton_product, cayley_transform, normalize_quat.
"""

import torch
import pytest

from quaternion_llm.primitives import hamilton_product, cayley_transform, normalize_quat


def test_hamilton_product_identity():
    """Multiplying by identity quaternion (1,0,0,0) returns original."""
    torch.manual_seed(0)
    q = normalize_quat(torch.randn(10, 4))
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand_as(q)

    assert torch.allclose(hamilton_product(identity, q), q, atol=1e-6)
    assert torch.allclose(hamilton_product(q, identity), q, atol=1e-6)


def test_hamilton_product_unit_norm_closed():
    """Product of unit quaternions is a unit quaternion."""
    torch.manual_seed(1)
    q1 = normalize_quat(torch.randn(100, 4))
    q2 = normalize_quat(torch.randn(100, 4))

    product = hamilton_product(q1, q2)
    norms = product.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(100), atol=1e-5)


def test_hamilton_product_noncommutative():
    """Hamilton product is non-commutative."""
    torch.manual_seed(2)
    q1 = normalize_quat(torch.randn(4))
    q2 = normalize_quat(torch.randn(4))

    diff = (hamilton_product(q1, q2) - hamilton_product(q2, q1)).norm()
    assert diff > 0.01


def test_hamilton_product_associative():
    """Hamilton product is associative: (q1*q2)*q3 == q1*(q2*q3)."""
    torch.manual_seed(3)
    q1 = normalize_quat(torch.randn(50, 4))
    q2 = normalize_quat(torch.randn(50, 4))
    q3 = normalize_quat(torch.randn(50, 4))

    left = hamilton_product(hamilton_product(q1, q2), q3)
    right = hamilton_product(q1, hamilton_product(q2, q3))
    assert torch.allclose(left, right, atol=1e-5)


def test_hamilton_product_inverse():
    """q * conjugate(q) = identity for unit quaternions."""
    torch.manual_seed(4)
    q = normalize_quat(torch.randn(50, 4))

    # Conjugate of (a, b, c, d) is (a, -b, -c, -d)
    q_conj = q.clone()
    q_conj[:, 1:] = -q_conj[:, 1:]

    product = hamilton_product(q, q_conj)
    identity = torch.zeros_like(product)
    identity[:, 0] = 1.0

    assert torch.allclose(product, identity, atol=1e-5)


def test_hamilton_product_batched_shapes():
    """Works on arbitrary batch dimensions."""
    q1 = normalize_quat(torch.randn(2, 8, 16, 4))
    q2 = normalize_quat(torch.randn(2, 8, 16, 4))
    out = hamilton_product(q1, q2)
    assert out.shape == (2, 8, 16, 4)


def test_cayley_unit_norm():
    """Cayley transform always produces unit quaternions."""
    torch.manual_seed(5)
    theta = torch.randn(10_000, 3) * 10.0  # stress test with large inputs
    q = cayley_transform(theta)
    norms = q.norm(dim=-1)
    assert (norms - 1.0).abs().max() < 1e-5


def test_cayley_near_identity():
    """Near-zero theta -> near-identity quaternion (1,0,0,0)."""
    theta = torch.zeros(1, 3)
    q = cayley_transform(theta)
    expected = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(q, expected, atol=1e-6)


def test_cayley_gradient_flow():
    """Gradients flow through cayley_transform with no NaNs."""
    theta = torch.randn(100, 3, requires_grad=True)
    q = cayley_transform(theta)
    q.sum().backward()
    assert theta.grad is not None
    assert not torch.isnan(theta.grad).any()


def test_normalize_quat_unit_norm():
    torch.manual_seed(6)
    q = torch.randn(1000, 4)
    q_norm = normalize_quat(q)
    norms = q_norm.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(1000), atol=1e-6)


def test_normalize_quat_direction_preserved():
    """Normalization preserves direction (only scales magnitude)."""
    torch.manual_seed(7)
    q = torch.randn(50, 4)
    q_norm = normalize_quat(q)

    # Dot product of normalized with original direction should be positive (same half-space)
    dots = (q_norm * (q / q.norm(dim=-1, keepdim=True))).sum(dim=-1)
    assert (dots > 0).all()
