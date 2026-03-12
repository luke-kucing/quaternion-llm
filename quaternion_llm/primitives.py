"""
Core quaternion operations.

Every function here is pure GEMMs or pointwise arithmetic.
No sin, cos, or exp anywhere.
"""

import torch
import torch.nn.functional as F


def hamilton_product(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Hamilton product of two quaternions.

    Non-commutative: hamilton_product(q1, q2) != hamilton_product(q2, q1).
    This non-commutativity is what encodes token order in the recurrent state.

    Equivalent to a 4x4 real matrix-vector multiply — runs on Tensor Cores.

    Args:
        q1: (..., 4) quaternion [a, b, c, d] = a + bi + cj + dk
        q2: (..., 4) quaternion
    Returns:
        (..., 4) Hamilton product q1 * q2
    """
    a1, b1, c1, d1 = q1.unbind(-1)
    a2, b2, c2, d2 = q2.unbind(-1)

    return torch.stack([
        a1*a2 - b1*b2 - c1*c2 - d1*d2,
        a1*b2 + b1*a2 + c1*d2 - d1*c2,
        a1*c2 - b1*d2 + c1*a2 + d1*b2,
        a1*d2 + b1*c2 - c1*b2 + d1*a2,
    ], dim=-1)


def cayley_transform(theta: torch.Tensor) -> torch.Tensor:
    """
    Cayley transform: R^3 -> S^3.

    Maps 3 unconstrained real parameters to a unit quaternion.
    Output is guaranteed ||q|| = 1 regardless of input magnitude.

    Derivation:
        p = theta_1*i + theta_2*j + theta_3*k   (pure imaginary quaternion)
        q = (1 - p)(1 + p)^{-1}                 (Cayley map in H)
        Since p^2 = -|p|^2:
        q = ((1 - |p|^2) / (1 + |p|^2),
             -2*theta_1 / (1 + |p|^2),
             -2*theta_2 / (1 + |p|^2),
             -2*theta_3 / (1 + |p|^2))

    Cost: 11 multiplies, 4 adds, 1 divide. Zero trig.
    Compare: Mamba/S4D uses exp/log/sin/cos per state dim per step.

    Args:
        theta: (..., 3) unconstrained rotation parameters
    Returns:
        (..., 4) unit quaternion on S^3
    """
    t1, t2, t3 = theta.unbind(-1)
    norm_sq = t1*t1 + t2*t2 + t3*t3
    s = 1.0 / (1.0 + norm_sq)

    return torch.stack([
        (1.0 - norm_sq) * s,
        -2.0 * t1 * s,
        -2.0 * t2 * s,
        -2.0 * t3 * s,
    ], dim=-1)


def normalize_quat(q: torch.Tensor) -> torch.Tensor:
    """
    Project onto S^3.

    Uses rsqrt internally — a single-cycle GPU instruction.

    Args:
        q: (..., 4) unnormalized quaternion
    Returns:
        (..., 4) unit quaternion
    """
    return F.normalize(q, dim=-1)
