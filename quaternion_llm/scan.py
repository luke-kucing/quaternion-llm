"""
Quaternion recurrence scan — PyTorch reference implementations.

The recurrence: s_t = R_t ⊗ s_{t-1} ⊗ q_t  (sandwich product)

KEY PROPERTY: ||s_t|| = 1 for all t, unconditionally.
Product of unit quaternions = unit quaternion. Always.

The sandwich product is associative under the composition rule:
    (L_b, P_b) ∘ (L_a, P_a) = (L_b * L_a, P_a * P_b)

This enables the Blelloch parallel scan (O(log n) depth).
The sequential version here is the mathematical ground truth.
"""

import torch
from .primitives import hamilton_product


def quaternion_scan_sequential(
    R: torch.Tensor,
    q: torch.Tensor,
    s0: torch.Tensor,
) -> torch.Tensor:
    """
    Sequential quaternion scan. Simple loop, O(n) depth.

    Use this as the reference to validate the parallel scan and Triton kernel.

    Args:
        R:  (batch, seq_len, K, 4) rotation quaternions — must be unit
        q:  (batch, seq_len, K, 4) token quaternions — must be unit
        s0: (batch, K, 4) initial state — must be unit
    Returns:
        states: (batch, seq_len, K, 4) all hidden states, all on S^3
    """
    B, T, K, _ = R.shape
    states = []
    s = s0

    for t in range(T):
        s = hamilton_product(hamilton_product(R[:, t], s), q[:, t])
        states.append(s)

    return torch.stack(states, dim=1)


def quaternion_scan_parallel(
    R: torch.Tensor,
    q: torch.Tensor,
    s0: torch.Tensor,
) -> torch.Tensor:
    """
    Parallel quaternion scan using the associative composition rule.

    Composition operator on (L, P) tuples:
        (L_b, P_b) ∘ (L_a, P_a) = (L_b * L_a, P_a * P_b)

    This is a pure-PyTorch parallel scan for validation.
    The production version is the Triton kernel in kernels/scan_kernel.py.

    Associativity verified:
        ((L_c,P_c) ∘ (L_b,P_b)) ∘ (L_a,P_a) = (L_c*L_b*L_a, P_a*P_b*P_c)
        (L_c,P_c) ∘ ((L_b,P_b) ∘ (L_a,P_a)) = (L_c*L_b*L_a, P_a*P_b*P_c)  ✓

    Args:
        R:  (batch, seq_len, K, 4) rotation quaternions — must be unit
        q:  (batch, seq_len, K, 4) token quaternions — must be unit
        s0: (batch, K, 4) initial state — must be unit
    Returns:
        states: (batch, seq_len, K, 4) all hidden states, all on S^3
    """
    B, T, K, _ = R.shape

    # Initialize per-position (L, P) tuples
    # L accumulates left rotations, P accumulates right token rotations
    L = R.clone()  # (B, T, K, 4)
    P = q.clone()  # (B, T, K, 4)

    # Blelloch upsweep: build prefix products at stride 1, 2, 4, ...
    stride = 1
    while stride < T:
        # For each position i >= stride, compose with position i - stride
        i = torch.arange(stride, T, device=R.device)
        j = i - stride

        L_new = L.clone()
        P_new = P.clone()

        # (L_b, P_b) ∘ (L_a, P_a) = (L_b * L_a, P_a * P_b)
        L_new[:, i] = hamilton_product(L[:, i], L[:, j])
        P_new[:, i] = hamilton_product(P[:, j], P[:, i])

        L = L_new
        P = P_new
        stride *= 2

    # Apply accumulated (L, P) to initial state s0
    # s_t = L_t * s0 * P_t
    s0_expanded = s0.unsqueeze(1).expand(B, T, K, 4)
    states = hamilton_product(hamilton_product(L, s0_expanded), P)

    return states


def magnitude_scan(
    coherence: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """
    Scalar magnitude recurrence with gated update.

    m_t = sigmoid(alpha) * m_{t-1} + sigmoid(beta) * c_t

    This is a linear recurrence with constant coefficients — parallel scan
    via the associative operator: (a, b) ∘ (a', b') = (a*a', a*b' + b)
    where a=decay (constant) and b=gate*coherence (input term).

    This CAN decay — by design. Magnitude tracks salience (how confident).
    Orientation (on S^3) tracks semantics (what is known) and cannot decay.

    Args:
        coherence: (batch, seq_len, K) phase coherence scores in [0, 1]
        alpha: (K,) learned decay parameter (pre-sigmoid)
        beta:  (K,) learned input gate (pre-sigmoid)
    Returns:
        magnitudes: (batch, seq_len, K)
    """
    B, T, K = coherence.shape
    decay = torch.sigmoid(alpha)  # (K,)
    gate = torch.sigmoid(beta)    # (K,)

    # Build per-position (a, b) pairs: m_t = a_t * m_{t-1} + b_t
    # a is constant (decay), b is the input contribution
    a = decay.expand(B, T, K)                      # (B, T, K)
    b = gate * coherence                            # (B, T, K)

    # Blelloch parallel scan on (a, b) tuples
    # Composition: (a2, b2) ∘ (a1, b1) = (a2*a1, a2*b1 + b2)
    stride = 1
    while stride < T:
        i = torch.arange(stride, T, device=coherence.device)
        j = i - stride
        a_new = a.clone()
        b_new = b.clone()
        a_new[:, i] = a[:, i] * a[:, j]
        b_new[:, i] = a[:, i] * b[:, j] + b[:, i]
        a = a_new
        b = b_new
        stride *= 2

    # b now holds the full prefix output (m_0 = 0, so no s0 term needed)
    return b
