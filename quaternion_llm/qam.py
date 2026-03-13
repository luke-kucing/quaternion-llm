"""
Quaternion Associative Memory (QAM).

A fixed set of M memory slots on S³, with coherence-gated read and write.
Runs after the quaternion scan in a layer, giving the model addressable
long-range memory without a growing KV cache.

Architecture:
    Read:  weight each slot by ⟨s_t, slot_k⟩² (coherence), project to ℝᴰ
    Write: slot_k ← normalize(slot_k + gate_k * s_t) per step sequentially
           gate_k = sigmoid(w_write_k) * ⟨s_t, slot_k⟩²

Key properties:
    - O(M) per step — M is a fixed hyperparameter (e.g. 64)
    - Slots stay on S³ unconditionally (normalize after each write)
    - Write is selective: only high-coherence tokens update a slot
    - Read produces a real-valued context vector added to the layer output
    - Slots are sequence-position state (not parameters) — reset each forward pass

Why sequential write is acceptable:
    M is small (64), so the sequential loop over T is M × T scalar ops,
    not a bottleneck. The quaternion scan (K channels) is the expensive part.
"""

import torch
import torch.nn as nn

from .primitives import normalize_quat


class QAMLayer(nn.Module):
    """
    Quaternion Associative Memory layer.

    Sits after the quaternion scan output. Takes the scan states and
    produces an additional context signal via slot read/write.

    Input:  states (batch, seq_len, K, 4) — quaternion scan output on S³
    Output: context (batch, seq_len, D)   — real-valued memory readout
    """

    def __init__(self, d_model: int, K: int, n_slots: int = 64):
        super().__init__()
        self.K = K
        self.M = n_slots

        # Learned initial slot orientations — one unit quaternion per slot per channel
        # Init as identity (1, 0, 0, 0) so slots start neutral
        self.slots_init = nn.Parameter(torch.zeros(1, n_slots, K, 4))
        nn.init.constant_(self.slots_init[..., 0], 1.0)

        # Per-slot write gate threshold (pre-sigmoid)
        # Init negative so slots start conservative — only strong coherence writes
        self.w_write = nn.Parameter(torch.full((n_slots,), -2.0))

        # Project slot readout (M * K * 4 floats) down to D
        self.proj_read = nn.Linear(n_slots * K * 4, d_model, bias=False)
        nn.init.normal_(self.proj_read.weight, std=0.02)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: (B, T, K, 4) quaternion scan output
        Returns:
            context: (B, T, D) memory readout
        """
        B, T, K, _ = states.shape
        M = self.M

        # Initialize slots for this batch from learned init
        # slots: (B, M, K, 4)
        slots = normalize_quat(self.slots_init).expand(B, -1, -1, -1).clone()

        # Per-slot write gate (pre-sigmoid, learned)
        write_threshold = torch.sigmoid(self.w_write)  # (M,)

        read_outputs = []

        for t in range(T):
            s_t = states[:, t]  # (B, K, 4)

            # Coherence: ⟨s_t, slot_k⟩² averaged over K channels → (B, M)
            # s_t: (B, K, 4), slots: (B, M, K, 4)
            coherence = (slots * s_t.unsqueeze(1)).sum(dim=-1).square().mean(dim=-1)  # (B, M)

            # Read: weight slots by coherence, flatten to real vector
            # weighted_slots: (B, M, K, 4)
            weights = coherence.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
            weighted = (slots * weights).reshape(B, M * K * 4)
            read_outputs.append(weighted)

            # Write: update each slot gated by coherence * write_threshold
            # gate: (B, M) — how much does s_t update slot k?
            gate = coherence * write_threshold.unsqueeze(0)  # (B, M)
            gate = gate.unsqueeze(-1).unsqueeze(-1)          # (B, M, 1, 1)

            # Soft update: slot_k ← normalize(slot_k + gate_k * s_t)
            slots = normalize_quat(slots + gate * s_t.unsqueeze(1))

        # Stack read outputs and project to D
        # (B, T, M*K*4)
        read_seq = torch.stack(read_outputs, dim=1)
        context = self.proj_read(read_seq)  # (B, T, D)

        return context
