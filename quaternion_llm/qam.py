"""
Quaternion Associative Memory (QAM).

A fixed set of M memory slots on S³, with coherence-gated read and write.
Runs after the quaternion scan in a layer, giving the model addressable
long-range memory without a growing KV cache.

Architecture:
    Read:  weight each slot by ⟨s_t, slot_k⟩² (coherence),
           compress per-slot to a small vector, sum, project to ℝᴰ
    Write: slot_k ← normalize(slot_k + gate_k * s_t) per step sequentially
           gate_k = sigmoid(w_write_k) * ⟨s_t, slot_k⟩²

Key properties:
    - O(M) per step — M is a fixed hyperparameter (e.g. 64)
    - Slots stay on S³ unconditionally (normalize after each write)
    - Write is selective: only high-coherence tokens update a slot
    - Read produces a real-valued context vector added to the layer output
    - Slots are sequence-position state (not parameters) — reset each forward pass
    - proj_slot compresses K*4 → slot_dim first, so proj_read is M*slot_dim → D
      (avoids the M*K*4 → D linear being enormous)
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

    def __init__(self, d_model: int, K: int, n_slots: int = 64, slot_dim: int = 16):
        super().__init__()
        self.K = K
        self.M = n_slots
        self.slot_dim = slot_dim

        # Learned initial slot orientations — one unit quaternion per slot per channel
        # Init as identity (1, 0, 0, 0) so slots start neutral
        self.slots_init = nn.Parameter(torch.zeros(1, n_slots, K, 4))
        nn.init.constant_(self.slots_init[..., 0], 1.0)

        # Per-slot write gate (pre-sigmoid), init negative = conservative writes
        self.w_write = nn.Parameter(torch.full((n_slots,), -2.0))

        # Compress each slot from K*4 floats down to slot_dim before aggregating
        # This keeps proj_read input size = M * slot_dim (small)
        self.proj_slot = nn.Linear(K * 4, slot_dim, bias=False)
        self.proj_read = nn.Linear(n_slots * slot_dim, d_model, bias=False)

        nn.init.normal_(self.proj_slot.weight, std=0.02)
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
        slot_dim = self.slot_dim

        # Initialize slots for this batch from learned init — (B, M, K, 4)
        slots = normalize_quat(self.slots_init).expand(B, -1, -1, -1).clone()

        write_threshold = torch.sigmoid(self.w_write)  # (M,)

        # Pre-allocate output to avoid building a Python list of T tensors
        context = torch.zeros(B, T, M * slot_dim, device=states.device, dtype=states.dtype)

        for t in range(T):
            s_t = states[:, t]  # (B, K, 4)

            # Coherence: ⟨s_t, slot_k⟩² averaged over K channels → (B, M)
            coherence = (slots * s_t.unsqueeze(1)).sum(dim=-1).square().mean(dim=-1)

            # Compress slots: (B, M, K*4) → (B, M, slot_dim)
            slot_flat = slots.reshape(B, M, K * 4)
            slot_compressed = self.proj_slot(slot_flat)  # (B, M, slot_dim)

            # Read: weight compressed slots by coherence, flatten → (B, M*slot_dim)
            weights = coherence.unsqueeze(-1)             # (B, M, 1)
            context[:, t] = (slot_compressed * weights).reshape(B, M * slot_dim)

            # Write: gate = coherence * write_threshold → (B, M, 1, 1)
            gate = (coherence * write_threshold.unsqueeze(0)).unsqueeze(-1).unsqueeze(-1)
            slots = normalize_quat(slots + gate * s_t.unsqueeze(1))

        # Project aggregated slot reads to D
        return self.proj_read(context)  # (B, T, D)
