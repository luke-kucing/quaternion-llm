"""
Quaternion Associative Memory (QAM).

A fixed set of M memory slots on S³, with coherence-gated read.
Fully parallel — no sequential loop, no autograd graph explosion.

Architecture:
    Slots: M learned unit quaternions per channel (parameters, not state)
    Read:  coherence[t,k] = ⟨s_t, slot_k⟩² — how well does state at t
           match slot k? Weight slot k's compressed representation by this,
           sum over slots, project to ℝᴰ.

This is equivalent to a soft content-addressable lookup:
    "Given the current quaternion state, which memory slots are relevant?"

The key difference from attention:
    - Keys are fixed learned quaternions on S³ (not input-dependent)
    - Similarity is quaternion coherence ⟨s,q⟩² (geometric, on S³)
    - No value projection — the slot quaternions ARE the values
    - O(M) per position, O(M×T) total — no O(T²) attention matrix

Why not sequential update:
    Sequential slot updates require T autograd steps per layer, making the
    backward graph enormous and slow to build. Fixed learned slots trained
    via gradient descent achieve the same specialization over training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QAMLayer(nn.Module):
    """
    Quaternion Associative Memory layer.

    Sits after the quaternion scan output. Takes the scan states and
    produces an additional context signal via coherence-weighted slot lookup.

    Input:  states (batch, seq_len, K, 4) — quaternion scan output on S³
    Output: context (batch, seq_len, D)   — real-valued memory readout
    """

    def __init__(self, d_model: int, K: int, n_slots: int = 64, slot_dim: int = 16):
        super().__init__()
        self.K = K
        self.M = n_slots
        self.slot_dim = slot_dim

        # Learned slot quaternions — M slots, each K unit quaternions on S³
        # Init as identity so slots start neutral, specialize during training
        self.slots = nn.Parameter(torch.zeros(n_slots, K, 4))
        nn.init.constant_(self.slots[..., 0], 1.0)
        # Small random perturbation so slots start distinct
        with torch.no_grad():
            self.slots.data += torch.randn_like(self.slots) * 0.01
            self.slots.data = F.normalize(self.slots.data, dim=-1)

        # Compress each slot K*4 → slot_dim, then aggregate M slots → D
        self.proj_slot = nn.Linear(K * 4, slot_dim, bias=False)
        self.proj_read = nn.Linear(n_slots * slot_dim, d_model, bias=False)

        nn.init.normal_(self.proj_slot.weight, std=0.02)
        nn.init.normal_(self.proj_read.weight, std=0.02)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: (B, T, K, 4) quaternion scan output on S³
        Returns:
            context: (B, T, D) memory readout
        """
        B, T, K, _ = states.shape
        M = self.M
        slot_dim = self.slot_dim

        # Normalize slots onto S³ (they drift slightly during training)
        slots = F.normalize(self.slots, dim=-1)  # (M, K, 4)

        # Coherence: ⟨state_t, slot_k⟩² averaged over K channels
        # states: (B, T, K, 4), slots: (M, K, 4)
        # → coherence: (B, T, M)
        # Use einsum to avoid manual broadcasting across K and 4 dims
        coherence = torch.einsum("btkd,mkd->btmk", states, slots).square().mean(dim=-1)  # (B, T, M)

        # Compress slots: (M, K*4) → (M, slot_dim)
        slot_vecs = self.proj_slot(slots.reshape(M, K * 4))  # (M, slot_dim)

        # Read: weight slot vectors by coherence, flatten
        # coherence: (B, T, M, 1) * slot_vecs: (M, slot_dim) → (B, T, M, slot_dim)
        weighted = coherence.unsqueeze(-1) * slot_vecs.unsqueeze(0).unsqueeze(0)
        # flatten slots: (B, T, M*slot_dim)
        weighted = weighted.reshape(B, T, M * slot_dim)

        return self.proj_read(weighted)  # (B, T, D)
