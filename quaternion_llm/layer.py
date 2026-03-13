"""
Q-LLM layer: selective quaternion recurrence + magnitude gating.
"""

import torch
import torch.nn as nn

from .primitives import cayley_transform, normalize_quat
from .scan import quaternion_scan_sequential, quaternion_scan_parallel, magnitude_scan


class QLLMLayer(nn.Module):
    """
    One layer of Q-LLM.

    Input:  (batch, seq_len, D) real-valued token embeddings
    Output: (batch, seq_len, D) real-valued updated embeddings

    Two parallel paths:
      Orientation (S^3): purely multiplicative quaternion scan, no decay
      Magnitude   (R+):  gated scalar recurrence, normal decay

    Forward pass ops: GEMMs, Cayley (11 muls + 1 div), rsqrt, Hamilton products.
    No sin, cos, or exp.
    """

    def __init__(self, d_model: int, n_channels: int, n_layers: int = 1):
        """
        Args:
            d_model:    model dimension D
            n_channels: number of independent quaternion channels K
            n_layers:   total layers in model (for output projection scaling)
        """
        super().__init__()
        self.d_model = d_model
        self.K = n_channels

        # Input projections
        self.proj_rot = nn.Linear(d_model, n_channels * 3, bias=False)
        self.proj_tok = nn.Linear(d_model, n_channels * 4, bias=False)

        # Learned initial state — starts as identity quaternion (1, 0, 0, 0)
        self.s0 = nn.Parameter(torch.zeros(1, n_channels, 4))
        nn.init.constant_(self.s0[..., 0], 1.0)

        # Magnitude gating parameters
        self.alpha = nn.Parameter(torch.zeros(n_channels))  # decay rate
        self.beta = nn.Parameter(torch.zeros(n_channels))   # input gate

        # Output projection
        self.proj_out = nn.Linear(n_channels * 4, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        import math
        # Orthogonal init on input projections: unit singular values, stable
        # gradient flow through the recurrence, maximum channel diversity.
        nn.init.orthogonal_(self.proj_rot.weight)
        nn.init.orthogonal_(self.proj_tok.weight)
        # Output projection scaled by 1/sqrt(n_layers): each layer contributes
        # equally to the residual stream without blowing up variance at depth.
        # Orthogonal gives the right direction diversity; scaling controls magnitude.
        with torch.no_grad():
            nn.init.orthogonal_(self.proj_out.weight)
            self.proj_out.weight.mul_(1.0 / math.sqrt(n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        K = self.K

        # Project to rotation params and token quaternion params
        theta = self.proj_rot(x).view(B, T, K, 3)
        v = self.proj_tok(x).view(B, T, K, 4)

        # Cayley transform -> unit rotation quaternions (no trig)
        R = cayley_transform(theta)

        # Normalize -> unit token quaternions (rsqrt)
        q = normalize_quat(v)

        # Quaternion recurrence scan: s_t = R_t * s_{t-1} * q_t
        # ||s_t|| = 1 for all t. Cannot decay.
        # Parallel scan at train time: O(log T) depth vs O(T) sequential.
        s0 = normalize_quat(self.s0).expand(B, -1, -1)
        states = quaternion_scan_parallel(R, q, s0)

        # Phase coherence: how aligned is each token with the previous state?
        # Computed before the state update — measures "surprise"
        s_prev = torch.cat([s0.unsqueeze(1), states[:, :-1]], dim=1)
        coherence = (s_prev * q).sum(dim=-1).square()  # (B, T, K) in [0, 1]

        # Magnitude recurrence (this CAN decay — by design)
        magnitudes = magnitude_scan(coherence, self.alpha, self.beta)

        # Gate orientations by magnitude and project back to R^D
        gated = states * magnitudes.unsqueeze(-1)
        out = self.proj_out(gated.reshape(B, T, K * 4))

        return self.norm(out + x)
