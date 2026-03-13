"""
Q-LLM layer: selective quaternion recurrence + magnitude gating.
"""

import math
import torch
import torch.nn as nn

from .primitives import cayley_transform, normalize_quat
from .scan import quaternion_scan_parallel, magnitude_scan


class QLLMLayer(nn.Module):
    """
    One layer of Q-LLM.

    Input:  (batch, seq_len, D) real-valued token embeddings
    Output: (batch, seq_len, D) real-valued updated embeddings

    Architecture:
      Pre-norm -> quaternion scan -> D skip -> scaled residual add

    Three gradient highways prevent vanishing at depth:
      1. D skip: direct x -> y path bypassing the scan entirely
      2. layer_scale (init 0.1): keeps each layer's contribution small so
         gradients can reach early layers without exploding
      3. Pre-norm: normalizes before the recurrent block, not after

    Optional QAM: if a QAMLayer is passed, its context output is added
    to the scan output before the residual, giving the layer access to
    addressable long-range memory.
    """

    def __init__(self, d_model: int, n_channels: int, n_layers: int = 1, qam=None):
        super().__init__()
        self.d_model = d_model
        self.K = n_channels
        self.qam = qam

        self.pre_norm = nn.LayerNorm(d_model)

        self.proj_rot = nn.Linear(d_model, n_channels * 3, bias=False)
        self.proj_tok = nn.Linear(d_model, n_channels * 4, bias=False)

        self.s0 = nn.Parameter(torch.zeros(1, n_channels, 4))
        nn.init.constant_(self.s0[..., 0], 1.0)

        self.alpha = nn.Parameter(torch.zeros(n_channels))
        self.beta = nn.Parameter(torch.zeros(n_channels))

        self.proj_out = nn.Linear(n_channels * 4, d_model, bias=False)

        self.D_skip = nn.Linear(d_model, d_model, bias=False)

        self.layer_scale = nn.Parameter(torch.ones(d_model) * 0.1)

        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        nn.init.orthogonal_(self.proj_rot.weight)
        nn.init.orthogonal_(self.proj_tok.weight)
        with torch.no_grad():
            nn.init.orthogonal_(self.proj_out.weight)
            self.proj_out.weight.mul_(1.0 / math.sqrt(n_layers))
        nn.init.normal_(self.D_skip.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        K = self.K

        h = self.pre_norm(x)

        theta = self.proj_rot(h).view(B, T, K, 3)
        v = self.proj_tok(h).view(B, T, K, 4)

        R = cayley_transform(theta)
        q = normalize_quat(v)

        s0 = normalize_quat(self.s0).expand(B, -1, -1)
        states = quaternion_scan_parallel(R, q, s0)

        s_prev = torch.cat([s0.unsqueeze(1), states[:, :-1]], dim=1)
        coherence = (s_prev * q).sum(dim=-1).square()  # (B, T, K) in [0, 1]

        magnitudes = magnitude_scan(coherence, self.alpha, self.beta)

        scan_out = self.proj_out(
            (states * magnitudes.unsqueeze(-1)).reshape(B, T, K * 4)
        )

        # Optional QAM: add addressable memory context to scan output
        if self.qam is not None:
            scan_out = scan_out + self.qam(states)

        y = scan_out + self.D_skip(h)

        return x + self.layer_scale * y
