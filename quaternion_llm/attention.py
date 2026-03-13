"""
Causal self-attention layer, drop-in compatible with QLLMLayer.

Input:  (batch, seq_len, D)
Output: (batch, seq_len, D)

Standard multi-head causal attention with pre-norm and residual.
Uses F.scaled_dot_product_attention which dispatches to FlashAttention
when available (PyTorch >= 2.0 with CUDA).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Drop-in replacement for QLLMLayer in hybrid models — same input/output
    signature (batch, seq_len, D) -> (batch, seq_len, D).
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.pre_norm = nn.LayerNorm(d_model)

        # Fused QKV projection
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)

        self.layer_scale = nn.Parameter(torch.ones(d_model) * 0.1)

        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        nn.init.normal_(self.qkv.weight, std=0.02)
        with torch.no_grad():
            nn.init.normal_(self.proj_out.weight, std=0.02)
            self.proj_out.weight.mul_(1.0 / math.sqrt(n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        h = self.pre_norm(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, n_heads, head_dim)

        # (B, n_heads, T, head_dim) for scaled_dot_product_attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Causal mask, dispatches to FlashAttention when available
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).reshape(B, T, D)
        y = self.proj_out(out)

        return x + self.layer_scale * y
