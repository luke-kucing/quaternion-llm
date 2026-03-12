"""
Full Q-LLM model and configs.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layer import QLLMLayer


@dataclass
class QLLMConfig:
    vocab_size: int = 32000
    d_model: int = 1024
    n_channels: int = 1024   # K: quaternion channels per layer
    n_layers: int = 24
    max_seq_len: int = 8192
    # Hybrid: insert full attention every `attn_every` layers (0 = pure recurrent)
    attn_every: int = 0


# Matched parameter budgets for scaling experiments
CONFIGS = {
    "350M": QLLMConfig(d_model=1024, n_channels=1024, n_layers=24),
    "1.3B": QLLMConfig(d_model=2048, n_channels=2048, n_layers=24),
    "3B":   QLLMConfig(d_model=2560, n_channels=2560, n_layers=32),
    # Hybrid variants
    "350M-hybrid": QLLMConfig(d_model=1024, n_channels=1024, n_layers=24, attn_every=6),
    "1.3B-hybrid": QLLMConfig(d_model=2048, n_channels=2048, n_layers=24, attn_every=6),
}


class QLLM(nn.Module):
    """
    Q-LLM: quaternion recurrence language model.

    Token Embedding -> [QLLMLayer x N] -> LayerNorm -> Vocab Head

    Embedding and head are standard — identical to any LM.
    The quaternion math is internal to each QLLMLayer.
    """

    def __init__(self, config: QLLMConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([
            QLLMLayer(config.d_model, config.n_channels, config.n_layers)
            for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying
        self.head.weight = self.embedding.weight

        nn.init.normal_(self.embedding.weight, std=0.02)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"Parameters: {n_params:,} ({n_params/1e6:.0f}M)")

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ):
        B, T = idx.shape
        assert T <= self.config.max_seq_len

        x = self.embedding(idx)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss
