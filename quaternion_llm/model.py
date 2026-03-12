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
    # SmolLM2 tokenizer vocab size (modern BPE, replaces GPT-2's 50257)
    vocab_size: int = 49152
    d_model: int = 1024
    n_channels: int = 1024   # K: quaternion channels per layer
    n_layers: int = 24
    max_seq_len: int = 8192


# Matched parameter budgets for scaling experiments.
# d_model == n_channels so every layer is compute-balanced.
# Parameter counts are approximate (exclude embedding table).
CONFIGS = {
    # Development / validation
    "tiny":  QLLMConfig(d_model=64,   n_channels=16,   n_layers=2,  max_seq_len=512),   # ~3M
    "small": QLLMConfig(d_model=512,  n_channels=128,  n_layers=8,  max_seq_len=512),   # ~55M

    # GPU training targets
    "360M":  QLLMConfig(d_model=1024, n_channels=1024, n_layers=24, max_seq_len=8192),  # ~360M
    "1B":    QLLMConfig(d_model=1536, n_channels=1536, n_layers=24, max_seq_len=8192),  # ~1B
    "3B":    QLLMConfig(d_model=2560, n_channels=2560, n_layers=32, max_seq_len=8192),  # ~3B
    "7B":    QLLMConfig(d_model=4096, n_channels=4096, n_layers=32, max_seq_len=8192),  # ~7B
    "13B":   QLLMConfig(d_model=5120, n_channels=5120, n_layers=40, max_seq_len=8192),  # ~13B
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
