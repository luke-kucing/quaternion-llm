"""
Q-LLM models and configs.

Three model variants:
    QLLM        — pure quaternion recurrence (baseline)
    QLLMHybrid  — quaternion recurrence + causal attention every N layers
    QLMMQAM     — quaternion recurrence + quaternion associative memory
"""

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layer import QLLMLayer
from .attention import CausalSelfAttention
from .qam import QAMLayer


@dataclass
class QLLMConfig:
    # SmolLM2 tokenizer vocab size (modern BPE, replaces GPT-2's 50257)
    vocab_size: int = 49152
    d_model: int = 1024
    n_channels: int = 1024   # K: quaternion channels per layer
    n_layers: int = 24
    max_seq_len: int = 8192
    # Hybrid: attention every this many layers (0 = pure recurrence)
    attn_every: int = 0
    # Attention heads (used when attn_every > 0)
    n_heads: int = 8
    # QAM: number of memory slots per layer (0 = no QAM)
    n_slots: int = 0


# Matched parameter budgets for scaling experiments.
# d_model == n_channels so every layer is compute-balanced.
CONFIGS = {
    # Development / validation
    "tiny":  QLLMConfig(d_model=64,   n_channels=16,   n_layers=2,  max_seq_len=512),
    "small": QLLMConfig(d_model=512,  n_channels=128,  n_layers=8,  max_seq_len=4096),

    # Hybrid variants (attention every 4th layer)
    "small-hybrid":  QLLMConfig(d_model=512,  n_channels=128,  n_layers=8,  max_seq_len=4096, attn_every=4, n_heads=8),
    "360M-hybrid":   QLLMConfig(d_model=1024, n_channels=1024, n_layers=24, max_seq_len=8192, attn_every=4, n_heads=16),

    # QAM variants (64 memory slots on each layer)
    "small-qam":  QLLMConfig(d_model=512,  n_channels=128,  n_layers=8,  max_seq_len=4096, n_slots=64),
    "360M-qam":   QLLMConfig(d_model=1024, n_channels=1024, n_layers=24, max_seq_len=8192, n_slots=64),

    # GPU training targets (pure recurrence)
    "360M":  QLLMConfig(d_model=1024, n_channels=1024, n_layers=24, max_seq_len=8192),
    "1B":    QLLMConfig(d_model=1536, n_channels=1536, n_layers=24, max_seq_len=8192),
    "3B":    QLLMConfig(d_model=2560, n_channels=2560, n_layers=32, max_seq_len=8192),
    "7B":    QLLMConfig(d_model=4096, n_channels=4096, n_layers=32, max_seq_len=8192),
    "13B":   QLLMConfig(d_model=5120, n_channels=5120, n_layers=40, max_seq_len=8192),
}


def _build_layers(config: QLLMConfig) -> nn.ModuleList:
    """
    Build the layer stack for any model variant.

    - attn_every > 0: replace every Nth layer with CausalSelfAttention
    - n_slots > 0: attach a QAMLayer to each QLLMLayer
    - both can be combined (hybrid + QAM on the recurrent layers)
    """
    layers = []
    for i in range(config.n_layers):
        if config.attn_every > 0 and (i + 1) % config.attn_every == 0:
            layers.append(CausalSelfAttention(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_layers=config.n_layers,
            ))
        else:
            qam = None
            if config.n_slots > 0:
                qam = QAMLayer(
                    d_model=config.d_model,
                    K=config.n_channels,
                    n_slots=config.n_slots,
                )
            layers.append(QLLMLayer(
                config.d_model,
                config.n_channels,
                config.n_layers,
                qam=qam,
            ))
    return nn.ModuleList(layers)


class QLLM(nn.Module):
    """
    Q-LLM: quaternion recurrence language model.

    Handles all three variants depending on config:
      - Pure recurrence (attn_every=0, n_slots=0)
      - Hybrid with attention (attn_every > 0)
      - With QAM memory (n_slots > 0)
      - Hybrid + QAM (both set)

    Token Embedding -> [layers] -> LayerNorm -> Vocab Head
    """

    def __init__(self, config: QLLMConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = _build_layers(config)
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
