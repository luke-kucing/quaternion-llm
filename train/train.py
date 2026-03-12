"""
Q-LLM training loop.

Usage:
    uv run train/train.py --config smoke          # fast smoke test on CPU
    uv run train/train.py --config tinystories-small
    uv run train/train.py --config 350M

Supports CPU, MPS (Apple Silicon), and CUDA automatically.
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from quaternion_llm.model import QLLM, CONFIGS as MODEL_CONFIGS

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from config import TRAIN_CONFIGS
from data import make_dataloader


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    # SSM/quaternion parameters should not be weight-decayed (they live on manifolds)
    # Everything else uses standard weight decay
    decay_params = []
    no_decay_params = []

    no_decay_names = {"s0", "alpha", "beta"}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Bias terms, LayerNorm, and quaternion state params: no decay
        if any(nd in name for nd in no_decay_names) or "norm" in name or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params,    "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
    )


def cosine_lr(step: int, warmup: int, max_steps: int, base_lr: float, min_lr: float = 0.0) -> float:
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def estimate_val_loss(model, val_loader, device, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def train(config_name: str):
    cfg = TRAIN_CONFIGS[config_name]
    model_cfg = MODEL_CONFIGS[cfg.model_size]
    device = get_device(cfg.device)

    print(f"Config:  {config_name}")
    print(f"Model:   {cfg.model_size}")
    print(f"Device:  {device}")
    print(f"Seq len: {cfg.seq_len}")
    print()

    model = QLLM(model_cfg).to(device)

    val_split = "validation" if cfg.dataset == "roneneldan/TinyStories" else "test"
    val_max = max(cfg.max_samples // 10, 1000) if cfg.max_samples else 0

    train_loader = make_dataloader(
        cfg.dataset, cfg.tokenizer, "train",
        cfg.seq_len, cfg.batch_size, cfg.max_samples, shuffle=True,
    )
    val_loader = make_dataloader(
        cfg.dataset, cfg.tokenizer, val_split,
        cfg.seq_len, cfg.batch_size, val_max, shuffle=False,
    )

    optimizer = make_optimizer(model, cfg)

    total_steps = cfg.max_steps or (len(train_loader) * cfg.num_epochs)
    min_lr = cfg.learning_rate / 10

    out_dir = Path(cfg.out_dir) / config_name
    out_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()

    for epoch in range(cfg.num_epochs):
        for x, y in train_loader:
            if cfg.max_steps and step >= cfg.max_steps:
                break

            lr = cosine_lr(step, cfg.warmup_steps, total_steps, cfg.learning_rate, min_lr)
            set_lr(optimizer, lr)

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()

            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()
            step += 1

            if step % cfg.log_every == 0:
                elapsed = time.time() - t0
                tokens_per_sec = step * cfg.batch_size * cfg.seq_len / elapsed
                print(
                    f"step {step:6d} | loss {loss.item():.4f} | "
                    f"lr {lr:.2e} | {tokens_per_sec:,.0f} tok/s"
                )

            if step % cfg.val_every == 0:
                val_loss = estimate_val_loss(model, val_loader, device)
                print(f"  val loss: {val_loss:.4f}")

            if step % cfg.save_every == 0:
                ckpt = out_dir / f"step_{step:07d}.pt"
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "model_config": model_cfg,
                }, ckpt)
                print(f"  saved {ckpt}")

    val_loss = estimate_val_loss(model, val_loader, device)
    print(f"\nFinal val loss: {val_loss:.4f}")

    ckpt = out_dir / "final.pt"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": cfg,
        "model_config": model_cfg,
    }, ckpt)
    print(f"Saved {ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="smoke", choices=list(TRAIN_CONFIGS.keys()))
    args = parser.parse_args()
    train(args.config)
