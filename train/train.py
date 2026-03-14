"""
Q-LLM training loop.

Usage:
    uv run train/train.py --config smoke              # fast smoke test on CPU/MPS
    uv run train/train.py --config tinystories-small
    uv run train/train.py --config 3B-a6000
    uv run train/train.py --config 7B-thor --grad_accum 8

Supports CPU, MPS (Apple Silicon), and CUDA automatically.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from quaternion_llm.model import QLLM, CONFIGS as MODEL_CONFIGS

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
    # Quaternion state params (s0, alpha, beta) live on manifolds — no weight decay
    # LayerNorm and bias terms also excluded per standard practice
    no_decay_names = {"s0", "alpha", "beta"}

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay_names) or "norm" in name or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay,    "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
    )


def cosine_lr(step: int, warmup: int, max_steps: int, base_lr: float, min_lr: float) -> float:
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


def train(config_name: str, grad_accum: int = 1):
    cfg = TRAIN_CONFIGS[config_name]
    model_cfg = MODEL_CONFIGS[cfg.model_size]
    device = get_device(cfg.device)

    effective_batch = cfg.batch_size * grad_accum

    print(f"Config:          {config_name}")
    print(f"Model:           {cfg.model_size}")
    print(f"Device:          {device}")
    print(f"Seq len:         {cfg.seq_len}")
    print(f"Batch size:      {cfg.batch_size} (x{grad_accum} accum = {effective_batch} effective)")
    print()

    model = QLLM(model_cfg).to(device)

    val_split = "validation" if cfg.dataset == "roneneldan/TinyStories" else "validation"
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

    # An optimizer step happens every grad_accum micro-batches
    total_steps = cfg.max_steps or (len(train_loader) * cfg.num_epochs // grad_accum)
    min_lr = cfg.learning_rate / 10

    out_dir = Path(cfg.out_dir) / config_name
    out_dir.mkdir(parents=True, exist_ok=True)

    step = 0          # optimizer steps (after accumulation)
    micro_step = 0    # individual forward passes
    t0 = time.time()

    for epoch in range(cfg.num_epochs):
        if cfg.max_steps and step >= cfg.max_steps:
            break
        optimizer.zero_grad()

        for x, y in train_loader:
            if cfg.max_steps and step >= cfg.max_steps:
                break

            x, y = x.to(device), y.to(device)

            # Scale loss by accumulation steps so gradients average correctly
            _, loss = model(x, y)
            (loss / grad_accum).backward()
            micro_step += 1

            if micro_step % grad_accum == 0:
                lr = cosine_lr(step, cfg.warmup_steps, total_steps, cfg.learning_rate, min_lr)
                set_lr(optimizer, lr)

                if cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

                optimizer.step()
                optimizer.zero_grad()
                step += 1

                if step % cfg.log_every == 0:
                    elapsed = time.time() - t0
                    tokens_per_sec = micro_step * cfg.batch_size * cfg.seq_len / elapsed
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
                        "grad_accum": grad_accum,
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
        "grad_accum": grad_accum,
    }, ckpt)
    print(f"Saved {ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="smoke", choices=list(TRAIN_CONFIGS.keys()))
    parser.add_argument(
        "--grad_accum", type=int, default=1,
        help="Gradient accumulation steps. Effective batch = batch_size * grad_accum."
    )
    args = parser.parse_args()
    train(args.config, args.grad_accum)
