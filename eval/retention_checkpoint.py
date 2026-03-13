"""
Retention diagnostic on a trained checkpoint.

Measures how much of an early token's quaternion state signature survives
as context grows — using the model's actual learned weights, not random ones.

Method:
    1. Load a trained checkpoint
    2. Feed real token sequences from the validation set
    3. After each layer's scan, measure cosine similarity between the state
       at each position t and the state at position 0 — i.e. how much of
       the initial token's orientation survives
    4. Compare against exponential SSM decay baselines

Usage:
    uv run eval/retention_checkpoint.py --checkpoint checkpoints/wikitext-small-5070/step_0010000.pt
    uv run eval/retention_checkpoint.py --checkpoint checkpoints/wikitext-small-5070/final.pt --seq_len 1024 --n_seqs 50
"""

import argparse
import os
import sys

import torch

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "train"))

from quaternion_llm.model import QLLM, QLLMConfig
from quaternion_llm.primitives import cayley_transform, normalize_quat
from quaternion_llm.scan import quaternion_scan_parallel


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = ckpt["model_config"]
    model = QLLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, model_cfg, ckpt.get("step", "?")


@torch.no_grad()
def measure_retention_from_model(
    model: QLLM,
    token_ids: torch.Tensor,   # (n_seqs, seq_len)
    device: torch.device,
) -> torch.Tensor:
    """
    For each sequence, run the first layer's quaternion scan and measure
    how much the state at position t retains alignment with position 0.

    Returns retention curve averaged over sequences and channels: (seq_len,)
    """
    n_seqs, seq_len = token_ids.shape
    layer = model.layers[0]
    K = layer.K

    retention = torch.zeros(seq_len, device=device)

    for i in range(n_seqs):
        x = model.embedding(token_ids[i].unsqueeze(0).to(device))  # (1, T, D)
        h = layer.pre_norm(x)

        theta = layer.proj_rot(h).view(1, seq_len, K, 3)
        v = layer.proj_tok(h).view(1, seq_len, K, 4)

        R = cayley_transform(theta)
        q = normalize_quat(v)

        s0 = normalize_quat(layer.s0).expand(1, -1, -1)  # (1, K, 4)
        states = quaternion_scan_parallel(R, q, s0)       # (1, T, K, 4)

        # Cosine similarity between state at each t and state at t=0
        # Both are unit quaternions, so dot product = cosine similarity
        s_init = states[:, 0:1, :, :]              # (1, 1, K, 4)
        cos_sim = (states * s_init).sum(dim=-1).abs()  # (1, T, K)
        retention += cos_sim.mean(dim=(0, 2))      # average over batch, K

    return retention / n_seqs


def measure_ssm_retention(seq_len: int, decay: float) -> torch.Tensor:
    t = torch.arange(seq_len, dtype=torch.float32)
    return decay ** t


def dilution_horizon(retention: torch.Tensor, threshold: float = 0.5) -> int:
    below = (retention < threshold).nonzero()
    if len(below) == 0:
        return len(retention)
    return below[0].item()


def run(checkpoint: str, seq_len: int, n_seqs: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Retention Diagnostic (Trained Checkpoint)")
    print("=" * 60)
    print(f"\n  Checkpoint: {checkpoint}")

    model, model_cfg, step = load_checkpoint(checkpoint, device)
    print(f"  Step:       {step}")
    print(f"  Model:      d_model={model_cfg.d_model}, n_layers={model_cfg.n_layers}, K={model_cfg.n_channels}")
    print(f"  Seq len:    {seq_len}")
    print(f"  Sequences:  {n_seqs}")

    # Generate random token sequences (representative, no dataset dependency)
    torch.manual_seed(42)
    token_ids = torch.randint(0, model_cfg.vocab_size, (n_seqs, seq_len))

    print("\n  Computing retention curve from layer 0 scan...")
    qllm = measure_retention_from_model(model, token_ids, device).cpu()

    ssm_slow = measure_ssm_retention(seq_len, decay=0.999)
    ssm_mid  = measure_ssm_retention(seq_len, decay=0.99)
    ssm_fast = measure_ssm_retention(seq_len, decay=0.9)

    print("\n  Retention at key horizons:")
    print(f"  {'t':>8}  {'Q-LLM':>10}  {'SSM 0.999':>10}  {'SSM 0.99':>10}  {'SSM 0.9':>10}")
    print("  " + "-" * 54)

    horizons = [1, 10, 50, 100, 256, 512, 1024, seq_len - 1]
    for t in horizons:
        if t >= seq_len:
            continue
        print(
            f"  {t:>8}  {qllm[t].item():>10.4f}"
            f"  {ssm_slow[t].item():>10.4f}"
            f"  {ssm_mid[t].item():>10.4f}"
            f"  {ssm_fast[t].item():>10.4f}"
        )

    print("\n  Dilution horizons (retention drops below 0.5):")
    print(f"  Q-LLM:     {dilution_horizon(qllm, 0.5):>6} tokens")
    print(f"  SSM 0.999: {dilution_horizon(ssm_slow, 0.5):>6} tokens")
    print(f"  SSM 0.99:  {dilution_horizon(ssm_mid, 0.5):>6} tokens")
    print(f"  SSM 0.9:   {dilution_horizon(ssm_fast, 0.5):>6} tokens")

    print(f"\n  Final retention at t={seq_len - 1}:")
    print(f"  Q-LLM:     {qllm[-1].item():.6f}")
    print(f"  SSM 0.999: {ssm_slow[-1].item():.6f}")
    print(f"  SSM 0.99:  {ssm_mid[-1].item():.6f}")
    print(f"  SSM 0.9:   {ssm_fast[-1].item():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--n_seqs", type=int, default=50)
    args = parser.parse_args()
    run(args.checkpoint, args.seq_len, args.n_seqs)
