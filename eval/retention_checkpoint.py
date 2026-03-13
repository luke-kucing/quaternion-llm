"""
Retention diagnostic on a trained checkpoint.

Same needle-in-a-haystack measurement as retention.py but using the model's
actual learned projection weights rather than random quaternions.

Method:
    1. Load a trained checkpoint
    2. Project real token sequences through the model's learned proj_rot/proj_tok
    3. Run layer 0's quaternion scan with a sentinel token injected at position 0
    4. Measure ⟨state_t, s_sentinel⟩² vs the noise floor (random token at pos 0)
    5. Compare SNR against exponential SSM decay baselines

Usage:
    uv run eval/retention_checkpoint.py --checkpoint checkpoints/wikitext-small-5070/final.pt
    uv run eval/retention_checkpoint.py --checkpoint checkpoints/wikitext-small-5070/step_0016000.pt --seq_len 1024 --n_seqs 50
"""

import argparse
import os
import sys

import torch

repo_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "train"))

from quaternion_llm.model import QLLM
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
def measure_rotation_magnitudes(
    model: QLLM,
    token_ids: torch.Tensor,   # (n_seqs, seq_len)
    device: torch.device,
) -> dict:
    """
    Measures how large the learned rotations actually are.

    For each rotation quaternion R = (w, x, y, z), the rotation angle is
    2 * arccos(|w|). A near-identity rotation has w ≈ 1, angle ≈ 0.
    A maximal rotation has w ≈ 0, angle ≈ π.

    Returns stats across all sequences, positions, and channels.
    """
    n_seqs, seq_len = token_ids.shape
    layer = model.layers[0]
    K = layer.K

    all_angles = []

    for i in range(n_seqs):
        x = model.embedding(token_ids[i].unsqueeze(0).to(device))
        h = layer.pre_norm(x)
        theta = layer.proj_rot(h).view(1, seq_len, K, 3)
        R = cayley_transform(theta)  # (1, T, K, 4)

        # w component = R[..., 0], rotation angle = 2 * arccos(|w|)
        w = R[..., 0].abs().clamp(max=1.0)
        angles = 2 * torch.acos(w)  # in radians, (1, T, K)
        all_angles.append(angles.reshape(-1).cpu())

    angles = torch.cat(all_angles)
    return {
        "mean_deg":   angles.mean().item() * 180 / 3.14159,
        "median_deg": angles.median().item() * 180 / 3.14159,
        "p95_deg":    angles.quantile(0.95).item() * 180 / 3.14159,
        "max_deg":    angles.max().item() * 180 / 3.14159,
        "near_identity_frac": (angles < 0.1).float().mean().item(),  # < ~6 degrees
    }


@torch.no_grad()
def measure_sentinel_retention(
    model: QLLM,
    token_ids: torch.Tensor,   # (n_seqs, seq_len)
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (signal, noise) each of shape (seq_len,).

    signal[t] = mean ⟨state_t, s_sentinel⟩² with sentinel at position 0
    noise[t]  = mean ⟨state_t, s_random⟩²   with random token at position 0

    Uses the model's learned proj_rot / proj_tok weights.
    """
    n_seqs, seq_len = token_ids.shape
    layer = model.layers[0]
    K = layer.K

    signal = torch.zeros(seq_len, device=device)
    noise  = torch.zeros(seq_len, device=device)

    for i in range(n_seqs):
        x = model.embedding(token_ids[i].unsqueeze(0).to(device))  # (1, T, D)
        h = layer.pre_norm(x)

        theta = layer.proj_rot(h).view(1, seq_len, K, 3)
        v     = layer.proj_tok(h).view(1, seq_len, K, 4)

        R = cayley_transform(theta)           # (1, T, K, 4) — shared rotations
        q = normalize_quat(v)                 # (1, T, K, 4) — token quaternions

        # Sentinel: the projected quaternion of the actual token at position 0
        s_sentinel = q[:, 0:1, :, :]         # (1, 1, K, 4)

        # Signal run: sentinel at position 0 (already the case — no change)
        s0 = normalize_quat(layer.s0).expand(1, -1, -1)
        states_signal = quaternion_scan_parallel(R, q, s0)  # (1, T, K, 4)

        # Noise run: replace position 0 with a different random token quaternion
        q_noise = q.clone()
        q_noise[:, 0] = normalize_quat(torch.randn_like(q[:, 0]))
        states_noise = quaternion_scan_parallel(R, q_noise, s0)

        # ⟨state_t, s_sentinel⟩² — how much sentinel orientation is in the state
        sig = (states_signal * s_sentinel).sum(dim=-1).square()  # (1, T, K)
        noi = (states_noise  * s_sentinel).sum(dim=-1).square()  # (1, T, K)

        signal += sig.mean(dim=(0, 2))
        noise  += noi.mean(dim=(0, 2))

    return signal / n_seqs, noise / n_seqs


def measure_ssm_retention(seq_len: int, decay: float) -> torch.Tensor:
    t = torch.arange(seq_len, dtype=torch.float32)
    return decay ** t


def dilution_horizon(snr: torch.Tensor, threshold: float = 0.1) -> int:
    below = (snr < threshold).nonzero()
    if len(below) == 0:
        return len(snr)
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

    torch.manual_seed(42)
    token_ids = torch.randint(0, model_cfg.vocab_size, (n_seqs, seq_len))

    print("\n  Measuring rotation magnitudes from layer 0...")
    rot = measure_rotation_magnitudes(model, token_ids, device)
    print(f"  Mean rotation:      {rot['mean_deg']:.2f} deg")
    print(f"  Median rotation:    {rot['median_deg']:.2f} deg")
    print(f"  95th pct rotation:  {rot['p95_deg']:.2f} deg")
    print(f"  Max rotation:       {rot['max_deg']:.2f} deg")
    print(f"  Near-identity (<6°):{rot['near_identity_frac']*100:.1f}% of rotations")
    print()
    print("  Interpretation:")
    print("  - Near 0°: rotations are tiny, scan barely moves the state")
    print("  - Near 90°: rotations are aggressive, state is scrambled quickly")
    print("  - Near 180°: maximal rotation, state fully flipped each step")

    print("\n  Computing sentinel retention curve from layer 0 scan...")
    signal, noise = measure_sentinel_retention(model, token_ids, device)
    signal, noise = signal.cpu(), noise.cpu()
    snr = signal - noise

    ssm_slow = measure_ssm_retention(seq_len, decay=0.999)
    ssm_mid  = measure_ssm_retention(seq_len, decay=0.99)
    ssm_fast = measure_ssm_retention(seq_len, decay=0.9)

    print("\n  Sentinel signal (above noise floor) vs SSM decay:")
    print(f"  {'t':>8}  {'signal':>8}  {'noise':>8}  {'SNR':>8}  {'SSM.999':>8}  {'SSM.99':>8}  {'SSM.9':>8}")
    print("  " + "-" * 66)

    for t in [0, 1, 10, 50, 100, 256, 512, min(1023, seq_len - 1)]:
        if t >= seq_len:
            continue
        print(
            f"  {t:>8}  {signal[t].item():>8.4f}  {noise[t].item():>8.4f}  {snr[t].item():>8.4f}"
            f"  {ssm_slow[t].item():>8.4f}  {ssm_mid[t].item():>8.4f}  {ssm_fast[t].item():>8.4f}"
        )

    print("\n  Dilution horizons (SNR drops below 0.1):")
    print(f"  Q-LLM:     {dilution_horizon(snr, 0.1):>6} tokens")
    print(f"  SSM 0.999: {dilution_horizon(ssm_slow, 0.1):>6} tokens")
    print(f"  SSM 0.99:  {dilution_horizon(ssm_mid, 0.1):>6} tokens")
    print(f"  SSM 0.9:   {dilution_horizon(ssm_fast, 0.1):>6} tokens")

    print(f"\n  SNR at t={seq_len - 1}: {snr[-1].item():.6f}")
    print(f"  (positive = sentinel still recoverable above noise floor)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--n_seqs", type=int, default=50)
    args = parser.parse_args()
    run(args.checkpoint, args.seq_len, args.n_seqs)
