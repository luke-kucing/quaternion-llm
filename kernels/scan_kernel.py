"""
Fused Triton kernel: Selective Quaternion Scan.

TODO: implement after PyTorch reference passes verify_math.py.

Target: within 2x throughput of Mamba's selective_scan_fn.
If >5x slower, profile and optimize before proceeding.

Fused operations (single kernel launch):
  1. Project -> rotation params: theta = Linear_1(x)  (B, T, K, 3)
  2. Project -> token params:    v     = Linear_2(x)  (B, T, K, 4)
  3. Normalize token quaternion: q = v / |v|          -> S^3
  4. Cayley transform (pointwise):
       norm_sq = t1^2 + t2^2 + t3^2
       s = 1 / (1 + norm_sq)
       R = ((1-norm_sq)*s, -2*t1*s, -2*t2*s, -2*t3*s)  -> S^3
  5. Blelloch parallel scan:
       (L_b, P_b) o (L_a, P_a) = (L_b * L_a, P_a * P_b)
       2 Hamilton products per step = 32 FLOPs per channel
  6. Final state: s_t = L_t * s0 * P_t

Memory layout: (batch, seq_len, K, 4) with 4-component innermost
for coalesced 128-bit loads.

Scan work buffer: (batch, seq_len, K, 8) for (L, P) pairs.
"""

# import triton
# import triton.language as tl


def quaternion_scan_triton(R, q, s0):
    raise NotImplementedError("Triton kernel not yet implemented — use scan.py reference")
