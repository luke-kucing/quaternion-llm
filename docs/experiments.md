# Experiments

Running log of training results, architectural findings, and decisions.

---

## Models

| Config | Params | Architecture | Notes |
|--------|--------|--------------|-------|
| `small` | 33M | Pure quaternion recurrence | Baseline |
| `small-hybrid` | ~35M | Recurrence + attention every 4th layer | 2/8 layers are attention |
| `small-qam` | 38M | Recurrence + parallel fixed-slot QAM | 64 slots, slot_dim=16 |

All trained on WikiText-103, seq_len=1024, batch_size=8, lr=3e-4, SmolLM2 tokenizer (49152 vocab).

---

## Training Results

### Val Loss Progression

| step | pure | hybrid | QAM (parallel fixed-slot) |
|------|------|--------|-----|
| 500  | 7.97 | — | — |
| 1000 | 6.81 | — | — |
| 1500 | 6.34 | — | — |
| 2000 | 6.16 | — | — |
| 2500 | 6.00 | — | — |
| 3000 | 5.88 | — | — |
| 3500 | 5.80 | — | — |
| 4000 | 5.73 | — | 5.67 |
| 4500 | 5.67 | — | 5.61 |
| 5000 | 5.62 | 5.42 | 5.56 |
| 5500 | 5.56 | 5.36 | 5.52 |
| 6000 | 5.52 | 5.30 | 5.49 (killed) |
| 6500 | 5.48 | 5.25 | — |
| 7000 | 5.45 | 5.21 | — |
| 7500 | 5.42 | — | — |
| 8000 | 5.39 | — | — |
| 9000 | 5.35 | — | — |
| 9500 | 5.32 | 5.03 | — |
| 10000 | 5.32 | — | — |
| 16000 | ~5.1 est | — | — |
| 40000 | — | 4.50 (plateau) | — |
| 41500 | — | 4.49 | — |

### Throughput

| Model | tok/s | Notes |
|-------|-------|-------|
| Pure recurrence | ~11.6k | Stable |
| Hybrid | ~15k → 17k | Increases as CUDA warms up |
| QAM (parallel fixed-slot) | ~6.1k | Einsum (B,T,K,4)×(M,K,4) is expensive |

### Best Checkpoints

| Model | Step | Val Loss | Path |
|-------|------|----------|------|
| Pure | 16000 | ~5.1 | `checkpoints/wikitext-small-5070/step_0016000.pt` |
| Hybrid | 40000 | 4.4984 | `checkpoints/wikitext-small-hybrid-5070/step_0040000.pt` |
| QAM (parallel fixed-slot) | 6000 (killed) | 5.49 | `checkpoints/wikitext-small-qam-5070/step_0006000.pt` |

---

## Retention Diagnostic

Run on `step_0016000.pt` (pure recurrence, 33M).

### Rotation Magnitudes (Layer 0)

| Metric | Value |
|--------|-------|
| Mean rotation | 74.93° |
| Median rotation | 66.64° |
| 95th percentile | 141.00° |
| Near-identity (<6°) | 0.0% |

**Finding:** Rotations are large and aggressive (~75° mean). Every token substantially rotates the state. Not near-identity.

### Sentinel SNR (Needle-in-a-Haystack)

| t | SNR (signal - noise) |
|---|---------------------|
| 0 | 0.393 |
| 1 | -0.009 |
| 10 | 0.011 |
| 100 | -0.002 |
| 1023 | -0.004 |

**Finding:** Sentinel signal drops to noise floor at t=1. The pure scan does not retain specific token signatures — the large rotations scramble state in one step.

---

## Key Findings

### 1. Pure recurrence scan does not retain information

The theoretical claim ("rotational interference is slower than magnitude decay") assumes rotations are small. The trained model learned ~75° mean rotations because large rotations are useful for next-token prediction. After one step, a sentinel token's orientation is indistinguishable from noise.

The fundamental tension: good prediction requires large rotations to update state aggressively; good retention requires small rotations to preserve early signatures. A plain scan cannot satisfy both.

### 2. Hybrid attention clearly outperforms pure recurrence

~0.25-0.3 nats better at equivalent step counts, runs faster (attention is cheap at seq_len=1024 on a 5070), and converges to 4.49 val loss vs ~5.0 estimate for pure.

The attention layers handle direct retrieval; the recurrent layers handle sequential context flow. This division of labor works well.

### 3. Parallel fixed-slot QAM: marginal improvement, high cost

~0.04 nats better than pure recurrence at equivalent steps, but runs at half the tok/s (~6k vs ~11k). Not competitive with hybrid on either metric.

The parallel version loses the key property of sequential QAM (dynamic slot updates as sequence progresses). Fixed learned slots act as a learned basis decomposition, not addressable memory. The small improvement comes from structured decomposition, not memory.

### 4. Sequential QAM is not trainable as implemented

T=1024 sequential normalize steps per layer → enormous autograd graph → minutes to compile or OOM. `torch.compile` fails with recursion error in Inductor's scheduler at this depth.

**Proposed fix:** Chunked causal QAM — process sequence in chunks of C=32 steps, run sequential update within each chunk, carry slot state across chunks. Autograd graph depth = C (manageable) not T (intractable).

---

## Architecture Decisions

### Pre-norm + D skip + layer_scale = 0.1

Fixed vanishing gradients at depth. Before: layers 5-7 had ~0 gradient norm. After: all 8 layers receive meaningful gradients. Grad norm dropped from 1776 → 46. Loss curve became healthy.

### Parallel scan (Blelloch) for quaternion recurrence

Replaced sequential Python loop with parallel prefix scan. Throughput: 2k → 18k tok/s on CPU/MPS. The scan operator `(L_b,P_b) ∘ (L_a,P_a) = (L_b·L_a, P_a·P_b)` is associative — verified in tests.

### Orthogonal init on proj_rot, proj_tok + 1/sqrt(n_layers) on proj_out

Prevents gradient explosion at depth. Raw orthogonal proj_out gave grad norm ~694k. Scaled by 1/sqrt(n_layers) brought it to manageable range.

---

## Next Experiments

- [ ] Chunked causal QAM: sequential slots in chunks of C=32, carry state across chunks
- [ ] Retention diagnostic on hybrid checkpoint — does attention fix the SNR?
- [ ] Scale hybrid to 360M
- [ ] Baseline comparison: train vanilla transformer and Mamba at matched params
---

## Notes on Paper Claims

The original one-sentence pitch:
> "Quaternion recurrence on S³ eliminates eigenvalue decay from the forgetting mechanism of linear language models, confining information loss to rotational interference — a geometrically slower process."

**Status: needs revision.** The rotational interference is NOT slower in practice — large learned rotations scramble state as fast as any SSM. The unit-norm property holds (verified) but does not translate to longer retention without a mechanism to keep rotations small.

**Revised framing:**
The scan provides a principled geometric sequential processor (unit norm, non-commutative, no trig). QAM or hybrid attention provides the retrieval mechanism. Together they form a complete architecture. The paper's contribution is the combination, not the scan alone.
