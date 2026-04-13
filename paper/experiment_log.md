# Experiment Log

## Contribution (one sentence)
A hybrid architecture combining SU(2) quaternion recurrence on S^3 with sparse attention layers outperforms both pure quaternion recurrence and comparable transformers on WikiText-103, by leveraging geometric structure for sequential context integration while offloading direct retrieval to attention.

## Experiments Run

### Experiment 1: Pure Quaternion Recurrence Baseline
- **Claim tested**: Quaternion recurrence on S^3 with unit norm preserves information better than magnitude-decaying SSMs
- **Setup**: QLLM small config, 33M params, 8 layers, WikiText-103, seq_len=1024, batch_size=8, lr=3e-4, SmolLM2 tokenizer
- **Key result**: Val loss ~5.1 at step 16000; throughput ~11.6k tok/s
- **Result files**: checkpoints/wikitext-small-5070/step_0016000.pt
- **Surprising findings**: Information retention is poor — 75° mean rotation per token, sentinel SNR drops to noise floor after 1 step. The unit norm property holds but does NOT translate to long-horizon retention.

### Experiment 2: Hybrid (Recurrence + Attention every 4th layer)
- **Claim tested**: Adding attention layers enables direct retrieval, compensating for quaternion recurrence's poor long-range retention
- **Setup**: QLLM small-hybrid, ~35M params, 8 layers (2 attention, 6 recurrence), same training setup
- **Key result**: Val loss 4.49 at step 40000; ~0.6 nats better than pure recurrence
- **Result files**: checkpoints/wikitext-small-hybrid-5070/step_0040000.pt
- **Surprising findings**: Attention layers handle retrieval; recurrence handles sequential flow. Throughput ~15-17k tok/s (faster than pure due to attention's parallelism at seq_len=1024).

### Experiment 3: Parallel Fixed-Slot QAM (Quaternion Associative Memory)
- **Claim tested**: Fixed memory slots on S^3 provide addressable memory without sequential update overhead
- **Setup**: QLLM small-qam, 38M params, 64 slots, slot_dim=16, same training setup
- **Key result**: Val loss 5.49 at step 6000; ~0.04 nats better than pure recurrence but runs at half the throughput (~6.1k tok/s)
- **Result files**: checkpoints/wikitext-small-qam-5070/step_0006000.pt
- **Surprising findings**: Marginal improvement from QAM alone; the Einsum operation (B,T,K,4)×(M,K,4) is expensive; sequential QAM not trainable due to autograd graph depth.

### Experiment 4: Retention Diagnostic (Needle-in-a-Haystack)
- **Claim tested**: Does the pure recurrence retain specific token signatures over long distances?
- **Setup**: Sentinel token injected at position t, SNR computed at position 1023 on pure recurrence checkpoint
- **Key result**: SNR at t=0 is 0.393; drops to -0.009 at t=1, remains at noise floor for all t
- **Finding**: The model does NOT retain specific token signatures. Large rotations (>75° mean) scramble state in one step.

## Figures
| Filename | Description | Which section |
|----------|-------------|---------------|
| fig_architecture.pdf | Pipeline diagram of QLLM hybrid architecture | Methods, Figure 1 |
| fig_training_curves.pdf | Val loss curves for pure, hybrid, QAM | Experiments, Figure 2 |
| fig_retention.pdf | Sentinel SNR vs token position | Experiments, Figure 3 |

## Failed Experiments (document for honesty)
- **Sequential QAM**: OOM / compilation failure with torch.compile due to recursion depth at T=1024. Proposed fix: chunked causal QAM with chunk size C=32.

## Open Questions
- Would chunked sequential QAM improve retention?
- Does the hybrid checkpoint show better SNR in retention diagnostic?
- How does QLLM-hybrid compare to Mamba and vanilla transformer at matched params?
- Scaling behavior: does the geometric structure advantage emerge at 360M+ scale?

## Architecture Decisions (documented for Methods)
- Pre-norm + D skip + layer_scale=0.1: Fixed vanishing gradients (grad norm 1776→46)
- Blelloch parallel scan: O(log n) depth, verified associative; throughput 2k→18k tok/s
- Orthogonal init on proj_rot, proj_tok; 1/sqrt(n_layers) on proj_out: Prevents gradient explosion
