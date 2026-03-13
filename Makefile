.PHONY: install install-kernels verify test benchmark ci smoke train-small train-360m train-small-5070 train-360m-5070 train-wikitext-small-5070 train-wikitext-360m-5070 train-wikitext-small-hybrid-5070 train-wikitext-small-qam-5070 train-1b-a6000 train-3b-a6000 train-wikitext-1b-a6000 train-wikitext-3b-a6000 train-7b-a6000 train-7b-thor train-13b-thor eval-retention eval-retention-ckpt fmt clean

# Install dependencies (Mac-safe, no Triton)
install:
	uv sync --extra train --extra dev

# Install with Triton kernels (Linux only)
install-kernels:
	uv sync --extra train --extra kernels --extra dev

# Verify core math: unit norm, gradient flow, scan associativity
verify:
	uv run scripts/verify_math.py

# Run tests
test:
	uv run pytest tests/ -v

# Benchmark scan throughput: sequential vs parallel (CPU/MPS)
benchmark:
	uv run scripts/benchmark_kernel.py

# Full CI pipeline: math validation + tests + smoke train
ci: verify test smoke

# Smoke test: ~1000 samples, tiny model, validates full pipeline on CPU/MPS
smoke:
	uv run train/train.py --config smoke

# Train small model on TinyStories (validates architecture learns)
train-small:
	uv run train/train.py --config tinystories-small

# RTX 5070 (12GB, WSL2) targets
train-small-5070:
	uv run train/train.py --config small-5070

train-360m-5070:
	uv run train/train.py --config 360M-5070

# WikiText-103 targets (5070)
train-wikitext-small-5070:
	uv run train/train.py --config wikitext-small-5070

train-wikitext-360m-5070:
	uv run train/train.py --config wikitext-360m-5070

# Hybrid and QAM variants
train-wikitext-small-hybrid-5070:
	uv run train/train.py --config wikitext-small-hybrid-5070

train-wikitext-small-qam-5070:
	uv run train/train.py --config wikitext-small-qam-5070

# WikiText-103 targets (A6000)
train-wikitext-1b-a6000:
	uv run train/train.py --config wikitext-1b-a6000

train-wikitext-3b-a6000:
	uv run train/train.py --config wikitext-3b-a6000

# TinyStories baseline
train-360m:
	uv run train/train.py --config tinystories

# A6000 (48GB) targets
train-1b-a6000:
	uv run train/train.py --config 1B-a6000

train-3b-a6000:
	uv run train/train.py --config 3B-a6000

train-7b-a6000:
	uv run train/train.py --config 7B-a6000

# Thor dev kit (128GB unified) targets
train-7b-thor:
	uv run train/train.py --config 7B-thor

train-13b-thor:
	uv run train/train.py --config 13B-thor

# Dilution horizon diagnostic — runs on CPU, no checkpoint needed
eval-retention:
	uv run eval/retention.py

# Retention diagnostic on a trained checkpoint
# Usage: make eval-retention-ckpt CKPT=checkpoints/wikitext-small-5070/final.pt
eval-retention-ckpt:
	uv run eval/retention_checkpoint.py --checkpoint $(CKPT)

# Format
fmt:
	uv run ruff format .
	uv run ruff check --fix .

# Remove caches and build artifacts
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -name "*.pyc" -delete
