.PHONY: install install-kernels verify test benchmark ci smoke train-small train-360m train-1b train-3b train-7b fmt clean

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

# GPU training targets (run on Linux box)
train-360m:
	uv run train/train.py --config tinystories

train-1b:
	uv run train/train.py --config 1B

train-3b:
	uv run train/train.py --config 3B

train-7b:
	uv run train/train.py --config 7B

# Format
fmt:
	uv run ruff format .
	uv run ruff check --fix .

# Remove caches and build artifacts
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -name "*.pyc" -delete
