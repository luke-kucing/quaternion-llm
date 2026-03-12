.PHONY: install install-kernels verify test benchmark smoke train-small train-350m fmt clean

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

# Smoke test: ~1000 samples, tiny model, validates full pipeline on CPU
smoke:
	uv run train/train.py --config smoke

# Train small model on TinyStories (validates architecture learns)
train-small:
	uv run train/train.py --config tinystories-small

# Train 350M on TinyStories
train-350m:
	uv run train/train.py --config tinystories

# Format
fmt:
	uv run ruff format .
	uv run ruff check --fix .

# Remove caches and build artifacts
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -name "*.pyc" -delete
