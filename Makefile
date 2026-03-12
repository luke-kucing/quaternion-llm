.PHONY: install verify test train-350m benchmark clean fmt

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

# Benchmark Triton kernel vs PyTorch reference
benchmark:
	uv run scripts/benchmark_kernel.py

# Train 350M baseline (pure recurrent)
train-350m:
	uv run train/train.py --config 350M

# Train 350M hybrid (recurrent + attention every 6th layer)
train-350m-hybrid:
	uv run train/train.py --config 350M-hybrid

# Format
fmt:
	uv run ruff format .
	uv run ruff check --fix .

# Remove caches and build artifacts
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -name "*.pyc" -delete
