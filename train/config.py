"""
Training configurations.

Separate from model configs (QLLMConfig) — these control the training loop,
not the architecture.
"""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    # Model size key — must match a key in quaternion_llm.model.CONFIGS
    model_size: str = "tiny"

    # Data
    dataset: str = "roneneldan/TinyStories"
    # SmolLM2 tokenizer: 49152 vocab, modern BPE, trained on diverse web+code+math data
    tokenizer: str = "HuggingFaceTB/SmolLM2-135M"
    seq_len: int = 512
    max_samples: int = 0  # 0 = full dataset

    # Optimization
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # Schedule
    warmup_steps: int = 200
    max_steps: int = 0  # 0 = run full dataset for num_epochs
    num_epochs: int = 1

    # Logging and checkpointing
    log_every: int = 50
    val_every: int = 500
    save_every: int = 1000
    out_dir: str = "checkpoints"

    # Device
    device: str = "auto"  # auto = cuda > mps > cpu


# Preset training configs
TRAIN_CONFIGS: dict[str, TrainConfig] = {
    # Smoke test: runs in minutes on CPU, validates the full pipeline
    "smoke": TrainConfig(
        model_size="tiny",
        seq_len=128,
        max_samples=1000,
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=20,
        log_every=10,
        val_every=50,
        save_every=999999,
    ),
    # Small run: validate architecture learns on TinyStories
    "tinystories-small": TrainConfig(
        model_size="small",
        seq_len=512,
        batch_size=16,
        learning_rate=3e-4,
        warmup_steps=200,
        num_epochs=3,
    ),
    # Full TinyStories run
    "tinystories": TrainConfig(
        model_size="360M",
        seq_len=512,
        batch_size=8,
        learning_rate=1e-4,
        warmup_steps=500,
        num_epochs=3,
    ),

    # GPU training configs — tune batch_size to VRAM
    "1B": TrainConfig(
        model_size="1B",
        seq_len=2048,
        batch_size=4,
        learning_rate=3e-4,
        warmup_steps=1000,
        num_epochs=1,
        log_every=50,
        val_every=500,
        save_every=2000,
    ),
    "3B": TrainConfig(
        model_size="3B",
        seq_len=2048,
        batch_size=2,
        learning_rate=2e-4,
        warmup_steps=1000,
        num_epochs=1,
        log_every=50,
        val_every=500,
        save_every=2000,
    ),
    "7B": TrainConfig(
        model_size="7B",
        seq_len=2048,
        batch_size=1,
        learning_rate=1e-4,
        warmup_steps=2000,
        num_epochs=1,
        log_every=50,
        val_every=500,
        save_every=2000,
    ),
}
