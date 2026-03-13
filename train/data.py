"""
Data pipeline for Q-LLM training.

Loads TinyStories (or any HuggingFace text dataset), tokenizes with the
SmolLM2 tokenizer, packs tokens into fixed-length chunks, and yields
(input_ids, targets) pairs.

Tokens are cached to .cache/ after first tokenization to avoid re-processing.
"""

import os
import hashlib
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


def _cache_path(dataset_name: str, tokenizer_name: str, split: str, seq_len: int) -> Path:
    key = f"{dataset_name}_{tokenizer_name}_{split}_{seq_len}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    return Path(".cache") / f"tokens_{h}.pt"


def load_tokenizer(tokenizer_name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_token_cache(
    dataset_name: str,
    tokenizer_name: str,
    split: str,
    seq_len: int,
    max_samples: int = 0,
) -> Path:
    cache = _cache_path(dataset_name, tokenizer_name, split, seq_len)
    if cache.exists():
        return cache

    print(f"Tokenizing {dataset_name}/{split} -> {cache}")
    from datasets import load_dataset

    cache.parent.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(tokenizer_name)
    eos = tok.eos_token_id

    # WikiText-103 requires a config name passed as second arg
    if dataset_name == "wikitext":
        ds = load_dataset(dataset_name, "wikitext-103-raw-v1", split=split, streaming=True)
    else:
        ds = load_dataset(dataset_name, split=split, streaming=True)

    all_tokens: list[int] = []
    n = 0
    for example in ds:
        text = example.get("text", example.get("story", ""))
        if not text.strip():
            continue
        ids = tok.encode(text, add_special_tokens=False)
        all_tokens.extend(ids)
        all_tokens.append(eos)
        n += 1
        if max_samples and n >= max_samples:
            break
        if n % 10_000 == 0:
            print(f"  {n:,} documents, {len(all_tokens):,} tokens...")

    tokens = torch.tensor(all_tokens, dtype=torch.int32)
    torch.save(tokens, cache)
    print(f"  Saved {len(tokens):,} tokens to {cache}")
    return cache


class TokenDataset(Dataset):
    """Packs a flat token array into (input, target) chunks of seq_len."""

    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens.long()
        self.seq_len = seq_len
        # Number of complete chunks
        self.n_chunks = (len(tokens) - 1) // seq_len

    def __len__(self):
        return self.n_chunks

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.tokens[start : start + self.seq_len]
        y = self.tokens[start + 1 : start + self.seq_len + 1]
        return x, y


def make_dataloader(
    dataset_name: str,
    tokenizer_name: str,
    split: str,
    seq_len: int,
    batch_size: int,
    max_samples: int = 0,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    cache = build_token_cache(dataset_name, tokenizer_name, split, seq_len, max_samples)
    tokens = torch.load(cache, weights_only=True)
    dataset = TokenDataset(tokens, seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
