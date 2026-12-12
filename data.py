"""Dataset, character-level tokenizer, and batching for soul-mini.

The tokenizer is built from the dataset itself. There are no pretrained
tokenizers, no pretrained weights, and no external model downloads here.
"""
from __future__ import annotations

import argparse
import math
import random
from typing import Dict, Tuple

import numpy as np
import torch

DATA_PATH = "data/tinyshakespeare.txt"
BLOCK = 128


def load(path: str = DATA_PATH) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[int, str]]:
    """Load text, build a char vocabulary, and return a 90/10 train/val split.

    Returns:
        train, val: np.uint16 arrays of token ids
        stoi: char -> id
        itos: id -> char
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    ids = np.array([stoi[ch] for ch in text], dtype=np.uint16)
    split = int(0.9 * len(ids))
    train = ids[:split]
    val = ids[split:]
    return train, val, stoi, itos


def encode(s: str, stoi: Dict[str, int]) -> list[int]:
    """Encode a string, ignoring characters outside the vocabulary."""
    return [stoi[ch] for ch in s if ch in stoi]


def decode(ids, itos: Dict[int, str]) -> str:
    """Decode token ids back into a string."""
    return "".join(itos[int(i)] for i in ids)


def get_batch(
    data: np.ndarray,
    batch_size: int = 32,
    block: int = BLOCK,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) sequences.

    x has shape (batch_size, block); y is x shifted one character to the
    left, so y[:, t] is the token the model should predict at position t.
    """
    if len(data) <= block + 1:
        raise ValueError(f"dataset too small ({len(data)} tokens) for block={block}")

    ix = torch.randint(len(data) - block - 1, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[i : i + block].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block].astype(np.int64)) for i in ix]
    )
    return x.to(device), y.to(device)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the soul-mini dataset.")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    _set_seed(args.seed)

    train, val, stoi, itos = load()
    vocab_size = len(stoi)
    baseline = math.log(vocab_size)

    print(f"vocab size : {vocab_size}")
    print(f"train tokens: {len(train):,}")
    print(f"val tokens  : {len(val):,}")
    print(f"baseline loss (ln vocab): {baseline:.4f}")

    x, y = get_batch(train, batch_size=2, block=80)
    print(f"x shape: {tuple(x.shape)}  dtype={x.dtype}")
    print(f"y shape: {tuple(y.shape)}  dtype={y.dtype}")
    print("decoded sample:")
    print("-" * 60)
    print(decode(x[0].tolist(), itos))
    print("-" * 60)


if __name__ == "__main__":
    main()
