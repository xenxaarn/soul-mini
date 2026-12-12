"""SoulMini: a tiny character-level Transformer language model.

Everything here is written from scratch with plain PyTorch. No pretrained
weights, tokenizers, or Hugging Face model code are used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMALL_CONFIG = {
    "d_model": 64,
    "n_head": 4,
    "n_layer": 2,
    "ctx": 64,
    "batch_size": 16,
}
DEFAULT_CONFIG = {
    "d_model": 128,
    "n_head": 4,
    "n_layer": 2,
    "ctx": 128,
    "batch_size": 32,
}


def load_config(path: str = "config.json") -> Dict[str, int]:
    """Read config.json, falling back to the safe small configuration."""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # Only keep the keys the model cares about.
        return {
            "d_model": int(cfg.get("d_model", SMALL_CONFIG["d_model"])),
            "n_head": int(cfg.get("n_head", SMALL_CONFIG["n_head"])),
            "n_layer": int(cfg.get("n_layer", SMALL_CONFIG["n_layer"])),
            "ctx": int(cfg.get("ctx", SMALL_CONFIG["ctx"])),
            "batch_size": int(cfg.get("batch_size", SMALL_CONFIG["batch_size"])),
        }
    return dict(SMALL_CONFIG)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (upper-triangular) mask."""

    def __init__(self, n_head: int, d_model: int, ctx: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.d_model = d_model
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Bool causal mask; positions may only attend to themselves and the past.
        mask = torch.tril(torch.ones(ctx, ctx, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, ctx, ctx), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)

        # (b, t, c) -> (b, n_head, t, head_dim)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.mask[:, :, :t, :t], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = (att @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """Transformer feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(self, d_model: int, n_head: int, ctx: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(n_head, d_model, ctx, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SoulMini(nn.Module):
    """A small decoder-only Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_head: int = 4,
        n_layer: int = 2,
        ctx: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.n_layer = n_layer
        self.ctx = ctx

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, ctx, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: the output projection shares the token embedding matrix.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t = idx.shape
        if t > self.ctx:
            raise ValueError(f"sequence length {t} exceeds context length {self.ctx}")

        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively sample new tokens after the prompt in ``idx``."""
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.ctx :]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / max(temperature, 1e-8)
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_id), dim=1)
        finally:
            self.train(was_training)
        return idx

    def num_params(self) -> int:
        """Count unique parameters (weight-tied matrices are counted once)."""
        return sum(p.numel() for p in self.parameters())


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="SoulMini sanity check.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--vocab-size", type=int, default=65)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    _set_seed(args.seed)

    cfg = load_config(args.config)
    model = SoulMini(
        vocab_size=args.vocab_size,
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        ctx=cfg["ctx"],
        dropout=0.0,
    )
    n_params = model.num_params()

    print("SoulMini sanity check")
    print(f"config            : {cfg}")
    print(f"vocab_size        : {args.vocab_size}")
    print(f"parameters        : {n_params:,}")
    print(f"parameters (M)    : {n_params / 1e6:.3f}M")

    block = min(32, cfg["ctx"])
    idx = torch.randint(0, args.vocab_size, (2, block))
    targets = torch.randint(0, args.vocab_size, (2, block))
    logits, loss = model(idx, targets)
    print(f"input shape       : {tuple(idx.shape)}")
    print(f"logits shape      : {tuple(logits.shape)}")
    print(f"init loss         : {loss.item():.4f}")
    print(f"expected ln(vocab): {math.log(args.vocab_size):.4f}")


if __name__ == "__main__":
    main()
