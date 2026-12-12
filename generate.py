"""Generate text from a trained SoulMini checkpoint."""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Dict, List

import numpy as np
import torch

from model import SoulMini


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"checkpoint not found: {path}\n"
            "Train first, for example: python3 train.py --smoke"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SoulMini(
        vocab_size=len(ckpt["stoi"]),
        d_model=int(cfg["d_model"]),
        n_head=int(cfg["n_head"]),
        n_layer=int(cfg["n_layer"]),
        ctx=int(cfg["ctx"]),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    stoi = ckpt["stoi"]
    itos = {int(k): v for k, v in ckpt["itos"].items()}
    return model, stoi, itos, cfg, int(ckpt.get("step", 0))


def prompt_ids(prompt: str, stoi: Dict[str, int]) -> List[int]:
    unknown = sorted({ch for ch in prompt if ch not in stoi})
    if unknown:
        print(
            f"warning: ignoring characters not in the vocabulary: {unknown}",
            file=sys.stderr,
        )
    ids = [stoi[ch] for ch in prompt if ch in stoi]
    if not ids:
        print("warning: prompt has no known characters; using newline", file=sys.stderr)
        ids = [stoi["\n"]]
    return ids


def generate_text(
    model: SoulMini,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    ids = prompt_ids(prompt, stoi)
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return "".join(itos[int(i)] for i in out[0].tolist())


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample text from SoulMini.")
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    try:
        model, stoi, itos, cfg, step = load_checkpoint(args.ckpt)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"loaded {args.ckpt} (step {step})", file=sys.stderr)
    print(f"config: {cfg}", file=sys.stderr)

    if not args.interactive:
        text = generate_text(
            model,
            stoi,
            itos,
            args.prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
        )
        print(text)
        return 0

    print("SoulMini interactive mode. Type a prompt, or 'quit' to exit.")
    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        text = generate_text(
            model,
            stoi,
            itos,
            prompt if prompt else "\n",
            args.max_new_tokens,
            args.temperature,
            args.top_k,
        )
        print(text)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
