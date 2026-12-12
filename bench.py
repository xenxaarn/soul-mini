"""CPU speed calibration for soul-mini.

Times a small Linear layer forward+backward pass and picks one of two
training configurations. The result is written to config.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn

DEFAULT_CONFIG = {
    "d_model": 128,
    "n_head": 4,
    "n_layer": 2,
    "ctx": 128,
    "batch_size": 32,
}
SMALL_CONFIG = {
    "d_model": 64,
    "n_head": 4,
    "n_layer": 2,
    "ctx": 64,
    "batch_size": 16,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate soul-mini for this CPU.")
    parser.add_argument("--force", action="store_true", help="overwrite config.json")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(1337)

    layer = nn.Linear(128, 128)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    x = torch.randn(32, 128, 128)

    # Warm up so allocator and caches are hot before timing.
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = layer(x).pow(2).mean()
        loss.backward()
        optimizer.step()

    start = time.perf_counter()
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        loss = layer(x).pow(2).mean()
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start
    ms_per_step = (elapsed / 50.0) * 1000.0

    print(f"benchmark: {ms_per_step:.2f} ms/step (50 forward+backward passes)")
    chosen = "default" if ms_per_step < 50.0 else "small"
    config = DEFAULT_CONFIG if chosen == "default" else SMALL_CONFIG
    print(f"CONFIG={chosen}")
    print(f"config: {config}")

    config_path = "config.json"
    if os.path.exists(config_path) and not args.force:
        with open(config_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        print(f"config.json already exists; keeping it: {existing}")
        print("(run `python3 bench.py --force` to overwrite)")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        print(f"wrote {config_path}")


if __name__ == "__main__":
    main()
