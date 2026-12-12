"""Train SoulMini from random initialization on Tiny Shakespeare."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict

import numpy as np
import torch

import data as data_module
from model import SoulMini, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def lr_at(step: int, max_steps: int, base_lr: float, warmup: int) -> float:
    """Linear warmup followed by cosine decay down to 10% of base_lr."""
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = base_lr * 0.1
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(
    model: SoulMini,
    datasets: Dict[str, np.ndarray],
    batch_size: int,
    block: int,
    eval_iters: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    out = {}
    for split, tokens in datasets.items():
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = data_module.get_batch(tokens, batch_size, block, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(
    path: str,
    model: SoulMini,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Dict[str, int],
    stoi: Dict[str, int],
    itos: Dict[int, str],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "config": config,
            "stoi": stoi,
            "itos": itos,
            "model_class": "SoulMini",
        },
        path,
    )


def sample_text(
    model: SoulMini,
    stoi: Dict[str, int],
    itos: Dict[int, str],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
) -> str:
    prompt = torch.tensor([[stoi["\n"]]], dtype=torch.long)
    out = model.generate(prompt, max_new_tokens, temperature=temperature, top_k=None)
    return data_module.decode(out[0].tolist(), itos)


def overfit_one_batch(args: argparse.Namespace, cfg: Dict[str, int]) -> int:
    """Train repeatedly on a single batch and verify the model can memorize it."""
    print("SoulMini overfit-one-batch test")
    train_data, _, stoi, itos = data_module.load(args.data)
    block = min(args.block or 64, cfg["ctx"])
    batch_size = args.batch_size or 16

    model = SoulMini(
        vocab_size=len(stoi),
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        ctx=cfg["ctx"],
        dropout=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    x, y = data_module.get_batch(train_data, batch_size, block)
    print(f"fixed batch: {tuple(x.shape)}  vocab={len(stoi)}  model params={model.num_params():,}")

    model.train()
    final_loss = float("inf")
    for step in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()
        if (step + 1) % 25 == 0:
            print(f"  step {step + 1:3d}  loss {final_loss:.5f}")

    passed = final_loss < 0.1
    print(f"final loss: {final_loss:.5f}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SoulMini from scratch.")
    parser.add_argument("--data", default=data_module.DATA_PATH)
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--block", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    # Optional model-size overrides; config.json remains the default source.
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--ctx", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)

    cfg = load_config("config.json")
    for key, value in (
        ("d_model", args.d_model),
        ("n_head", args.n_head),
        ("n_layer", args.n_layer),
        ("ctx", args.ctx),
    ):
        if value is not None:
            cfg[key] = value

    if args.overfit_one_batch:
        return overfit_one_batch(args, cfg)

    if args.smoke:
        args.max_steps = 30
        args.batch_size = 8
        args.block = 64
        args.eval_interval = 10
        args.save_interval = args.max_steps
        args.eval_iters = min(args.eval_iters, 10)

    batch_size = args.batch_size or cfg["batch_size"]
    block = args.block or cfg["ctx"]
    if block > cfg["ctx"]:
        parser.error(f"--block {block} exceeds model context {cfg['ctx']}")
    if not 1 <= args.max_steps:
        parser.error("--max-steps must be positive")

    print("soul-mini training")
    print(f"config: {cfg}")
    print(
        f"steps={args.max_steps} batch={batch_size} block={block} "
        f"lr={args.lr} warmup={args.warmup} seed={args.seed}"
    )

    train_data, val_data, stoi, itos = data_module.load(args.data)
    vocab_size = len(stoi)
    print(f"vocab={vocab_size}  train={len(train_data):,}  val={len(val_data):,}")

    model = SoulMini(
        vocab_size=vocab_size,
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        ctx=cfg["ctx"],
        dropout=0.1,
    )
    print(f"model parameters: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    os.makedirs(args.out, exist_ok=True)
    latest_path = os.path.join(args.out, "latest.pt")
    best_path = os.path.join(args.out, "best.pt")
    metrics_path = "metrics.jsonl"
    samples_path = "samples.txt"

    start_step = 0
    if args.resume and os.path.exists(latest_path):
        print(f"resuming from {latest_path}")
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        print(f"resumed at step {start_step}")
    elif args.resume:
        print(f"warning: --resume requested but {latest_path} does not exist; starting fresh")

    if start_step == 0:
        # A fresh run starts with clean logs.
        open(metrics_path, "w", encoding="utf-8").close()
        open(samples_path, "w", encoding="utf-8").close()

    datasets = {"train": train_data, "val": val_data}
    best_val = float("inf")
    best_step = start_step
    if start_step > 0 and os.path.exists(metrics_path):
        # Preserve the historical best across resumed runs.
        with open(metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row["val_loss"] < best_val:
                    best_val = row["val_loss"]
                    best_step = row["step"]
    eval_count = 0
    sample_written = False
    tokens_per_step = batch_size * block
    run_start = time.perf_counter()

    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args.max_steps, args.lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = data_module.get_batch(train_data, batch_size, block)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        completed = step + 1
        if completed % 50 == 0:
            print(f"step {completed:5d} | loss {loss.item():.4f} | lr {lr:.2e}")

        is_final = completed == args.max_steps
        if completed % args.eval_interval == 0 or is_final:
            elapsed = time.perf_counter() - run_start
            losses = estimate_loss(
                model, datasets, batch_size, block, args.eval_iters, "cpu"
            )
            train_loss = losses["train"]
            val_loss = losses["val"]
            eval_count += 1
            tok_per_sec = (
                (completed - start_step) * tokens_per_step / elapsed if elapsed > 0 else 0.0
            )

            row = {
                "step": completed,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "elapsed_s": elapsed,
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            print(
                f"eval step {completed:5d} | train {train_loss:.4f} | "
                f"val {val_loss:.4f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s"
            )

            if val_loss < best_val:
                best_val = val_loss
                best_step = completed
                if not args.smoke:
                    save_checkpoint(
                        best_path, model, optimizer, completed, cfg, stoi, itos
                    )
                    print(f"saved {best_path}")

            # Save at the configured cadence and always at the end.
            if not args.smoke and (
                completed % args.save_interval == 0 or is_final
            ):
                save_checkpoint(
                    latest_path, model, optimizer, completed, cfg, stoi, itos
                )
                print(f"saved {latest_path}")

            # Generate on the first eval, the final eval, and every fifth
            # eval, so even very short smoke runs leave behind a sample.
            if eval_count == 1 or eval_count % 5 == 0 or is_final:
                text = sample_text(model, stoi, itos)
                with open(samples_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"=== SoulMini step {completed} | "
                        f"val_loss {val_loss:.4f} ===\n{text}\n\n"
                    )
                sample_written = True
                model.train()

    # Guarantee a checkpoint and a sample after short runs (including --smoke).
    if args.smoke:
        save_checkpoint(latest_path, model, optimizer, args.max_steps, cfg, stoi, itos)
        print(f"saved {latest_path}")
        if not os.path.exists(best_path):
            save_checkpoint(best_path, model, optimizer, best_step, cfg, stoi, itos)
            print(f"saved {best_path}")
    if not sample_written or not os.path.exists(samples_path):
        text = sample_text(model, stoi, itos)
        with open(samples_path, "a", encoding="utf-8") as f:
            f.write(f"=== SoulMini step {args.max_steps} | val_loss {best_val:.4f} ===\n{text}\n\n")
        sample_written = True

    total_elapsed = time.perf_counter() - run_start
    total_tokens = (args.max_steps - start_step) * tokens_per_step
    print("\ntraining summary")
    print(f"steps        : {args.max_steps - start_step} (now at {args.max_steps})")
    print(f"best val loss: {best_val:.4f} (step {best_step})")
    print(f"total time   : {total_elapsed:.1f}s")
    print(f"throughput   : {total_tokens / total_elapsed:,.0f} tokens/sec")
    print(f"best checkpoint: {best_path}")
    print(f"latest checkpoint: {latest_path}")

    if args.smoke:
        # Acceptance test looks for a short sample; print the last one.
        with open(samples_path, "r", encoding="utf-8") as f:
            print("\nlast sample:\n" + f.read()[-600:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
