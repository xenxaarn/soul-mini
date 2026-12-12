# soul-mini - a tiny LLM from scratch

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-421%2C504-6f42c1)
![Pretrained](https://img.shields.io/badge/pretrained-none-success)

**SoulMini** is a character-level decoder-only Transformer language model that
you train from random initialization on Tiny Shakespeare. There are no
pretrained weights, no pretrained tokenizers, and no Hugging Face models. It is
plain PyTorch, CPU-only, and small enough to train in one sitting.

One command runs the whole project: setup, dataset check, CPU benchmark,
smoke test, overfit test, full training, loss plot, and text generation.

---

## 1. What this is

- A 65-character tokenizer built from the dataset itself.
- A decoder-only Transformer with learned token and positional embeddings,
  pre-LayerNorm blocks, causal multi-head self-attention, GELU MLPs, residual
  connections, and weight tying.
- A training loop with AdamW, linear warmup, cosine decay, gradient clipping,
  periodic evaluation, checkpoints, and text samples.
- A sampling CLI, a CPU benchmark that auto-selects a config, and a loss
  plotter.

At a glance:

| | |
|---|---|
| Model | `SoulMini`, decoder-only Transformer |
| Data | Tiny Shakespeare, character level, vocab 65 |
| Initialization | random (no pretrained weights) |
| Params | 421,504 default, 108,352 small |
| Compute | CPU only |
| Dependencies | `torch`, `numpy`, `matplotlib` |

Training starts at a loss of about `ln(65) = 4.1744`, which is random guessing
over 65 characters. Everything after that is learned from the text.

---

## 2. Quick start

One command:

```bash
bash run.sh
```

That is the whole project. The script:

1. Creates `.venv` and installs CPU-only dependencies if needed.
2. Downloads and verifies Tiny Shakespeare.
3. Checks the tokenizer and prints the random baseline.
4. Benchmarks the CPU and writes `config.json`.
5. Runs a 30-step smoke test.
6. Runs the overfit sanity test.
7. Trains for 5,000 steps.
8. Writes `loss.png` and generates a sample from `checkpoints/best.pt`.

Useful variants:

```bash
bash run.sh --quick        # 30-step end-to-end test
bash run.sh --steps 1000   # shorter training run
bash run.sh --resume       # continue from checkpoints/latest.pt
bash run.sh --help
```

`run.sh` starts a fresh run unless you pass `--resume`. A fresh run replaces
the old logs and checkpoints. Use `--resume` after an interruption.

### Example result

A completed 5,000-step run with the `default` config produced this curve:

![soul-mini training loss](assets/training-loss.png)

- Final train loss: 1.6857
- Final validation loss: 1.8377
- Best validation loss: 1.8377 at step 5,000

---

## 3. Hardware target and expected performance

This project is designed for a modest CPU-only machine. No CUDA or GPU is
needed.

`bench.py` times a `Linear(128, 128)` forward+backward pass on a
`(32, 128, 128)` tensor and writes `config.json`:

| Benchmark result | Config | d_model | n_layer | n_head | ctx | batch |
|---|---|---|---|---|---|---|
| `< 50 ms/step` | `default` | 128 | 2 | 4 | 128 | 32 |
| `>= 50 ms/step` | `small` | 64 | 2 | 4 | 64 | 16 |

Estimated runtime for a 5,000-step run with CPU-only PyTorch and 4 threads:

| Config | Params | Tokens/step | Step time | 5,000 steps |
|---|---|---|---|---|
| default | 421,504 | 4,096 | about 0.2 to 0.5 s | about 15 to 40 min |
| small | 108,352 | 1,024 | about 0.05 to 0.15 s | about 5 to 12 min |

The first setup can take longer if PyTorch must be downloaded. On later runs,
`run.sh` reuses the virtual environment and the dataset.

Every evaluation prints tokens/sec, so you can track the real speed on your
machine.

---

## 4. One-day plan

A typical schedule with the `default` config:

| Stage | What happens | Time |
|---|---|---|
| 1 | Setup and dependency check | 1 min, or longer on first install |
| 2 | Data and tokenizer check | under 1 min |
| 3 | CPU benchmark and config | under 1 min |
| 4 | Smoke and overfit tests | about 1 min |
| 5 | Full 5,000-step training | about 15 to 40 min |
| 6 | Loss plot and sample | under 1 min |

Total: about **20 to 45 minutes** after dependencies are installed. The
`small` config is faster, roughly 5 to 12 minutes for training.

What to watch:

- `CONFIG=default` or `CONFIG=small` from the benchmark.
- `vocab size : 65` and `baseline loss (ln vocab): 4.1744`.
- `PASS` from the overfit test.
- Validation loss falling from about 4.17 toward 2.3 or lower.
- Recognizable words in the final sample.

---

## 5. Architecture summary

![SoulMini architecture](assets/soul-mini-architecture.svg)

Flow:

```text
token ids (batch, time)
  -> token embedding + learned positional embedding
  -> dropout
  -> N x Transformer block
       x = x + Attention(LayerNorm(x))
       x = x + MLP(LayerNorm(x))
  -> final LayerNorm
  -> LM head, weights tied to the token embedding
  -> logits and cross-entropy loss
```

Key details:

- **Causal mask:** a lower-triangular boolean buffer registered with
  `register_buffer`. Positions can attend only to themselves and the past.
- **Pre-LN residual blocks:** normalization happens before attention and the
  MLP, which is stable for small models.
- **Weight tying:** `lm_head.weight` is the same tensor as the token
  embedding.
- **Generation:** context is cropped to `ctx`, then temperature and optional
  top-k sampling are applied with `torch.multinomial`.

---

## 6. Hyperparameters

| Setting | default | small |
|---|---|---|
| d_model | 128 | 64 |
| n_head | 4 | 4 |
| n_layer | 2 | 2 |
| ctx | 128 | 64 |
| batch_size | 32 | 16 |
| dropout | 0.1 | 0.1 |
| optimizer | AdamW | AdamW |
| learning rate | 3e-4 | 3e-4 |
| weight decay | 0.01 | 0.01 |
| warmup steps | 100 | 100 |
| max steps | 5,000 | 5,000 |
| gradient clip | 1.0 | 1.0 |
| seed | 1337 | 1337 |

`config.json` is written by `bench.py` and read by `model.py`, `train.py`, and
`generate.py`. If the file is missing, the safe `small` config is used. CLI
flags override the file.

---

## 7. Success criteria checklist

- [ ] `bash run.sh` completes without errors.
- [ ] `data/tinyshakespeare.txt` is about 1.1 MB and starts with
      `First Citizen:`.
- [ ] `python3 data.py` prints vocab size 65 and baseline 4.1744.
- [ ] `python3 model.py` shows an initial loss in `[3.9, 4.4]`.
- [ ] The smoke test finishes in under 60 seconds.
- [ ] The overfit test prints `PASS`.
- [ ] Final validation loss is below 2.3.
- [ ] Generated text contains recognizable English words and speaker names.
- [ ] `loss.png` shows a descending loss curve.

---

## 8. Troubleshooting

**Steps are very slow**

Run `python3 bench.py --force` to re-calibrate and switch to the `small`
config. Keep the default 4 PyTorch threads, close memory-hungry applications,
and use a performance power profile if available.

**Out of memory**

This model uses only a few hundred MB, so OOM should not happen. If it does,
lower `--batch-size` and `--block`, or switch to the `small` config.

**PyTorch installation fails**

Retry with:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Do not install CUDA wheels. Never use `sudo pip`. If `python3` is newer than
the available PyTorch wheels, rerun `bash setup.sh` or use a compatible
Python.

**Dataset download fails**

`setup.sh` retries twice and then falls back to a synthetic corpus. To fetch
the real file manually:

```bash
curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Verify with `wc -c data/tinyshakespeare.txt` (about 1.1 MB) and
`head -1 data/tinyshakespeare.txt` (`First Citizen:`).

**Generation says checkpoint not found**

Run `bash run.sh --quick` first, or resume training with:

```bash
source .venv/bin/activate
python3 train.py --max-steps 5000 --resume
```

---

## 9. No pretrained weights

This project trains **from random initialization**. It does not download,
load, fine-tune, or use any pretrained model weights, tokenizers, or
embeddings. The only download is the public-domain Tiny Shakespeare text
file. The vocabulary is built character by character from that file at
runtime.

---

## 10. License and data notes

- Tiny Shakespeare is public domain. This project downloads the copy
  maintained in Andrej Karpathy's `char-rnn` repository:
  <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>
- The synthetic fallback corpus is generated locally from a fixed word list
  and is clearly marked with `data/SYNTHETIC_DATA.txt`.
- TinyStories is mentioned only as an optional stretch corpus. No TinyStories
  data or models are included or downloaded.

---

## Project layout

```text
soul-mini/
  assets/soul-mini-architecture.svg
  assets/training-loss.png     example loss curve from a completed run
  data/tinyshakespeare.txt     downloaded corpus, about 1.1 MB
  .venv/                       local virtual environment, gitignored
  .gitignore
  requirements.txt
  README.md
  run.sh                       one-command pipeline
  setup.sh                     environment and data bootstrap
  bench.py                     CPU calibration and config selection
  data.py                      tokenizer, dataset, batching
  model.py                     SoulMini Transformer
  train.py                     training loop and checkpoints
  generate.py                  prompt to sample CLI
  plot_loss.py                 metrics.jsonl to loss.png
  Makefile                     convenience targets
```

Generated during use: `config.json`, `checkpoints/`, `metrics.jsonl`,
`samples.txt`, and `loss.png`. These are gitignored.

## Manual controls

The Python tools still work on their own:

```bash
source .venv/bin/activate
python3 data.py
python3 bench.py
python3 train.py --smoke
python3 train.py --overfit-one-batch
python3 train.py --max-steps 5000
python3 plot_loss.py
python3 generate.py --ckpt checkpoints/best.pt --prompt "ROMEO:"
```

Resume a previous run:

```bash
python3 train.py --max-steps 5000 --resume
```

Make targets:

```bash
make run
make bench
make smoke
make overfit
make train
make sample
make plot
```

## Implementation notes

- Exact parameter counts are 421,504 (`default`) and 108,352 (`small`),
  counting tied weights once. These differ from rough estimates because the
  vocabulary has 65 characters and the embedding and output matrices are
  shared.
- Training writes a sample on the first evaluation, the final evaluation, and
  every fifth evaluation.
- `--smoke` saves `latest.pt`, and `best.pt` if missing, at the end of the
  run.
- `best.pt` is saved immediately whenever validation loss improves.
  Historical best values are preserved across `--resume` runs by reading
  `metrics.jsonl`.
- `--batch-size` and `--block` default to the values in `config.json`. Model
  dimensions can be overridden with `--d-model`, `--n-head`, `--n-layer`, and
  `--ctx`.
