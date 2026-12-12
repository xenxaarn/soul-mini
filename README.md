# soul-mini - a tiny LLM from scratch

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-421%2C504-6f42c1)
![Pretrained](https://img.shields.io/badge/pretrained-none-success)

**SoulMini** is a character-level decoder-only Transformer language model that
you train from random initialization on Tiny Shakespeare. There are no
pretrained weights, no pretrained tokenizers, and no Hugging Face models. It is
plain PyTorch, CPU-only, and small enough to train in short sessions.

The repository is a complete seven-day project: setup, benchmark, smoke test,
training, checkpointing, sampling, and loss plotting. Every script runs from
the repository root.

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

## 2. Hardware target and expected performance

This project is designed for a modest CPU-only machine. No CUDA or GPU is
needed.

`bench.py` times a `Linear(128, 128)` forward+backward pass on a
`(32, 128, 128)` tensor and writes `config.json`:

| Benchmark result | Config | d_model | n_layer | n_head | ctx | batch |
|---|---|---|---|---|---|---|
| `< 50 ms/step` | `default` | 128 | 2 | 4 | 128 | 32 |
| `>= 50 ms/step` | `small` | 64 | 2 | 4 | 64 | 16 |

Estimated full-run performance for 5,000 steps with CPU-only PyTorch and 4
threads:

| Config | Params | Tokens/step | Step time | 5,000 steps |
|---|---|---|---|---|
| default | 421,504 | 4,096 | about 0.2 to 0.5 s | about 15 to 40 min |
| small | 108,352 | 1,024 | about 0.05 to 0.15 s | about 5 to 12 min |

Run `python3 bench.py` on your machine for the real numbers. Every evaluation
also prints tokens/sec, so you can track throughput while training.

---

## 3. Setup

One command:

```bash
bash setup.sh
```

Then activate the environment in each new shell:

```bash
source .venv/bin/activate
```

`setup.sh` is idempotent and does the following:

1. Creates `.venv` if it is missing.
2. Installs CPU-only PyTorch, numpy, and matplotlib if they are not already
   importable.
3. Downloads Tiny Shakespeare to `data/tinyshakespeare.txt` and verifies both
   the size and the first line (`First Citizen:`).
4. Prints the installed versions and the next command.

Quick verification:

```bash
python3 data.py
python3 bench.py
python3 train.py --smoke
```

Expected results:

- `data.py` prints `vocab size : 65` and `baseline loss (ln vocab): 4.1744`.
- `bench.py` prints `CONFIG=default` or `CONFIG=small` and writes
  `config.json`.
- `train.py --smoke` finishes in under a minute and creates
  `checkpoints/latest.pt`, `metrics.jsonl`, and `samples.txt`.

> If the download fails twice, `setup.sh` generates a synthetic
> public-domain-style corpus and prints a warning. Replace
> `data/tinyshakespeare.txt` with the real file before trusting your loss
> curve. If `python3` is too new for available PyTorch wheels, `setup.sh`
> provisions a compatible Python through uv, without `sudo` and without
> touching system Python.

Repository layout:

```text
soul-mini/
  data/tinyshakespeare.txt     downloaded corpus, about 1.1 MB
  .venv/                       local virtual environment, gitignored
  .gitignore
  requirements.txt
  README.md
  setup.sh                     venv, dependencies, data verification
  bench.py                     CPU calibration and config selection
  data.py                      tokenizer, dataset, batching
  model.py                     SoulMini Transformer
  train.py                     training loop and checkpoints
  generate.py                  prompt to sample CLI
  plot_loss.py                 metrics.jsonl to loss.png
  run_day1.sh ... run_day7.sh  convenience wrappers
  Makefile                     setup, bench, smoke, train, sample, plot
  assets/
    soul-mini-architecture.svg
```

Generated during use: `config.json`, `checkpoints/`, `metrics.jsonl`,
`samples.txt`, and `loss.png`. These are gitignored.

---

## 4. Day-by-day commands

Run from the repository root after setup and activation.

### Day 1: environment, calibration, data

```bash
bash setup.sh
python3 bench.py
python3 data.py
```

Look for `CONFIG=default` or `CONFIG=small`, vocab size 65, baseline 4.1744,
and a decoded sample that looks like Shakespeare.

### Day 2: prove the pipeline works

```bash
python3 train.py --smoke
python3 train.py --overfit-one-batch
```

Look for a smoke run under 60 seconds, a `=== SoulMini step ...` header in
`samples.txt`, and `PASS` from the overfit test.

### Day 3: first real run

```bash
python3 train.py --max-steps 250
```

Look for eval lines such as
`eval step 250 | train 3.1... | val 3.2... | ... tok/s`. Validation loss
should move below the random baseline.

### Day 4: continue to 1,000 steps

```bash
python3 train.py --max-steps 1000 --resume
python3 plot_loss.py
```

Look for a resumed step count, a falling validation loss, and `loss.png`.

### Day 5: continue to 2,500 steps

```bash
python3 train.py --max-steps 2500 --resume
python3 plot_loss.py
```

Validation loss should approach 2.5. Stretch idea: replace the corpus with a
TinyStories-style public-domain or synthetic children's-story text of your
own. Do not download a pretrained tokenizer or model.

### Day 6: finish the 5,000-step run

```bash
python3 train.py --max-steps 5000 --resume
python3 plot_loss.py
```

Look for a best validation loss well under 2.3 and recognizable words in
`samples.txt`.

### Day 7: sample and inspect

```bash
python3 generate.py --ckpt checkpoints/best.pt --prompt "ROMEO:" --max-new-tokens 500
python3 generate.py --ckpt checkpoints/best.pt --prompt "JULIET:" --temperature 0.7 --top-k 40
python3 plot_loss.py
```

Look for speaker names, line breaks, and recognizable English words. A 0.42M
parameter model trained for 5,000 steps is a learning project, not a chatbot.

Convenience wrappers:

```bash
bash run_day1.sh   # ... through run_day7.sh
make day1          # ... through day7
```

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

- [ ] `bash setup.sh` exits 0 and `data/tinyshakespeare.txt` starts with
      `First Citizen:`.
- [ ] `python3 data.py` prints vocab size 65 and baseline 4.1744.
- [ ] `python3 model.py` shows an initial loss in `[3.9, 4.4]`.
- [ ] `python3 train.py --smoke` finishes in under 60 seconds and creates the
      expected checkpoint, metrics, and sample files.
- [ ] `python3 train.py --overfit-one-batch` prints `PASS`.
- [ ] After the full run, validation loss is below 2.3.
- [ ] Generated text contains recognizable English words and speaker names.
- [ ] `python3 plot_loss.py` writes `loss.png` with a descending loss curve.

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

Train first with `python3 train.py --smoke`. `sample` defaults to
`checkpoints/best.pt`; use `--ckpt checkpoints/latest.pt` if needed.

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
- TinyStories is mentioned only as an optional Day 5 stretch corpus. No
  TinyStories data or models are included or downloaded.

---

## Implementation notes

- Exact parameter counts are 421,504 (`default`) and 108,352 (`small`),
  counting tied weights once. These differ from rough estimates because the
  vocabulary has 65 characters and the embedding and output matrices are
  shared.
- Training writes a sample on the first evaluation, the final evaluation, and
  every fifth evaluation. This guarantees that a 30-step smoke run leaves a
  sample in `samples.txt`.
- `--smoke` saves `latest.pt`, and `best.pt` if missing, at the end of the
  run.
- `best.pt` is saved immediately whenever validation loss improves.
  Historical best values are preserved across `--resume` runs by reading
  `metrics.jsonl`.
- `--batch-size` and `--block` default to the values in `config.json`. Model
  dimensions can be overridden with `--d-model`, `--n-head`, `--n-layer`, and
  `--ctx`.
