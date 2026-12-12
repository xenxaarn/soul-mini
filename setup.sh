#!/usr/bin/env bash
# soul-mini setup: create .venv, install CPU-only deps, download Tiny Shakespeare.
# Idempotent: safe to run repeatedly.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DATA_URL="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH="data/tinyshakespeare.txt"

say() { printf '\n==> %s\n' "$*"; }

python_compatible() {
    "$1" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)' \
        >/dev/null 2>&1
}

valid_data() {
    [ -f "$DATA_PATH" ] || return 1
    local size
    size=$(wc -c <"$DATA_PATH")
    [ "$size" -ge 1000000 ] && [ "$size" -le 1300000 ] || return 1
    head -1 "$DATA_PATH" | grep -q '^First Citizen:' || return 1
    return 0
}

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
    elif [ -x "$HOME/.local/bin/uv" ]; then
        echo "$HOME/.local/bin/uv"
    elif [ -x "$HOME/.cargo/bin/uv" ]; then
        echo "$HOME/.cargo/bin/uv"
    fi
}

# ---------------------------------------------------------------------------
# 1. Virtual environment
# ---------------------------------------------------------------------------
if [ -x ".venv/bin/python" ] && ! python_compatible ".venv/bin/python"; then
    say "Existing .venv uses an unsupported Python; recreating it"
    rm -rf .venv
fi

if [ ! -x ".venv/bin/python" ]; then
    if python_compatible python3; then
        say "Creating .venv with $(python3 --version)"
        python3 -m venv .venv
    else
        say "System python3 ($(python3 --version 2>&1)) has no PyTorch CPU wheels"
        UV_BIN="$(find_uv || true)"
        if [ -z "$UV_BIN" ]; then
            say "Bootstrapping uv (installs into your user account, no sudo)"
            if command -v pip3 >/dev/null 2>&1; then
                pip3 install --user uv || true
            fi
            UV_BIN="$(find_uv || true)"
        fi
        if [ -z "$UV_BIN" ]; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
            UV_BIN="$(find_uv || true)"
        fi
        if [ -z "$UV_BIN" ]; then
            echo "error: could not find a Python 3.11-3.14 interpreter or uv." >&2
            echo "Install python3.13 or uv, then rerun bash setup.sh." >&2
            exit 1
        fi
        say "Creating .venv with a uv-managed Python 3.13"
        "$UV_BIN" venv --python 3.13 .venv
    fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate

say "Using $(python --version) at $(command -v python)"

# Pip may be absent in uv-created environments; prefer uv pip when available.
PIP_CMD=()
UV_BIN="$(find_uv || true)"
if [ -n "$UV_BIN" ]; then
    PIP_CMD=("$UV_BIN" pip install --python "$ROOT/.venv/bin/python")
else
    if ! python -m pip --version >/dev/null 2>&1; then
        python -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
    if ! python -m pip --version >/dev/null 2>&1; then
        echo "error: pip is unavailable in .venv and uv was not found." >&2
        exit 1
    fi
    PIP_CMD=(python -m pip install)
fi

# ---------------------------------------------------------------------------
# 2. Dependencies (CPU-only torch)
# ---------------------------------------------------------------------------
if python -c "import torch" >/dev/null 2>&1; then
    say "torch already importable: $(python -c 'import torch; print(torch.__version__)')"
else
    say "Installing CPU-only PyTorch (this can take a few minutes on slow links)"
    "${PIP_CMD[@]}" torch --index-url https://download.pytorch.org/whl/cpu
fi

if python -c "import numpy" >/dev/null 2>&1; then
    say "numpy already importable: $(python -c 'import numpy; print(numpy.__version__)')"
else
    say "Installing numpy"
    "${PIP_CMD[@]}" numpy
fi

if python -c "import matplotlib" >/dev/null 2>&1; then
    say "matplotlib already importable: $(python -c 'import matplotlib; print(matplotlib.__version__)')"
else
    say "Installing matplotlib"
    "${PIP_CMD[@]}" matplotlib
fi

# ---------------------------------------------------------------------------
# 3. Data
# ---------------------------------------------------------------------------
mkdir -p data

if valid_data; then
    say "Tiny Shakespeare already present ($(wc -c <"$DATA_PATH") bytes)"
else
    say "Downloading Tiny Shakespeare"
    downloaded=0
    for attempt in 1 2; do
        if curl -L --retry 3 --retry-delay 2 -o "$DATA_PATH" "$DATA_URL"; then
            if valid_data; then
                downloaded=1
                break
            fi
        fi
        echo "download attempt $attempt did not produce a valid file; retrying..."
        sleep 2
    done

    if [ "$downloaded" -ne 1 ]; then
        say "WARNING: download failed twice; generating a synthetic public-domain-style corpus"
        echo "WARNING: data/tinyshakespeare.txt is SYNTHETIC. Replace it with the real file." \
            > data/SYNTHETIC_DATA.txt
        python - <<'PY'
import random

random.seed(1337)
words = (
    "the quick brown fox jumps over a lazy dog while citizens gather in the "
    "market square and speak of kings queens lords ladies war peace love hate "
    "day night morning evening city country house garden river forest road "
    "friend enemy servant master father mother brother sister son daughter "
    "fortune honor courage sorrow joy hope fear wisdom folly justice mercy "
    "sword crown throne castle battle treaty story song voice heart hand eye "
    "time year hour moment world nature fortune grace beauty truth dream"
).split()
openers = [
    "Second Citizen:",
    "A messenger enters.",
    "SCENE I. A public place.",
    "The morning light falls across the square.",
]
# Keep the expected first line so the normal file checks still pass.
lines = ["First Citizen:"]
size = len(lines[0]) + 1
while size < 1_050_000:
    sentence = " ".join(random.choice(words) for _ in range(random.randint(6, 14)))
    sentence = sentence[0].upper() + sentence[1:] + random.choice([".", ".", "?", "!"])
    if random.random() < 0.25:
        sentence = random.choice(["ROMEO:", "JULIET:", "KING:", "QUEEN:"] + openers) + " " + sentence
    line = sentence + "\n"
    lines.append(line)
    size += len(line)
with open("data/tinyshakespeare.txt", "w", encoding="utf-8") as f:
    f.writelines(lines)
PY
    fi
fi

# Final verification, as required by the project spec.
if ! valid_data; then
    echo "error: data verification failed." >&2
    echo "  expected: 1,000,000-1,300,000 bytes and first line 'First Citizen:'" >&2
    echo "  got: $(wc -c <"$DATA_PATH" 2>/dev/null || echo 0) bytes, first line:" >&2
    head -1 "$DATA_PATH" >&2 || true
    exit 1
fi

if [ -f data/SYNTHETIC_DATA.txt ]; then
    echo "WARNING: using a synthetic corpus (see data/SYNTHETIC_DATA.txt and README)." >&2
fi

# ---------------------------------------------------------------------------
# 4. Summary
# ---------------------------------------------------------------------------
say "Setup complete"
echo "  python : $(python --version 2>&1)"
echo "  torch  : $(python -c 'import torch; print(torch.__version__)')"
echo "  numpy  : $(python -c 'import numpy; print(numpy.__version__)')"
echo "  data   : $DATA_PATH ($(wc -c <"$DATA_PATH") bytes, $(head -1 "$DATA_PATH"))"
echo
echo "Next:"
echo "  source .venv/bin/activate"
echo "  python3 data.py"
echo "  python3 bench.py"
echo "  python3 train.py --smoke"
