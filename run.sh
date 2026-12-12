#!/usr/bin/env bash
# soul-mini one-day pipeline: setup, checks, full training, plot, and sample.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

STEPS=5000
RESUME=0

usage() {
    cat <<'EOF'
Usage: bash run.sh [options]

Options:
  --steps N   Train for N steps instead of 5000.
  --resume    Continue from checkpoints/latest.pt instead of starting fresh.
  --quick     Short end-to-end run (30 steps), useful for testing.
  -h, --help  Show this help.

Examples:
  bash run.sh
  bash run.sh --quick
  bash run.sh --steps 1000
  bash run.sh --resume
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --steps)
            if [ "$#" -lt 2 ]; then
                echo "error: --steps needs a value" >&2
                exit 2
            fi
            STEPS="$2"
            shift 2
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --quick)
            STEPS=30
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! [[ "$STEPS" =~ ^[0-9]+$ ]] || [ "$STEPS" -lt 1 ]; then
    echo "error: --steps must be a positive integer" >&2
    exit 2
fi

stage() {
    printf '\n========== %s ==========\n' "$*"
}

if [ "$RESUME" -eq 1 ]; then
    stage "soul-mini resume run (target: $STEPS steps)"
else
    stage "soul-mini one-day run ($STEPS steps)"
fi

stage "1/6 setup"
bash setup.sh

# shellcheck disable=SC1091
source .venv/bin/activate

stage "2/6 data check"
python3 data.py

stage "3/6 CPU benchmark"
python3 bench.py

if [ "$RESUME" -eq 1 ]; then
    if [ ! -f "checkpoints/latest.pt" ]; then
        echo "error: --resume requested but checkpoints/latest.pt does not exist" >&2
        echo "Run without --resume to start a fresh model." >&2
        exit 1
    fi
    stage "4/6 training (resuming to $STEPS steps)"
    python3 train.py --max-steps "$STEPS" --resume
else
    stage "4/6 smoke test"
    python3 train.py --smoke

    stage "5/6 overfit sanity test"
    python3 train.py --overfit-one-batch

    stage "6/6 training ($STEPS steps)"
    python3 train.py --max-steps "$STEPS"
fi

stage "plot"
python3 plot_loss.py

stage "sample"
python3 generate.py --ckpt checkpoints/best.pt --prompt "ROMEO:" --max-new-tokens 500

stage "done"
echo "checkpoints: checkpoints/latest.pt and checkpoints/best.pt"
echo "metrics:     metrics.jsonl"
echo "samples:     samples.txt"
echo "plot:        loss.png"
