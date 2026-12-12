#!/usr/bin/env bash
# Day 2: smoke test and overfit-one-batch sanity test.
set -euo pipefail
cd "$(dirname "$0")"
exec make day2
