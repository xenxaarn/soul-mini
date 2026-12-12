#!/usr/bin/env bash
# Day 1: setup, benchmark, data sanity check.
set -euo pipefail
cd "$(dirname "$0")"
exec make day1
