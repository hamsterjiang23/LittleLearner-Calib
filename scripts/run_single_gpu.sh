#!/usr/bin/env bash
# One visible device, one checkpoint at a time. Repeating an unchanged command resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/smoke.yaml}"
if [ "$#" -gt 0 ]; then shift; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo 'Select exactly one device with CUDA_VISIBLE_DEVICES' >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in
    --simulate|--device|--device=*|--config|--config=*)
      echo 'This entrypoint runs one real GPU. See README for offline checks.' >&2
      exit 2 ;;
  esac
done
uv sync --locked --extra gpu
uv run --no-sync python scripts/prepare_data.py
uv run --no-sync python scripts/check_environment.py --gpu --config "$config"
uv run --no-sync python scripts/run_eval.py --config "$config" "$@"
uv run --no-sync python scripts/analyze.py --config "$config"
