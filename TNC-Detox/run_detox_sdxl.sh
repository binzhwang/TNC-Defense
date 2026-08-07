#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT_DIR}/detox_sdxl.py"
OUTPUT_DIR="${SCRIPT_DIR}/checkpoints/sdxl"

METHOD="pixel_mul_tokens"
GPU_ID=0
SEED=42

"${PYTHON}" "${SCRIPT}" \
  --method "${METHOD}" \
  --device "cuda:${GPU_ID}" \
  --seed "${SEED}" \
  --output-dir "${OUTPUT_DIR}"
