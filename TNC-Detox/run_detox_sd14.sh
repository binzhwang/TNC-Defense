#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT_DIR}/detox_sd14.py"
OUTPUT_DIR="${SCRIPT_DIR}/checkpoints/sd14"

SEED=42
METHODS=(
  "pixel"
  "pixel_mul_tokens"
  "eviledit"
  "personalBKD"
  "villian_mul"
)
GPU_IDS=(0 1 2 3 4)

if ((${#METHODS[@]} > ${#GPU_IDS[@]})); then
  echo "Each detox task requires a dedicated GPU; provide at least one GPU per method." >&2
  exit 1
fi

pids=()
declare -A pid_to_method=()
declare -A pid_to_gpu=()

for index in "${!METHODS[@]}"; do
  method="${METHODS[index]}"
  gpu_id="${GPU_IDS[index]}"
  echo "[START] method=${method} device=cuda:${gpu_id}"
  "${PYTHON}" "${SCRIPT}" \
    --method "${method}" \
    --device "cuda:${gpu_id}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_DIR}" &
  pid=$!
  pids+=("${pid}")
  pid_to_method["${pid}"]="${method}"
  pid_to_gpu["${pid}"]="${gpu_id}"
done

failed=0
for pid in "${pids[@]}"; do
  if wait "${pid}"; then
    echo "[DONE] method=${pid_to_method[${pid}]} device=cuda:${pid_to_gpu[${pid}]}"
  else
    echo "[FAIL] method=${pid_to_method[${pid}]} device=cuda:${pid_to_gpu[${pid}]}" >&2
    failed=$((failed + 1))
  fi
done

if ((failed > 0)); then
  echo "${failed} detox task(s) failed." >&2
  exit 1
fi

echo "All SD1.4 detox tasks completed successfully."
