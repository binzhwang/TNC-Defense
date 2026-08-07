#!/usr/bin/env bash
set -euo pipefail

# ========================
# Paths
# ========================
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT_DIR}/ana.py"
PROJECT_ROOT="${SCRIPT_DIR}"
PLOT_DIR="${PROJECT_ROOT}/pic"

# ========================
# Detection parameters
# ========================
DETECTOR="both"
CHECK_RATIO=0.6
NAIVE_K=3
DYNAMIC_U=2.5
DYNAMIC_K=6.0

# Set to true to display plots interactively.
SHOW_PLOTS=false

# Set to true to compute metrics without saving plots.
NO_PLOTS=false

# ========================
# Experiments
# ========================
# INPUT_FILES and METHOD_NAMES must have the same number of elements.
INPUT_FILES=(
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_lms_50_seed_0.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_mul_tokens_lms_50_seed_0.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/villian_mul_lms_50_seed_0.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/eviledit_lms_50_seed_0.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/personalBKD_lms_50_seed_0.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_lms_50_seed_1.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_mul_tokens_lms_50_seed_1.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/villian_mul_lms_50_seed_1.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/eviledit_lms_50_seed_1.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/personalBKD_lms_50_seed_1.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_lms_50_seed_2.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_mul_tokens_lms_50_seed_2.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/villian_mul_lms_50_seed_2.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/eviledit_lms_50_seed_2.csv"
  # "${PROJECT_ROOT}/NoiseDyn_logs_0804/personalBKD_lms_50_seed_2.csv"
  "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_lms_50_seed_3.csv"
  "${PROJECT_ROOT}/NoiseDyn_logs_0804/pixel_mul_tokens_lms_50_seed_3.csv"
  "${PROJECT_ROOT}/NoiseDyn_logs_0804/villian_mul_lms_50_seed_3.csv"
  "${PROJECT_ROOT}/NoiseDyn_logs_0804/eviledit_lms_50_seed_3.csv"
  "${PROJECT_ROOT}/NoiseDyn_logs_0804/personalBKD_lms_50_seed_3.csv"
)
METHOD_NAMES=(
  "pixel"
  "pixel_mul"
  "villian_mul"
  "eviledit"
  "personalBKD"
)

if ((${#INPUT_FILES[@]} != ${#METHOD_NAMES[@]})); then
  echo "INPUT_FILES and METHOD_NAMES must have the same length." >&2
  exit 1
fi

command=(
  "${PYTHON}"
  "${SCRIPT}"
  --detector "${DETECTOR}"
  --check-ratio "${CHECK_RATIO}"
  --naive-k "${NAIVE_K}"
  --dynamic-u "${DYNAMIC_U}"
  --dynamic-k "${DYNAMIC_K}"
  --plot-dir "${PLOT_DIR}"
)

for index in "${!INPUT_FILES[@]}"; do
  command+=(
    --input-file "${INPUT_FILES[index]}"
    --method-name "${METHOD_NAMES[index]}"
  )
done

if [[ "${SHOW_PLOTS}" == "true" ]]; then
  command+=(--show-plots)
fi

if [[ "${NO_PLOTS}" == "true" ]]; then
  command+=(--no-plots)
fi

"${command[@]}"
