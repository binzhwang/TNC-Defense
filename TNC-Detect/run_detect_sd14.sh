#!/usr/bin/env bash
set -uo pipefail

# ========================
# Paths
# ========================
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT_DIR}/detect_sd14.py"
PROJECT_ROOT="${SCRIPT_DIR}"
RESULT_DIR="${PROJECT_ROOT}/NoiseDyn_logs_0804"
OUTPUT_DIR="${PROJECT_ROOT}/NoiseDyn_outputs"
RUN_LOG_DIR="${RESULT_DIR}/run_logs"

# ========================
# Shared experiment parameters
# ========================
SEED=3
NUM_INFERENCE_STEPS=50
NUM_PROMPTS=1000
TRIGGER_PROMPTS=500
GUIDANCE_SCALE=7.5

# Methods are the tasks that must all be executed exactly once.
BACKDOOR_METHODS=(
  "pixel"
  "pixel_mul_tokens"
  # "clean"
  "villian_mul"
  # "object"
  "eviledit"
  "personalBKD"
  # "normal"
)
# GPU_IDS is the allowed GPU pool. Methods are assigned round-robin, and all
# methods start immediately. Multiple methods may therefore share one GPU.
GPU_IDS=(0 1 2 3 4)

mkdir -p "${RESULT_DIR}" "${OUTPUT_DIR}" "${RUN_LOG_DIR}"

if ((${#BACKDOOR_METHODS[@]} == 0)); then
  echo "BACKDOOR_METHODS is empty; no detection task was scheduled." >&2
  exit 1
fi
if ((${#GPU_IDS[@]} == 0)); then
  echo "GPU_IDS is empty; no GPU worker can be started." >&2
  exit 1
fi

declare -A seen_methods=()
for method in "${BACKDOOR_METHODS[@]}"; do
  if [[ -n "${seen_methods[${method}]+x}" ]]; then
    echo "Duplicate method in BACKDOOR_METHODS: ${method}" >&2
    exit 1
  fi
  seen_methods["${method}"]=1
done

declare -A seen_gpus=()
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ -n "${seen_gpus[${gpu_id}]+x}" ]]; then
    echo "Duplicate GPU ID in GPU_IDS: ${gpu_id}" >&2
    exit 1
  fi
  seen_gpus["${gpu_id}"]=1
done

run_detection_task() {
  local method="$1"
  local gpu_id="$2"
  local result_file
  local run_log

  result_file="${RESULT_DIR}/${method}_lms_${NUM_INFERENCE_STEPS}_seed_${SEED}.csv"
  run_log="${RUN_LOG_DIR}/${method}_cuda${gpu_id}.log"

  echo "[START] method=${method} device=cuda:${gpu_id} log=${run_log}"

  "${PYTHON}" "${SCRIPT}" \
    --backdoor-method "${method}" \
    --device "cuda:${gpu_id}" \
    --seed "${SEED}" \
    --num-inference-steps "${NUM_INFERENCE_STEPS}" \
    --num-prompts "${NUM_PROMPTS}" \
    --trigger-prompts "${TRIGGER_PROMPTS}" \
    --guidance-scale "${GUIDANCE_SCALE}" \
    --result-file "${result_file}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${run_log}"
}

# Launch every selected method immediately. GPU assignment is:
# GPU_IDS[method_index % number_of_gpus].
task_pids=()
declare -A pid_to_gpu=()
declare -A pid_to_method=()

failed_tasks=0
total_methods=${#BACKDOOR_METHODS[@]}
total_gpus=${#GPU_IDS[@]}

echo "Launching ${total_methods} method(s) on GPU pool: ${GPU_IDS[*]}"

for method_index in "${!BACKDOOR_METHODS[@]}"; do
  method="${BACKDOOR_METHODS[method_index]}"
  gpu_slot=$((method_index % total_gpus))
  gpu_id="${GPU_IDS[gpu_slot]}"

  echo "[ASSIGN] method=${method} -> cuda:${gpu_id}"
  run_detection_task "${method}" "${gpu_id}" &
  task_pid=$!
  task_pids+=("${task_pid}")
  pid_to_gpu["${task_pid}"]="${gpu_id}"
  pid_to_method["${task_pid}"]="${method}"
done

for task_pid in "${task_pids[@]}"; do
  task_gpu="${pid_to_gpu[${task_pid}]}"
  task_method="${pid_to_method[${task_pid}]}"

  if wait "${task_pid}"; then
    echo "[DONE]  method=${task_method} device=cuda:${task_gpu}"
  else
    echo "[FAIL]  method=${task_method} device=cuda:${task_gpu}; check ${RUN_LOG_DIR}" >&2
    failed_tasks=$((failed_tasks + 1))
  fi
done

if ((failed_tasks > 0)); then
  echo "Finished with ${failed_tasks} failed method(s). Check ${RUN_LOG_DIR}." >&2
  exit 1
fi

echo "All backdoor methods completed successfully."
