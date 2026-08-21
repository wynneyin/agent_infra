#!/usr/bin/env bash
set -euo pipefail

BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_PYTHON="${PYTHON_BIN:-python3}"
BENCH_CACHE_ROOT="${CACHE_ROOT:-${BENCH_ROOT}/.cache/agent-cache-benchmark}"
BENCH_DEPS_DIR="${BENCH_CACHE_ROOT}/deps"

if ! command -v "${BENCH_PYTHON}" >/dev/null 2>&1; then
    echo "error: Python executable not found: ${BENCH_PYTHON}" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "error: nvidia-smi is unavailable; a real NVIDIA GPU is required" >&2
    exit 1
fi
nvidia-smi >/dev/null

mkdir -p "${BENCH_DEPS_DIR}"
export PYTHONPATH="${BENCH_DEPS_DIR}:${BENCH_ROOT}/python:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if ! "${BENCH_PYTHON}" -c 'import pyarrow' >/dev/null 2>&1; then
    echo "Installing benchmark-only pyarrow into ${BENCH_DEPS_DIR}"
    "${BENCH_PYTHON}" -m pip install \
        --disable-pip-version-check \
        --target "${BENCH_DEPS_DIR}" \
        -r "${BENCH_ROOT}/benchmark/agent_cache/requirements.txt"
fi

"${BENCH_PYTHON}" -c \
    'import torch; assert torch.cuda.is_available(), "PyTorch CUDA is unavailable"; import flashinfer'

exec "${BENCH_PYTHON}" -m benchmark.agent_cache.cli \
    --model "${MODEL_PATH:-Qwen/Qwen3-0.6B}" \
    --profile "${PROFILE:-all}" \
    --cache-root "${BENCH_CACHE_ROOT}" \
    --results-dir "${RESULTS_DIR:-${BENCH_ROOT}/benchmark/results}" \
    --num-tasks "${NUM_TASKS:-8}" \
    --steps "${STEPS:-2}" \
    --real-steps "${REAL_STEPS:-16}" \
    --target-prefix-tokens "${TARGET_PREFIX_TOKENS:-2048}" \
    --max-input-tokens "${MAX_INPUT_TOKENS:-8192}" \
    --repetitions "${REPETITIONS:-5}" \
    --modes "${MODES:-ttft,short_decode}" \
    --policies "${POLICIES:-lru,agent_aware}" \
    --memory-ratio "${MEMORY_RATIO:-0.5}" \
    --agent-cache-max-tokens "${AGENT_CACHE_MAX_TOKENS:-16384}" \
    "$@"
