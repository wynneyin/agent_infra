#!/usr/bin/env bash
# Run every measurement for the interview answer sheet, in order, with logs.
#
#   cd interview/scripts && ./run_all.sh                 # everything, small model
#   MODEL=/models/Qwen2.5-7B-Instruct ./run_all.sh       # the model you actually ship
#   ./run_all.sh 00 01 02                                # only these stages
#   SKIP_HEAVY=1 ./run_all.sh                            # skip vLLM eval + needle
#
# Env knobs
#   MODEL          aios/HF model for stages 00-09   (default Qwen/Qwen3-0.6B)
#   BIG_MODEL      model for stages 07-11           (default = MODEL)
#   MAX_BS         max batch / graph ceiling        (default 32)
#   DECODE_REQS    decoders in the stall test       (default 32)
#   LONG_PROMPT    injected prompt length           (default 8192)
#   CTX_LEN        context for the FP8 error test   (default 8192)
#   SKIP_HEAVY     1 = skip stage 10 and 11         (default 0)
#
# Each stage is independent and writes ../results/<name>.json, so a stage that
# fails does not invalidate the others -- the summary at the end lists what ran.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
LOGDIR="$HERE/../results/logs"
mkdir -p "$LOGDIR" "$HERE/../results"

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
BIG_MODEL="${BIG_MODEL:-$MODEL}"
MAX_BS="${MAX_BS:-32}"
DECODE_REQS="${DECODE_REQS:-32}"
LONG_PROMPT="${LONG_PROMPT:-8192}"
CTX_LEN="${CTX_LEN:-8192}"
SKIP_HEAVY="${SKIP_HEAVY:-0}"
PY="${PYTHON:-python}"

WANT=("$@")
want() {
  [ ${#WANT[@]} -eq 0 ] && return 0
  local s
  for s in "${WANT[@]}"; do [ "$s" = "$1" ] && return 0; done
  return 1
}

STATUS=()
step() {  # step <stage> <label> <cmd...>
  local stage="$1"; shift
  local label="$1"; shift
  want "$stage" || return 0
  local log="$LOGDIR/${stage}_${label}.log"
  echo
  echo "##############################################################################"
  echo "# [$stage] $label"
  echo "#   \$ $*"
  echo "#   log: $log"
  echo "##############################################################################"
  local t0 rc
  t0=$(date +%s)
  "$@" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  STATUS+=("$(printf '%-6s %-34s exit=%-3s %4ss' "$stage" "$label" "$rc" "$(( $(date +%s) - t0 ))")")
  [ "$rc" -ne 0 ] && echo "# [$stage] FAILED (exit $rc) -- continuing"
  return 0
}

echo "model=$MODEL  big_model=$BIG_MODEL  max_bs=$MAX_BS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null

# ---- Part 1: hardware anchors, roofline, launch overhead
step 00 env_peak        $PY 00_env_peak.py
step 01 roofline_eager  $PY 01_roofline.py --model "$MODEL" --tag eager \
                            --decode-bs "1,4,16,$MAX_BS"
step 01 roofline_graph  $PY 01_roofline.py --model "$MODEL" --tag graph --cuda-graph \
                            --decode-bs "1,4,16,$MAX_BS"
step 02 launch_eager    $PY 02_launch_overhead.py --model "$MODEL" --tag eager \
                            --decode-bs "1,8,$MAX_BS"
step 02 launch_graph    $PY 02_launch_overhead.py --model "$MODEL" --tag graph \
                            --cuda-graph --decode-bs "1,8,$MAX_BS"

# ---- Part 2: throughput decomposition, prefill stall
step 03 ablation_eager  $PY 03_throughput_ablation.py --model "$MODEL" \
                            --modes seq,static,cont --batch-size "$MAX_BS" --tag eager
step 03 ablation_graph  $PY 03_throughput_ablation.py --model "$MODEL" \
                            --modes cont --batch-size "$MAX_BS" --cuda-graph --tag graph
step 05 prefill_stall   $PY 05_prefill_stall.py --model "$MODEL" \
                            --decode-reqs "$DECODE_REQS" --long-prompt "$LONG_PROMPT"

# ---- Part 3: bucket trade-off (one process per preset) + capture pitfalls
for preset in aios pow2 coarse dense; do
  step 04 "buckets_$preset" $PY 04_graph_buckets.py --model "$MODEL" \
                                --preset "$preset" --max-bs "$MAX_BS" --skip-e2e
done
step 06 graph_pitfalls  $PY 06_graph_capture_pitfalls.py

# ---- Part 4: FP8
step 07 kv_distribution $PY 07_kv_distribution.py --model "$BIG_MODEL" --max-len 1024
step 08 fp8_error_ctx   $PY 08_fp8_error_vs_ctx.py --model "$BIG_MODEL" \
                            --max-len "$CTX_LEN" --chunk 1024
step 09 mem_eager       $PY 09_mem_accounting.py --model "$MODEL" --max-bs "$MAX_BS"
step 09 mem_graph       $PY 09_mem_accounting.py --model "$MODEL" --max-bs "$MAX_BS" \
                            --cuda-graph

if [ "$SKIP_HEAVY" != "1" ]; then
  step 10 fp8_eval      env MODEL="$BIG_MODEL" bash ./10_fp8_eval.sh
  step 11 needle_fp16   $PY 11_needle.py --model "$BIG_MODEL" --kv-cache-dtype auto
  step 11 needle_fp8    $PY 11_needle.py --model "$BIG_MODEL" --kv-cache-dtype fp8_e4m3
else
  echo; echo "# SKIP_HEAVY=1 -> skipping stages 10 (lm_eval) and 11 (needle)"
fi

# ---- collate
step 99 merge_report    $PY ../merge_report.py

echo
echo "=============================================================================="
echo "  run_all summary"
echo "=============================================================================="
for line in "${STATUS[@]}"; do echo "  $line"; done
echo
echo "  results : $HERE/../results/"
echo "  report  : $HERE/../RESULTS.md"
