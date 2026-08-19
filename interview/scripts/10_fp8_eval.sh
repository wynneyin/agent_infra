#!/usr/bin/env bash
# Part 4.2 Q7: the accuracy number behind "KV cache FP8 costs <0.3%".
#
# This is the script that replaces the one that never actually measured anything.
# It runs lm-eval to COMPLETION for each KV dtype and records the exit code, the
# wall time and the --limit that was used. No `sleep N && kill`, no "expected"
# numbers: if a run does not finish, the summary says so.
#
#   ./10_fp8_eval.sh
#   MODEL=/models/Qwen2.5-7B-Instruct LIMIT=200 TASKS=gsm8k,wikitext ./10_fp8_eval.sh
#
# Env knobs
#   MODEL         HF path or id                      (default Qwen/Qwen2.5-7B-Instruct)
#   KV_DTYPES     space-separated                    (default "auto fp8_e4m3 fp8_e5m2")
#   TASKS         lm-eval tasks                      (default "gsm8k,wikitext,mmlu_stem")
#   LIMIT         examples per task, "" for all      (default 200)
#   MAX_LEN       vLLM max_model_len                 (default 4096)
#   GPU_UTIL      vLLM gpu_memory_utilization        (default 0.85)
#   TP            tensor parallel size               (default 1)
#   BENCH         also run throughput benchmarks     (default 1)
#   OUTDIR        results dir                        (default ../results/fp8_eval)

set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
KV_DTYPES="${KV_DTYPES:-auto fp8_e4m3 fp8_e5m2}"
TASKS="${TASKS:-gsm8k,wikitext,mmlu_stem}"
LIMIT="${LIMIT:-200}"
MAX_LEN="${MAX_LEN:-4096}"
GPU_UTIL="${GPU_UTIL:-0.85}"
TP="${TP:-1}"
BENCH="${BENCH:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTDIR="${OUTDIR:-$HERE/../results/fp8_eval}"
mkdir -p "$OUTDIR"

echo "=============================================================================="
echo "  KV cache FP8: accuracy + throughput, measured end to end"
echo "=============================================================================="
echo "  model     : $MODEL"
echo "  kv dtypes : $KV_DTYPES"
echo "  tasks     : $TASKS"
echo "  limit     : ${LIMIT:-<all examples>}"
echo "  max_len   : $MAX_LEN   tp=$TP   gpu_util=$GPU_UTIL"
echo "  outdir    : $OUTDIR"
echo

if ! command -v lm_eval >/dev/null 2>&1; then
  echo "  [!] lm_eval not found.  pip install 'lm-eval[vllm]'"
  echo "      (continuing so the throughput half can still run)"
  HAVE_LM_EVAL=0
else
  HAVE_LM_EVAL=1
  lm_eval --version 2>/dev/null | sed 's/^/      lm_eval /'
fi
python -c "import vllm, sys; print('      vllm', vllm.__version__)" 2>/dev/null \
  || { echo "  [x] vllm is not importable -- nothing to do"; exit 1; }

LIMIT_ARG=()
[ -n "$LIMIT" ] && LIMIT_ARG=(--limit "$LIMIT")

STATUS_FILE="$OUTDIR/status.tsv"
: > "$STATUS_FILE"
printf 'kind\tkv_dtype\texit_code\tseconds\tlog\n' >> "$STATUS_FILE"

run_eval() {
  local kvd="$1"
  local name="eval_${kvd}"
  local log="$OUTDIR/${name}.log"
  local args="pretrained=$MODEL,tensor_parallel_size=$TP,max_model_len=$MAX_LEN"
  args="$args,gpu_memory_utilization=$GPU_UTIL,kv_cache_dtype=$kvd,enforce_eager=False"

  echo "------------------------------------------------------------------------------"
  echo "  lm_eval  kv_cache_dtype=$kvd"
  echo "  log -> $log"
  echo "------------------------------------------------------------------------------"
  local t0 t1 rc
  t0=$(date +%s)
  lm_eval --model vllm \
          --model_args "$args" \
          --tasks "$TASKS" \
          "${LIMIT_ARG[@]}" \
          --batch_size auto \
          --output_path "$OUTDIR/$name" \
          2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  t1=$(date +%s)
  printf 'lm_eval\t%s\t%s\t%s\t%s\n' "$kvd" "$rc" "$((t1 - t0))" "$log" >> "$STATUS_FILE"
  if [ "$rc" -ne 0 ]; then
    echo "  [x] kv_cache_dtype=$kvd FAILED (exit $rc). Recorded as a failure, not skipped."
  else
    echo "  [ok] finished in $((t1 - t0))s"
  fi
}

run_bench() {
  local kvd="$1"
  local log="$OUTDIR/bench_${kvd}.log"
  local json="$OUTDIR/bench_${kvd}.json"
  echo "------------------------------------------------------------------------------"
  echo "  throughput benchmark  kv_cache_dtype=$kvd"
  echo "------------------------------------------------------------------------------"
  local t0 t1 rc
  t0=$(date +%s)
  # `vllm bench throughput` on new versions; fall back to the old script path.
  if vllm bench throughput --help >/dev/null 2>&1; then
    vllm bench throughput \
      --model "$MODEL" --tensor-parallel-size "$TP" \
      --kv-cache-dtype "$kvd" --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --input-len 1024 --output-len 256 --num-prompts 200 \
      --output-json "$json" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
  else
    python -m vllm.entrypoints.benchmarks.benchmark_throughput \
      --model "$MODEL" --tensor-parallel-size "$TP" \
      --kv-cache-dtype "$kvd" --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --input-len 1024 --output-len 256 --num-prompts 200 \
      2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
  fi
  t1=$(date +%s)
  printf 'bench\t%s\t%s\t%s\t%s\n' "$kvd" "$rc" "$((t1 - t0))" "$log" >> "$STATUS_FILE"
}

for kvd in $KV_DTYPES; do
  [ "$HAVE_LM_EVAL" = "1" ] && run_eval "$kvd"
  [ "$BENCH" = "1" ] && run_bench "$kvd"
done

echo
echo "=============================================================================="
echo "  Summary"
echo "=============================================================================="
column -t -s $'\t' "$STATUS_FILE" 2>/dev/null || cat "$STATUS_FILE"

python - "$OUTDIR" <<'PY'
import json, pathlib, sys, re

outdir = pathlib.Path(sys.argv[1])
rows = {}
for p in sorted(outdir.rglob("results*.json")):
    try:
        blob = json.loads(p.read_text())
    except Exception:
        continue
    args = json.dumps(blob.get("config", {}).get("model_args", ""))
    m = re.search(r"kv_cache_dtype=([a-z0-9_]+)", args)
    tag = m.group(1) if m else p.parent.name
    for task, metrics in (blob.get("results") or {}).items():
        for name, value in metrics.items():
            if not isinstance(value, (int, float)) or name.endswith("_stderr,none"):
                continue
            rows.setdefault((task, name), {})[tag] = value

if not rows:
    print("\n  no lm_eval result json found yet")
    raise SystemExit

tags = sorted({t for v in rows.values() for t in v})
base = "auto" if "auto" in tags else tags[0]
print(f"\n  baseline column = {base}\n")
hdr = f"  {'task':<22} {'metric':<26}" + "".join(f"{t:>14}" for t in tags) + "   rel vs base"
print(hdr)
print("  " + "-" * (len(hdr) - 2))
summary = []
for (task, name), vals in sorted(rows.items()):
    line = f"  {task:<22} {name:<26}"
    for t in tags:
        v = vals.get(t)
        line += f"{v:>14.4f}" if isinstance(v, float) else f"{'-':>14}"
    b = vals.get(base)
    rel = ""
    for t in tags:
        if t == base or b in (None, 0) or vals.get(t) is None:
            continue
        rel += f"  {t}:{100 * (vals[t] / b - 1):+.2f}%"
    print(line + rel)
    summary.append({"task": task, "metric": name, "values": vals})

(outdir / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\n  [saved] {outdir / 'summary.json'}")
print(
    "\n  Report these as-is. If --limit was set, every number above is a subset\n"
    "  estimate -- quote the limit next to the number. A 'relative delta' smaller\n"
    "  than the task's stderr is NOT evidence of no regression; it is evidence that\n"
    "  the eval was too small to tell. gsm8k stderr at n=200 is ~3 points."
)
PY
