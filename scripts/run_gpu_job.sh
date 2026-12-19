#!/usr/bin/env bash
# Runs the experiment stages on an allocated A100.
#
#   scripts/run_gpu_job.sh submit [stages...]   # sbatch this script with scripts/asu_config.sh
#   scripts/run_gpu_job.sh run [stages...]      # inside an salloc / interactive GPU shell
#
# Stages (default: all, in this order):
#   env build test sanitize bench_kernel bench_operator profile summarize
#
# Each stage's exit status is recorded in results/raw/stages_<job>.txt; a failing
# stage does not stop later ones, and is never reported as passed.
set -uo pipefail

# Under sbatch the script runs from a spooled copy, so submit() passes LN_REPO.
REPO="${LN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"
CONFIG="$REPO/scripts/asu_config.sh"
ALL_STAGES=(env build test sanitize bench_kernel bench_operator profile summarize)

load_config() {
  if [[ ! -f "$CONFIG" ]]; then
    echo "missing $CONFIG; copy scripts/asu_config.example.sh and fill in your lab settings" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source "$CONFIG"
}

submit() {
  load_config
  local args=(--job-name=ln_bench --output="$REPO/results/raw/slurm_%j.out"
              --chdir="$REPO" --export="ALL,LN_REPO=$REPO"
              --time="$LN_SBATCH_TIME" --cpus-per-task="$LN_SBATCH_CPUS" --mem="$LN_SBATCH_MEM")
  [[ -n "$LN_SBATCH_ACCOUNT" ]] && args+=(-A "$LN_SBATCH_ACCOUNT")
  [[ -n "$LN_SBATCH_PARTITION" ]] && args+=(-p "$LN_SBATCH_PARTITION")
  [[ -n "$LN_SBATCH_QOS" ]] && args+=(-q "$LN_SBATCH_QOS")
  if [[ -z "$LN_SBATCH_GPUS" ]]; then
    echo "LN_SBATCH_GPUS is empty in $CONFIG" >&2
    exit 1
  fi
  if [[ "$LN_SBATCH_GPU_FLAG" == "-G" ]]; then args+=(-G "$LN_SBATCH_GPUS"); else args+=("--gres=$LN_SBATCH_GPUS"); fi
  # shellcheck disable=SC2206
  [[ -n "$LN_SBATCH_EXTRA" ]] && args+=($LN_SBATCH_EXTRA)
  mkdir -p "$REPO/results/raw"
  echo "sbatch ${args[*]} $0 run $*"
  sbatch "${args[@]}" "$0" run "$@"
}

JOB="${SLURM_JOB_ID:-local$(date +%Y%m%d%H%M%S)}"
RAW="$REPO/results/raw"
PROF="$REPO/results/profiles"
STAGE_LOG="$RAW/stages_${JOB}.txt"

record() {  # stage status
  echo "$(date -Is) stage=$1 exit=$2" | tee -a "$STAGE_LOG"
}

export_metadata() {
  export LN_COMMIT
  LN_COMMIT="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  if [[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then LN_COMMIT="${LN_COMMIT}-dirty"; fi
  export LN_DRIVER_VERSION
  LN_DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)"
  local mig
  mig="$(nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null | head -n1)"
  export LN_GPU_CONFIG="mig=${mig:-unknown}"
  export LN_BUILD_FLAGS="nvcc -O3 -lineinfo sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')"
  export SLURM_JOB_ID="${SLURM_JOB_ID:-$JOB}"
}

stage_env() {
  python scripts/env_check.py --out-dir "$RAW" || return $?
  make hello && build/hello_cuda | tee "$RAW/hello_${JOB}.txt"
}

stage_build() {
  python -c "import ln_ext; ln_ext.load(verbose=True)" > "$RAW/build_ext_${JOB}.log" 2>&1 || { tail -50 "$RAW/build_ext_${JOB}.log"; return 1; }
  make bench > "$RAW/build_bench_${JOB}.log" 2>&1 || { tail -50 "$RAW/build_bench_${JOB}.log"; return 1; }
  # Registers, spills and shared memory per kernel instantiation.
  make ptxas PTXAS_OUT="$RAW/ptxas_${JOB}.txt"
}

stage_test() {
  LN_ERROR_LOG="$RAW/correctness_errors_${JOB}.csv" \
    python -m pytest tests -v -rs --junitxml="$RAW/pytest_${JOB}.xml" 2>&1 | tee "$RAW/pytest_${JOB}.log"
  return "${PIPESTATUS[0]}"
}

stage_sanitize() { scripts/run_sanitizers.sh "$JOB"; }

# Regular 16-case matrix, all thread counts, both cache conditions, plus
# CUDA Graph launches (reuse) to expose host launch gaps for tiny kernels.
KERNEL_COMMON=(--variants v1,v2,v3,v4 --rows 1,32,512,4096 --hidden 256,768,1024,4096
               --threads 128,256,512 --warmup 100 --target-ms 30 --batches 15)
stage_bench_kernel() {
  local rc=0
  build/bench_kernel "${KERNEL_COMMON[@]}" --cache-mode reuse --timing-mode launch \
    --out "$RAW/kernel_reuse_launch_${JOB}.csv" --meta "$RAW/kernel_meta_${JOB}.json" || rc=$?
  build/bench_kernel "${KERNEL_COMMON[@]}" --cache-mode rotate --timing-mode launch \
    --out "$RAW/kernel_rotate_launch_${JOB}.csv" || rc=$?
  build/bench_kernel "${KERNEL_COMMON[@]}" --cache-mode reuse --timing-mode graph \
    --out "$RAW/kernel_reuse_graph_${JOB}.csv" || rc=$?
  # Application-shaped cases ([B,T,H] -> [B*T,H]) and held-out widths, plus V0 for reference.
  build/bench_kernel --variants v0,v1,v2,v3,v4 --threads 128,256,512 \
    --shapes 1x4096,128x768,2048x1024,1024x4096,512x1536,512x3072 \
    --cache-mode reuse --timing-mode launch --out "$RAW/kernel_app_reuse_launch_${JOB}.csv" || rc=$?
  return $rc
}

stage_bench_operator() {
  local rc=0
  python bench/bench_operator.py --cache-mode reuse --out "$RAW/operator_reuse_${JOB}.csv" \
    --meta "$RAW/operator_meta_${JOB}.json" || rc=$?
  python bench/bench_operator.py --cache-mode rotate --out "$RAW/operator_rotate_${JOB}.csv" || rc=$?
  return $rc
}

stage_profile() { scripts/run_profiles.sh "$JOB"; }

stage_summarize() {
  shopt -s nullglob
  local k=("$RAW"/kernel_*.csv) o=("$RAW"/operator_*.csv)
  python scripts/summarize.py --kernel ${k[@]+"${k[@]}"} --operator ${o[@]+"${o[@]}"} --out-dir "$REPO/results/summary"
}

run_stages() {
  load_config
  ln_setup_env
  mkdir -p "$RAW" "$PROF"
  export_metadata
  local stages=("$@")
  [[ ${#stages[@]} -eq 0 ]] && stages=("${ALL_STAGES[@]}")
  echo "job=$JOB commit=$LN_COMMIT stages=${stages[*]}" | tee -a "$STAGE_LOG"
  for s in "${stages[@]}"; do
    if ! declare -F "stage_$s" > /dev/null; then echo "unknown stage $s" >&2; record "$s" 127; continue; fi
    echo "===== stage $s ====="
    "stage_$s"
    record "$s" $?
  done
}

case "${1:-}" in
  submit) shift; submit "$@" ;;
  run) shift; run_stages "$@" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
