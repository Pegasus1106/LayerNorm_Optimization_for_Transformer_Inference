#!/usr/bin/env bash
# Compute Sanitizer runs on small cases. Usage: scripts/run_sanitizers.sh [job_tag]
#
# Primary evidence: the standalone harness in --check-only mode (exact-size
# cudaMalloc buffers, no PyTorch kernels in the trace), for every variant,
# tail widths, three block sizes, aligned and misaligned inputs.
# Secondary: the PyTorch extension path via tests/sanitizer_case.py with the
# caching allocator disabled so out-of-bounds accesses are not hidden.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
JOB="${1:-${SLURM_JOB_ID:-local}}"
OUT="$REPO/results/raw/sanitizer_${JOB}"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
: > "$SUMMARY"

if ! command -v compute-sanitizer > /dev/null; then
  echo "compute-sanitizer not found: sanitizer evidence unavailable in this environment" | tee "$SUMMARY"
  exit 2
fi
compute-sanitizer --version >> "$SUMMARY" 2>&1

SHAPES="17x1,17x7,17x31,17x32,17x33,17x127,5x255,5x769,3x1025,3x4096,3x4097,1x4096,33x1024"
VARIANTS="v0,v1,v2,v3,v4"
THREADS="128,256,512"
rc=0

run() {  # name, command...
  local name="$1"; shift
  "$@" > "$OUT/${name}.log" 2>&1
  local s=$?
  echo "$name exit=$s" | tee -a "$SUMMARY"
  [[ $s -ne 0 ]] && rc=1
}

for tool in memcheck racecheck synccheck initcheck; do
  for align in aligned misaligned; do
    extra=()
    [[ "$align" == misaligned ]] && extra=(--misalign)
    run "harness_${tool}_${align}" compute-sanitizer --tool "$tool" --error-exitcode 99 \
      build/bench_kernel --check-only --variants "$VARIANTS" --threads "$THREADS" \
      --shapes "$SHAPES" ${extra[@]+"${extra[@]}"}
  done
done

# PyTorch extension path (memcheck/racecheck/synccheck). Hazards reported in
# non-ln_ kernels belong to PyTorch and are listed in the logs for reference.
for tool in memcheck racecheck synccheck; do
  run "torch_${tool}" env PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
    compute-sanitizer --tool "$tool" --error-exitcode 99 \
    python tests/sanitizer_case.py --variant all --rows 17 --hidden 1 31 33 769 1025 4097 \
      --threads 128 256 --misaligned
done

echo "overall exit=$rc" | tee -a "$SUMMARY"
exit $rc
