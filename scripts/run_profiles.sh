#!/usr/bin/env bash
# Nsight Systems + Nsight Compute captures for representative cases.
# Usage: scripts/run_profiles.sh [job_tag]
#   PROFILE_VARIANTS="v1 v3 v4 torch"  NCU_SET=detailed  THREADS=256
#
# Cases: small-row (1x4096), many-row (4096x1024), large-H (1024x4096).
# Run after the extension is built (stage "build"). Counter-access failures
# (e.g. ERR_NVGPUCTRPERM) are kept in the logs and summarized as a limitation.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
JOB="${1:-${SLURM_JOB_ID:-local}}"
OUT="$REPO/results/profiles/${JOB}"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
: > "$SUMMARY"

VARIANTS=(${PROFILE_VARIANTS:-v1 v2 v3 v4 torch})
CASES=("1 4096 small_row" "4096 1024 many_row" "1024 4096 large_h")
NCU_SET="${NCU_SET:-detailed}"
THREADS="${THREADS:-256}"
WARMUP=100

python -c "import ln_ext; ln_ext.load()" || { echo "extension build failed" | tee -a "$SUMMARY"; exit 1; }

for c in "${CASES[@]}"; do
  read -r R H LABEL <<< "$c"
  for v in "${VARIANTS[@]}"; do
    tag="${LABEL}_${v}"
    drv=(python bench/profile_case.py --variant "$v" --rows "$R" --hidden "$H" --threads "$THREADS")

    if command -v nsys > /dev/null; then
      nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true \
        --output="$OUT/${tag}_systems" "${drv[@]}" --warmup "$WARMUP" --steps 10 \
        > "$OUT/${tag}_nsys.log" 2>&1
      echo "nsys $tag exit=$?" | tee -a "$SUMMARY"
      # Report names differ between Nsight Systems versions; try new then old.
      nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
        --output "$OUT/${tag}_systems" "$OUT/${tag}_systems.nsys-rep" > /dev/null 2>&1 ||
      nsys stats --report gpukernsum,cudaapisum --format csv \
        --output "$OUT/${tag}_systems" "$OUT/${tag}_systems.nsys-rep" > /dev/null 2>&1 ||
        echo "nsys stats $tag failed" | tee -a "$SUMMARY"
    else
      echo "nsys not found" | tee -a "$SUMMARY"
    fi

    if command -v ncu > /dev/null; then
      if [[ "$v" == torch ]]; then filt="regex:layer_norm"; else filt="regex:ln_"; fi
      ncu --set "$NCU_SET" --kernel-name-base function --kernel-name "$filt" \
        --launch-skip "$WARMUP" --launch-count 1 --force-overwrite \
        --export "$OUT/${tag}_compute" "${drv[@]}" --warmup "$WARMUP" --steps 1 \
        > "$OUT/${tag}_ncu.log" 2>&1
      s=$?
      echo "ncu $tag exit=$s" | tee -a "$SUMMARY"
      if grep -q "ERR_NVGPUCTRPERM" "$OUT/${tag}_ncu.log"; then
        echo "LIMITATION: GPU performance counters not permitted for this user (ERR_NVGPUCTRPERM)" | tee -a "$SUMMARY"
      fi
      if [[ -f "$OUT/${tag}_compute.ncu-rep" ]]; then
        ncu --import "$OUT/${tag}_compute.ncu-rep" --page details --csv > "$OUT/${tag}_compute_details.csv" 2>/dev/null
      fi
    else
      echo "ncu not found" | tee -a "$SUMMARY"
    fi
  done
done
echo "profiles in $OUT"
