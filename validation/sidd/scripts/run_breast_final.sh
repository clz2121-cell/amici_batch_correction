#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?stage required}; shift
if [ "$#" -eq 0 ]; then set -- 21 42 99; fi
PY=${PYTHON:-python}
run() {
  local dataset=$1 variant=$2 seed=$3
  shift 3
  "$PY" -u scripts/breast_final_run.py --dataset "$dataset" --variant "$variant" --seed "$seed" "$@"
}
for seed in "$@"; do
  case "$stage" in
    diagnostic)
      for d in clean pc1 lognormal_sigma1; do
        for v in original baseline; do run "$d" "$v" "$seed" --diagnostic-only; done
      done ;;
    coherence)
      for d in random_clean random_shift spatial_clean spatial_shift; do
        for v in original baseline; do run "$d" "$v" "$seed" --score-interactions; done
      done ;;
    compare)
      for d in clean pc1; do
        for v in mean_pre baseline_sender; do run "$d" "$v" "$seed" --score-interactions; done
      done ;;
    compare_lognormal)
      for v in mean_pre baseline_sender; do run lognormal_sigma1 "$v" "$seed" --score-interactions; done ;;
    *) echo "Unknown stage: $stage" >&2; exit 2;;
  esac
done
echo "$stage COMPLETE"
