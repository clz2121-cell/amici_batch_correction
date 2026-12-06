#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
P="$HOME/miniforge3/envs/amici-gpu/bin/python"
RUN=experiments/carly_twoslice/run.py
stage=${1:?usage: run_stage.sh reproduction|ablation|frozen|preprocessing|severity}
shift
seeds=("$@")
if (( ${#seeds[@]} == 0 )); then seeds=(22 38 42); fi
run() { "$P" -u "$RUN" run --variant "$1" --condition "$2" --seed "$3" "${@:4}"; }
case "$stage" in
 reproduction) variants=(original baseline); conditions=(clean induced);;
 ablation) variants=(off legacy_baseline residual neighbor baseline_residual baseline_neighbor residual_neighbor full); conditions=(clean induced);;
 preprocessing) variants=(mean_pre affine_pre); conditions=(clean induced);;
 frozen)
  for seed in "${seeds[@]}"; do
    for v in original baseline; do
      run "$v" clean "$seed" --score-only --eval-condition induced
      run "$v" induced "$seed" --score-only --eval-condition clean
    done
  done
  echo "FROZEN COMPLETE";exit 0;;
 severity)
  "$P" "$RUN" severity
  # Additional conditions; clean/induced reused from reproduction.
  variants=(original "${SEVERITY_VARIANT:-baseline}"); conditions=(s025 s050 s150 s200);;
 *) echo "Unknown stage: $stage" >&2;exit 2;;
esac
for seed in "${seeds[@]}"; do
 for v in "${variants[@]}"; do
  for c in "${conditions[@]}"; do
    run "$v" "$c" "$seed"
  done
 done
done
echo "$stage COMPLETE"
