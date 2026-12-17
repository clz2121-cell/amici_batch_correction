#!/usr/bin/env bash
# Adds seeds 21 and 99 for the new variants; also validates/reuses seed42.
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate amici-gpu
mkdir -p results/carly_batch_ablation_v2/logs
for seed in 21 42 99; do
  for variant in standard baseline_only center_only; do
    for dataset in clean pc1; do
      out="results/carly_batch_ablation_v2/$variant/$dataset/seed_$seed/interaction_AP.csv"
      if [[ -f "$out" ]]; then echo "SKIP finished: $variant $dataset seed$seed"; continue; fi
      log="results/carly_batch_ablation_v2/logs/${variant}_${dataset}_seed${seed}.log"
      echo "=== $variant $dataset seed$seed (log: $log) ==="
      python -u scripts/run_carly_ablation.py \
        --variant "$variant" --dataset "$dataset" --seed "$seed" \
        --score-interactions 2>&1 | tee "$log"
    done
  done
done
python scripts/summarize_batch_ablation.py --distortion pc1 --seeds 21 42 99
echo 'ALL THREE-SEED ABLATIONS COMPLETE'
