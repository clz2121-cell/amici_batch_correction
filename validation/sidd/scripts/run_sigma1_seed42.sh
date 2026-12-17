#!/usr/bin/env bash
# Count-consistent sigma=1 perturbation (one simulator realization, seed42 training).
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate amici-gpu
mkdir -p results/carly_batch_ablation_v2/logs
for variant in standard baseline_only center_only idea1; do
  for dataset in clean sigma1; do
    if [[ "$variant" == 'idea1' && "$dataset" == 'clean' ]]; then
      echo 'Reusing prior idea1 clean seed42 checkpoint and AP'; continue
    fi
    out="results/carly_batch_ablation_v2/$variant/$dataset/seed_42/interaction_AP.csv"
    if [[ -f "$out" ]]; then echo "SKIP finished: $variant $dataset seed42"; continue; fi
    log="results/carly_batch_ablation_v2/logs/${variant}_${dataset}_seed42.log"
    echo "=== $variant $dataset seed42 (log: $log) ==="
    python -u scripts/run_carly_ablation.py \
      --variant "$variant" --dataset "$dataset" --seed 42 \
      --score-interactions 2>&1 | tee "$log"
  done
done
python scripts/summarize_batch_ablation.py --distortion sigma1 --seeds 42
echo 'SIGMA1 SEED42 PILOT COMPLETE'
