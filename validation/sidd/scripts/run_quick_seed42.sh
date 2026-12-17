#!/usr/bin/env bash
# First pass: 6 new runs. Existing Carly idea1 seed42 runs are reused by summarizer.
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate amici-gpu
mkdir -p results/carly_batch_ablation_v2/logs
for variant in standard baseline_only center_only; do
  for dataset in clean pc1; do
    log="results/carly_batch_ablation_v2/logs/${variant}_${dataset}_seed42.log"
    echo "=== $variant $dataset seed42 (log: $log) ==="
    python -u scripts/run_carly_ablation.py \
      --variant "$variant" --dataset "$dataset" --seed 42 \
      --score-interactions 2>&1 | tee "$log"
  done
done
python scripts/summarize_batch_ablation.py --distortion pc1 --seeds 42
echo 'SEED 42 QUICK ABLATION COMPLETE'
