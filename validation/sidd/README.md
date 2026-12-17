# AMICI Batch Correction: Experimental Validation

## Experiments

### Two-slice semi-synthetic dataset
- Original AMICI vs batch-aware AMICI
- Architectural factorial ablations
- Frozen-model sensitivity analysis
- Batch-effect severity sweeps
- Mean and affine preprocessing comparisons
- Technical shift attribution
- Slice-specific biological recovery

### Xenium breast cancer semi-synthetic dataset
- PC1 and log-normal batch induction
- Sender and receiver correction
- Frozen-model sensitivity analysis
- Consensus interaction inference
- Dedicated batch-baseline architecture validation

## Setup

Run commands from validation/sidd/.

The experiments require the amici-gpu environment.
Package versions are listed in environment_versions.txt.

For the two-slice experiments, run:

bash experiments/carly_twoslice/setup_sources.sh

Datasets and experimental results are shared separately
through the project Google Drive.

The breast cancer experiments also require the upstream
AMICI benchmark utilities, dataset files, and the original
split and interaction manifests in their expected locations.

See experiments/carly_twoslice/README.md for the
two-slice experimental protocol and hyperparameters.

## Extended batch-effect validation

- [Experiment documentation](EXPERIMENTS.md)
- [Experiment scripts](scripts/)
- [Real-data experiments](experiments/)
- [Published results](results/published/)
- [Reproducibility information](reproducibility/)

See the experiment documentation for the mixed-batch
input-centering limitation and interpretation of results.
