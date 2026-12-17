# AMICI Batch-Effect Validation

## Overview

This directory contains experiments investigating how batch
effects influence AMICI spatial interaction recovery.

The validation includes:

- Log-normal batch-effect severity sweeps.
- Global versus cell-type-specific batch induction.
- PC1-based linear and nonlinear perturbations.
- scVI latent-space perturbations.
- Semi-synthetic breast cancer interaction recovery.
- Batch-aware architecture ablations.
- Real MERFISH cross-section validation.

## Environment

Use Python 3.11 and the supplied dependency files.

The original experiments were conducted in the amici-gpu
Conda environment.

External AMICI implementations must be restored at their
recorded source versions. See reproducibility/.

## Architecture variants

| Variant | Batch baseline | Residual center | Input center | Sender adapter |
|---|---|---|---|---|
| off | No | No | No | No |
| baseline | Yes | No | No | No |
| sender | No | No | No | Yes |
| joint | Yes | No | No | Yes |
| idea1 | Yes | Yes | No | No |
| full_batch | Yes | Yes | Yes | No |
| full_no_residual | Yes | No | Yes | No |

The off variant uses AMICIBatch with its correction
switches disabled; it is not necessarily identical to
the original upstream AMICI implementation.

## Training configuration

- Maximum epochs: 400
- Early stopping patience: 20
- Training seeds: 21, 42, 99
- Attention heads: 10
- Spatial neighbors: 50
- Batch size: 256
- Learning rate: 0.001

Batch profiles and residual calibration use training
cells only.

Spatial evaluation uses held-out receivers with
transductive neighbor context.

Gene recovery uses full-tissue clean DE references.

## Example experiment

Run commands from validation/sidd after restoring
the required data and external source dependencies.

    python scripts/repro_ablation.py \
        --dataset lognormal_sigma1 \
        --input data/processed/sigma_cuda_sweep/lognormal_sigma_1_seed4101.h5ad \
        --variant idea1 \
        --seed 42 \
        --epochs 400 \
        --score-interactions

The clean dataset does not require --input.

## Results

Published result snapshots are stored in:

    results/published/

These include aggregate metrics, individual training
runs, configuration files and selected figures.

Raw datasets and model checkpoints are maintained
separately from GitHub. Exact input hashes and
environment information are in reproducibility/.

## Important implementation limitation

The original AMICIBatch input-centering implementation
assigns the receiver's batch label to all its neighbors.

An audit of the mixed-batch PC1 dataset found:

- Full graph cross-batch edges: 49.90%.
- Training/validation graph cross-batch edges: 49.87%.
- Receivers with cross-batch neighbors: 100%.

Therefore, the full_batch and full_no_residual results
are provisional for mixed-batch spatial neighborhoods.

A corrected implementation must use actual sender batch
labels throughout training and interpretation.

The idea1 ablation disables input centering and enables
batch-specific baselines and residual centering.

## Interpretation

Interaction recovery is measured by average precision
for genes, sender relationships and receiver cells.

Reconstruction error is measured against observed
expression and, where available, clean expression.

Real MERFISH slices have no known interaction ground
truth or clean counterfactual. Their results measure
reconstruction and cross-section consistency, not
verified recovery of biological interactions.

Three training seeds measure optimization variability,
not independent simulated dataset variability.
