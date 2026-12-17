#!/usr/bin/env bash
set -euo pipefail
printf '\n=== Git state ===\n'; git status --short; git rev-parse HEAD; git submodule status || true
printf '\n=== Likely model and runner files ===\n'; find experiments src scripts external/amici -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' \) 2>/dev/null | grep -vE '/(\.git|__pycache__|results|data)/' | head -150 || true
printf '\n=== Batch, split, neighbors and inference symbols ===\n'; grep -RInE --include='*.py' --include='*.sh' 'class AMICIBatch|AMICIBatch|group_center|batch_key|slice_key|NN_IDX_KEY|setup_anndata|predict_expression|n_genes|train_test_split' experiments src scripts external/amici/amici 2>/dev/null | head -220 || true
