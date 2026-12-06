#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p vendor
CARLY=https://raw.githubusercontent.com/clz2121-cell/amici_batch_correction
NEW=42f8ad09026fb36cc378612739ab3f5da3f1a30e
OLD=052e418384dbc592f345a9418a361b0b5b2d89f0
UP=https://raw.githubusercontent.com/azizilab/amici/ea78c1854f8d7496b8da1a0e731accf6e0a3c21a
fetch() { curl -fL --retry 2 "$1" -o "$2.tmp"; mv "$2.tmp" "$2"; }
fetch "$CARLY/$NEW/batch_mean_baseline/amici_batch_baseline.py" vendor/amici_batch_baseline.py
fetch "$CARLY/$NEW/batch_mean_baseline/model_params.json" vendor/model_params.json
fetch "$CARLY/$NEW/batch_mean_baseline/pipeline_config.json" vendor/pipeline_config.json
fetch "$CARLY/$OLD/amici_batch.py" vendor/amici_batch.py
fetch "$UP/benchmarks/amici_benchmark_utils.py" vendor/amici_benchmark_utils.py
sha256sum vendor/* > vendor/SHA256SUMS.tmp
# Avoid a self-reference on repeated invocations.
grep -v 'SHA256SUMS' vendor/SHA256SUMS.tmp > vendor/SHA256SUMS
rm vendor/SHA256SUMS.tmp
printf 'Pinned source files ready.\n'
