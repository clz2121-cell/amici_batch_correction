# AMICIBaseline: per-batch baseline (`amici_batch_baseline.py`)

AMICI with one change: a **per-batch baseline**. It subclasses the `AMICI` model and `AMICIModule` from `amici-st`; AMICI itself is not edited.

AMICI predicts each cell's expression as its cell type's baseline plus a neighborhood residual learned by attention over neighboring cells:

| Model | Prediction for cell *c* of type *t* on slice *b* |
|---|---|
| Original AMICI | `mu_t + r(c)` |
| AMICIBaseline | `mu_{b,t} + r(c)` |

- `mu_t`: mean expression of cell type *t*, pooled over all slices (AMICI's baseline)
- `mu_{b,t}`: mean expression of cell type *t* on slice *b*, computed from the training cells. If type *t* has no cells on slice *b*, it falls back to `mu_t`.
- `r(c)`: AMICI's neighborhood residual, unchanged

When slices are trained together, the original AMICI has one baseline per cell type, so any technical shift between slices can only be explained by the residual. That's the part of the model used to infer cell-cell interactions. AMICIBaseline gives each slice its own baseline, so an additive shift between slices is absorbed by the baseline rather than attributed to neighbors.

**What it does not do:** the correction is mean-only (an additive per-slice, per-cell-type offset). It doesn't rescale expression or correct per-gene variance, so a multiplicative batch effect would not be fully removed. It doesn't center the residual either: attention can still learn to add part of a group-wide shift back into `r(c)`. The other versions in `models/` add those steps.

## Usage

```python
import sys; sys.path.insert(0, "models/batch_baseline")
from amici_batch_baseline import AMICIBaseline

AMICIBaseline.setup_anndata(adata, batch_key="batch", labels_key="leiden", coord_obsm_key="spatial")
model = AMICIBaseline(adata, n_heads=8)
model.train(...)
```

`setup_anndata` is the same as AMICI's, plus a required `batch_key`: the `.obs` column with each cell's slice.

In our experiments you don't call it directly: `experiments/3ct/run_amici_baseline.py --model baseline` swaps AMICIBaseline in for AMICI inside the AMICI benchmark scripts, so both models are trained and evaluated with exactly the same code.

## Extra outputs

- `model.technical_shift_table()`: `mu_{b,t} - mu_t` for every (slice, cell type, gene), i.e. the shift the baseline absorbs.
- `model.residual_group_means(adata)`: mean residual per (slice, cell type). It's not forced to 0, so it shows how much group-wide shift attention put back into the residual.