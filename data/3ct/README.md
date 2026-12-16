# 3-cell-type two-slice dataset (semi-synthetic)

Generated datasets (`.h5ad`) are **not** tracked in git. This folder holds the scripts that build the semi-synthetic 3-cell-type two-slice datasets and explains how to regenerate them.

All commands below are run from the **repository root**.

## Files

| File | Purpose |
|---|---|
| `generate_two_slice.py` | Builds the clean 3-cell-type two-slice dataset |
| `induce_batch.py` | Adds a technical batch effect (PC1 shift) to slice B |
| `generate_dataset.py` | AMICI's original semi-synthetic generator (imported by `generate_two_slice.py`) |
| `benchmark_config.yaml` | AMICI's benchmark config; the ground-truth interactions are read from its `3ct_dataset_2way` entry |
| `gpu_utils.py` | Optional GPU selection helper from the AMICI repo |
| `umap_batches.py` | Optional: UMAP of the two slices plus a batch-mixing score, to visualize the batch effect |
| `inspect_gene_task.py` | Exploratory: inspects the gene-level downstream task |

`generate_two_slice.py` imports `generate_dataset.py`, `benchmark_config.yaml` and `gpu_utils.py` from its own folder (`data/3ct/`), so keep these files together.

## Download the datasets used in our experiments

The exact datasets used in the report are on Google Drive, so you can reproduce the results without regenerating them:

**https://drive.google.com/drive/folders/1FAtekz_al4y45TiHhU1L6tyRkc2gs7_R?usp=drive_link**

The folder has the clean and induced datasets for the 5 dataset seeds we ran: 40, 41, 42, 43, 44.

To use them, download the files into `data/3ct/generated/`, the folder the training scripts expect:

```
data/3ct/generated/
├── 3ct_twoslice_<seed>.h5ad           # clean
├── 3ct_twoslice_<seed>_induced.h5ad   # batch effect in slice B
└── ...
```

The files were made with the scripts in this folder, using the commands below. To regenerate them yourself instead, follow the steps in the rest of this README.

## Input data

The datasets are built from the **10x Genomics Fresh 68k PBMC** dataset (`fresh_68k_pbmc_donor_a`). You don't need to download it yourself: `generate_two_slice.py` looks for it at `--pbmc`, then `/tmp/pbmc_ad.h5ad`, then `~/data/fresh_68k_pbmc_donor_a.h5ad`. If none of those exists, it downloads the data with `scvi.data.dataset_10x` and caches it at `/tmp/pbmc_ad.h5ad`.

## The 3-cell-type two-slice dataset

Three cell types (Leiden clusters `3`, `0`, `2`) and two planted interactions:

| Interaction | Sender | Receiver | Length scale |
|---|---|---|---|
| interaction_1 | `0` | `2` | 10 |
| interaction_2 | `3` | `0` | 20 |

Each receiver type is split into a neutral subtype (`_sub0`) and an interacting subtype (`_sub1`). A receiver becomes `_sub1` only if a sender is within that interaction's length scale.

The PBMC data is clustered once, and two independent spatial slices are laid out from the same clustered cells, so both slices share identical cell types and subtypes:

- Slice A: x in [0, 2000], y in [0, 1000]
- Slice B: x in [3000, 5000], y in [0, 1000] (with the default gap of 1000, so no cell has a neighbor in the other slice)

Each slice gets its own train/test split (test = the strip 900 < x < 1100 within that slice), and `.obs["batch"]` is `"A"` or `"B"`.

### Step 1: Generate the clean data

```bash
python data/3ct/generate_two_slice.py --seed 40
```

Outputs in `data/3ct/generated/`:
- `3ct_twoslice_40.h5ad`: the two-slice dataset (20,000 cells per slice)
- `3ct_twoslice_40_pp.h5ad`: the clustered PBMC data both slices were sampled from
- `3ct_twoslice_40_meta.json`: the settings and interactions used

Options:

| Option | Default | Description |
|---|---|---|
| `--seed` | 40 | Dataset seed |
| `--cells-per-slice` | 20000 | Cells per slice |
| `--gap` | 1000 | Empty space between the slices along x |
| `--out-dir` | `data/3ct/generated/` | Output folder |
| `--name` | `3ct_twoslice` | Output file prefix |
| `--pbmc` | none | Path to a local PBMC `.h5ad` |
| `--max-tries` | 10 | Clustering retries if the DEG check fails |
| `--force` | off | Overwrite existing outputs and re-cluster |

Without `--force`, the script refuses to overwrite an existing dataset, and it reuses `_pp.h5ad` if one exists for that seed.

### Step 2: Induce the batch effect

```bash
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_40.h5ad
```

The script runs PCA on the clean expression to get the PC1 gene loadings and PC1's standard deviation. Then it shifts every slice-B cell of each cell type along PC1 by the same amount. Slice A, labels, positions, the train/test split and `layers["counts"]` are untouched; only `X` changes. Every slice-B cell of a type gets the same shift, so the shift carries no information about neighbors: any interaction AMICI attributes to it is spurious.

Outputs (next to the input, unless `--out` is given):
- `3ct_twoslice_40_induced.h5ad`: the induced dataset (the shift record is in `.uns["induced_batch"]`)
- `3ct_twoslice_40_induced_meta.json`: settings, per-type shifts, and interactions
- `3ct_twoslice_40_induced_shift.csv`: injected vs. measured shift per cell type

Options:

| Option | Default | Description |
|---|---|---|
| `--magnitude` | 1.0 | Shift size, in PC1 standard deviations |
| `--mode` | `per-type` | `per-type`: each cell type gets its own shift, `sign * Uniform(0.5, 1.5) * magnitude * sd`. `uniform`: every type gets `magnitude * sd` |
| `--shift-batch` | `B` | Which slice gets the shift |
| `--seed` | 0 | Seed for the per-type shift draws |
| `--out` | `<name>_induced.h5ad` | Output path |

### Rerunning with a different seed

To make another dataset, run Steps 1 and 2 again with a new `--seed`, and use that seed in the induce command's file name. For example, seed 123:

```bash
python data/3ct/generate_two_slice.py --seed 123
python data/3ct/induce_batch.py data/3ct/generated/3ct_twoslice_123.h5ad
```

This writes `3ct_twoslice_123.h5ad` and `3ct_twoslice_123_induced.h5ad`, so datasets from different seeds sit side by side without overwriting each other.

Notes:
- Each seed re-clusters the PBMC data and lays out new slices, which trains an scVI model, so it takes a while. A GPU helps.
- To regenerate a seed that already exists, add `--force` to the first command. Without it, the script stops rather than overwrite the dataset.
- `induce_batch.py --seed` sets the random draw of the per-type shifts. It is separate from the dataset seed and defaults to 0.

### Optional: visualize the batch effect

```bash
python data/3ct/umap_batches.py data/3ct/generated/3ct_twoslice_40.h5ad data/3ct/generated/3ct_twoslice_40_induced.h5ad
```

This draws one row of UMAP panels per dataset (colored by slice, cell type and interacting subtype) and saves `3ct_twoslice_40_umap.png` next to the first dataset. It also prints a batch-mixing score per cell type: the fraction of each cell's 15 nearest neighbors that come from the other slice. The score is about 0.5 with no batch effect, and a batch effect pushes it toward 0.

## Expected output

```
data/3ct/generated/
├── 3ct_twoslice_<seed>.h5ad                  # clean
├── 3ct_twoslice_<seed>_pp.h5ad               # clustered PBMC data
├── 3ct_twoslice_<seed>_meta.json
├── 3ct_twoslice_<seed>_induced.h5ad          # batch effect in slice B
├── 3ct_twoslice_<seed>_induced_meta.json
└── 3ct_twoslice_<seed>_induced_shift.csv
```