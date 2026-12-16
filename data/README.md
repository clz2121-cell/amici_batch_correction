# Data

Raw data and generated datasets are **not** tracked in git. This folder explains how to download the inputs and regenerate every dataset used in the report.

## 1. Download the raw input

The semi-synthetic datasets are built from the **10x Genomics Fresh 68k PBMC** dataset.

1. Download it from [link].
2. Place it in `10X/`:
   ```
   data/
   └── 10X/
       └── [filename(s)]
   ```

## 2. Generate the 3-cell-type two-slice dataset

This dataset has three cell types (Leiden clusters `3`, `0`, `2`) and two planted interactions, spread across two tissue slices:

| Interaction | Sender | Receiver | Length scale |
|---|---|---|---|
| interaction_1 | `0` | `2` | 10 |
| interaction_2 | `3` | `0` | 20 |

Each receiver type is split into a neutral subtype (`_sub0`) and an interacting subtype (`_sub1`). A receiver is labeled `_sub1` only if a sender is within that interaction's length scale.

Run all commands from `gen_data/`.

### Step 1: Generate the clean two-slice data

```bash
python generate_two_slice.py --seed 40   # [check actual arguments]
```

Output: `data/3ct_twoslice_40.h5ad`

This file holds both slices in one AnnData. `.obs` has `batch`, `leiden`, `subtype`, and `train_test_split` columns, and the spatial coordinates are in `.obsm["spatial"]`. The slices are placed far enough apart that no cell has a neighbor in the other slice.

### Step 2: Sanity-check the clean data

```bash
python check_two_slice.py data/3ct_twoslice_40.h5ad
```

Every check should print `PASS` before you continue. The checks cover:

1. Required columns, spatial coordinates, and counts layer
2. Cell counts and train/test cells in both slices, and enough distance between slices
3. Clusters `3`, `0`, `2` present in both slices at similar proportions
4. Every `_sub1` receiver has a sender within the length scale, and no `_sub0` receiver does
5. Marker-gene signal between `_sub1` and `_sub0`, per slice
6. Matching PC1 mean per (slice, cell type) between the two slices on clean data

The script also saves `3ct_twoslice_40_check.png` next to the dataset.

### Step 3: Induce the batch effect

```bash
python induce_[name].py data/3ct_twoslice_40.h5ad   # [check actual script name and arguments]
```

This shifts one slice along PC1 to simulate a technical batch effect, and writes the "induced" version of the dataset: `data/3ct_twoslice_40_[induced suffix].h5ad`.

### Step 4: Sanity-check the induced data

```bash
python check_two_slice.py data/3ct_twoslice_40_[induced suffix].h5ad
```

Checks 1–5 should still pass, since the batch effect must not change the structure, cell types, or planted interactions. Check 6 should now show a PC1 gap between the slices, roughly the size of the shift you applied.

### Step 5: Repeat for all 10 dataset seeds

The dataset seeds are listed in `seeds.txt`. To run Steps 1–4 for every seed:

```bash
while read seed; do
  python generate_two_slice.py --seed "$seed"                      # [check arguments]
  python check_two_slice.py "data/3ct_twoslice_${seed}.h5ad"
  python induce_[name].py "data/3ct_twoslice_${seed}.h5ad"         # [check arguments]
  python check_two_slice.py "data/3ct_twoslice_${seed}_[induced suffix].h5ad"
done < seeds.txt
```

## 3. Optional: visualize the batch effect

These scripts don't affect the data, but they produce the batch-effect figures used in the report:

```bash
python umap_batches.py [dataset.h5ad]        # UMAP colored by slice and cell type
python plot_pc1.py [dataset.h5ad]            # PC1 distribution per slice
python plot_pc1_celltype.py [dataset.h5ad]   # PC1 per slice, split by cell type
```

## Expected output

```
data/
├── 10X/                               # raw input (downloaded)
├── 3ct_twoslice_<seed>.h5ad           # clean, one per seed
├── 3ct_twoslice_<seed>_[induced].h5ad # batch effect induced, one per seed
└── 3ct_twoslice_<seed>_check.png      # sanity-check figure
```