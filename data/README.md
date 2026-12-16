# Data

Each dataset has its own subfolder with the scripts to build or prepare it and a README explaining how. Generated and downloaded data files (`.h5ad`) are not tracked in git.

| Folder | Dataset | Use |
|---|---|---|
| [`3ct/`](3ct/README.md) | 3-cell-type two-slice semi-synthetic dataset (built from 10x Fresh 68k PBMCs) | Main benchmark: clean vs. induced batch effect |
| `xenium/` | Xenium breast cancer | Real-data application |
| `merfish/` | MERFISH [tissue] | Real-data application |

All commands in the subfolder READMEs are run from the **repository root**.
