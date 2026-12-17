"""Execute selected notebooks with the registered project kernel (Stage 1 by default)."""
from pathlib import Path
import argparse
import os
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('notebooks', nargs='*', default=['00_dataset_setup', '01_clean_baseline'])
args = parser.parse_args()
for directory in ['figures','metrics','checkpoints','predictions','logs','manifests','ground_truth']:
    (root / 'results/clean_baseline' / directory).mkdir(parents=True, exist_ok=True)
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', WANDB_MODE='disabled')
for name in args.notebooks:
    path = root / 'notebooks' / f'{name}.ipynb'
    notebook = nbformat.read(path, as_version=4)
    def save_cell(**kwargs):
        nbformat.write(notebook, path)
    client = NotebookClient(notebook, timeout=None, kernel_name='amici-batch-effects',
                            resources={'metadata': {'path': str(root)}},
                            on_cell_executed=save_cell)
    print(f'Executing {path.name}', flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
    print(f'Completed {path.name}', flush=True)
