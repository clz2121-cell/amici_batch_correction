#!/usr/bin/env python3
"""Matched clean versus scVI-latent AMICI training with explicit fixed split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import pytorch_lightning as pl
from amici import AMICI
from amici.callbacks import AttentionPenaltyMonitor

ROOT = Path(__file__).resolve().parents[1]
pa=argparse.ArgumentParser()
pa.add_argument('--condition', choices=['clean','latent'], required=True)
pa.add_argument('--strength', type=float, default=1.0)
pa.add_argument('--sim-seed', type=int, default=42)
pa.add_argument('--train-seed', type=int, choices=[21,42,99], default=42)
a=pa.parse_args()
if a.condition == 'clean':
    name='clean_matched'
    data_path=ROOT/'data/raw/breast_cancer_42.h5ad'
else:
    tag=str(a.strength).replace('.','p')
    name=f'latent_z1_strength{tag}_seed{a.sim_seed}'
    data_path=ROOT/f'results/scvi_latent_batch_induction/seed_{a.sim_seed}/datasets/{name}.h5ad'
model_root=ROOT/'results/scvi_latent_batch_induction/amici_results'/name/f'train_seed_{a.train_seed}'
model_root.mkdir(parents=True,exist_ok=True)
model_dir=model_root/'model'
if (model_dir/'model.pt').is_file():
    print('Checkpoint exists:',model_dir,flush=True)
    raise SystemExit(0)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable. Fix NVIDIA driver first.')
if not data_path.is_file():
    raise FileNotFoundError(data_path)
full=sc.read_h5ad(data_path)
split_path=ROOT/'results/clean_baseline/manifests/splits.csv'
if not split_path.is_file():
    raise FileNotFoundError(f'Fixed split manifest missing: {split_path}')
splits=pd.read_csv(split_path)
np.testing.assert_array_equal(splits.cell_id.astype(str).to_numpy(),full.obs_names.astype(str))
labels=splits['split'].astype(str).to_numpy()
assert [(labels==x).sum() for x in ['train','validation','test']] == [31851,3539,3455]
non_test=labels!='test'
fit=full[non_test].copy()
local=labels[non_test]
train_idx=np.flatnonzero(local=='train')
val_idx=np.flatnonzero(local=='validation')
pl.seed_everything(a.train_seed)
AMICI.setup_anndata(fit,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
model=AMICI(fit,n_heads=10,value_l1_penalty_coef=1e-5)
model.train(max_epochs=400,batch_size=256,plan_kwargs={'lr':1e-3},
            external_indexing=[train_idx,val_idx,np.array([],dtype=int)],
            early_stopping=True,early_stopping_monitor='elbo_validation',
            early_stopping_patience=20,check_val_every_n_epoch=1,
            use_wandb=False,
            callbacks=[AttentionPenaltyMonitor(start_val=1e-6,end_val=1e-5,
                        epoch_start=15,epoch_end=30,flavor='linear')])
AMICI.setup_anndata(full,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
model.save(str(model_dir),overwrite=True)
(model_root/'config.json').write_text(json.dumps({
    'condition':a.condition,'name':name,'data_path':str(data_path.relative_to(ROOT)),
    'sim_seed':a.sim_seed,'train_seed':a.train_seed,
    'n_heads':10,'lr':.001,'max_epochs':400,'batch_size_requested':256,
    'value_l1_penalty_coef':1e-5,'attention_penalty':[1e-6,1e-5,15,30],
    'split_manifest':str(split_path.relative_to(ROOT)),
    'training_cells':int(len(train_idx)),'validation_cells':int(len(val_idx)),
    'test_cells':int((labels=='test').sum()),'early_stopping_patience':20,
},indent=2))
print('SAVED:',model_dir,flush=True)
