"""Validate the executed Stage 4 fit, immutable references, actual optimizer and held-out predictions."""
from pathlib import Path
import json
import sys

import nbformat
import numpy as np
import pandas as pd
import torch
import scanpy as sc

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from amici import AMICI
from amici_batch_effects.retraining import select_distorted_artifact,validate_data_pair,audit_registered_expression,parameter_digest
from amici_batch_effects.simulation import sha256_file,matrix_digest

OUT=ROOT/'results/lognormal_sigma1/retraining'
BASE=ROOT/'results/clean_baseline'
config=json.loads((OUT/'manifests/training_config.json').read_text())
run=json.loads((OUT/'manifests/training_manifest.json').read_text())
for name,record in json.loads((OUT/'manifests/protected_inputs.json').read_text()).items():
    assert sha256_file(ROOT/name)==record['sha256'],name
    if 'mtime_ns' in record: assert (ROOT/name).stat().st_mtime_ns==record['mtime_ns'],name
notebook_path=ROOT/'notebooks/04_amici_retraining.ipynb'
notebook=nbformat.read(notebook_path,4)
nbformat.validate(notebook)
cells=[c for c in notebook.cells if c.cell_type=='code']
assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
assert not any(o.output_type=='error' for c in cells for o in c.outputs)
artifact,sidecar=select_distorted_artifact(ROOT)
assert artifact['path']==config['distorted_dataset'] and artifact['adata_sha256']==config['distorted_sha256']
clean=sc.read_h5ad(ROOT/config['clean_dataset'])
distorted=sc.read_h5ad(ROOT/config['distorted_dataset'])
assignment=pd.read_csv(ROOT/'results/batch_simulation/manifests/batch_assignment.csv',dtype={'cell_id':str})
splits=pd.read_csv(OUT/'manifests/splits.csv',dtype={'cell_id':str})
validate_data_pair(clean,distorted,assignment,splits,sidecar)
assert sha256_file(OUT/'manifests/splits.csv')==config['splits_sha256']
non_test=np.flatnonzero(splits['split'].to_numpy()!='test')
test=np.flatnonzero(splits['split'].to_numpy()=='test')
local=splits['split'].to_numpy()[non_test]
initial=torch.load(OUT/'checkpoints/initial_state.pt',map_location='cpu',weights_only=False)
model_file=OUT/'checkpoints/amici/model.pt'
trained=torch.load(model_file,map_location='cpu',weights_only=False)
clean_file=ROOT/config['clean_checkpoint']
original=torch.load(clean_file,map_location='cpu',weights_only=False)
terminal=torch.load(OUT/'checkpoints/terminal.ckpt',map_location='cpu',weights_only=False)
assert sha256_file(model_file)==run['model_sha256']
assert sha256_file(clean_file)==config['clean_checkpoint_sha256']
assert initial['warm_started'] is False
assert initial['learnable_parameter_sha256']==initial['clean_untrained_parameter_sha256']==run['initial_learnable_parameter_sha256']
assert run['final_learnable_parameter_sha256']!=run['initial_learnable_parameter_sha256']
assert run['training_origin']=='fresh distorted-data model; no clean checkpoint initialization'
assert trained['attr_dict']['is_trained_']
assert trained['attr_dict']['init_params_']==original['attr_dict']['init_params_']
np.testing.assert_array_equal(trained['var_names'],distorted.var_names)
np.testing.assert_array_equal(trained['attr_dict']['train_indices_'],np.flatnonzero(local=='train'))
np.testing.assert_array_equal(trained['attr_dict']['validation_indices_'],np.flatnonzero(local=='validation'))
for name,tensor in trained['model_state_dict'].items():
    assert tensor.shape==original['model_state_dict'][name].shape,name
    if name=='attention_layer.IGNORE':
        assert tensor.numel()==1 and torch.isneginf(tensor).all()
        assert torch.equal(tensor,original['model_state_dict'][name])
    else:
        assert torch.isfinite(tensor).all(),name
    np.testing.assert_array_equal(tensor.cpu().numpy(),terminal['state_dict']['module.'+name].cpu().numpy())
np.testing.assert_array_equal(initial['state_dict']['ct_profiles'],trained['model_state_dict']['ct_profiles'])
assert any(not torch.equal(initial['state_dict'][name],value) for name,value in trained['model_state_dict'].items() if name!='ct_profiles')
# Optimizer, effective batch, actual update count and stopping rule.
optimizer={k:v for k,v in terminal['optimizer_states'][0]['param_groups'][0].items() if k!='params'}
assert json.loads(json.dumps(optimizer))==config['baseline_optimizer_group']
assert run['observed_batch_size']==config['effective_batch_size']==128
history=pd.read_csv(OUT/'metrics/loss_history.csv')
assert len(history)==run['epochs_completed'] and 1<len(history)<=400
for metric in ['elbo_train','elbo_validation','reconstruction_loss_train','reconstruction_loss_validation']:
    recorded=trained['attr_dict']['history_'][metric].iloc[:,0].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(history[metric],recorded,rtol=1e-12,atol=1e-12)
assert np.isfinite(history.select_dtypes('number')).all().all()
np.testing.assert_array_equal(history.epoch,np.arange(len(history)))
np.testing.assert_allclose(history.kl_weight,np.minimum(history.epoch/400,1),atol=1e-7)
assert terminal['global_step']==len(history)*249
best=float('inf');wait=0
for position,value in enumerate(history.elbo_validation):
    if value<best: best=float(value);wait=0
    else: wait+=1
    if wait>=20:
        assert position==len(history)-1,'Training continued after the matched early stopping rule.'
if len(history)<400:
    assert wait==20 and run['stopping']['wait_count']==20
    assert run['stopping']['stopped_epoch']==len(history)-1
np.testing.assert_allclose(run['stopping']['best_validation_elbo'],history.elbo_validation.min())
progress=pd.read_csv(OUT/'metrics/training_progress.csv')
assert len(progress)==len(history)
expected=[]
p=config['penalty']
for epoch in progress.epoch:
    value=0. if epoch<p['epoch_start'] else (p['start_val']+(p['end_val']-p['start_val'])*(epoch-p['epoch_start'])/(p['epoch_end']-p['epoch_start']) if epoch<p['epoch_end'] else p['end_val'])
    expected.append(value)
np.testing.assert_allclose(progress.attention_penalty,expected,rtol=1e-10,atol=1e-14)
assert history.elbo_validation.min()<history.elbo_validation.iloc[0]
# Verify saved model profiles were estimated only from distorted non-test X.
fit=distorted[non_test].copy()
AMICI.setup_anndata(fit,layer=None,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
labels=trained['attr_dict']['registry_']['field_registries']['labels']['state_registry']['categorical_mapping']
profiles=np.stack([np.asarray(fit.X[fit.obs.cell_type.to_numpy()==name].mean(0)) for name in labels])
np.testing.assert_allclose(trained['model_state_dict']['ct_profiles'].numpy(),profiles,rtol=0,atol=0)
torch.set_num_threads(2)
# A fresh CPU constructor reproduces the initial random learnable tensors; no clean fit is trained.
clean_fit=clean[non_test].copy()
AMICI.setup_anndata(clean_fit,layer=None,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    fresh_reference=AMICI(clean_fit,**config['model_kwargs'])
for name,parameter in fresh_reference.module.named_parameters():
    np.testing.assert_array_equal(initial['state_dict'][name].numpy(),parameter.detach().numpy())
del fresh_reference
for data in [clean,distorted]:
    AMICI.setup_anndata(data,layer=None,labels_key='cell_type',coord_obsm_key='spatial',n_neighbors=50)
np.testing.assert_array_equal(clean.obsm['_nn_idx'],distorted.obsm['_nn_idx'])
np.testing.assert_array_equal(clean.obsm['_nn_dist'],distorted.obsm['_nn_dist'])
reloaded=AMICI.load(model_file.parent,adata=distorted,accelerator='cpu',device='auto')
reloaded.module.eval()
assert parameter_digest(reloaded.module)==run['final_learnable_parameter_sha256']
audit_registered_expression(reloaded,distorted,test[:7])
saved=np.load(OUT/'predictions/heldout_expression.npz',allow_pickle=False)
np.testing.assert_array_equal(saved['cell_ids'],distorted.obs_names[test])
np.testing.assert_array_equal(saved['genes'],distorted.var_names)
np.testing.assert_array_equal(saved['observed'],distorted.X[test].toarray())
np.testing.assert_array_equal(saved['clean_reference'],clean.X[test].toarray())
assert saved['prediction'].shape==(3455,500)
with torch.inference_mode():
    repeated=reloaded.get_predictions(distorted,indices=test,batch_size=128,prog_bar=False)
np.testing.assert_allclose(saved['prediction'],repeated,rtol=1e-6,atol=1e-7)
references=np.load(OUT/'predictions/reference_model_expression.npz',allow_pickle=False)
old=np.load(BASE/'predictions/heldout_expression.npz',allow_pickle=False)
np.testing.assert_allclose(references['clean_input_prediction'],old['prediction'],rtol=1e-6,atol=1e-7)
reference_model=AMICI.load(clean_file.parent,adata=distorted,accelerator='cpu',device='auto')
reference_model.module.eval()
for name,value in reference_model.module.state_dict().items():
    np.testing.assert_array_equal(value.detach().cpu().numpy(),original['model_state_dict'][name].cpu().numpy())
with torch.inference_mode():
    frozen=reference_model.get_predictions(distorted,indices=test,batch_size=128,prog_bar=False)
np.testing.assert_allclose(references['distorted_input_prediction'],frozen,rtol=1e-6,atol=1e-7)
metrics=pd.read_csv(OUT/'metrics/expression_comparison.csv')
assert len(metrics)==9
batches=saved['technical_batch']
predictions={'retrained_distorted_model_on_distorted':saved['prediction'],
             'clean_model_on_clean':references['clean_input_prediction'],
             'frozen_clean_model_on_distorted':references['distorted_input_prediction']}
for _,row in metrics.iterrows():
    mask=np.ones(len(test),dtype=bool) if row['batch']=='all' else batches==row['batch']
    target=saved['clean_reference'] if row.scenario=='clean_model_on_clean' else saved['observed']
    predicted=predictions[row.scenario].astype(np.float64)
    expected_mse=np.mean((predicted[mask]-target[mask])**2)
    reference_mse=np.mean((predicted[mask]-saved['clean_reference'][mask])**2)
    assert row.cells==mask.sum()
    np.testing.assert_allclose(row.mse_observed,expected_mse,rtol=1e-10)
    np.testing.assert_allclose(row.mse_clean_reference,reference_mse,rtol=1e-10)
# Attention shape/IDs and numerical agreement for one held-out receiver of every type.
attention=np.load(OUT/'predictions/heldout_attention.npz',allow_pickle=False)
assert attention['attention'].shape==(3455,14,50)
assert np.isfinite(attention['attention']).all() and (attention['attention']>=0).all()
assert (attention['attention'].sum(2)<=1+2e-5).all()
np.testing.assert_array_equal(attention['cell_ids'],saved['cell_ids'])
np.testing.assert_array_equal(attention['neighbor_indices'],distorted.obsm['_nn_idx'][test])
np.testing.assert_array_equal(attention['neighbor_ids'],distorted.obs_names[attention['neighbor_indices'].ravel()].to_numpy(dtype=str).reshape(3455,50))
probe=np.array([np.flatnonzero(distorted.obs.cell_type.to_numpy()[test]==ct)[0] for ct in labels])
with torch.inference_mode():
    official=reloaded.get_attention_patterns(distorted,indices=test[probe],batch_size=8,prog_bar=False)._attention_patterns_df
for i,position in enumerate(probe):
    rows=official[official.cell_idx==distorted.obs_names[test[position]]].copy()
    rows['head']=rows['head'].astype(int)
    actual=rows.sort_values('head')[[f'neighbor_{j}' for j in range(50)]].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(attention['attention'][position],actual,rtol=2e-5,atol=2e-7)
manifest_path=OUT/'manifests/run_manifest.json'
manifest=json.loads(manifest_path.read_text())
for name,record in manifest['files'].items():
    assert sha256_file(OUT/name)==record['sha256'],name
manifest['independent_validation']={'full_dataset_shape':[38845,500],'effective_batch_size':128,
    'training_epochs':len(history),'optimizer_and_stopping_rule_match':True,'fresh_initialization_reproduced':True,
    'distorted_X_loaded_and_reloaded_predictions_match':True,'all_nine_MSE_results_recomputed':True,
    'attention_verified_for_all_seven_types':True,'clean_checkpoint_and_previous_artifacts_unchanged':True}
manifest['notebook_sha256']=sha256_file(notebook_path)
manifest['validation_source_sha256']=sha256_file(Path(__file__))
manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
print(f'PASS: fresh distorted model, {len(history)} epochs, actual batch 128, matched optimizer/stopping rules, full held-out predictions and immutable references.')
print(metrics[metrics['batch']=='all'][['scenario','mse_observed','mse_clean_reference']].to_string(index=False))
