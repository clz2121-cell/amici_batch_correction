#!/usr/bin/env python3
"""One-seed Carly-style expression stress-test AMICI pilot.

Matches previously trained scVI-pilot clean model's fixed splits/hyperparams.
Evaluates geometric sender AP, receiver AP and official gene AP on same tissue.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import anndata as ad
import pytorch_lightning as pl
import torch
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/amici/benchmarks"))
from amici import AMICI
from amici.callbacks import AttentionPenaltyMonitor
from amici_benchmark_utils import (get_amici_gene_task_scores,
    get_amici_neighbor_interaction_scores, get_amici_receiver_subtype_scores)
from benchmark_utils import (get_receiver_gt_ranked_genes,
    get_interaction_gt_neighbor_classes)

p = argparse.ArgumentParser()
p.add_argument("--shift", type=float, default=2.0)
p.add_argument("--sim-seed", type=int, default=0)
p.add_argument("--train-seed", type=int, default=42)
a = p.parse_args()
name = f"shift_{a.shift:g}_seed_{a.sim_seed}"
OUT = ROOT / "results/carly_pc1_amici_trial" / name
DATA = OUT / "carly_pc1_full.h5ad"
MODEL_DIR = OUT / f"train_seed_{a.train_seed}" / "model"
CLEAN_MODEL = (ROOT / "results/scvi_latent_batch_induction/amici_results"
               / f"clean_matched/train_seed_{a.train_seed}/model")
SPLIT = ROOT / "results/clean_baseline/manifests/splits.csv"
INTERACTIONS = ROOT / "results/clean_baseline/manifests/interactions.json"
for required in [DATA, SPLIT, INTERACTIONS, CLEAN_MODEL / "model.pt"]:
    if not required.is_file():
        raise FileNotFoundError(required)

clean = ad.read_h5ad(ROOT / "data/raw/breast_cancer_42.h5ad")
distorted = ad.read_h5ad(DATA)
np.testing.assert_array_equal(clean.obs_names, distorted.obs_names)
np.testing.assert_array_equal(clean.var_names, distorted.var_names)
np.testing.assert_array_equal(clean.obsm["spatial"], distorted.obsm["spatial"])
assert clean.shape == distorted.shape == (38845, 500)
B = distorted.obs["technical_batch"].astype(str).to_numpy() == "B"
assert (distorted.X[~B] != clean.X[~B]).nnz == 0
splits = pd.read_csv(SPLIT)
np.testing.assert_array_equal(splits.cell_id.astype(str).to_numpy(),clean.obs_names.astype(str))
labels = splits["split"].astype(str).to_numpy()
assert [(labels == x).sum() for x in ["train", "validation", "test"]] == [31851,3539,3455]

if not (MODEL_DIR / "model.pt").exists():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: check nvidia-smi")
    fit = distorted[labels != "test"].copy()
    local = labels[labels != "test"]
    train_idx = np.flatnonzero(local == "train")
    val_idx = np.flatnonzero(local == "validation")
    pl.seed_everything(a.train_seed)
    AMICI.setup_anndata(fit, labels_key="cell_type", coord_obsm_key="spatial",n_neighbors=50)
    model = AMICI(fit,n_heads=10,value_l1_penalty_coef=1e-5)
    model.train(max_epochs=400, batch_size=256, plan_kwargs={"lr":1e-3},
                external_indexing=[train_idx,val_idx,np.array([],dtype=int)],
                early_stopping=True,early_stopping_monitor="elbo_validation",
                early_stopping_patience=20, check_val_every_n_epoch=1,
                use_wandb=False, callbacks=[AttentionPenaltyMonitor(
                    start_val=1e-6, end_val=1e-5, epoch_start=15,
                    epoch_end=30, flavor="linear")])
    AMICI.setup_anndata(distorted,labels_key="cell_type",coord_obsm_key="spatial",n_neighbors=50)
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    model.save(str(MODEL_DIR),overwrite=True)
    print("SAVED checkpoint:",MODEL_DIR,flush=True)
    del model,fit
else:
    print("Reusing checkpoint:", MODEL_DIR,flush=True)

rules=json.loads(INTERACTIONS.read_text())
TEST=np.flatnonzero(labels == "test")
TEST_NAMES=set(clean.obs_names[TEST].astype(str))
ct_map=pd.Series(clean.obs.cell_type.astype(str).to_numpy(),index=clean.obs_names.astype(str))
st_map=pd.Series(clean.obs.subtype.astype(str).to_numpy(),index=clean.obs_names.astype(str))

# Clean biological labels and geometric spatial graph are fixed for both arms.
AMICI.setup_anndata(clean,labels_key="cell_type",coord_obsm_key="spatial",n_neighbors=50)
gt_edges=get_interaction_gt_neighbor_classes(clean,rules,"cell_type")
for col in ["cell_idx","neighbor_idx"]:
    gt_edges[col]=gt_edges[col].astype(str)
gt_edges=gt_edges[gt_edges.cell_idx.isin(TEST_NAMES)].copy()
assert len(gt_edges)==len(TEST)*50
gt_edges["receiver_type"]=gt_edges.cell_idx.map(ct_map)
gene_labels={}
for interaction,rule in rules.items():
    gt=get_receiver_gt_ranked_genes(clean,rule["receiver"],rule["interaction_subtype"],
                                     rule["neutral_subtype"],"subtype")
    gene_labels[interaction]=gt[["gene","class"]].copy()
    gene_labels[interaction]["gene"]=gene_labels[interaction]["gene"].astype(str)

ap_rows=[]
gene_rankings={}
attention={}
mse_rows=[]

def ap(y,s):
    y=np.asarray(y).astype(int)
    return float(average_precision_score(y,s)) if y.sum() else float("nan")

def record(kind,task,scope,tab):
    ap_rows.append({"kind":kind,"task":task,"scope":scope,
                    "AP":ap(tab["class"],tab["amici_scores"]),
                    "n":len(tab),"positives":int(tab["class"].sum())})

for kind, data, checkpoint in [
        ("clean",clean,CLEAN_MODEL),
        ("carly_pc1",distorted,MODEL_DIR)]:
    AMICI.setup_anndata(data,labels_key="cell_type",coord_obsm_key="spatial",n_neighbors=50)
    model=AMICI.load(str(checkpoint),adata=data)
    model.module.eval()
    print("EVALUATING",kind,flush=True)
    pred=model.get_predictions(data,indices=TEST,batch_size=128,prog_bar=False)
    reference=clean.X[TEST].toarray()
    mse_rows.append({"kind":kind,"MSE_to_clean_expression":float(np.mean((pred-reference)**2))})
    del pred,reference

    e=get_amici_neighbor_interaction_scores(model,data)
    for col in ["cell_idx","neighbor_idx"]:
        e[col]=e[col].astype(str)
    e=e[e.cell_idx.isin(TEST_NAMES)][["cell_idx","neighbor_idx","amici_scores"]].copy()
    assert len(e)==len(gt_edges) and not e.duplicated(["cell_idx","neighbor_idx"]).any()
    attention[kind]=e
    sender=gt_edges.merge(e,on=["cell_idx","neighbor_idx"],validate="one_to_one")
    record(kind,"sender_geometric","pooled",sender)
    for interaction,rule in rules.items():
        record(kind,"sender_geometric",interaction,
               sender[sender.receiver_type == rule["receiver"]])

    rec=get_amici_receiver_subtype_scores(model,data)
    rec["cell_idx"]=rec.cell_idx.astype(str)
    rec=rec[rec.cell_idx.isin(TEST_NAMES)].copy()
    rec["cell_type"]=rec.cell_idx.map(ct_map)
    rec["subtype"]=rec.cell_idx.map(st_map)
    positives=[r["interaction_subtype"] for r in rules.values()]
    rec["class"]=rec.subtype.isin(positives).astype(int)
    record(kind,"receiver_pooled_test","pooled",rec)
    for interaction,rule in rules.items():
        subset=rec[(rec.cell_type==rule["receiver"]) &
                   rec.subtype.isin([rule["neutral_subtype"],rule["interaction_subtype"]])].copy()
        subset["class"]=(subset.subtype==rule["interaction_subtype"]).astype(int)
        record(kind,"receiver_subtype",interaction,subset)

    gt_list=[]
    for interaction,rule in rules.items():
        pred_g=get_amici_gene_task_scores(model,data,rule["sender"],rule["receiver"])
        pred_g=pred_g[pred_g.sender.astype(str)==rule["sender"]]
        g=gene_labels[interaction].merge(pred_g[["gene","amici_scores"]],on="gene",validate="one_to_one")
        g["interaction"]=interaction
        record(kind,"gene",interaction,g)
        gt_list.append(g)
    allgenes=pd.concat(gt_list,ignore_index=True)
    record(kind,"gene","pooled",allgenes)
    gene_rankings[kind]=allgenes
    del model

summary=pd.DataFrame(ap_rows)
summary.to_csv(OUT / "pilot_AP.csv", index=False)
pd.DataFrame(mse_rows).to_csv(OUT / "pilot_MSE.csv",index=False)
print("\n=== MATCHED CLEAN VS CARLY PC1 AP ===")
print(summary.pivot_table(index=["task","scope"],columns="kind",values="AP").round(4).to_string())
print("\nClean reference MSE:")
print(pd.DataFrame(mse_rows).round(5).to_string(index=False))

ranks=[]
for interaction in rules:
    a0=gene_rankings["clean"]
    a0=a0[a0.interaction==interaction].sort_values(["amici_scores","gene"],ascending=[False,True])
    b0=gene_rankings["carly_pc1"]
    b0=b0[b0.interaction==interaction].sort_values(["amici_scores","gene"],ascending=[False,True])
    A=set(a0.head(50).gene.astype(str));B0=set(b0.head(50).gene.astype(str))
    ranks.append({"interaction":interaction,"shared_top50":len(A&B0),
                  "top50_jaccard":len(A&B0)/len(A|B0),
                  "clean_top50_TP":int(a0.head(50)["class"].sum()),
                  "distorted_top50_TP":int(b0.head(50)["class"].sum())})
pd.DataFrame(ranks).to_csv(OUT/"top50.csv",index=False)
print("\n=== TOP 50 ===")
print(pd.DataFrame(ranks).to_string(index=False))

merged=attention["clean"].merge(attention["carly_pc1"],on=["cell_idx","neighbor_idx"],suffixes=("_clean","_pc1"),validate="one_to_one")
check=[]
for cell,g in merged.groupby("cell_idx",sort=False):
    ids=g.neighbor_idx.to_numpy(str)
    x=g.amici_scores_clean.to_numpy(float)
    y=g.amici_scores_pc1.to_numpy(float)
    s=float(spearmanr(x,y).statistic) if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    topx=set(ids[np.lexsort((ids,-x))[:5]])
    topy=set(ids[np.lexsort((ids,-y))[:5]])
    check.append({"cell_idx":cell,"batch":str(distorted.obs.loc[cell,"technical_batch"]),
                  "spearman":s,"top5_jaccard":len(topx&topy)/len(topx|topy)})
cs=pd.DataFrame(check)
cs.to_csv(OUT/"attention_stability.csv",index=False)
print("\n=== ATTENTION STABILITY (different models) ===")
print(cs.groupby("batch")[["spearman","top5_jaccard"]].mean().round(4).to_string())
print("\nOutput:",OUT)
print("CAVEAT: direct log-expression shift; not count-consistent; one training seed.")
