"""
AMICIBaseline: AMICI with ONE change, a per-batch baseline (Idea 1a only).

Stripped-down version of amici_batch.py. Subclasses amici-st 0.1.0's AMICI model and AMICIModule;
AMICI itself is not edited.

    Original AMICI:   prediction_c = mu_t       + r(c)
    AMICIBaseline:    prediction_c = mu_{b,t}   + r(c)

  mu_t      pooled mean of cell type t over all slides (AMICI's baseline)
  mu_{b,t}  mean of cell type t on slide b, shrunk toward mu_t for small groups:
                mu_{b,t} = mu_t + s_{b,t} (xbar_{b,t} - mu_t),   s_{b,t} = n_{b,t} / (n_{b,t} + kappa)
  r(c)      AMICI's neighborhood residual (attention over neighbors), completely unchanged

Not included (see amici_batch.py for these):
  - residual centering   (r is NOT forced to average 0 within each (slide, type) group)
  - input centering      (neighbors enter the neighbor MLP as raw x_j, no cell-type embedding)

Because r is not centered, attention can still learn to add a group-wide shift back in; the
baseline removes the shift from the starting point but does not enforce it.

Requires a batch column registered with setup_anndata(..., batch_key="slice_id").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField, ObsmField
from scvi.model.base import BaseModelClass
from scvi.module.base import auto_move_data

from amici import AMICI
from amici._constants import NN_REGISTRY_KEYS
from amici._module import AMICIModule


class AMICIBaselineModule(AMICIModule):
    def __init__(
        self,
        n_genes: int,
        n_labels: int,
        empirical_ct_means: torch.Tensor,   # n_labels x n_genes            (mu_t)
        n_batch: int,
        empirical_bt_means: torch.Tensor,   # n_batch x n_labels x n_genes  (mu_{b,t}, already shrunk)
        **kwargs,
    ):
        super().__init__(n_genes=n_genes, n_labels=n_labels, empirical_ct_means=empirical_ct_means, **kwargs)
        self.n_batch = n_batch
        # fixed lookup table of per-(slide, type) baselines; a buffer, not a trainable weight
        self.register_buffer("bt_profiles", empirical_bt_means.float())
        self.setup()   # same call as amici_batch.py (kept so behaviour matches it exactly)

    def _get_generative_input(self, tensors, inference_outputs):
        # pass each receiver cell's slide index into generative()
        out = super()._get_generative_input(tensors, inference_outputs)
        out["batch_index"] = tensors[REGISTRY_KEYS.BATCH_KEY]
        return out

    @auto_move_data
    def generative(self, labels, label_embed, nn_embed, nn_dist, batch_index=None, **kwargs):
        # 1. original AMICI: attention over neighbors -> residual r(c)  (and prediction mu_t + r)
        outs = super().generative(labels, label_embed, nn_embed, nn_dist, **kwargs)
        if batch_index is None:   # interpretation helpers that only need attention / values
            return outs
        t = labels.long().reshape(-1)        # receiver cell type
        b = batch_index.long().reshape(-1)   # receiver slide
        residual = outs["residual"].reshape(t.shape[0], -1)

        # 2. THE ONE CHANGE: baseline looked up by (slide, type) instead of by type
        baseline = self.bt_profiles[b, t]
        outs["residual"] = residual
        outs["prediction"] = (baseline + residual).float()
        return outs


class AMICIBaseline(AMICI):
    _module_cls = AMICIBaselineModule

    def __init__(self, adata, kappa: float = 10.0, **model_kwargs):
        self._data_splitter_cls.data_loader_cls = self._data_loader_cls  # same hack as AMICI.__init__
        BaseModelClass.__init__(self, adata)
        self.n_neighbors = adata.uns[NN_REGISTRY_KEYS.NUM_NEIGHBORS_KEY]

        X = self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        lab = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()
        bat = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).ravel()
        n_labels, n_batch = self.summary_stats.n_labels, self.summary_stats.n_batch

        # baselines, computed once from the training cells
        ct = np.zeros((n_labels, X.shape[1]), dtype=np.float32)            # mu_t
        bt = np.zeros((n_batch, n_labels, X.shape[1]), dtype=np.float32)   # mu_{b,t}
        n_bt = np.zeros((n_batch, n_labels), dtype=int)                    # group sizes
        for t in range(n_labels):
            mt = lab == t
            ct[t] = X[mt].mean(0) if mt.any() else 0
            for b in range(n_batch):
                m = mt & (bat == b)
                n_bt[b, t] = int(m.sum())
                s = n_bt[b, t] / (n_bt[b, t] + kappa) if n_bt[b, t] else 0.0          # shrinkage weight
                bt[b, t] = ct[t] + s * ((X[m].mean(0) if m.any() else ct[t]) - ct[t])
        self.group_counts_ = n_bt

        self.module = self._module_cls(
            n_genes=adata.n_vars, n_labels=n_labels, empirical_ct_means=torch.tensor(ct),
            n_batch=n_batch, empirical_bt_means=torch.tensor(bt), **model_kwargs,
        )
        self._model_summary_string = f"AMICIBaseline (per-batch baseline only, kappa={kappa})"
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(cls, adata, batch_key: str, layer=None, labels_key=None, coord_obsm_key=None,
                      nn_dist_key="_nn_dist", nn_idx_key="_nn_idx", cell_radius_key=None,
                      n_neighbors=None, **kwargs):
        # same as AMICI.setup_anndata, plus the batch (slide) column
        if n_neighbors is None:
            n_neighbors = adata.uns.get(NN_REGISTRY_KEYS.NUM_NEIGHBORS_KEY, 30)
        setup_method_args = cls._get_setup_method_args(**locals())
        cls._compute_nn(adata, coord_obsm_key, nn_idx_key, nn_dist_key, n_neighbors,
                        labels_obs_key=labels_key, exclude_self_labels=True, cell_radius_key=cell_radius_key)
        fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=False),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            ObsmField(NN_REGISTRY_KEYS.COORD_KEY, coord_obsm_key),
            ObsmField(NN_REGISTRY_KEYS.NN_IDX_KEY, nn_idx_key),
            ObsmField(NN_REGISTRY_KEYS.NN_DIST_KEY, nn_dist_key),
        ]
        manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
        manager.register_fields(adata, **kwargs)
        cls.register_manager(manager)

    # ---------------- outputs ----------------
    def technical_shift_table(self) -> pd.DataFrame:
        """delta_{b,t} = mu_{b,t} - mu_t per (slide, cell type, gene): the shift the baseline absorbs."""
        bt = self.module.bt_profiles.cpu().numpy()
        ct = self.module.ct_profiles.cpu().numpy()
        slides = self.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
        types = self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY).categorical_mapping
        rows, idx = [], []
        for b, s in enumerate(slides):
            for t, ty in enumerate(types):
                rows.append(bt[b, t] - ct[t])
                idx.append((s, ty, int(self.group_counts_[b, t]) if hasattr(self, "group_counts_") else -1))
        genes = self.adata.var_names if self.adata is not None else None
        return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["slice_id", "cell_type", "n_cells"]),
                            columns=genes)

    def residual_group_means(self, adata=None, batch_size=128) -> pd.DataFrame:
        """Mean of r per (slide, cell type). Not forced to 0 here: shows how much group-wide shift
        attention put back into the residual."""
        ad_v = self._validate_anndata(adata)
        self.module.eval()
        r = self.get_predictions(adata=ad_v, batch_size=batch_size, get_residuals=True, prog_bar=False)
        lab_key = self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY).original_key
        bat_key = self.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).original_key
        df = pd.DataFrame({"slice_id": ad_v.obs[bat_key].astype(str).values,
                           "cell_type": ad_v.obs[lab_key].astype(str).values})
        out = []
        for (s, t), grp in df.groupby(["slice_id", "cell_type"]).groups.items():
            rows = np.asarray(list(grp))
            gm = r[rows].mean(0)
            out.append(dict(slice_id=s, cell_type=t, n_cells=len(grp),
                            mean_abs_group_mean=float(np.abs(gm).mean()),
                            mean_abs_residual=float(np.abs(r[rows]).mean())))
        return pd.DataFrame(out)
