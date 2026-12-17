"""Sender-only fixed additive adapter for pinned AMICI. No edits to installed code.
In-memory AnnData only. Targets remain in X; sender vectors in a separate layer.
Only the spatial dataloader read path is adapted, not generic direct inference helpers.
"""
import numpy as np
import torch
from amici._constants import NN_REGISTRY_KEYS
from amici._anntorchdataset import SpatialAnnTorchDataset

LAYER = 'sender_expression'

def corrected_expression(X, types, batch, training, kappa=10.):
    x = X.toarray() if hasattr(X,'toarray') else np.asarray(X)
    x = np.asarray(x, dtype=np.float32)
    result = x.copy()
    for t in np.unique(types):
        m = training & (types == t)
        if not m.any(): raise ValueError(f'No training cells for {t}')
        mu = x[m].mean(axis=0)
        for b in np.unique(batch):
            g = m & (batch == b)
            n = int(g.sum())
            if n:
                result[(types == t) & (batch == b)] -= (n/(n+kappa))*(x[g].mean(axis=0)-mu)
    if not np.isfinite(result).all(): raise ValueError('Nonfinite correction')
    return result

def install():
    original = SpatialAnnTorchDataset.__getitem__
    if getattr(original, '_sender_adapter', False): return
    def getitem(self, indexes):
        out = original(self, indexes)
        adata = self.adata_manager.adata
        key = NN_REGISTRY_KEYS.NN_X_KEY
        if LAYER not in adata.layers or key not in out: return out
        if adata.isbacked: raise ValueError('Sender adapter requires in-memory AnnData')
        ix = np.atleast_1d(np.asarray(indexes, dtype=int))
        neighbors = np.asarray(adata.obsm['_nn_idx'])[ix]
        if NN_REGISTRY_KEYS.NN_IDX_KEY in out:
            np.testing.assert_array_equal(neighbors, np.asarray(out[NN_REGISTRY_KEYS.NN_IDX_KEY]))
        # Check one row on each data access against original sender values.
        raw = adata.X[neighbors[0]]
        raw = raw.toarray() if hasattr(raw,'toarray') else np.asarray(raw)
        np.testing.assert_allclose(raw, np.asarray(out[key])[0], rtol=1e-5, atol=1e-6)
        values = np.asarray(adata.layers[LAYER][neighbors], dtype=np.float32)
        old = out[key]
        if values.shape != old.shape: raise ValueError((values.shape, old.shape))
        out[key] = torch.as_tensor(values, dtype=old.dtype, device=old.device) if torch.is_tensor(old) else values
        return out
    getitem._sender_adapter = True
    SpatialAnnTorchDataset.__getitem__ = getitem
