"""Pick plain AMICI or AMICIBatch for the benchmark scripts.

  AMICI_BATCH_KEY unset     -> plain AMICI, exactly as before.
  AMICI_BATCH_KEY=batch     -> AMICIBatch (~/batch_correction/amici_batch.py), slice column = obs["batch"].
  AMICI_BATCH_VARIANT       -> both (default) | idea1 | idea2
  AMICI_BATCH_KAPPA         -> shrinkage of small (slice, type) groups, default 10
"""
import os
import sys

from amici import AMICI as _PlainAMICI

BATCH_KEY = os.environ.get("AMICI_BATCH_KEY")

if not BATCH_KEY:
    AMICI = _PlainAMICI
else:
    sys.path.insert(0, os.path.expanduser(os.environ.get("AMICI_BATCH_DIR", "~/batch_correction")))
    from amici_batch import AMICIBatch

    _VARIANTS = {
        "idea1": dict(batch_baseline=True, center_residual=True, center_inputs=False),
        "idea2": dict(batch_baseline=False, center_residual=False, center_inputs=True),
        "both": dict(batch_baseline=True, center_residual=True, center_inputs=True),
        "baseline": dict(batch_baseline=True, center_residual=False, center_inputs=False),
        "baseline_inputs": dict(batch_baseline=True, center_residual=False, center_inputs=True),
    }
    _VARIANT_NAME = os.environ.get("AMICI_BATCH_VARIANT", "both")
    _VARIANT = _VARIANTS[_VARIANT_NAME]
    _KAPPA = float(os.environ.get("AMICI_BATCH_KAPPA", "10"))

    class AMICIBatchBenchmark(AMICIBatch):
        """AMICIBatch with the benchmark's call signatures: no batch_key needed, calibration after train."""

        # Same parameter names as AMICIBatch.__init__: scvi saves init params by matching the names in
        # this signature against AMICIBatch.__init__'s locals, and rebuilds the model from them on load.
        def __init__(self, adata, batch_baseline=None, center_residual=None, center_inputs=None,
                     kappa=None, min_group_count=8, **model_kwargs):
            super().__init__(
                adata,
                batch_baseline=_VARIANT["batch_baseline"] if batch_baseline is None else batch_baseline,
                center_residual=_VARIANT["center_residual"] if center_residual is None else center_residual,
                center_inputs=_VARIANT["center_inputs"] if center_inputs is None else center_inputs,
                kappa=_KAPPA if kappa is None else kappa,
                min_group_count=min_group_count,
                **model_kwargs,
            )

        @classmethod
        def setup_anndata(cls, adata, *args, batch_key=None, **kwargs):
            return super().setup_anndata(adata, batch_key or BATCH_KEY, *args, **kwargs)

        def train(self, *args, **kwargs):
            out = super().train(*args, **kwargs)
            self.calibrate_residual_centering()   # exact (slice, type) residual means for inference
            return out

    AMICI = AMICIBatchBenchmark
    print(f"[amici_model_select] AMICIBatch variant={_VARIANT_NAME} batch_key={BATCH_KEY} kappa={_KAPPA}",
          file=sys.stderr, flush=True)
