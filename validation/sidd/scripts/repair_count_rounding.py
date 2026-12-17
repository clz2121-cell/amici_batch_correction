#!/usr/bin/env python3
"""Safely replace balanced_integer_counts with zero-library-aware rounding."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'scripts/pc1_batch_induction.py'
if not p.is_file():
    raise FileNotFoundError(p)
s = p.read_text()
start = s.index('def balanced_integer_counts(')
end = s.index('\ndef load_clean_batch(', start)
replacement = '''def balanced_integer_counts(weights: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Project nonnegative weights to integer counts with exact library totals.

    Originally empty cells remain empty. Previously nonempty cells are not
    silently allowed to lose every gene. Largest-remainder allocation is
    deterministic and introduces no independent sequencing noise.
    """
    weights = np.asarray(weights, dtype=np.float64)
    totals = np.asarray(totals, dtype=np.int64)
    if weights.ndim != 2 or totals.shape != (weights.shape[0],):
        raise ValueError("Mismatched weights and totals dimensions")
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(totals < 0):
        raise ValueError("Weights and totals must be finite and nonnegative")
    denom = weights.sum(axis=1, keepdims=True)
    if np.any((totals > 0) & (denom[:, 0] <= 0)):
        raise ValueError("A formerly nonempty cell lost all gene weights")
    expected = np.divide(weights, denom, out=np.zeros_like(weights), where=denom > 0)
    expected *= totals[:, None]
    base = np.floor(expected).astype(np.int64)
    extra = totals - base.sum(axis=1)
    if np.any(extra < 0) or np.any(extra > weights.shape[1]):
        raise ValueError("Rounding remainder outside valid range")
    for i, k in enumerate(extra):
        if k:
            fractional = expected[i] - base[i]
            selected = np.argpartition(-fractional, int(k) - 1)[:int(k)]
            base[i, selected] += 1
    if not np.array_equal(base.sum(axis=1), totals):
        raise AssertionError("Count totals changed")
    if np.any(base > np.iinfo(np.int32).max):
        raise OverflowError("Gene count exceeds int32 range")
    return base.astype(np.int32)
'''
if 'np.divide(weights, denom, out=np.zeros_like(weights)' in s[start:end]:
    print('Helper already patched; no changes made.')
else:
    backup = p.with_suffix('.py.pre_scvi_fix.bak')
    if backup.exists():
        raise FileExistsError(f'Backup already exists: {backup}')
    backup.write_text(s)
    p.write_text(s[:start] + replacement + s[end:])
    print('Updated:', p)
    print('Backup:', backup)

import sys
import numpy as np
sys.path.insert(0, str(p.parent))
from pc1_batch_induction import balanced_integer_counts
w = np.array([[0., 0., 0.], [2., 3., 0.], [1., 0., 0.]])
t = np.array([0, 5, 7])
res = balanced_integer_counts(w, t)
assert np.array_equal(res.sum(axis=1), t)
assert res.dtype == np.int32
assert not res[0].any()
print('PASS: zero-count cells and valid counts handled correctly.')
