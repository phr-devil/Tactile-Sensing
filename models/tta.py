"""Flip test-time augmentation with the left/right mapping.

A horizontal mirror of the pressure field flips the image axis, so a prediction
made on the mirrored field has to be mapped back before it can be averaged with
the upright one. Two operations are needed, and both are needed together:

1. mirror the x coordinate about the width axis: ``x -> (W - 1) - x``
2. relabel the joints with the left/right permutation (:data:`models.encoder.PERM`)

Applying only one of them inflates MPJPE by a factor of 2.9-3.9 on this task
(see ``scripts/tta_ablation.py``), which is why the mapping is validated against
ground truth rather than assumed. Applying both brings the error back to the
upright level (7.92 vs 7.66 for ``F1``) -- close, but *not* the same, so the
mirrored view is not an exact second observation of the same estimate. The
averaging gain is therefore a property of the read-out, not of an identity.

Two identities hold for this decoder and are worth knowing before reading the
original code of the baseline we compare against:

* under soft-argmax, averaging heatmaps and averaging coordinates are the same
  operation, so "average the maps, then take the peak" only differs for a hard
  argmax;
* the 1-pixel right shift used in that reference implementation is the identity
  here, because mirroring and the shift act in the same direction:
  ``(W - 1) - (x + 1) == (W - 2) - x``.
"""
from __future__ import annotations

import numpy as np

from .encoder import PERM, POOL_W, RAW_W

MIRROR_RAW = RAW_W - 1            # 83: pressure-grid coordinates
MIRROR_FEATURE = 2 * (POOL_W - 1)  # 82: coordinates decoded from the feature grid


def mirror_x(p, c=MIRROR_RAW):
    """Mirror the x coordinate about ``c``."""
    q = np.array(p, copy=True)
    q[..., 0] = c - q[..., 0]
    return q


def relabel(p):
    """Swap left/right joints (and every other pair) with the LSP permutation."""
    return p[:, PERM]


def flip_tta(pred_upright, pred_flip, mirror_c=MIRROR_RAW):
    """Average the upright prediction with the mapped mirrored prediction."""
    return 0.5 * (pred_upright + relabel(mirror_x(pred_flip, mirror_c)))
