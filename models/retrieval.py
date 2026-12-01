"""Retrieval read-out: k-NN over per-joint descriptors.

The library stores one 64-d descriptor per (frame, joint) plus the joint
coordinate and visibility flag. At test time the prediction for joint *j* is a
softmax-weighted average of the top-k library coordinates, where the weight is
exp(similarity / tau) and only visible library joints contribute.

Ensembling happens in *similarity* space: scores from several encoders are
averaged before the top-k is taken.
"""
from __future__ import annotations

import numpy as np
import torch

from .encoder import NJ

CHUNK = 256


@torch.no_grad()
def joint_embeddings(model, x, idx, flip=False, chunk=CHUNK):
    """Per-joint descriptors (N, 14, 64) for the frames in ``idx``.

    ``flip=True`` feeds the horizontally mirrored field, i.e. the second view of
    flip-TTA. Decoding stays in the *library* coordinate frame, so the mirrored
    prediction needs the equivariant mapping afterwards (see :mod:`models.tta`).
    """
    if model.training:
        raise RuntimeError("model is in train() mode: BatchNorm1d(affine=False) would "
                           "normalise with batch statistics and the descriptors would "
                           "depend on batch composition. Call model.eval() first.")
    out = []
    for i in range(0, len(idx), chunk):
        b = x[idx[i:i + chunk]].to(next(model.parameters()).device)
        if flip:
            b = b.flip(-1)
        _, e, _, _ = model(b)
        out.append(e.cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


def knn_decode(query, library, joints, visible, k=80, tau=0.05):
    """Predict (N, 14, 2) coordinates from one or more descriptor sets.

    Parameters
    ----------
    query, library : list of arrays
        One (N, 14, 64) array per encoder / seed. Scores are averaged across
        the list, which is the ensemble used throughout the paper.
    joints : (M, 14, 2) float
        Library coordinates, in pressure-grid units.
    visible : (M, 14) bool
        Library visibility; invisible joints are given zero weight.
    """
    n = len(query[0])
    # a library smaller than k (a reduced cache, or the synthetic cache in the
    # tests) would otherwise fail inside argpartition with "kth out of bounds"
    k = max(1, min(int(k), len(joints)))
    out = np.zeros((n, NJ, 2), dtype=np.float32)
    for j in range(NJ):
        s = sum(q[:, j] @ l[:, j].T for q, l in zip(query, library)) / len(query)
        ii = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ss = np.take_along_axis(s, ii, 1)
        w = np.exp((ss - ss.max(1, keepdims=True)) / tau) * visible[ii, j]
        out[:, j] = (joints[ii, j] * w[..., None]).sum(1) / np.maximum(w.sum(1)[:, None], 1e-6)
    return out


def select_knn(query, library, joints, visible, gt, vis,
               k_grid=(40, 80, 120), tau_grid=(0.02, 0.05, 0.1)):
    """Grid-search ``(k, tau)`` on the validation split by visible-joint MPJPE.

    ``gt``/``vis`` describe the validation frames that ``query`` was computed on.
    The score is the frame-macro error over visible joints, the criterion that was
    frozen before the test split was scored (see ``configs/eval.json``). The test
    split never takes part in this choice.
    """
    best = None
    for k in k_grid:
        for tau in tau_grid:
            p = knn_decode(query, library, joints, visible, k=k, tau=tau)
            d = np.linalg.norm(p - gt, axis=-1) * vis
            s = float((d.sum(1) / np.maximum(vis.sum(1), 1)).mean())
            if best is None or s < best[0]:
                best = (s, k, tau)
    return {"k": best[1], "tau": best[2], "val_mpjpe_visible": best[0],
            "grid_k": list(k_grid), "grid_tau": list(tau_grid)}
