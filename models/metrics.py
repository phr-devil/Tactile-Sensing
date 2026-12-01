"""Metrics: PCKh@0.5, MPJPE, visibility stratification, bootstrap intervals.

PCKh@0.5 follows the protocol of the SLP baselines we compare against: the
tolerance for every joint is ``0.5 * ||head - thorax||`` of the *same frame*,
errors are pooled over all (frame, joint) pairs, and low-visibility joints are
**not** excluded -- they are only reported separately.

MPJPE is reported over all 14 joints (frame-macro: per-frame mean, then mean
over frames). A visible-only variant is kept because earlier internal results
used it and the difference is informative rather than negligible.
"""
from __future__ import annotations

import numpy as np

from .encoder import NJ


def pck_hits(pred, gt, visible=None):
    """Per (frame, joint) hit mask at PCKh@0.5.

    ``pred`` and ``gt`` are (N, 14, 2) in pressure-grid coordinates; ``visible``
    is accepted for API symmetry and does not affect the mask.
    """
    dd = np.linalg.norm(pred - gt, axis=-1)
    scale = np.linalg.norm(gt[:, 13] - gt[:, 12], axis=-1)
    return dd <= (0.5 * scale)[:, None]


def joint_errors(pred, gt):
    """Euclidean error per (frame, joint), in pressure-grid units."""
    return np.linalg.norm(pred - gt, axis=-1)


def evaluate(pred, gt, visible):
    """Official PCKh plus visibility-stratified and MPJPE readings."""
    hit = pck_hits(pred, gt, visible)
    dd = joint_errors(pred, gt)
    vis = np.asarray(visible, dtype=bool)
    return {
        "official_pck": float(hit.mean()),
        "visible_pck": float(hit[vis].mean()) if vis.any() else None,
        "lowvis_pck": float(hit[~vis].mean()) if (~vis).any() else None,
        "mpjpe_all": float(dd.mean(1).mean()),
        "mpjpe_visible": float(((dd * vis).sum(1) / np.maximum(vis.sum(1), 1)).mean()),
        "n_lowvis_joint_samples": int((~vis).sum()),
    }


def per_subject(pred, gt, visible, subject, mask=None):
    """Subject-level PCKh: one number per subject, frames pooled inside a subject.

    This is the unit of all interval estimates in the paper, because frames from
    one subject are not independent.
    """
    hit = pck_hits(pred, gt, visible)
    if mask is not None:
        hit = hit[mask]
        subject = np.asarray(subject)[mask]
    out = {}
    for s in np.unique(subject):
        m = subject == s
        if m.any():
            out[int(s)] = float(hit[m].mean())
    return out


def bootstrap_ci(values, n_boot=4000, seed=11, alpha=0.05):
    """Percentile bootstrap on the mean of ``values`` (in the input's units)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), [float(np.percentile(bs, 100 * alpha / 2)),
                             float(np.percentile(bs, 100 * (1 - alpha / 2)))]


def paired_delta(scores_a, scores_b):
    """Paired per-subject differences, ordered by the shared subject ids."""
    keys = sorted(set(scores_a) & set(scores_b))
    return keys, np.array([scores_a[k] - scores_b[k] for k in keys])


def paired_bootstrap(scores_a, scores_b, n_boot=4000, seed=11):
    """Bootstrap CI of the mean paired difference (percentage points)."""
    _, dif = paired_delta(scores_a, scores_b)
    mean, ci = bootstrap_ci(dif, n_boot, seed)
    return {"mean_delta_pp": round(mean * 100, 2),
            "ci95_pp": [round(c * 100, 2) for c in ci],
            "n_positive": int((dif > 0).sum()),
            "n": int(len(dif))}


def interaction(scores_a_occ, scores_a_vis, scores_b_occ, scores_b_vis,
                n_boot=10000, seed=44):
    """Per-subject interaction ``I = (A-B | low-vis) - (A-B | visible)``.

    Positive ``I`` means arm A gains relative to B where joints are poorly
    visible: the two arms fail on different joints instead of one dominating.
    The four inputs are ``{subject: score}`` for the same subjects. The interval
    is a bootstrap over *subjects*, because frames inside one subject are not
    independent.
    """
    keys = sorted(set(scores_a_occ) & set(scores_a_vis)
                  & set(scores_b_occ) & set(scores_b_vis))
    vals = np.array([(scores_a_occ[k] - scores_b_occ[k])
                     - (scores_a_vis[k] - scores_b_vis[k]) for k in keys])
    mean, ci = bootstrap_ci(vals, n_boot, seed)
    return {"I_pp": round(mean * 100, 2),
            "ci95_pp": [round(c * 100, 2) for c in ci],
            "n_subjects": int(len(vals)),
            "n_positive": int((vals > 0).sum())}


__all__ = ["pck_hits", "joint_errors", "evaluate", "per_subject", "bootstrap_ci",
           "paired_delta", "paired_bootstrap", "interaction", "NJ"]
