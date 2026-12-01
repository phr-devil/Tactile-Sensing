"""Data handling: SLP cache, official split, input normalisation.

The SLP release is **not** redistributed here (non-commercial licence). Run
``scripts/prepare_data.py`` against your own copy to build ``slp_cache.npz``;
this module only knows how to read that cache.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

from .encoder import RAW_H, RAW_W, POOL_H, POOL_W, NJ

CACHE_KEYS = ("P", "J", "J_full", "V", "sid", "cov", "frm", "site")


def cache_fingerprint(path):
    """sha256 over the stored arrays: the identity of the data, not of its path.

    Two caches built from the same release on different machines must produce the
    same digest, and a cache rebuilt with a different frame order must not. Every
    script writes this digest next to its numbers and every consumer of a
    prediction file compares it, so "the numbers came from this cache" is a
    checkable statement instead of a comment.
    """
    z = np.load(path)
    missing = [k for k in CACHE_KEYS if k not in z.files]
    if missing:
        raise KeyError("%s is missing keys %s; rebuild it with scripts/prepare_data.py"
                       % (path, missing))
    h = hashlib.sha256()
    for k in CACHE_KEYS:
        a = np.ascontiguousarray(z[k])
        h.update(("%s|%s|%s;" % (k, a.dtype.str, a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def check_cache_order(sid, cov, frm):
    """Raise unless rows are sorted by (subject, cover, frame) and unique.

    The split is defined over frame *indices*, so the order is part of the data
    identity: a cache with the same rows in another order would silently score
    different frames against each other. ``scripts/prepare_data.py`` sorts
    explicitly; this is the guard that the stored file matches.
    """
    sid = np.asarray(sid)
    cov = np.asarray(cov)
    frm = np.asarray(frm)
    n = len(sid)
    if not (len(cov) == len(frm) == n):
        raise ValueError("cache columns have different lengths: sid %d, cov %d, frm %d"
                         % (n, len(cov), len(frm)))
    if n == 0:
        return {"n_frames": 0, "n_subjects": 0, "n_groups": 0}
    # lexsort on the triple: exact, and independent of the width of any field
    order = np.lexsort((frm, cov, sid))
    if not np.array_equal(order, np.arange(n)):
        bad = int(np.flatnonzero(order != np.arange(n))[0])
        raise ValueError(
            "cache is not ordered by (subject, cover, frame): row %d is "
            "(subject %d, cover %d, frame %d), which does not belong there. Frame "
            "indices are part of the split, so this file cannot be scored; rebuild "
            "it with scripts/prepare_data.py."
            % (bad, sid[bad], cov[bad], frm[bad]))
    same = (sid[1:] == sid[:-1]) & (cov[1:] == cov[:-1]) & (frm[1:] == frm[:-1])
    if same.any():
        dup = int(np.flatnonzero(same)[0])
        raise ValueError("cache has a duplicate row at %d: (subject %d, cover %d, "
                         "frame %d)" % (dup, sid[dup], cov[dup], frm[dup]))
    return {"n_frames": int(n),
            "n_subjects": int(len(np.unique(sid))),
            "n_groups": int(len(np.unique(np.stack([sid, cov], 1), axis=0)))}


def load_cache(path):
    """Read ``slp_cache.npz`` and return pool-resolution inputs plus labels.

    Returns a dict with

        x    (N, 96, 42) float32   pressure field, 2x2 mean pooled
        raw  (N, 192, 84) float32  pressure field at native resolution
        J    (N, 14, 2) float32    joints in pressure-grid coordinates, invisible ones zeroed
        J_full (N, 14, 2) float32  the same joints without masking
        V    (N, 14) bool          per-joint visibility flag
        sid  (N,) int32            subject id
        cov  (N,) int32            0 = uncovered, 1 = cover1, 2 = cover2
        frm  (N,) int32            frame index inside its (subject, cover) group
        sha256                     digest of the stored arrays, see cache_fingerprint

    ``J`` is the training target. Invisible joints are stored at the origin and
    the ranking loss measures distance over **all** 14 joints: ``V`` selects
    which *pairs of frames* enter each loss term, not which coordinates
    contribute. ``J_full`` is the evaluation target, because the PCKh protocol
    scores all 14 joints.
    """
    z = np.load(path)
    missing = [k for k in CACHE_KEYS if k not in z.files]
    if missing:
        raise KeyError("%s is missing keys %s; rebuild it with scripts/prepare_data.py"
                       % (path, missing))
    sid = z["sid"].astype(np.int32)
    cov = z["cov"].astype(np.int32)
    frm = z["frm"].astype(np.int32)
    check_cache_order(sid, cov, frm)
    raw = z["P"].astype(np.float32)
    if raw.shape[1:] != (RAW_H, RAW_W):
        raise ValueError("unexpected pressure shape %s, expected (%d, %d)"
                         % (raw.shape[1:], RAW_H, RAW_W))
    pool = raw.reshape(len(raw), POOL_H, 2, POOL_W, 2).mean(axis=(2, 4))
    return {
        "x": pool.astype(np.float32),
        "raw": raw,
        "J": z["J"].astype(np.float32),
        "J_full": z["J_full"].astype(np.float32),
        "V": z["V"].astype(bool),
        "sid": sid,
        "cov": cov,
        "frm": frm,
        "sha256": cache_fingerprint(path),
    }


def feature_image(pool):
    """Per-frame density normalisation followed by a log compression.

    Absolute pressure readings vary with mattress and subject weight, so each
    frame is rescaled to unit mass before the log. This is deterministic; no
    statistics are fitted.
    """
    tot = pool.reshape(len(pool), -1).sum(1, keepdims=True) + 1e-6
    return np.log1p(pool / tot[:, :, None] * 1000.0)


def normalise(x, train_idx):
    """Channel-wise standardisation with statistics from the training frames only."""
    mu = x[train_idx].mean(0)
    sd = x[train_idx].std(0)
    return (x - mu) / (sd + 1e-6), {"mu": mu, "sd": sd}


def as_tensor(xn):
    """(N, H, W) -> (N, 1, H, W) float32 tensor."""
    return torch.from_numpy(xn[:, None].astype(np.float32))


# ------------------------------------------------------------------- splits
def load_split(path):
    """Read a split config: ``{"train": [...], "val": [...], "test": [...]}``."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    out = {}
    for k in ("train", "val", "test"):
        key = k if k in cfg else ("test_official" if k == "test" and
                                  "test_official" in cfg else None)
        if key is None:
            raise KeyError("%s has no '%s' subject list" % (path, k))
        out[k] = np.array(sorted(cfg[key]), dtype=np.int64)
    return out


def subject_frames(sid, subjects):
    """Frame indices belonging to ``subjects``, in ascending order.

    Frame order inside the cache is (subject, cover condition, frame), so this
    reproduces the frozen split manifest exactly.
    """
    return np.where(np.isin(sid, subjects))[0]


def split_indices(data, split):
    """Resolve a split config to frame indices.

    The training index is additionally restricted to the uncovered condition
    (``cov == 0``), matching the protocol: cover1/cover2 are only ever used for
    the all-cover sensitivity table.
    """
    sid, cov = data["sid"], data["cov"]
    tr = subject_frames(sid, split["train"])
    return {
        "train": tr[cov[tr] == 0],
        "train_all_covers": tr,
        "val": subject_frames(sid, split["val"]),
        "test": subject_frames(sid, split["test"]),
    }


def describe(data, idx):
    return {
        "n_frames": int(len(data["x"])),
        "n_subjects": int(len(np.unique(data["sid"]))),
        "train_cov0": int(len(idx["train"])),
        "val": int(len(idx["val"])),
        "test": int(len(idx["test"])),
        "train_subjects": int(len(np.unique(data["sid"][idx["train"]]))),
        "val_subjects": int(len(np.unique(data["sid"][idx["val"]]))),
        "test_subjects": int(len(np.unique(data["sid"][idx["test"]]))),
    }


def default_cache(root=None):
    """``TACTILE_DATA`` if set, else ``<repo>/data``."""
    root = root or os.environ.get("TACTILE_DATA")
    if root is None:
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data")
    return os.path.join(root, "slp_cache.npz")


__all__ = ["load_cache", "feature_image", "normalise", "as_tensor", "load_split",
           "split_indices", "subject_frames", "describe", "default_cache",
           "cache_fingerprint", "check_cache_order", "POOL_H", "POOL_W", "NJ"]
