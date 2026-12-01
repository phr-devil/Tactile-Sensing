"""Data handling: SLP cache, official split, input normalisation.

The SLP release is **not** redistributed here (non-commercial licence). Run
``scripts/prepare_data.py`` against your own copy to build ``slp_cache.npz``;
this module only knows how to read that cache.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from .encoder import RAW_H, RAW_W, POOL_H, POOL_W, NJ

CACHE_KEYS = ("P", "J", "J_full", "V", "sid", "cov", "frm", "site")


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

    ``J`` is the training target (every loss is masked by ``V``, so the zeroed
    entries never contribute). ``J_full`` is the evaluation target: the PCKh
    protocol scores all 14 joints, including those flagged as occluded or
    outside the pressure array.
    """
    z = np.load(path)
    missing = [k for k in CACHE_KEYS if k not in z.files]
    if missing:
        raise KeyError("%s is missing keys %s; rebuild it with scripts/prepare_data.py"
                       % (path, missing))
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
        "sid": z["sid"].astype(np.int32),
        "cov": z["cov"].astype(np.int32),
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
           "POOL_H", "POOL_W", "NJ"]
