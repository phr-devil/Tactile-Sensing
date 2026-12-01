"""Small helpers shared by the command line scripts."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data import (load_cache, feature_image, normalise, as_tensor,  # noqa: E402
                         load_split, split_indices, default_cache)          # noqa: E402
from models.encoder import Encoder, NJ                                 # noqa: E402
from models.jlc import LocalNet                                         # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve(path, base=None):
    """Resolve a possibly repo-relative path against the repository root.

    Paths in ``configs/*.json`` ("runs", "configs/split_official.json") must mean
    the same thing regardless of the working directory the script is called from;
    explicit absolute paths are returned unchanged.
    """
    if path is None:
        return None
    p = os.path.expanduser(str(path))
    return p if os.path.isabs(p) else os.path.join(base or HERE, p)


def rel_to_repo(path):
    """Repository-relative form of ``path`` for anything written into a results
    file, so published JSON never carries a local absolute path."""
    if path is None:
        return None
    p = os.path.abspath(str(path))
    try:
        rel = os.path.relpath(p, HERE)
    except ValueError:                    # different drive on Windows
        return p.replace(os.sep, "/")
    return p.replace(os.sep, "/") if rel.startswith("..") else rel.replace(os.sep, "/")


def file_sha256(path):
    """sha256 of a file's bytes: the identity of a split definition."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pred_alignment(z, idx, data, split_path=None):
    """Refuse to score a prediction file that does not match the cache and split.

    ``scripts/evaluate.py --pred-out`` writes frame-aligned arrays; every consumer
    indexes them with offsets derived from the *cache*, so a file built from a
    different split or a rebuilt cache would silently score the wrong frames (the
    arrays only have to agree in length). This checks identity, not just shape:
    the array lengths, the frame indices, the subject ids of the test frames and
    -- when the producing script recorded them -- the cache and split digests.
    """
    files = z.files if hasattr(z, "files") else list(z)
    if "idx_test" not in files or "idx_val" not in files:
        raise SystemExit("%s has no idx_test/idx_val; rebuild it with "
                         "'scripts/evaluate.py --pred-out ...'" % getattr(z, "filename", "file"))
    te, va = idx["test"], idx["val"]
    if not np.array_equal(z["idx_test"], te):
        raise SystemExit("prediction file was built for a different test split "
                         "(%d vs %d frames); rerun scripts/evaluate.py with this split"
                         % (len(z["idx_test"]), len(te)))
    if not np.array_equal(z["idx_val"], va):
        raise SystemExit("prediction file was built for a different validation split")
    if "n_frames" in files and int(z["n_frames"]) != len(data["x"]):
        raise SystemExit("prediction file was built from a cache with %d frames, "
                         "this cache has %d" % (int(z["n_frames"]), len(data["x"])))
    if "subject_test" in files and not np.array_equal(z["subject_test"], data["sid"][te]):
        raise SystemExit("prediction file was built from a different cache (subject ids "
                         "of the test frames differ)")
    if "cache_sha256" in files and data.get("sha256"):
        got = str(z["cache_sha256"].item() if hasattr(z["cache_sha256"], "item")
                  else z["cache_sha256"])
        if got != data["sha256"]:
            raise SystemExit("prediction file was built from a different cache "
                             "(sha256 %s..., this cache is %s...); the frames would "
                             "still line up by length, so this is refused rather than "
                             "scored" % (got[:12], data["sha256"][:12]))
    if split_path and "split_sha256" in files:
        got = str(z["split_sha256"].item() if hasattr(z["split_sha256"], "item")
                  else z["split_sha256"])
        if got != file_sha256(split_path):
            raise SystemExit("prediction file was built for a different split file "
                             "(sha256 %s... vs %s...)" % (got[:12],
                                                           file_sha256(split_path)[:12]))
    for k in files:
        if not (k.endswith("_test_tta") or k.endswith("_test_noTTA")
                or k.endswith("_val_tta") or k.endswith("_val_noTTA")):
            continue
        want = (len(te), NJ, 2) if "_test_" in k else (len(va), NJ, 2)
        if z[k].shape != want:
            raise SystemExit("%s has shape %s, expected %s" % (k, z[k].shape, want))
    return {"n_test_frames": int(len(te)), "n_val_frames": int(len(va)),
            "n_cache_frames": int(len(data["x"])),
            "cache_sha256": data.get("sha256"),
            "split_sha256": file_sha256(split_path) if split_path else None}


def rel_for(arm):
    """Only the d2 / e3 arms carry the bone-displacement branch."""
    return arm in ("d2", "e3")


def load_encoder(weights, arm, seed):
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=rel_for(arm))
    net.load_state_dict(torch.load(os.path.join(weights, "enc_%s_s%d.pt" % (arm, seed)),
                                   map_location="cpu"))
    return net.to(device()).eval()


def load_soft_argmax(weights, seed):
    ck = torch.load(os.path.join(weights, "mse2_m2_s%d.pt" % seed), map_location="cpu")
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=False)
    net.load_state_dict(ck["enc"])
    return net.to(device()).eval()


def load_local(weights, seed):
    net = LocalNet()
    net.load_state_dict(torch.load(os.path.join(weights, "jlc_s%d.pt" % seed),
                                  map_location="cpu"))
    return net.to(device()).eval()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def prepare(split_path, cache_path=None):
    """Load the cache, resolve the split and return normalised inputs."""
    data = load_cache(cache_path or default_cache())
    idx = split_indices(data, load_split(split_path))
    x = feature_image(data["x"])
    xn, _ = normalise(x, idx["train"])
    return data, idx, as_tensor(xn)
