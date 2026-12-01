#!/usr/bin/env python
"""Build ``slp_cache.npz`` from a local copy of the SLP v2022 release.

The dataset is **not** redistributed with this repository; request it from the
authors (see README). This script only reorganises the pressure arrays and joint
labels into a single array so that training does not have to touch 130k files.

Produces, for every subject and every cover condition:

    P    (N, 192, 84) uint8     raw pressure readings
    J    (N, 14, 2)  float16    joints in pressure-grid coordinates, invisible joints zeroed
    J_full (N, 14, 2) float32   the same joints without masking (evaluation target)
    V    (N, 14)     uint8      1 = the joint is visible in the pressure image
    sid  (N,)        int16      subject id (the numeric directory name)
    cov  (N,)        uint8      0 = uncovered, 1 = cover1, 2 = cover2
    frm  (N,)        uint8      frame index inside the sequence
    site (N,)        uint8      0 = danaLab, 1 = simLab

Two coordinate arrays are kept on purpose. Training uses ``J`` and evaluation
uses ``J_full``: the PCKh protocol scores all 14 joints, including those the
annotators flagged as occluded or out of frame, so the zeroing that ``J`` does
for invisible joints must not reach the metric. (``J`` zeroing is also not
"harmless at training time": the ranking loss measures distance over all 14
joints, and ``V`` only selects which frame pairs enter a term. See README,
"Numerical notes".)

Only sites that contain pressure arrays are included, which is why the cache has
102 subjects and 13,770 frames (102 x 3 covers x 45 frames).

Usage
-----
    python scripts/prepare_data.py --slp-root /path/to/SLP/v2022 --out data
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data import cache_fingerprint, check_cache_order        # noqa: E402

R, C = 192, 84
COVERS = ("uncover", "cover1", "cover2")


def frame_order(names, n):
    """Pick the first ``n`` pressure files in lexicographic order, and prove they
    are also in numeric order.

    The cache layout is (subject, cover, frame) and training/evaluation rely on
    ``frm`` being 0..n-1 in sequence order. ``sorted()`` alone is silently wrong
    for unpadded names ("10" < "9"), which would permute every sequence without
    any error surfacing downstream. Refuse instead of guessing.
    """
    sel = names[:n]
    keys = []
    for f in sel:
        stem = os.path.splitext(f)[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        if not digits:
            raise RuntimeError("cannot read a frame index from %r" % f)
        keys.append(int(digits))
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise RuntimeError("pressure files under %s are not in numeric order when "
                           "sorted lexicographically; the frame index would be "
                           "permuted" % os.path.dirname(sel[0]))
    return sel


def one_subject(root, site, sid):
    base = os.path.join(root, site, sid)
    T = np.load(os.path.join(base, "align_PTr_RGB.npy"))
    j = sio.loadmat(os.path.join(base, "joints_gt_RGB.mat"))["joints_gt"]      # 3 x 14 x F
    n = j.shape[2]

    # RGB pixels -> pressure grid, using the per-subject homography. Applying it
    # per subject is what absorbs the different camera/mattress placement.
    xy = np.concatenate([j[:2].astype(np.float64), np.ones((1, j.shape[1], n))], 0)
    q = np.einsum("ij,jkn->ikn", T, xy)
    col = q[0] / np.maximum(q[2], 1e-9)
    row = q[1] / np.maximum(q[2], 1e-9)
    coords = np.stack([col, row], -1).transpose(1, 0, 2)     # float64, (F, 14, 2)

    # Third channel of joints_gt is "if_occluded" (SLP README: <x, y, if_occluded>).
    # A joint can also be unusable simply because the homography pushes it outside
    # the pressure array; both cases set the visibility flag to 0.
    inside = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    vis = ((j[2] < 0.5) & inside).transpose(1, 0).astype(np.uint8)
    joints_full = coords.astype(np.float32)                   # full precision, for scoring
    # single rounding step, then mask, so the stored training target keeps the
    # float16 values a cast-first pipeline would produce
    joints = np.where(vis[..., None] > 0, coords.astype(np.float16), np.float16(0.0))

    ps, covs, frs = [], [], []
    for ci, cover in enumerate(COVERS):
        d = os.path.join(base, "PMarray", cover)
        for fi, f in enumerate(frame_order(sorted(os.listdir(d)), n)):
            ps.append(np.load(os.path.join(d, f)).astype(np.uint8))
            covs.append(ci)
            frs.append(fi)
    p = np.stack(ps)
    return (p, np.concatenate([joints] * 3, 0),
            np.concatenate([joints_full] * 3, 0),
            np.concatenate([vis] * 3, 0),
            np.array(covs, np.uint8), np.array(frs, np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slp-root", required=True,
                    help="directory containing danaLab/ and simLab/")
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--sites", default="danaLab,simLab")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    P, J, JF, V, S, Cv, F, St = [], [], [], [], [], [], [], []
    skipped = []
    for site, tag in [(s.strip(), i) for i, s in enumerate(a.sites.split(","))]:
        root = os.path.join(a.slp_root, site)
        if not os.path.isdir(root):
            print("missing site %s -> skipped" % root, flush=True)
            continue
        subs = sorted([s for s in os.listdir(root) if s.isdigit()])
        subs = [s for s in subs if os.path.isdir(os.path.join(root, s, "PMarray"))]
        if not subs:
            print("no PMarray under %s -> skipped (site has no pressure array)" % root,
                  flush=True)
            continue
        for k, sid in enumerate(subs):
            try:
                p, j, jf, v, cv, fr = one_subject(a.slp_root, site, sid)
            except Exception as exc:                      # noqa: BLE001
                print("SKIP %s/%s: %s" % (site, sid, exc), flush=True)
                skipped.append("%s/%s: %s" % (site, sid, exc))
                continue
            P.append(p); J.append(j); JF.append(jf); V.append(v)
            Cv.append(cv); F.append(fr)
            S.append(np.full(len(p), int(sid), np.int16))
            St.append(np.full(len(p), tag, np.uint8))
            print("[%s %d/%d] %s %d frames" % (site, k + 1, len(subs), sid, len(p)),
                  flush=True)
    if not P:
        raise SystemExit("nothing was read; check --slp-root")

    out = dict(P=np.concatenate(P), J=np.concatenate(J), J_full=np.concatenate(JF),
               V=np.concatenate(V),
               sid=np.concatenate(S), cov=np.concatenate(Cv), frm=np.concatenate(F),
               site=np.concatenate(St))
    order = check_cache_order(out["sid"], out["cov"], out["frm"])
    path = os.path.join(a.out, "slp_cache.npz")
    np.savez_compressed(path, **out)

    meta = {
        "n": int(len(out["P"])),
        "shape": [R, C],
        "subjects_dana": int(len(np.unique(out["sid"][out["site"] == 0]))),
        "subjects_sim": int(len(np.unique(out["sid"][out["site"] == 1]))),
        "frames_per_subject_per_cover": 45,
        "skipped": skipped,
        "zero_frac": float((out["P"] == 0).mean()),
        "vis_frac": float(out["V"].mean()),
        "joint_range_col": [float(np.nanmin(out["J"][..., 0])), float(np.nanmax(out["J"][..., 0]))],
        "joint_range_row": [float(np.nanmin(out["J"][..., 1])), float(np.nanmax(out["J"][..., 1]))],
        # identity of the file that was just written: every evaluation script
        # records the same digest, so "these numbers came from this cache" is a
        # comparison rather than a claim
        "order": order,
        "sha256": cache_fingerprint(path),
    }
    with io.open(os.path.join(a.out, "cache_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
