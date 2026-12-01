#!/usr/bin/env python
"""2x2 read-out matrix: does the decoder have to match the training objective?

Two encoders with the same backbone and the same data, differing only in the
objective they were trained with:

    R1n  ranking (order-preserving contrastive)   -- supervises z and e
    M2   soft-argmax coordinate regression        -- supervises the attention centroid

Two read-outs applied to both:

    kNN      retrieval over the per-joint descriptor e
    argmax   the attention centroid, decoded to coordinates

The four cells are scored identically (same split, same library, same batch-norm
mode). The interaction

    I(s) = [kNN - argmax | R1n] - [kNN - argmax | M2]

is a per-subject quantity with a bootstrap interval. A large positive value
means the two objectives are not interchangeable: each one only makes its own
read-out usable.

This experiment runs on the internal 60/21/21 split, because the R1n encoder was
never retrained on the official split. It is reported separately from the main
table and the two must not be pooled.

Reading the interaction: it is large (+89.8 points) because one cell is close to
the floor. Ranking never supervises the attention map, so ``argmax`` decoding of
an R1n encoder is very nearly a constant prediction; the matrix therefore shows
that a mismatched read-out is *unusable*, not that it is mildly worse. A
constant-pose reference computed on the same split is printed alongside, so the
floor is explicit rather than implied.

Usage
-----
    python scripts/readout_matrix.py --weights runs_dev --out results/readout_matrix.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.retrieval import joint_embeddings, knn_decode             # noqa: E402
from models.heatmap import centroids, decode_centroids               # noqa: E402
from models.metrics import pck_hits, bootstrap_ci, joint_errors     # noqa: E402
from common import (prepare, resolve, rel_to_repo, load_encoder,  # noqa: E402
                    load_soft_argmax)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENCODERS = ("r1n", "m2")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default=os.path.join(HERE, "configs", "split_dev.json"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--weights", required=True,
                    help="directory holding enc_r1n_s*.pt and mse2_m2_s*.pt")
    ap.add_argument("--out", default=os.path.join(HERE, "results",
                                                 "readout_matrix_reproduced.json"))
    a = ap.parse_args()

    weights = resolve(a.weights)
    data, idx, xt = prepare(resolve(a.split), a.cache)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    J, Jf, V, sid = data["J"], data["J_full"], data["V"], data["sid"]
    sel_v, sel_t = data["cov"][va] == 0, data["cov"][te] == 0

    nets = {e: {s: (load_encoder(weights, e, s) if e == "r1n"
                    else load_soft_argmax(weights, s)) for s in (0, 1)} for e in ENCODERS}
    lib = {e: [joint_embeddings(n, xt, tr) for n in nets[e].values()] for e in ENCODERS}
    qv = {e: [joint_embeddings(n, xt, va) for n in nets[e].values()] for e in ENCODERS}
    qt = {e: [joint_embeddings(n, xt, te) for n in nets[e].values()] for e in ENCODERS}

    def stats(pred, ix, sel):
        hit = pck_hits(pred[sel], Jf[ix][sel], V[ix][sel])
        err = joint_errors(pred[sel], Jf[ix][sel])
        return float(hit.mean()), float(err.mean(1).mean()), hit

    cells, hits = {}, {}
    for e in ENCODERS:
        # the 2x2 keeps its own selection criterion (all-joint MPJPE), the one
        # the frozen numbers were produced with; see configs/eval.json for why
        # the main table uses the visible-joint criterion instead
        best = None
        for k in (40, 80, 120):
            for tau in (0.02, 0.05, 0.1):
                p = knn_decode(qv[e], lib[e], J[tr], V[tr], k=k, tau=tau)
                s = float(joint_errors(p[sel_v], Jf[va][sel_v]).mean(1).mean())
                if best is None or s < best[0]:
                    best = (s, k, tau)
        _, k, tau = best
        p = knn_decode(qt[e], lib[e], J[tr], V[tr], k=k, tau=tau)
        pck, mp, hit = stats(p, te, sel_t)
        cells["%s|kNN" % e] = {"pck": round(pck, 4), "mpjpe": round(mp, 4), "k": k, "tau": tau}
        hits["%s|kNN" % e] = hit

        p = decode_centroids(np.mean([centroids(n, xt, te) for n in nets[e].values()], 0))
        pck, mp, hit = stats(p, te, sel_t)
        cells["%s|argmax" % e] = {"pck": round(pck, 4), "mpjpe": round(mp, 4),
                                  "k": None, "tau": None}
        hits["%s|argmax" % e] = hit

    # Floor: the same metric applied to a constant prediction, the per-joint mean
    # training pose. It is a point estimate like every cell, so it gets the same
    # subject-level interval: "below the floor" is only a statement if the paired
    # per-subject difference excludes zero.
    const = np.repeat(Jf[tr].mean(0)[None], len(te), 0)
    floor_pck, floor_mpjpe, floor_hit = stats(const, te, sel_t)

    subs = np.unique(sid[te][sel_t])
    mask = sel_t
    per_s = {c: {int(s): float(h[(sid[te][mask] == s)].mean())
                 for s in subs if (sid[te][mask] == s).any()} for c, h in hits.items()}
    per_floor = {int(s): float(floor_hit[(sid[te][mask] == s)].mean())
                 for s in subs if (sid[te][mask] == s).any()}

    below = {}
    for c in ("r1n|argmax", "m2|argmax"):
        keys_c = sorted(set(per_s[c]) & set(per_floor))
        dif_c = np.array([per_s[c][s] - per_floor[s] for s in keys_c])
        m, ci_c = bootstrap_ci(dif_c, 10000, 44)
        below[c] = {"delta_vs_floor_pp": round(float(m) * 100, 2),
                    "ci95_pp": [round(float(v) * 100, 2) for v in ci_c],
                    "n_below": int((dif_c < 0).sum()), "n": int(len(dif_c))}

    keys = sorted(set(per_s["r1n|kNN"]) & set(per_s["m2|kNN"]))
    dif = np.array([(per_s["r1n|kNN"][s] - per_s["r1n|argmax"][s])
                    - (per_s["m2|kNN"][s] - per_s["m2|argmax"][s]) for s in keys])
    mean, ci = bootstrap_ci(dif, 10000, 44)

    drop = {}
    for e in ENCODERS:
        k_, g_ = cells["%s|kNN" % e], cells["%s|argmax" % e]
        drop[e] = {"kNN_minus_argmax_pck_pp": round((k_["pck"] - g_["pck"]) * 100, 2),
                   "kNN_minus_argmax_mpjpe": round(k_["mpjpe"] - g_["mpjpe"], 3),
                   "native_readout": "kNN" if k_["pck"] > g_["pck"] else "argmax"}

    res = {"split": os.path.basename(a.split), "weights": rel_to_repo(weights),
           "n_test_frames_uncovered": int(sel_t.sum()),
           "n_test_subjects": int(len(subs)),
           "cells": cells,
           "constant_pose_floor": {"pck": round(floor_pck, 4),
                                   "mpjpe": round(floor_mpjpe, 4),
                                   "definition": "per-joint mean training pose, same "
                                                 "metric and split; no model involved",
                                   "n_subjects": int(len(per_floor)),
                                   "per_subject": {str(s): round(v, 4)
                                                   for s, v in sorted(per_floor.items())},
                                   "below_floor": below},
           "interaction": {"I_pp": round(mean * 100, 2),
                           "ci95_pp": [round(c * 100, 2) for c in ci],
                           "n_positive": int((dif > 0).sum()), "n": int(len(dif)),
                           "definition": "target x read-out interaction; larger means a "
                                         "stronger penalty for mismatching them",
                           "interpretation": "the magnitude is set by the argmax cells, "
                                             "which sit at or below the constant-pose floor; "
                                             "read it as 'a mismatched read-out is unusable', "
                                             "not as a calibrated effect size"},
           "within_encoder_drop": drop,
           "per_subject": {c: {str(s): round(v, 4) for s, v in d.items()}
                           for c, d in per_s.items()}}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    print("== 2x2 (dev split, uncovered test) ==")
    for k, v in cells.items():
        print("  %-12s PCKh %.4f  MPJPE %.3f" % (k, v["pck"], v["mpjpe"]))
    print("  %-12s PCKh %.4f  MPJPE %.3f  (constant-pose floor)"
          % ("floor", floor_pck, floor_mpjpe))
    for c, v in below.items():
        print("  %-12s vs floor: %+.2f pp  CI[%+.2f, %+.2f]  %d/%d subjects below"
              % (c, v["delta_vs_floor_pp"], v["ci95_pp"][0], v["ci95_pp"][1],
                 v["n_below"], v["n"]))
    print("  interaction I = %+.2f pp  CI[%+.2f, %+.2f]  %d/%d"
          % (res["interaction"]["I_pp"], res["interaction"]["ci95_pp"][0],
             res["interaction"]["ci95_pp"][1], res["interaction"]["n_positive"],
             res["interaction"]["n"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
