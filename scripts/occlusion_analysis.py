#!/usr/bin/env python
"""Where do the arms fail? Subject-level interaction between read-out and visibility.

For every subject we compute PCKh separately on visible and on low-visibility
joints, then the interaction

    I(s) = [PCKh_A(low-vis) - PCKh_B(low-vis)] - [PCKh_A(visible) - PCKh_B(visible)]

``I > 0`` means arm A is relatively better exactly where the joint has no
reliable pressure contact. Because frames inside a subject are strongly
dependent, the interval is a bootstrap over *subjects*, not over joint samples.

"Low visibility" means the SLP per-joint visibility flag is 0, i.e. the limb had
no usable contact with the sensor -- not that it was covered by a blanket.

Usage
-----
    python scripts/evaluate.py --pred-out runs/pred.npz
    python scripts/occlusion_analysis.py --pred runs/pred.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoder import NJ                                        # noqa: E402
from models.metrics import pck_hits, bootstrap_ci                   # noqa: E402
from common import prepare                                          # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = (("M2_argmax", "JLC"), ("M2_argmax", "F1_kNN"), ("JLC", "F1_kNN"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", default=os.path.join(HERE, "runs", "pred.npz"))
    ap.add_argument("--split", default=os.path.join(HERE, "configs", "split_official.json"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "occlusion_reproduced.json"))
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    data, idx, _ = prepare(a.split, a.cache)
    z = np.load(a.pred)
    te = idx["test"]
    if not np.array_equal(z["idx_test"], te):
        raise SystemExit("prediction file was built for a different split")
    # same condition as the main table: uncovered only
    keep = data["cov"][te] == 0
    J, V, sid = data["J_full"][te][keep], data["V"][te][keep], data["sid"][te][keep]
    suffix = "test_noTTA" if a.no_tta else "test_tta"
    arms = [k[:-len(suffix) - 1] for k in z.files if k.endswith("_" + suffix)]

    hit, per_subject = {}, {}
    for arm in arms:
        h = pck_hits(z["%s_%s" % (arm, suffix)][keep], J, V)
        hit[arm] = h
        per_subject[arm] = {}
        for s in np.unique(sid):
            m = sid == s
            vis = V[m]
            if not (~vis).any():
                continue
            per_subject[arm][int(s)] = {
                "visible_pck": float(h[m][vis].mean()),
                "lowvis_pck": float(h[m][~vis].mean()),
                "n_visible": int(vis.sum()), "n_lowvis": int((~vis).sum())}

    res = {"split": os.path.basename(a.split), "pred": os.path.basename(a.pred),
           "tta": not a.no_tta, "n_test_frames_uncovered": int(len(J)),
           "lowvis_fraction": float((~V).mean()),
           "per_subject": {k: {str(s): v for s, v in d.items()}
                           for k, d in per_subject.items()},
           "interaction": {}, "per_joint_interaction": {}}

    for x, y in PAIRS:
        keys = sorted(set(per_subject[x]) & set(per_subject[y]))
        vals = np.array([(per_subject[x][k]["lowvis_pck"] - per_subject[y][k]["lowvis_pck"])
                         - (per_subject[x][k]["visible_pck"] - per_subject[y][k]["visible_pck"])
                         for k in keys])
        mean, ci = bootstrap_ci(vals, a.n_boot, 44)
        res["interaction"]["%s-%s" % (x, y)] = {
            "I_pp": round(mean * 100, 2), "ci95_pp": [round(c * 100, 2) for c in ci],
            "n_subjects": int(len(vals)), "n_positive": int((vals > 0).sum())}

    subs = np.unique(sid)
    for c in range(NJ):
        vals = []
        for s in subs:
            m = sid == s
            vis = V[m][:, c]
            if (~vis).sum() < 3 or vis.sum() < 1:
                continue
            hx = hit["M2_argmax"][m][:, c]
            hy = hit["JLC"][m][:, c]
            vals.append((hx[~vis].mean() - hy[~vis].mean())
                        - (hx[vis].mean() - hy[vis].mean()))
        if len(vals) < 6:
            continue
        mean, ci = bootstrap_ci(np.array(vals), a.n_boot, 44)
        res["per_joint_interaction"]["j%02d" % c] = {
            "I_pp": round(mean * 100, 1), "ci95_pp": [round(v * 100, 1) for v in ci],
            "n_subjects": int(len(vals))}

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    print("== subject-level interaction (M2 vs JLC shown, low-vis minus visible) ==")
    for k, v in res["interaction"].items():
        print("  %-22s I=%+.2f pp  CI[%+.2f, %+.2f]  %d/%d"
              % (k, v["I_pp"], v["ci95_pp"][0], v["ci95_pp"][1],
                 v["n_positive"], v["n_subjects"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
