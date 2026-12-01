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
from models.metrics import pck_hits, bootstrap_ci, interaction      # noqa: E402
from common import prepare, check_pred_alignment, resolve           # noqa: E402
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

    data, idx, _ = prepare(resolve(a.split), a.cache)
    split_path = resolve(a.split)
    z = np.load(resolve(a.pred))
    checked = check_pred_alignment(z, idx, data, split_path)
    te = idx["test"]
    # same condition as the main table: uncovered only
    keep = data["cov"][te] == 0
    J, V, sid = data["J_full"][te][keep], data["V"][te][keep], data["sid"][te][keep]
    suffix = "test_noTTA" if a.no_tta else "test_tta"
    arms = [k[:-len(suffix) - 1] for k in z.files if k.endswith("_" + suffix)]
    if not arms:
        raise SystemExit("%s has no *%s arrays" % (a.pred, suffix))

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
           "alignment_checked": checked,
           "lowvis_fraction": float((~V).mean()),
           "per_subject": {k: {str(s): v for s, v in d.items()}
                           for k, d in per_subject.items()},
           "interaction": {}, "per_joint_interaction": {}}

    for x, y in PAIRS:
        res["interaction"]["%s-%s" % (x, y)] = interaction(
            {s: v["lowvis_pck"] for s, v in per_subject[x].items()},
            {s: v["visible_pck"] for s, v in per_subject[x].items()},
            {s: v["lowvis_pck"] for s, v in per_subject[y].items()},
            {s: v["visible_pck"] for s, v in per_subject[y].items()},
            n_boot=a.n_boot, seed=44)

    subs = np.unique(sid)
    # Per-stratum paired differences. The interaction above says "arm A loses less
    # where joints are invisible"; it does not by itself support the stronger
    # sentence "the ranking of the arms flips". That needs an interval on the
    # difference *within* each stratum, which is what this block adds.
    for x, y in PAIRS:
        for stratum, field in (("visible", "visible_pck"), ("lowvis", "lowvis_pck")):
            keys = sorted(set(per_subject[x]) & set(per_subject[y]))
            dif = np.array([per_subject[x][s][field] - per_subject[y][s][field]
                            for s in keys])
            if len(dif) < 3:
                continue
            mean, ci = bootstrap_ci(dif, a.n_boot, 44)
            res.setdefault("stratum_paired", {})["%s-%s@%s" % (x, y, stratum)] = {
                "delta_pp": round(float(mean) * 100, 2),
                "ci95_pp": [round(float(v) * 100, 2) for v in ci],
                "n_positive": int((dif > 0).sum()), "n": int(len(dif))}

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
