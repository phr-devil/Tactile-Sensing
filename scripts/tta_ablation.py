#!/usr/bin/env python
"""Flip-TTA ablation: which mapping is the right one, and is TTA worth it?

The mirrored view is decoded in the *library* coordinate frame, so the mapping
back to the upright frame is a modelling choice. Four combinations of
{mirror x} x {relabel joints} are scored, plus a fifth wrong variant that
permutes the query descriptor before decoding. The decision must come from
ground truth, not from priors: only one variant lands at the upright error
level, the others inflate MPJPE by a factor of 2.5-4.2.

Selection rule: TTA is switched on for an arm when it gains at least 0.2 PCKh
points **on the validation split**. The test split is reported once and never
used to revisit the choice.

Usage
-----
    python scripts/tta_ablation.py --split configs/split_official.json --weights runs
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoder import PERM                                     # noqa: E402
from models.retrieval import joint_embeddings, knn_decode, select_knn  # noqa: E402
from models.heatmap import centroids, decode_centroids               # noqa: E402
from models.jlc import refine                                        # noqa: E402
from models.tta import mirror_x, relabel, flip_tta, MIRROR_RAW, MIRROR_FEATURE  # noqa: E402
from models import metrics as M                                      # noqa: E402
from common import (prepare, resolve, rel_to_repo, load_encoder,  # noqa: E402
                    load_soft_argmax, load_local, load_json)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ("00", "10_mirror", "01_relabel", "11_mirror_relabel", "query_perm")


def maps_for(pred_flip, mirror_c):
    """The four coordinate mappings of a mirrored prediction."""
    return {"00": pred_flip,
            "10_mirror": mirror_x(pred_flip, mirror_c),
            "01_relabel": relabel(pred_flip),
            "11_mirror_relabel": relabel(mirror_x(pred_flip, mirror_c))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default=os.path.join(HERE, "configs", "split_official.json"),
                    help="split to score; use configs/split_dev.json for the internal "
                         "one (the frozen results/tta_ablation.json is the official split)")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--weights", default=os.path.join(HERE, "runs"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-gain-pp", type=float, default=0.2)
    a = ap.parse_args()

    cfg = load_json(os.path.join(HERE, "configs", "eval.json"))
    weights = resolve(a.weights)
    data, idx, xt = prepare(resolve(a.split), a.cache)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    J, Jf, V, cov = data["J"], data["J_full"], data["V"], data["cov"]
    sel = {"val": cov[va] == 0, "test": cov[te] == 0}
    res = {"split": os.path.basename(a.split), "weights": rel_to_repo(weights),
           "decision_rule": "TTA on if the validation PCKh gain is >= %.1f pp" % a.min_gain_pp,
           "variants": list(VARIANTS)}

    def score(pred, ix, which):
        return M.evaluate(pred[sel[which]], Jf[ix][sel[which]], V[ix][sel[which]])

    tables = {}

    # ------------------------------------------------------------ F1 retrieval
    f1 = {s: load_encoder(weights, "f1", s) for s in (0, 1)}
    lib = [joint_embeddings(n, xt, tr) for n in f1.values()]
    qv = [joint_embeddings(n, xt, va) for n in f1.values()]
    # same (k, tau) rule as scripts/evaluate.py: chosen on the uncovered
    # validation frames by visible-joint MPJPE, so the two scripts cannot drift
    kn = select_knn([e[sel["val"]] for e in qv], lib, J[tr], V[tr],
                    Jf[va][sel["val"]], V[va][sel["val"]],
                    tuple(cfg["knn_grid"]["k"]), tuple(cfg["knn_grid"]["tau"]))
    K, TAU = kn["k"], kn["tau"]
    res["knn_selection"] = {"k": K, "tau": TAU,
                            "val_mpjpe_visible": round(kn["val_mpjpe_visible"], 4)}
    print("kNN selection: k=%d tau=%.2f (val %.3f)" % (K, TAU, kn["val_mpjpe_visible"]),
          flush=True)
    for which, ix in (("val", va), ("test", te)):
        up = knn_decode([joint_embeddings(n, xt, ix) for n in f1.values()],
                        lib, J[tr], V[tr], k=K, tau=TAU)
        fl = knn_decode([joint_embeddings(n, xt, ix, flip=True) for n in f1.values()],
                        lib, J[tr], V[tr], k=K, tau=TAU)
        qp = knn_decode([joint_embeddings(n, xt, ix, flip=True)[:, PERM]
                         for n in f1.values()], lib, J[tr], V[tr], k=K, tau=TAU)
        t = {"upright": up, **maps_for(fl, MIRROR_RAW), "query_perm": qp}
        t["tta"] = flip_tta(up, fl, MIRROR_RAW)
        tables["F1_kNN|" + which] = t

    # -------------------------------------------------------------- M2 readout
    m2 = {s: load_soft_argmax(weights, s) for s in (0, 1)}
    for which, ix in (("val", va), ("test", te)):
        up = decode_centroids(np.mean([centroids(n, xt, ix) for n in m2.values()], 0))
        fl = decode_centroids(np.mean([centroids(n, xt, ix, flip=True)
                                       for n in m2.values()], 0))
        t = {"upright": up, **maps_for(fl, MIRROR_FEATURE)}
        t["tta"] = flip_tta(up, fl, MIRROR_FEATURE)
        tables["M2_argmax|" + which] = t

    # --------------------------------------------------------------------- JLC
    j = cfg["jlc"]
    base = [(b, s) for b in j["base"] for s in (0, 1)]
    nets = {k: load_encoder(weights, *k) for k in base}
    blib = [joint_embeddings(n, xt, tr) for n in nets.values()]
    mu, sd = data["raw"][tr].mean(), data["raw"][tr].std() + 1e-6
    pn = (data["raw"] - mu) / sd
    pn_f = pn[:, :, ::-1].copy()
    ctx = F.interpolate(torch.from_numpy(pn)[:, None], size=(j["crop"], j["crop"]),
                        mode="bilinear", align_corners=False).squeeze(1).numpy()
    ctx_f = F.interpolate(torch.from_numpy(pn_f)[:, None], size=(j["crop"], j["crop"]),
                          mode="bilinear", align_corners=False).squeeze(1).numpy()
    for which, ix in (("val", va), ("test", te)):
        ups, fls = [], []
        for s in (0, 1):
            net = load_local(weights, s)
            b_up = knn_decode([joint_embeddings(n, xt, ix) for n in nets.values()],
                              blib, J[tr], V[tr], k=j["k"], tau=j["tau"])
            b_fl = knn_decode([joint_embeddings(n, xt, ix, flip=True) for n in nets.values()],
                              blib, J[tr], V[tr], k=j["k"], tau=j["tau"])
            ups.append(refine(net, pn, ctx, b_up, ix, joints=tuple(j["joints"]), c=j["crop"]))
            fls.append(refine(net, pn_f, ctx_f, b_fl, ix, joints=tuple(j["joints"]), c=j["crop"]))
        up = np.mean(ups, 0)
        fl = np.mean(fls, 0)
        t = {"upright": up, **maps_for(fl, MIRROR_RAW)}
        t["tta"] = flip_tta(up, fl, MIRROR_RAW)
        tables["JLC|" + which] = t

    # ------------------------------------------------------------------ report
    mpjpe, pck, decision = {}, {}, {}
    for arm in ("F1_kNN", "M2_argmax", "JLC"):
        mpjpe[arm], pck[arm] = {}, {}
        for which, ix in (("val", va), ("test", te)):
            t = tables[arm + "|" + which]
            mpjpe[arm][which] = {k: round(score(v, ix, which)["mpjpe_all"], 3) for k, v in t.items()}
            pck[arm][which] = {k: round(score(v, ix, which)["official_pck"], 4) for k, v in t.items()}
        gain = (pck[arm]["val"]["tta"] - pck[arm]["val"]["upright"]) * 100
        decision[arm] = {"val_gain_pp": round(gain, 2),
                         "tta": "on" if gain >= a.min_gain_pp else "off",
                         "test_gain_pp": round((pck[arm]["test"]["tta"]
                                                - pck[arm]["test"]["upright"]) * 100, 2)}

    res["mpjpe_by_mapping"] = mpjpe
    res["pck_by_mapping"] = pck
    res["decision"] = decision
    out = a.out or os.path.join(HERE, "results", "tta_ablation_reproduced.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    print("== MPJPE by mapping (lower is better) ==")
    for arm in mpjpe:
        for which in ("val", "test"):
            print("  %-10s %-5s %s" % (arm, which,
                                       "  ".join("%s %.2f" % (k, v)
                                                 for k, v in mpjpe[arm][which].items())))
    print("== TTA decision ==")
    for k, v in decision.items():
        print("  %-10s val %+.2f pp -> TTA %-3s (test %+.2f pp)"
              % (k, v["val_gain_pp"], v["tta"], v["test_gain_pp"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
