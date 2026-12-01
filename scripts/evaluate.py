#!/usr/bin/env python
"""Score the three arms and write the main table plus the statistics.

Arms
----
F1_kNN      retrieval on two F1 encoders, k-NN over joint descriptors
M2_argmax   soft-argmax on two M2 encoders, centroid decoding
JLC         retrieval on the six f1/d2/e3 encoders, then local refinement

Every arm is evaluated twice: upright only, and with the flip-TTA of
:mod:`models.tta` that was selected on the validation split. Test frames never
take part in any choice.

Usage
-----
    python scripts/evaluate.py --weights runs --out results/reproduced.json
    python scripts/evaluate.py --timing            # also measure latency
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data import default_cache, describe                        # noqa: E402
from models.encoder import NJ                                           # noqa: E402
from models.retrieval import joint_embeddings, knn_decode               # noqa: E402
from models.heatmap import centroids, decode_centroids                  # noqa: E402
from models.jlc import refine                                           # noqa: E402
from models.tta import flip_tta, MIRROR_RAW, MIRROR_FEATURE             # noqa: E402
from models import metrics as M                                         # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, "configs", "eval.json")

from common import (device, load_encoder, load_soft_argmax, load_local,  # noqa: E402
                    prepare)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--split", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pred-out", default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--timing", action="store_true", help="measure latency (device dependent)")
    a = ap.parse_args()

    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    split_path = a.split or cfg["split"]
    cache = a.cache or default_cache()
    weights = a.weights or cfg["weights"]
    out = a.out or os.path.join(HERE, "results", "eval_reproduced.json")
    t0 = time.time()

    data, idx, xt = prepare(split_path, cache)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    J, Jf, V, sid, cov = data["J"], data["J_full"], data["V"], data["sid"], data["cov"]
    sel_v, sel_t = cov[va] == 0, cov[te] == 0

    res = {"config": {"split": split_path, "weights": weights,
                      "cache": os.path.basename(cache),
                      "tta": not a.no_tta},
           "counts": describe(data, idx),
           "split_subjects": {k: sorted(set(sid[idx[k]].tolist())) for k in ("train", "val", "test")}}
    print("split=%s %s" % (split_path, res["counts"]), flush=True)

    def score(pred, ix, sel):
        # Jf (unmasked labels) is the evaluation target; J is the training target
        return M.evaluate(pred[sel], Jf[ix][sel], V[ix][sel])

    arms = {}

    # ---------------------------------------------------------------- F1_kNN
    f1 = {s: load_encoder(weights, "f1", s) for s in (0, 1)}
    e_tr = [joint_embeddings(n, xt, tr) for n in f1.values()]
    e_va = [joint_embeddings(n, xt, va) for n in f1.values()]
    e_te = [joint_embeddings(n, xt, te) for n in f1.values()]

    def val_mpjpe(pred, ix):
        d = np.linalg.norm(pred - Jf[ix], axis=-1) * V[ix]
        return float((d.sum(1) / np.maximum(V[ix].sum(1), 1)).mean())

    best = None
    for k in cfg["knn_grid"]["k"]:
        for tau in cfg["knn_grid"]["tau"]:
            p = knn_decode(e_va, e_tr, J[tr], V[tr], k=k, tau=tau)
            s = val_mpjpe(p[sel_v], va[sel_v])
            if best is None or s < best[0]:
                best = (s, k, tau)
    _, K, TAU = best
    res["knn_selection"] = {"k": K, "tau": TAU, "val_mpjpe_visible": round(best[0], 4),
                            "grid": cfg["knn_grid"]["k"], "tau": cfg["knn_grid"]["tau"]}
    print("kNN selection: k=%d tau=%.2f (val %.3f)" % (K, TAU, best[0]), flush=True)

    pv0 = knn_decode(e_va, e_tr, J[tr], V[tr], k=K, tau=TAU)
    pt0 = knn_decode(e_te, e_tr, J[tr], V[tr], k=K, tau=TAU)
    pv1 = knn_decode([joint_embeddings(n, xt, va, flip=True) for n in f1.values()],
                     e_tr, J[tr], V[tr], k=K, tau=TAU)
    pt1 = knn_decode([joint_embeddings(n, xt, te, flip=True) for n in f1.values()],
                     e_tr, J[tr], V[tr], k=K, tau=TAU)
    arms["F1_kNN"] = {"val_noTTA": pv0, "test_noTTA": pt0,
                      "val_tta": flip_tta(pv0, pv1, MIRROR_RAW),
                      "test_tta": flip_tta(pt0, pt1, MIRROR_RAW)}

    # -------------------------------------------------------------- M2_argmax
    m2 = {s: load_soft_argmax(weights, s) for s in (0, 1)}
    cv = np.mean([centroids(n, xt, va) for n in m2.values()], 0)
    ct = np.mean([centroids(n, xt, te) for n in m2.values()], 0)
    cvf = np.mean([centroids(n, xt, va, flip=True) for n in m2.values()], 0)
    ctf = np.mean([centroids(n, xt, te, flip=True) for n in m2.values()], 0)
    pv0, pt0 = decode_centroids(cv), decode_centroids(ct)
    pv1, pt1 = decode_centroids(cvf), decode_centroids(ctf)
    arms["M2_argmax"] = {"val_noTTA": pv0, "test_noTTA": pt0,
                         "val_tta": flip_tta(pv0, pv1, MIRROR_FEATURE),
                         "test_tta": flip_tta(pt0, pt1, MIRROR_FEATURE)}

    # -------------------------------------------------------------------- JLC
    j = cfg["jlc"]
    base = [(b, s) for b in j["base"] for s in (0, 1)]
    base_nets = {}
    for (b, s) in base:
        base_nets[(b, s)] = load_encoder(weights, b, s)
    b_tr = [joint_embeddings(n, xt, tr) for n in base_nets.values()]
    bv0 = knn_decode([joint_embeddings(n, xt, va) for n in base_nets.values()],
                     b_tr, J[tr], V[tr], k=j["k"], tau=j["tau"])
    bt0 = knn_decode([joint_embeddings(n, xt, te) for n in base_nets.values()],
                     b_tr, J[tr], V[tr], k=j["k"], tau=j["tau"])
    bv1 = knn_decode([joint_embeddings(n, xt, va, flip=True) for n in base_nets.values()],
                     b_tr, J[tr], V[tr], k=j["k"], tau=j["tau"])
    bt1 = knn_decode([joint_embeddings(n, xt, te, flip=True) for n in base_nets.values()],
                     b_tr, J[tr], V[tr], k=j["k"], tau=j["tau"])

    mu, sd = data["raw"][tr].mean(), data["raw"][tr].std() + 1e-6
    pn = (data["raw"] - mu) / sd
    pn_f = pn[:, :, ::-1].copy()
    crop = j["crop"]
    ctx = F.interpolate(torch.from_numpy(pn)[:, None], size=(crop, crop), mode="bilinear",
                        align_corners=False).squeeze(1).numpy()
    ctx_f = F.interpolate(torch.from_numpy(pn_f)[:, None], size=(crop, crop), mode="bilinear",
                          align_corners=False).squeeze(1).numpy()

    v_list, t_list, vt_list, tt_list, params_jlc = [], [], [], [], 0
    for s in (0, 1):
        net = load_local(weights, s)
        params_jlc += sum(p.numel() for p in net.parameters())
        pv0 = refine(net, pn, ctx, bv0, va, joints=tuple(j["joints"]), c=crop)
        pt0 = refine(net, pn, ctx, bt0, te, joints=tuple(j["joints"]), c=crop)
        # on the mirrored field the base position is the *unmirrored* base
        # prediction: mirroring and relabelling are output-side operations only.
        qv1 = refine(net, pn_f, ctx_f, bv1, va, joints=tuple(j["joints"]), c=crop)
        qt1 = refine(net, pn_f, ctx_f, bt1, te, joints=tuple(j["joints"]), c=crop)
        v_list.append(pv0); t_list.append(pt0)
        vt_list.append(flip_tta(pv0, qv1, MIRROR_RAW))
        tt_list.append(flip_tta(pt0, qt1, MIRROR_RAW))
    arms["JLC"] = {"val_noTTA": np.mean(v_list, 0), "test_noTTA": np.mean(t_list, 0),
                   "val_tta": np.mean(vt_list, 0), "test_tta": np.mean(tt_list, 0),
                   "_params_base": sum(p.numel() for p in base_nets[base[0]].parameters()),
                   "_params_total": int(params_jlc
                                        + sum(p.numel() for n in base_nets.values()
                                              for p in n.parameters()))}
    arms["F1_kNN"]["_params_total"] = 2 * sum(p.numel() for p in f1[0].parameters())
    arms["M2_argmax"]["_params_total"] = 2 * sum(p.numel() for p in m2[0].parameters())

    # ---------------------------------------------------------------- scoring
    table, table_all = {}, {}
    for name in arms:
        d = arms[name]
        table[name] = {"val_tta": score(d["val_tta"], va, sel_v),
                       "val_noTTA": score(d["val_noTTA"], va, sel_v),
                       "test_tta": score(d["test_tta"], te, sel_t),
                       "test_noTTA": score(d["test_noTTA"], te, sel_t)}
        table_all[name] = {"test_tta": score(d["test_tta"], te, np.ones(len(te), bool)),
                           "test_noTTA": score(d["test_noTTA"], te, np.ones(len(te), bool))}
    res["table"] = table
    res["table_all_covers"] = table_all

    # ---------------------------------------------- per joint / per subject
    subs = np.unique(sid[te])
    per_j, per_s, occ = {}, {}, {}
    for name, d in arms.items():
        pred = d["test_tta"] if not a.no_tta else d["test_noTTA"]
        hit = M.pck_hits(pred, Jf[te], V[te])
        vis = V[te]
        per_j[name] = {str(c): round(float(hit[sel_t][:, c].mean()), 4) for c in range(NJ)}
        occ[name] = {"visible_pck": round(float(hit[sel_t][vis[sel_t]].mean()), 4),
                     "lowvis_pck": round(float(hit[sel_t][~vis[sel_t]].mean()), 4),
                     "n_lowvis_joint_samples": int((~vis[sel_t]).sum())}
        per_s[name] = {int(s): round(float(hit[(sid[te] == s) & sel_t].mean()), 4)
                       for s in subs if ((sid[te] == s) & sel_t).any()}
    res["per_joint_test"] = per_j
    res["occlusion_stratified"] = occ
    res["subject_level_test"] = per_s
    res["subject_spread_pp"] = {k: round((max(v.values()) - min(v.values())) * 100, 2)
                                for k, v in per_s.items()}

    nb, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    res["paired_bootstrap"] = {
        "%s-%s" % (x_, y_): M.paired_bootstrap(per_s[x_], per_s[y_], nb, seed)
        for x_, y_ in (("JLC", "M2_argmax"), ("JLC", "F1_kNN"), ("M2_argmax", "F1_kNN"))}

    # ------------------------------------------------------------------- cost
    lib_frames = len(tr)
    per_seed_bytes = lib_frames * NJ * 64 * 4
    coord_bytes = int(J[tr].nbytes + V[tr].nbytes)
    res["cost"] = {
        "M2_argmax": {"params": arms["M2_argmax"]["_params_total"],
                      "library_MB": 0.0, "library_note": "no library; decoding is parametric"},
        "F1_kNN": {"params": arms["F1_kNN"]["_params_total"],
                   "library_MB": round((2 * per_seed_bytes + coord_bytes) / 2 ** 20, 2),
                   "library_note": "2 x (3240 x 14 x 64) float32 descriptors + coordinates"},
        "JLC": {"params": arms["JLC"]["_params_total"],
                "library_MB": round((6 * per_seed_bytes + coord_bytes) / 2 ** 20, 2),
                "library_note": "6 x (3240 x 14 x 64) float32 descriptors + coordinates"},
    }

    if a.timing:
        dev = device()
        res["timing"] = {"device": dev, "note": "batch=1, excludes data loading"}
        with torch.no_grad():
            one = xt[te[:1]].to(dev)
            for _ in range(5):
                f1[0](one)
            t = time.time()
            for _ in range(50):
                f1[0](one)
            if dev == "cuda":
                torch.cuda.synchronize()
            enc_ms = (time.time() - t) / 50 * 1000
            t = time.time()
            knn_decode([joint_embeddings(f1[0], xt, te[:64])], [e_tr[0]], J[tr], V[tr], k=K, tau=TAU)
            ret_ms = (time.time() - t) / 64 * 1000
            net0 = load_local(weights, 0)
            t = time.time()
            refine(net0, pn, ctx, bt0[:64], te[:64], joints=tuple(j["joints"]), c=crop)
            loc_ms = (time.time() - t) / 64 * 1000
        res["timing"].update({
            "encoder_ms_per_frame": round(enc_ms, 3),
            "retrieval_ms_per_frame": round(ret_ms, 3),
            "localnet_ms_per_frame": round(loc_ms, 3),
            "end_to_end_ms": {"M2_argmax": round(enc_ms, 3),
                              "F1_kNN": round(enc_ms + ret_ms, 3),
                              "JLC": round(6 * enc_ms + ret_ms + loc_ms, 3)}})

    res["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    if a.pred_out:
        np.savez_compressed(
            a.pred_out,
            **{("%s_%s" % (n, k)): d[k] for n, d in arms.items()
               for k in ("val_noTTA", "test_noTTA", "val_tta", "test_tta")},
            idx_val=va, idx_test=te, subject_test=sid[te])

    print("\n== main table (uncovered, %s) ==" % ("TTA on" if not a.no_tta else "TTA off"))
    for n, v in table.items():
        print("  %-10s val PCKh %.4f  test PCKh %.4f  MPJPE %.3f  (no TTA %.4f)"
              % (n, v["val_tta"]["official_pck"], v["test_tta"]["official_pck"],
                 v["test_tta"]["mpjpe_all"], v["test_noTTA"]["official_pck"]))
    print("== paired, subject level ==")
    for k, v in res["paired_bootstrap"].items():
        print("  %-22s %+.2f pp  CI[%+.2f, %+.2f]  %d/%d"
              % (k, v["mean_delta_pp"], v["ci95_pp"][0], v["ci95_pp"][1],
                 v["n_positive"], v["n"]))
    print("wrote %s  (%.0fs)" % (out, res["wall_s"]))


if __name__ == "__main__":
    main()
