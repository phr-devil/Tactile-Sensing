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
    python scripts/evaluate.py --out results/main_table.json
    python scripts/evaluate.py --pred-out runs/pred.npz --timing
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
from models.retrieval import joint_embeddings, knn_decode, select_knn  # noqa: E402
from models.heatmap import centroids, decode_centroids                  # noqa: E402
from models.jlc import refine                                           # noqa: E402
from models.tta import flip_tta, MIRROR_RAW, MIRROR_FEATURE             # noqa: E402
from models import metrics as M                                         # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, "configs", "eval.json")

from common import (device, load_encoder, load_soft_argmax, load_local,  # noqa: E402
                    prepare, resolve, rel_to_repo, file_sha256)


TIMING_FRAMES = 32      # one call in the batched regime == one streaming sequence
TIMING_REPEAT = 5       # one number for every regime and every arm


def _time(fn, repeat, warmup=2):
    """Per-call wall-clock milliseconds, one sample per repeat, device synced."""
    dev = device()
    with torch.no_grad():
        for _ in range(warmup):
            fn()                                    # allocators, cuDNN, caches
        if dev == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(repeat):
            t = time.perf_counter()
            fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t) * 1000.0)
    return samples


def _per_frame(fn, frames, repeat, batched):
    """Per-frame milliseconds as median/min/max over repeats.

    A single timing sample of a sub-millisecond call is not reproducible on a
    shared machine, so the median is reported together with the spread instead
    of a bare mean. ``repeat`` is the same for every arm, both regimes and the
    component decomposition, so the columns are comparable.
    """
    if batched:
        samples = _time(lambda: fn(frames), repeat)
    else:
        samples = _time(lambda: [fn(frames[i:i + 1]) for i in range(len(frames))], repeat)
    per = np.array(samples) / len(frames)
    return {"median": round(float(np.median(per)), 3),
            "min": round(float(per.min()), 3),
            "max": round(float(per.max()), 3)}


def measure_timing(xt, te, tr, weights, f1, m2, base_nets, e_lib, b_lib, b_pred,
                   J, V, pn, ctx, pn_f, ctx_f, joints, crop, K, TAU, jk, jtau,
                   n_frames=TIMING_FRAMES, repeat=TIMING_REPEAT):
    """Measure per-frame latency of each arm as it is actually evaluated.

    "End to end" means: frame indices in, **final fused coordinates out**, with
    everything the reported numbers use -- both seeds, the six JLC base encoders,
    and for the ``tta_on`` column the mirrored view *and the fusion step*
    (mirror + relabel + average). Timing only the two forward passes without the
    fusion would undercount the TTA column by the arithmetic it adds, so the
    fused output of the same expression used in ``main`` is what is timed.
    Cache loading is excluded.

    Two regimes are reported because they answer different questions:

    ``streaming``  one frame at a time, which is how a bedside monitor would run;
    ``batched``    the same ``n_frames`` in one call, i.e. throughput per frame.

    Both use the same number of repeats, so the columns and the component
    decomposition are comparable with each other.
    """
    dev = device()
    frames = te[:n_frames]
    l0, l1 = load_local(weights, 0), load_local(weights, 1)
    jl = tuple(joints)

    def m2_view(xi, flip):
        return decode_centroids(np.mean([centroids(n, xt, xi, flip=flip)
                                        for n in m2.values()], 0))

    def f1_view(xi, flip):
        q = [joint_embeddings(n, xt, xi, flip=flip) for n in f1.values()]
        return knn_decode(q, e_lib, J[tr], V[tr], k=K, tau=TAU)

    def jlc_view(xi, flip):
        field, context = (pn_f, ctx_f) if flip else (pn, ctx)
        q = [joint_embeddings(n, xt, xi, flip=flip) for n in base_nets.values()]
        ctr = knn_decode(q, b_lib, J[tr], V[tr], k=jk, tau=jtau)
        return np.mean([refine(net, field, context, ctr, xi, joints=jl, c=crop)
                        for net in (l0, l1)], 0)

    views = {"M2_argmax": (m2_view, MIRROR_FEATURE),
             "F1_kNN": (f1_view, MIRROR_RAW),
             "JLC": (jlc_view, MIRROR_RAW)}

    def off(name):
        view, _ = views[name]
        return lambda xi: view(xi, False)

    def on(name):
        view, mc = views[name]
        # the fused output, exactly as reported: 0.5 * (upright + relabel(mirror))
        return lambda xi: flip_tta(view(xi, False), view(xi, True), mc)

    measured = {}
    for name in views:
        measured[name] = {
            "streaming_tta_off": _per_frame(off(name), frames, repeat, False),
            "streaming_tta_on": _per_frame(on(name), frames, repeat, False),
            "batched_tta_off": _per_frame(off(name), frames, repeat, True),
            "batched_tta_on": _per_frame(on(name), frames, repeat, True),
        }

    # coarser decomposition, kept for comparison with the earlier report
    enc_d = _per_frame(lambda xi: f1[0](xt[xi].to(dev)), frames, repeat, False)
    ret_d = _per_frame(lambda xi: knn_decode([joint_embeddings(f1[0], xt, xi)],
                                             [e_lib[0]], J[tr], V[tr], k=K, tau=TAU),
                       frames, repeat, False)
    loc_d = _per_frame(lambda xi: refine(l0, pn, ctx, b_pred[:len(xi)], xi,
                                         joints=jl, c=crop), frames, repeat, False)
    enc, ret, loc = enc_d["median"], ret_d["median"] - enc_d["median"], loc_d["median"]
    est = {"M2_argmax": enc, "F1_kNN": enc + ret, "JLC": 6 * enc + ret + loc}

    return {
        "device": dev,
        "n_frames": int(n_frames), "repeat": int(repeat),
        "warmup": 2,
        "tta_fusion_included": True,
        "note": "per frame; cache loading excluded; device synchronised; 'streaming' = "
                "one frame per call, 'batched' = all frames in one call; the tta_on "
                "column times the fused output (both views, mirror + relabel + average); "
                "median[min,max] over the same number of repeats everywhere",
        "measured_ms_per_frame": measured,
        "components_ms_per_frame": {"encoder_one_seed": enc_d,
                                    "encoder_plus_retrieval_one_seed": ret_d,
                                    "local_net_one_seed": loc_d},
        "estimated_ms_per_frame": {k: round(v, 3) for k, v in est.items()},
        "estimated_note": "streaming, encoder + one retrieval pass + one local net, "
                          "single seed, no TTA and no x6 retrieval; this is the coarser "
                          "decomposition used by earlier versions and is *not* the "
                          "reported latency",
    }


def selection_keys(no_tta):
    """Which table columns the reported statistics use, and which is shown for
    reference.

    ``--no-tta`` used to change the statistics but not the printed headline, so
    the table could show TTA numbers under a "TTA off" heading. Both the print
    and the per-joint / per-subject / paired sections now go through this.
    """
    if no_tta:
        return "val_noTTA", "test_noTTA", "test_tta"
    return "val_tta", "test_tta", "test_noTTA"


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

    with open(resolve(a.config), encoding="utf-8") as f:
        cfg = json.load(f)
    split_path = resolve(a.split or cfg["split"])
    cache = a.cache or default_cache()
    weights = resolve(a.weights or cfg["weights"])
    out = resolve(a.out or os.path.join(HERE, "results", "eval_reproduced.json"))
    sel_v_key, sel_t_key, other_t_key = selection_keys(a.no_tta)
    t0 = time.time()

    data, idx, xt = prepare(split_path, cache)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    J, Jf, V, sid, cov = data["J"], data["J_full"], data["V"], data["sid"], data["cov"]
    sel_v, sel_t = cov[va] == 0, cov[te] == 0

    res = {"config": {"split": rel_to_repo(split_path), "weights": rel_to_repo(weights),
                      "cache": os.path.basename(cache),
                      "cache_sha256": data["sha256"],
                      "split_sha256": file_sha256(split_path),
                      "tta": not a.no_tta},
           "selected": {"val": sel_v_key, "test": sel_t_key},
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

    # (k, tau) are chosen on the uncovered validation frames only, by
    # visible-joint frame-macro MPJPE; the test split never takes part.
    sel = select_knn([e[sel_v] for e in e_va], e_tr, J[tr], V[tr],
                     Jf[va][sel_v], V[va][sel_v],
                     tuple(cfg["knn_grid"]["k"]), tuple(cfg["knn_grid"]["tau"]))
    K, TAU = sel["k"], sel["tau"]
    res["knn_selection"] = {"k": K, "tau": TAU,
                            "val_mpjpe_visible": round(sel["val_mpjpe_visible"], 4),
                            "grid_k": sel["grid_k"], "grid_tau": sel["grid_tau"]}
    print("kNN selection: k=%d tau=%.2f (val %.3f)" % (K, TAU, sel["val_mpjpe_visible"]),
          flush=True)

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
        pred = d[sel_t_key]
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
        res["timing"] = measure_timing(
            xt, te, tr, weights, f1, m2, base_nets, e_tr, b_tr, bt0,
            J, V, pn, ctx, pn_f, ctx_f, j["joints"], crop, K, TAU, j["k"], j["tau"])

    res["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    if a.pred_out:
        np.savez_compressed(
            a.pred_out,
            **{("%s_%s" % (n, k)): d[k] for n, d in arms.items()
               for k in ("val_noTTA", "test_noTTA", "val_tta", "test_tta")},
            idx_val=va, idx_test=te, subject_val=sid[va], subject_test=sid[te],
            n_frames=len(data["x"]), split=os.path.basename(split_path),
            cache=os.path.basename(cache), tta=not a.no_tta,
            cache_sha256=data["sha256"], split_sha256=file_sha256(split_path))


    print("\n== main table (uncovered, TTA %s) ==" % ("off" if a.no_tta else "on"))
    for n, v in table.items():
        print("  %-10s val PCKh %.4f  test PCKh %.4f  MPJPE %.3f  (TTA %s: %.4f / %.3f)"
              % (n, v[sel_v_key]["official_pck"], v[sel_t_key]["official_pck"],
                 v[sel_t_key]["mpjpe_all"], "on" if a.no_tta else "off",
                 v[other_t_key]["official_pck"], v[other_t_key]["mpjpe_all"]))
    print("  (statistics below use %s)" % sel_t_key)
    print("== paired, subject level ==")
    for k, v in res["paired_bootstrap"].items():
        print("  %-22s %+.2f pp  CI[%+.2f, %+.2f]  %d/%d"
              % (k, v["mean_delta_pp"], v["ci95_pp"][0], v["ci95_pp"][1],
                 v["n_positive"], v["n"]))
    print("wrote %s  (%.0fs)" % (out, res["wall_s"]))


if __name__ == "__main__":
    main()
