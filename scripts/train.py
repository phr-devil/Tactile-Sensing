#!/usr/bin/env python
"""Train one arm. Faithful port of the research training code.

Arms
----
f1   ranking objective, flip+shift augmentation          (reference encoder)
d2   f1 + bone-displacement branch + limb attention term, batch 256
e3   f1 + bone-displacement branch, batch 128, *without* the limb attention term
r1n  ranking objective, flip-only augmentation           (2x2 control)
m2   soft-argmax coordinate regression                   (heatmap encoder)
jlc  local refinement on top of the six f1/d2/e3 encoders

Note that ``e3`` is not "``d2`` at batch 128": the auxiliary limb-attention
term is applied to ``d2`` only (``if arm == "D2":`` in the research code), so
the two arms differ in the batch size *and* in that term. The difference is
kept exactly as it was trained; see README, "What each arm actually changes".

The pipeline used in the paper is ten fits: ``f1 d2 e3 m2 jlc`` x ``0 1``.

Usage
-----
    python scripts/train.py --arm f1 --seed 0
    python scripts/train.py --arm jlc --seed 0          # needs the six base encoders
    python scripts/train.py --arm m2 --seed 0 --epochs 2 --dry
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data import (load_cache, feature_image, normalise, as_tensor,  # noqa: E402
                         load_split, split_indices, default_cache, describe)
from models.encoder import (Encoder, NJ, PAR, SEG_J, LIMB,  # noqa: E402
                            augment, augment_no_shift, joint_distance, rank_nce)
from models.jlc import LocalNet, extract_crops                          # noqa: E402
from models.retrieval import knn_decode, joint_embeddings               # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(HERE, "configs", "train.json")


def load_cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        return json.load(f)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def prepare(split_path, cache_path):
    data = load_cache(cache_path)
    split = load_split(split_path)
    idx = split_indices(data, split)
    x = feature_image(data["x"])
    xn, stats = normalise(x, idx["train"])
    return data, idx, as_tensor(xn), stats


# --------------------------------------------------------- gradient accounting
def _param_snapshot(*mods):
    """Copy of every parameter, so a fit can report what it actually changed.

    A checkpoint existing is not evidence that the optimiser ran: a fit with an
    empty data loader writes the initial weights and would look identical. The
    metadata therefore records how many steps were taken and how many tensors
    moved, which is what the smoke tests assert.
    """
    return {(i, k): v.detach().clone() for i, m in enumerate(mods)
            for k, v in m.named_parameters()}


def _params_changed(snap, *mods):
    return sum(1 for i, m in enumerate(mods) for k, v in m.named_parameters()
               if not torch.equal(snap[(i, k)], v.detach()))


def _total_params(*mods):
    return sum(p.numel() for m in mods for p in m.parameters())


# ------------------------------------------------------------------- encoders
def train_encoder(arm, seed, cfg, data, idx, xt, epochs, dry=False, out="runs",
                  split_name="split_official.json"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    a = cfg["arms"][arm]
    dev = device()
    tr, va, te = idx["train"], idx["val"], idx["test"]
    rel = bool(a["rel"])
    batch = int(a["batch"])
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=rel).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    init = _param_snapshot(net)
    print("arm=%s seed=%d rel=%s batch=%d train=%d val=%d test=%d params=%d dev=%s"
          % (arm, seed, rel, batch, len(tr), len(va), len(te), npar, dev), flush=True)

    jp = torch.from_numpy(data["J"][:, :, :] / 2.0).float()
    vt = torch.from_numpy(data["V"].astype(np.float32))
    aug = augment if a["aug"] == "shift" else augment_no_shift

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = max(1, len(tr) // batch) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps,
                                              pct_start=cfg["onecycle_pct_start"])
    it, t0 = 0, time.time()
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            b = perm[i:i + batch]
            xb, jb, vb = aug(xt[b].to(dev), jp[b].to(dev), vt[b].to(dev))
            z, e, ac, u = net(xb)
            dg = joint_distance(jb).mean(-1).detach()
            okg = (vb[:, None, :] * vb[None, :, :]).sum(-1) >= 5
            loss = rank_nce(z, dg, okg, tau=0.07, q=0.08)
            dj = joint_distance(jb).detach()
            lj = 0.0
            for j in range(NJ):
                okj = okg & (vb[:, None, j] * vb[None, :, j] > 0)
                lj = lj + rank_nce(e[:, j], dj[:, :, j], okj, tau=0.07, q=0.10)
            loss = loss + lj / NJ
            if rel:
                dr = 0.0
                for j in SEG_J:
                    dr = dr + torch.linalg.norm(
                        (jb[:, None, j] - jb[:, None, PAR[j]])
                        - (jb[None, :, j] - jb[None, :, PAR[j]]), dim=-1)
                dr = (dr / len(SEG_J)).detach()
                okr = okg & (vb[:, None, 12] * vb[None, :, 12] > 0)
                lr_, cr = 0.0, 0
                for j in SEG_J:
                    lr_ = lr_ + rank_nce(u[:, j], dr, okr, tau=0.10, q=0.15)
                    cr += 1
                loss = loss + 0.60 * lr_ / cr
            if arm == "d2":
                # weak supervision that pulls the attention centroid of the four
                # extremities towards the true joint, so the bone branch has a
                # trustworthy input at inference time. Deliberately *not* applied
                # to e3: that arm was trained without it, and adding it here would
                # change the arm that the JLC ensemble depends on.
                sc = torch.tensor([5.0 / 41.0, 11.0 / 95.0], device=dev)
                tgt = jb[:, LIMB] * sc
                la = (torch.linalg.norm(ac[:, LIMB] - tgt, dim=-1)
                      * vb[:, LIMB]).sum() / vb[:, LIMB].sum().clamp(min=1)
                loss = loss + 0.10 * la
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            sch.step()
            tot += float(loss.detach())
            nb += 1
            it += 1
            if dry and it >= 4:
                break
        if dry and it >= 4:
            print("DRY OK loss %.4f" % (tot / max(nb, 1)), flush=True)
            return None
        if ep % 20 == 0 or ep == epochs - 1:
            print("  ep%03d loss %.4f  %.0fs" % (ep, tot / max(nb, 1), time.time() - t0),
                  flush=True)

    if dry:
        # fewer than four batches fitted (train split smaller than the batch):
        # --dry must never leave a checkpoint behind, so stop before saving
        print("DRY: only %d batch(es) fitted, nothing written" % it, flush=True)
        return None

    net.eval()
    os.makedirs(out, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(out, "enc_%s_s%d.pt" % (arm, seed)))
    meta = {"arm": arm, "seed": seed, "epochs": epochs, "batch": batch, "params": npar,
            "rel": rel, "aug": a["aug"], "wall_s": round(time.time() - t0, 1),
            "split": split_name, "inference": "eval",
            "selection": "last_epoch",
            "grad_steps": it, "params_changed": _params_changed(init, net),
            "params_total": _total_params(net), "last_epoch_loss": round(tot / max(nb, 1), 4)}
    with open(os.path.join(out, "meta_%s_s%d.json" % (arm, seed)), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("DONE %s s%d wall %.0fs" % (arm, seed, meta["wall_s"]), flush=True)
    return meta


# ------------------------------------------------------------------------- m2
def train_soft_argmax(seed, cfg, data, idx, xt, epochs, dry=False, out="runs",
                      split_name="split_official.json"):
    """Soft-argmax arm: the attention centroid *is* the prediction."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    tr, va, te = idx["train"], idx["val"], idx["test"]
    batch = int(cfg["arms"]["m2"]["batch"])
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=False).to(dev)
    head_e = nn.Linear(64, 2).to(dev)
    head_z = nn.Linear(128, NJ * 2).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    init = _param_snapshot(net, head_e, head_z)
    print("arm=m2 seed=%d train=%d params=%d dev=%s" % (seed, len(tr), npar, dev), flush=True)

    jp = torch.from_numpy(data["J"] / 2.0).float()
    vt = torch.from_numpy(data["V"].astype(np.float32))
    params = list(net.parameters()) + list(head_e.parameters()) + list(head_z.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = max(1, len(tr) // batch) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps,
                                              pct_start=cfg["onecycle_pct_start"])
    sx, sy = 41.0 / 5.0, 95.0 / 11.0          # feature grid -> pool grid
    it, t0 = 0, time.time()
    for ep in range(epochs):
        net.train(); head_e.train(); head_z.train()
        perm = np.random.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            b = perm[i:i + batch]
            xb, jb, vb = augment_no_shift(xt[b].to(dev), jp[b].to(dev), vt[b].to(dev))
            z, e, ac, _ = net(xb)
            vj = vb[..., None]
            tgt = torch.stack([ac[..., 0] * sx, ac[..., 1] * sy], -1)
            l_ac = (((tgt - jb) ** 2) * vj).sum() / vj.sum().clamp(min=1)
            l_e = (((head_e(e) - jb) ** 2) * vj).sum() / vj.sum().clamp(min=1)
            l_z = (((head_z(z).reshape(-1, NJ, 2) - jb) ** 2) * vj).sum() / \
                vj.sum().clamp(min=1)
            loss = l_ac + 0.5 * l_e + 0.25 * l_z
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["clip"])
            opt.step()
            sch.step()
            tot += float(loss.detach())
            nb += 1
            it += 1
            if dry and it >= 4:
                break
        if dry and it >= 4:
            print("DRY OK loss %.4f" % (tot / max(nb, 1)), flush=True)
            return None
        if ep % 20 == 0 or ep == epochs - 1:
            print("  ep%03d loss %.4f  %.0fs" % (ep, tot / max(nb, 1), time.time() - t0),
                  flush=True)

    if dry:
        # fewer than four batches fitted (train split smaller than the batch):
        # --dry must never leave a checkpoint behind, so stop before saving
        print("DRY: only %d batch(es) fitted, nothing written" % it, flush=True)
        return None

    net.eval()
    os.makedirs(out, exist_ok=True)
    torch.save({"enc": net.state_dict(), "head_e": head_e.state_dict(),
                "head_z": head_z.state_dict()}, os.path.join(out, "mse2_m2_s%d.pt" % seed))
    meta = {"arm": "m2", "seed": seed, "epochs": epochs, "batch": batch, "params": npar,
            "loss": "soft_argmax + 0.5*linear_e + 0.25*linear_z", "split": split_name,
            "wall_s": round(time.time() - t0, 1), "inference": "eval",
            "selection": "last_epoch",
            "grad_steps": it, "params_changed": _params_changed(init, net, head_e, head_z),
            "params_total": _total_params(net, head_e, head_z),
            "last_epoch_loss": round(tot / max(nb, 1), 4)}
    with open(os.path.join(out, "meta_m2_s%d.json" % seed), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("DONE m2 s%d wall %.0fs" % (seed, meta["wall_s"]), flush=True)
    return meta


# ------------------------------------------------------------------------ jlc
def train_jlc(seed, cfg, data, idx, epochs, dry=False, out="runs",
              split_name="split_official.json"):
    """Local refinement. The base prediction comes from the six frozen encoders.

    Fitting budget: this is one fit, but the arm depends end-to-end on six
    earlier encoder fits (f1/d2/e3 x 2 seeds) -- seven in total.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    a = cfg["arms"]["jlc"]
    tr, va, te = idx["train"], idx["val"], idx["test"]
    crop = int(a["crop"])
    joints = tuple(a["joints"])

    # normalised full field at native resolution (input to the refinement crops)
    mu, sd = data["raw"][tr].mean(), data["raw"][tr].std() + 1e-6
    pn = (data["raw"] - mu) / sd
    gsm = F.interpolate(torch.from_numpy(pn)[:, None], size=(crop, crop), mode="bilinear",
                        align_corners=False).squeeze(1).numpy()

    # ---- base predictions from the six encoders
    x = feature_image(data["x"])
    xn, _ = normalise(x, tr)
    xt = as_tensor(xn)
    nets = {}
    for base in a["base"]:
        for s in a["seeds"]:
            p = os.path.join(out, "enc_%s_s%d.pt" % (base, s))
            if not os.path.exists(p):
                raise SystemExit("missing base encoder %s -- train %s seed %d first"
                                 % (p, base, s))
            net = Encoder(d=128, dj=64, multi=True, hr=False,
                          rel=bool(cfg["arms"][base]["rel"]))
            net.load_state_dict(torch.load(p, map_location="cpu"))
            net.to(dev).eval()
            nets[(base, s)] = net

    def emb(net, ix):
        return joint_embeddings(net, xt, ix)

    keys = list(nets)
    lib_e = [emb(nets[k], tr) for k in keys]
    qv_e = [emb(nets[k], va) for k in keys]
    qt_e = [emb(nets[k], te) for k in keys]
    bv = knn_decode(qv_e, lib_e, data["J"][tr], data["V"][tr], k=a["k"], tau=a["tau"])
    bt = knn_decode(qt_e, lib_e, data["J"][tr], data["V"][tr], k=a["k"], tau=a["tau"])

    # training window centres: leave-one-subject-out, so that the centre error
    # distribution matches inference (a library frame is never its own neighbour)
    btr = np.zeros((len(tr), NJ, 2), dtype=np.float32)
    sid_tr = data["sid"][tr]
    tr_e = [emb(nets[k], tr) for k in keys]
    for s in np.unique(sid_tr):
        q = np.where(sid_tr == s)[0]
        keep = np.where(sid_tr != s)[0]
        btr[q] = knn_decode([e[q] for e in tr_e], [e[keep] for e in tr_e],
                            data["J"][tr][keep], data["V"][tr][keep],
                            k=a["k"], tau=a["tau"])

    pos_in_tr = np.repeat(np.arange(len(tr)), len(joints))
    frame_of = tr[pos_in_tr]
    joint_of = np.tile(np.array(joints), len(tr))
    ok = data["V"][frame_of, joint_of]
    frame_of, joint_of, pos_in_tr = frame_of[ok], joint_of[ok], pos_in_tr[ok]
    ctr0 = btr[pos_in_tr, joint_of]

    net = LocalNet(nch=4).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    init = _param_snapshot(net)
    print("jlc seed=%d params=%d samples=%d (frames %d x joints %d)"
          % (seed, npar, len(frame_of), len(tr), len(joints)), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a["lr"], weight_decay=a["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # numpy, not a tensor: the validation metric below is plain numpy, and mixing
    # the two raised TypeError on the first validation epoch
    jt = data["J"].astype(np.float32)

    def refine_split(ctr, ix):
        net.eval()
        out_pred = ctr.copy()
        for j in joints:
            xb, org = extract_crops(pn, ctr[:, j], ix, crop)
            xb[:, :, :, 3] = gsm[ix]
            res = []
            with torch.no_grad():
                for i in range(0, len(ix), 128):
                    t = torch.from_numpy(xb[i:i + 128].transpose(0, 3, 1, 2)).to(dev)
                    jid = F.one_hot(torch.full((len(t),), int(j), device=dev), NJ).float()
                    res.append(net(t, jid).cpu().numpy())
            out_pred[:, j] = np.concatenate(res, 0) + org
        return out_pred

    def val_mpjpe(pred, ix=va):
        # visible-joint frame-macro MPJPE on the split given by ``ix``; the model
        # selection metric, so it must be the same for the dry probe and for the
        # periodic validation (the dry probe only looks at a few frames).
        d = np.linalg.norm(pred - jt[ix], axis=-1) * data["V"][ix]
        return float((d.sum(1) / np.maximum(data["V"][ix].sum(1), 1)).mean())

    best = (1e9, None, -1)
    it, t0 = 0, time.time()
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(len(frame_of))
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - 127, 128):
            b = perm[i:i + 128]
            fi, jj = frame_of[b], joint_of[b]
            ctr = ctr0[b] + np.random.randn(len(b), 2).astype(np.float32) * a["jitter"]
            xb, org = extract_crops(pn, ctr, fi, crop)
            xb[:, :, :, 3] = gsm[fi]
            y = (data["J"][fi, jj] - org).astype(np.float32)
            t = torch.from_numpy(xb.transpose(0, 3, 1, 2)).to(dev)
            yb = torch.from_numpy(y).to(dev)
            jid = F.one_hot(torch.from_numpy(jj.copy()).long(), NJ).float().to(dev)
            loss = (net(t, jid) - yb).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
            it += 1
            if dry and it >= 2:
                break
        sch.step()
        if dry and it >= 2:
            # the probe must run on a slice of the validation split *and* score
            # that same slice: scoring 32 predictions against all 2430 frames is
            # a shape mismatch, not a smoke test.
            nv = min(32, len(va))
            print("DRY eval path ok, probe val %.2f"
                  % val_mpjpe(refine_split(bv[:nv], va[:nv]), va[:nv]), flush=True)
            return None
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            v = val_mpjpe(refine_split(bv, va))
            print("  ep%03d loss %.3f val %.3f (base %.3f, best %.3f) %.0fs"
                  % (ep, tot / max(nb, 1), v, val_mpjpe(bv), best[0], time.time() - t0),
                  flush=True)
            if v < best[0]:
                best = (v, {k: v_.detach().cpu().clone()
                            for k, v_ in net.state_dict().items()}, ep)

    if dry:
        print("DRY: only %d batch(es) fitted, nothing written" % it, flush=True)
        return None

    net.load_state_dict(best[1])
    os.makedirs(out, exist_ok=True)
    torch.save(best[1], os.path.join(out, "jlc_s%d.pt" % seed))
    meta = {"arm": "jlc", "seed": seed, "epochs": epochs, "best_epoch": best[2],
            "params_localnet": npar, "crop": crop, "joints": list(joints),
            "k": a["k"], "tau": a["tau"], "base": a["base"], "seeds": a["seeds"],
            "split": split_name,
            "val_mpjpe": round(best[0], 4), "base_val_mpjpe": round(val_mpjpe(bv), 4),
            "wall_s": round(time.time() - t0, 1), "inference": "eval",
            "selection": "best val MPJPE every 5 epochs",
            "grad_steps": it, "params_changed": _params_changed(init, net),
            "params_total": _total_params(net)}
    with open(os.path.join(out, "meta_jlc_s%d.json" % seed), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("DONE jlc s%d val %.3f -> %.3f wall %.0fs"
          % (seed, meta["base_val_mpjpe"], meta["val_mpjpe"], meta["wall_s"]), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True,
                    choices=("f1", "d2", "e3", "r1n", "m2", "jlc"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--split", default=os.path.join(HERE, "configs", "split_official.json"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    cfg = load_cfg()
    cache = a.cache or default_cache()
    epochs = a.epochs or (cfg["epochs_jlc"] if a.arm == "jlc" else cfg["epochs_encoder"])
    split_name = os.path.basename(a.split)
    data, idx, xt, _ = prepare(a.split, cache)
    print("split=%s %s" % (a.split, describe(data, idx)), flush=True)

    if a.arm == "m2":
        train_soft_argmax(a.seed, cfg, data, idx, xt, epochs, a.dry, a.out, split_name)
    elif a.arm == "jlc":
        train_jlc(a.seed, cfg, data, idx, epochs, a.dry, a.out, split_name)
    else:
        train_encoder(a.arm, a.seed, cfg, data, idx, xt, epochs, a.dry, a.out, split_name)


if __name__ == "__main__":
    main()
