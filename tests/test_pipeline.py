"""Smoke tests on a synthetic cache: no SLP data and no trained weights needed.

These pin the defects that only appear on paths a full run takes:

* the encoder metadata was built from an undefined name, so training crashed
  *after* the checkpoint had been written and the metadata was lost;
* the JLC dry-run probe scored 32 predictions against the whole validation
  split (a shape mismatch, so ``--dry`` could not be used as a smoke test);
* ``--dry`` could still leave a checkpoint behind when the training split was
  smaller than the batch size, although it promises to write nothing;
* consumers of ``pred.npz`` compared array lengths only, so predictions built
  from a different split or a rebuilt cache could score the wrong frames.

Everything here runs on a random 6-subject cache in ``tmp_path`` in a few
seconds on CPU.

The cache carries ``N_FRM = 128`` frames per (subject, cover) on purpose: the
training index is restricted to the uncovered condition, so four training
subjects give 512 frames, which is the smallest round number that lets the real
arm batch (256) run *twice*. With 24 frames the loader was empty, the optimiser
never stepped, and a fit that trained nothing still wrote a checkpoint and a
metadata file -- which is the defect the gradient-step assertions below exist to
catch.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from models.data import (load_cache, load_split, split_indices,  # noqa: E402
                         feature_image, normalise, as_tensor, cache_fingerprint)
from models.encoder import Encoder, RAW_H, RAW_W, NJ            # noqa: E402
from common import resolve, check_pred_alignment                # noqa: E402

N_SUB, N_FRM = 6, 128
SPLIT = {"train": [1, 2, 3, 4], "val": [5], "test": [6]}


def build_cache(path):
    """A cache with the same keys, dtypes and layout as the real one."""
    rng = np.random.default_rng(0)
    rows = [(sid, cov, f) for sid in range(1, N_SUB + 1)
            for cov in (0, 1, 2) for f in range(N_FRM)]
    n = len(rows)
    xy = np.stack([rng.uniform(4, RAW_W - 5, (n, NJ)),
                   rng.uniform(4, RAW_H - 5, (n, NJ))], -1).astype(np.float32)
    vis = (rng.random((n, NJ)) > 0.1).astype(np.uint8)
    np.savez_compressed(
        path,
        P=rng.integers(0, 200, (n, RAW_H, RAW_W)).astype(np.uint8),
        J=np.where(vis[..., None] > 0, xy.astype(np.float16), np.float16(0.0)),
        J_full=xy,
        V=vis,
        sid=np.array([r[0] for r in rows], np.int16),
        cov=np.array([r[1] for r in rows], np.uint8),
        frm=np.array([r[2] for r in rows], np.uint8),
        site=np.zeros(n, np.uint8))


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    cache = str(d / "slp_cache.npz")
    split = str(d / "split_synth.json")
    build_cache(cache)
    with open(split, "w", encoding="utf-8") as f:
        json.dump(SPLIT, f)
    data = load_cache(cache)
    idx = split_indices(data, load_split(split))
    return {"dir": d, "cache": cache, "split": split, "data": data, "idx": idx}


def run(args, **kw):
    return subprocess.run([sys.executable] + args, capture_output=True, text=True,
                          cwd=str(ROOT), **kw)


# --------------------------------------------------------------- train.py ----
@pytest.mark.parametrize("arm", ["f1", "m2"])
def test_training_writes_metadata_with_the_split_name(synth, arm):
    out = synth["dir"] / ("out_" + arm)
    r = run([os.path.join(ROOT, "scripts", "train.py"), "--arm", arm, "--seed", "0",
             "--epochs", "1", "--cache", synth["cache"], "--split", synth["split"],
             "--out", str(out)])
    assert r.returncode == 0, r.stderr[-2000:]
    meta_path = out / ("meta_%s_s0.json" % arm)
    assert meta_path.exists(), r.stdout[-800:]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["split"] == "split_synth.json"
    assert meta["params"] > 300000


@pytest.mark.parametrize("arm", ["f1", "m2"])
def test_training_takes_gradient_steps_and_moves_the_weights(synth, arm):
    """A checkpoint is not evidence that the optimiser ran.

    A fit whose loader yields no batch writes the initial weights and looks
    exactly like a real one. The metadata therefore records the step count and
    the number of tensors that actually moved, and this pins both.
    """
    out = synth["dir"] / ("grad_" + arm)
    r = run([os.path.join(ROOT, "scripts", "train.py"), "--arm", arm, "--seed", "0",
             "--epochs", "1", "--cache", synth["cache"], "--split", synth["split"],
             "--out", str(out)])
    assert r.returncode == 0, r.stderr[-2000:]
    meta = json.loads((out / ("meta_%s_s0.json" % arm)).read_text(encoding="utf-8"))
    assert meta["grad_steps"] >= 1, meta
    assert meta["params_changed"] > 0, "no parameter moved during training"
    assert meta["params_changed"] <= meta["params_total"]
    assert np.isfinite(meta.get("last_epoch_loss", np.nan))

    # and the saved tensors are not the ones the module was built with
    ck = torch.load(str(out / ("enc_%s_s0.pt" % arm if arm == "f1" else
                               "mse2_m2_s0.pt")), map_location="cpu")
    enc = ck["enc"] if arm == "m2" else ck
    torch.manual_seed(0)                       # the seed train_encoder starts from
    fresh = Encoder(d=128, dj=64, multi=True, hr=False, rel=False).state_dict()
    diff = max(float((enc[k] - fresh[k]).abs().max()) for k in fresh
               if enc[k].shape == fresh[k].shape and enc[k].is_floating_point())
    assert diff > 1e-6, "the checkpoint equals its initialisation"


@pytest.mark.parametrize("arm", ["f1", "m2"])
def test_dry_run_writes_nothing(synth, arm):
    out = synth["dir"] / ("dry_" + arm)
    r = run([os.path.join(ROOT, "scripts", "train.py"), "--arm", arm, "--seed", "0",
             "--epochs", "1", "--dry", "--cache", synth["cache"],
             "--split", synth["split"], "--out", str(out)])
    assert r.returncode == 0, r.stderr[-2000:]
    assert not out.exists() or not any(out.iterdir()), "a dry run left artefacts behind"
    assert "DRY" in r.stdout


def test_jlc_dry_run_completes(synth):
    """The dry probe must score a slice of val, not 32 predictions vs 2432 frames."""
    from train import train_jlc

    out = synth["dir"] / "out_jlc"
    out.mkdir(exist_ok=True)
    for arm in ("f1", "d2", "e3"):
        for s in (0, 1):
            torch.save(Encoder(rel=(arm != "f1")).state_dict(),
                       str(out / ("enc_%s_s%d.pt" % (arm, s))))
    with open(os.path.join(ROOT, "configs", "train.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    meta = train_jlc(0, cfg, synth["data"], synth["idx"], epochs=1, dry=True,
                     out=str(out), split_name="split_synth.json")
    assert meta is None
    assert not (out / "jlc_s0.pt").exists()


# ------------------------------------------------------- prediction files ----
def fake_preds(synth, **over):
    data, idx = synth["data"], synth["idx"]
    n_va, n_te = len(idx["val"]), len(idx["test"])
    z = {"F1_kNN_test_tta": np.zeros((n_te, NJ, 2), np.float32),
         "F1_kNN_test_noTTA": np.zeros((n_te, NJ, 2), np.float32),
         "F1_kNN_val_tta": np.zeros((n_va, NJ, 2), np.float32),
         "F1_kNN_val_noTTA": np.zeros((n_va, NJ, 2), np.float32),
         "idx_val": idx["val"], "idx_test": idx["test"],
         "subject_test": data["sid"][idx["test"]], "n_frames": len(data["x"])}
    z.update(over)
    return z


def test_alignment_accepts_a_matching_file(synth):
    info = check_pred_alignment(fake_preds(synth), synth["idx"], synth["data"])
    assert info["n_test_frames"] == len(synth["idx"]["test"])


@pytest.mark.parametrize("field,value,msg", [
    ("idx_test", np.arange(4), "different test split"),
    ("n_frames", 999, "cache with"),
    ("subject_test", np.full(16, 99, np.int32), "different cache"),
])
def test_alignment_rejects_a_foreign_file(synth, field, value, msg):
    with pytest.raises(SystemExit, match=msg):
        check_pred_alignment(fake_preds(synth, **{field: value}), synth["idx"],
                             synth["data"])


def test_alignment_rejects_a_wrong_prediction_shape(synth):
    z = fake_preds(synth)
    z["F1_kNN_test_tta"] = np.zeros((7, NJ, 2), np.float32)
    with pytest.raises(SystemExit, match="shape"):
        check_pred_alignment(z, synth["idx"], synth["data"])


def test_jlc_fit_updates_the_local_net(synth):
    """The refinement arm must be trainable, not only dry-runnable.

    Before the numpy/torch fix its first validation raised ``TypeError``, and a
    dry run stopped two batches in, so nothing downstream of validation was ever
    exercised. One epoch on the synthetic cache now completes and records that
    the local net moved.
    """
    from train import train_jlc

    out = synth["dir"] / "fit_jlc"
    out.mkdir(exist_ok=True)
    for arm in ("f1", "d2", "e3"):
        for s in (0, 1):
            torch.save(Encoder(rel=(arm != "f1")).state_dict(),
                       str(out / ("enc_%s_s%d.pt" % (arm, s))))
    with open(os.path.join(ROOT, "configs", "train.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    meta = train_jlc(0, cfg, synth["data"], synth["idx"], epochs=1, dry=False,
                     out=str(out), split_name="split_synth.json")
    assert meta is not None
    assert (out / "jlc_s0.pt").exists()
    assert meta["grad_steps"] >= 1
    assert meta["params_changed"] > 0
    assert meta["val_mpjpe"] < 1e6


# --------------------------------------------------------- data identity ----
def test_cache_reports_a_digest_and_a_frame_order(synth):
    data = synth["data"]
    assert len(data["sha256"]) == 64
    assert data["frm"].shape == data["sid"].shape
    assert int(data["frm"].max()) == N_FRM - 1


def test_a_permuted_cache_is_refused(tmp_path, synth):
    """Same rows, different order: the frame indices no longer mean anything."""
    z = np.load(synth["cache"])
    perm = np.arange(len(z["sid"]))[::-1]
    np.savez_compressed(tmp_path / "perm.npz", **{k: z[k][perm] for k in z.files})
    with pytest.raises(ValueError, match="not ordered"):
        load_cache(str(tmp_path / "perm.npz"))


def test_the_digest_follows_the_content_not_the_path(tmp_path, synth):
    z = np.load(synth["cache"])
    np.savez_compressed(tmp_path / "copy.npz", **{k: z[k] for k in z.files})
    assert cache_fingerprint(str(tmp_path / "copy.npz")) == synth["data"]["sha256"]
    z2 = {k: z[k] for k in z.files}
    z2["V"] = np.zeros_like(z2["V"])
    np.savez_compressed(tmp_path / "other.npz", **z2)
    assert cache_fingerprint(str(tmp_path / "other.npz")) != synth["data"]["sha256"]


def test_alignment_rejects_a_foreign_cache_digest(synth):
    z = fake_preds(synth, cache_sha256="0" * 64)
    with pytest.raises(SystemExit, match="different cache"):
        check_pred_alignment(z, synth["idx"], synth["data"])


# -------------------------------------------------------------- plumbing ----
def test_relative_paths_resolve_against_the_repository(tmp_path):
    assert resolve("runs") == os.path.join(ROOT, "runs")
    absolute = str(tmp_path / "weights")
    assert resolve(absolute) == absolute
    assert resolve(None) is None


def test_no_tta_selects_the_no_tta_column():
    """--no-tta must change what is reported, not only what is computed."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import evaluate

    assert evaluate.selection_keys(True) == ("val_noTTA", "test_noTTA", "test_tta")
    assert evaluate.selection_keys(False) == ("val_tta", "test_tta", "test_noTTA")
