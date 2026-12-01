"""Reproduce the archived main table from saved predictions.

Requires ``runs/pred.npz`` (written by ``scripts/evaluate.py --pred-out``) and
``results/main_table.json``. Skipped when either is missing, so the unit tests
stay runnable without the dataset.

    python scripts/evaluate.py --pred-out runs/pred.npz
    pytest tests/test_reproduce.py -q
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from models.metrics import evaluate, pck_hits, per_subject, paired_bootstrap  # noqa: E402
from common import check_pred_alignment                              # noqa: E402

PRED = os.environ.get("TACTILE_PRED", os.path.join(ROOT, "runs", "pred.npz"))
REF = os.path.join(ROOT, "results", "main_table.json")
CACHE = os.environ.get("TACTILE_CACHE", os.path.join(ROOT, "data", "slp_cache.npz"))


@pytest.fixture(scope="module")
def loaded():
    if not (os.path.exists(PRED) and os.path.exists(REF) and os.path.exists(CACHE)):
        pytest.skip("predictions, reference table or cache not present")
    from models.data import load_cache, load_split, split_indices
    data = load_cache(CACHE)
    idx = split_indices(data, load_split(os.path.join(ROOT, "configs",
                                                      "split_official.json")))
    with open(REF, encoding="utf-8") as f:
        ref = json.load(f)
    z = np.load(PRED)
    check_pred_alignment(z, idx, data)
    return z, data, idx, ref


def test_table_matches(loaded):
    z, data, idx, ref = loaded
    te = idx["test"]
    sel = data["cov"][te] == 0
    for arm, row in ref["table"].items():
        for key in ("test_tta", "test_noTTA"):
            pred = z["%s_%s" % (arm, key)][sel]
            got = evaluate(pred, data["J_full"][te][sel], data["V"][te][sel])
            assert got["official_pck"] == pytest.approx(row[key]["official_pck"], abs=1e-3)
            assert got["mpjpe_all"] == pytest.approx(row[key]["mpjpe_all"], abs=1e-3)


def test_subject_level_matches(loaded):
    z, data, idx, ref = loaded
    te = idx["test"]
    sel = data["cov"][te] == 0
    for arm, want in ref["subject_level_test"].items():
        got = per_subject(z["%s_test_tta" % arm], data["J_full"][te], data["V"][te],
                          data["sid"][te], mask=sel)
        for s, v in want.items():
            assert got[int(s)] == pytest.approx(v, abs=1e-3)


def test_paired_interval_matches(loaded):
    z, data, idx, ref = loaded
    te = idx["test"]
    sel = data["cov"][te] == 0
    scores = {arm: per_subject(z["%s_test_tta" % arm], data["J_full"][te], data["V"][te],
                               data["sid"][te], mask=sel)
              for arm in ref["subject_level_test"]}
    got = paired_bootstrap(scores["JLC"], scores["M2_argmax"], 4000, 11)
    want = ref["paired_bootstrap"]["JLC-M2_argmax"]
    assert got["mean_delta_pp"] == pytest.approx(want["mean_delta_pp"], abs=0.01)
    assert got["ci95_pp"][0] == pytest.approx(want["ci95_pp"][0], abs=0.01)
    assert got["n_positive"] == want["n_positive"]
