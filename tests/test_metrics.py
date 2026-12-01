"""Metric definitions: PCKh@0.5, MPJPE variants, bootstrap intervals."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.metrics import (evaluate, pck_hits, per_subject,  # noqa: E402
                            paired_bootstrap, bootstrap_ci, interaction)
from models.encoder import NJ                                # noqa: E402


def make_case(scale=10.0, offset=(4.9, 0.0)):
    """One frame where the PCKh tolerance is 0.5 * 10 = 5 grid cells."""
    gt = np.zeros((1, NJ, 2), dtype=np.float32)
    gt[0, 13] = (0.0, 0.0)          # head
    gt[0, 12] = (scale, 0.0)        # thorax
    pred = gt + np.array(offset, dtype=np.float32)
    return pred, gt, np.ones((1, NJ), dtype=bool)


def test_pckh_tolerance_is_half_the_head_thorax_length():
    pred, gt, vis = make_case(offset=(4.9, 0.0))
    assert pck_hits(pred, gt, vis).all()
    pred, gt, vis = make_case(offset=(5.1, 0.0))
    assert not pck_hits(pred, gt, vis).any()


def test_pckh_does_not_drop_low_visibility_joints():
    pred, gt, vis = make_case(offset=(0.0, 0.0))
    vis = vis.copy()
    vis[0, 6] = False
    pred[0, 6] += 20.0
    m = evaluate(pred, gt, vis)
    assert m["official_pck"] == pytest.approx(13 / 14)      # the miss is still counted
    assert m["lowvis_pck"] == pytest.approx(0.0)
    assert m["visible_pck"] == pytest.approx(1.0)
    assert m["n_lowvis_joint_samples"] == 1


def test_mpjpe_all_and_visible_differ_on_low_visibility_joints():
    pred, gt, vis = make_case(offset=(0.0, 0.0))
    vis = vis.copy()
    vis[0, 6] = False
    pred[0, 6, 0] += 20.0
    m = evaluate(pred, gt, vis)
    assert m["mpjpe_all"] == pytest.approx(20.0 / 14, abs=1e-6)
    assert m["mpjpe_visible"] == pytest.approx(0.0, abs=1e-6)


def test_per_subject_groups_frames():
    pred, gt, vis = make_case(offset=(0.0, 0.0))
    pred = np.repeat(pred, 4, 0)
    gt = np.repeat(gt, 4, 0)
    vis = np.repeat(vis, 4, 0)
    pred[2:] += 20.0
    scores = per_subject(pred, gt, vis, np.array([1, 1, 2, 2]))
    assert scores[1] == pytest.approx(1.0)
    assert scores[2] == pytest.approx(0.0)


def test_bootstrap_interval_brackets_the_mean():
    rng = np.random.default_rng(0)
    v = rng.normal(0.5, 0.1, 40)
    mean, ci = bootstrap_ci(v, 2000, 3)
    assert mean == pytest.approx(v.mean())
    assert ci[0] < mean < ci[1]


def test_paired_bootstrap_reports_direction():
    a = {i: 0.8 + 0.01 * i for i in range(12)}
    b = {i: 0.7 + 0.01 * i for i in range(12)}
    r = paired_bootstrap(a, b, 2000, 3)
    assert r["mean_delta_pp"] == pytest.approx(10.0)
    assert r["n_positive"] == 12
    assert r["ci95_pp"][0] > 0


def test_interaction_is_occ_minus_visible():
    a_occ = {i: 0.70 for i in range(10)}
    b_occ = {i: 0.60 for i in range(10)}
    a_vis = {i: 0.80 for i in range(10)}
    b_vis = {i: 0.80 for i in range(10)}
    r = interaction(a_occ, a_vis, b_occ, b_vis)
    assert r["I_pp"] == pytest.approx(10.0)
    assert r["n_positive"] == 10
