"""Every number quoted in README.md must exist in ``results/*.json``.

The repository's claim is that the prose is a view of the result files, not an
independent transcription. That only holds if something checks it: a number
typed into the README by hand drifts silently the moment a script is re-run, and
a negative result is the one most likely to be quietly softened.

This module therefore pins the arithmetic between the two. It reads only the
tracked ``results/*.json``, so it runs without the dataset or the weights, and a
failure means either the README or the frozen results changed -- in which case
the other one has to be regenerated on purpose.
"""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def main_table():
    return load("main_table.json")


@pytest.fixture(scope="module")
def tta():
    return load("tta_ablation.json")


@pytest.fixture(scope="module")
def occlusion():
    return load("occlusion_interaction.json")


@pytest.fixture(scope="module")
def matrix():
    return load("readout_matrix.json")


def close(a, b, tol=5e-3):
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------- main table ----
def test_main_table_headline(main_table):
    t = main_table["table"]
    for arm, val, test, mpjpe in (("F1_kNN", 0.7832, 0.7832, 6.933),
                                  ("M2_argmax", 0.7722, 0.7713, 6.990),
                                  ("JLC", 0.7960, 0.7943, 6.817)):
        assert close(t[arm]["val_tta"]["official_pck"], val, 5e-5), arm
        assert close(t[arm]["test_tta"]["official_pck"], test, 5e-5), arm
        assert close(t[arm]["test_tta"]["mpjpe_all"], mpjpe), arm


def test_no_tta_column(main_table):
    t = main_table["table"]
    for arm, v in (("F1_kNN", 0.7774), ("M2_argmax", 0.7574), ("JLC", 0.7907)):
        assert close(t[arm]["test_noTTA"]["official_pck"], v, 5e-5), arm


def test_all_cover_sensitivity(main_table):
    a = main_table["table_all_covers"]
    for arm, v in (("M2_argmax", 0.7735), ("F1_kNN", 0.7834), ("JLC", 0.7932)):
        assert close(a[arm]["test_tta"]["official_pck"], v, 5e-5), arm


def test_paired_intervals(main_table):
    p = main_table["paired_bootstrap"]
    assert close(p["JLC-M2_argmax"]["mean_delta_pp"], 2.30)
    assert [round(x, 2) for x in p["JLC-M2_argmax"]["ci95_pp"]] == [1.30, 3.32]
    assert (p["JLC-M2_argmax"]["n_positive"], p["JLC-M2_argmax"]["n"]) == (11, 12)
    assert close(p["JLC-F1_kNN"]["mean_delta_pp"], 1.11)
    assert [round(x, 2) for x in p["JLC-F1_kNN"]["ci95_pp"]] == [0.66, 1.53]
    assert p["JLC-F1_kNN"]["n_positive"] == 9
    assert close(p["M2_argmax-F1_kNN"]["mean_delta_pp"], -1.19)
    assert [round(x, 2) for x in p["M2_argmax-F1_kNN"]["ci95_pp"]] == [-2.42, -0.08]
    assert p["M2_argmax-F1_kNN"]["n_positive"] == 4


def test_visibility_strata(main_table):
    o = main_table["occlusion_stratified"]
    assert (round(o["F1_kNN"]["visible_pck"], 4),
            round(o["F1_kNN"]["lowvis_pck"], 4)) == (0.8192, 0.5930)
    assert (round(o["M2_argmax"]["visible_pck"], 4),
            round(o["M2_argmax"]["lowvis_pck"], 4)) == (0.7884, 0.6811)
    assert (round(o["JLC"]["visible_pck"], 4),
            round(o["JLC"]["lowvis_pck"], 4)) == (0.8274, 0.6196)
    assert o["JLC"]["n_lowvis_joint_samples"] == 1204


def test_cost_table(main_table):
    c = main_table["cost"]
    assert c["M2_argmax"]["params"] == 672940
    assert c["F1_kNN"]["params"] == 672940
    assert c["JLC"]["params"] == 2402440
    assert close(c["F1_kNN"]["library_MB"], 22.5, 0.1)
    assert close(c["JLC"]["library_MB"], 66.8, 0.1)
    assert c["M2_argmax"]["library_MB"] == 0.0


def test_latency_is_measured_not_estimated(main_table):
    tm = main_table["timing"]
    assert tm["device"] == "cuda"            # the README says which device it is
    assert tm["repeat"] == 5                 # one repeat count for every cell
    assert tm["tta_fusion_included"] is True
    m = tm["measured_ms_per_frame"]

    # The README prints one snapshot; between sessions the same measurement moves
    # by ~15%, so the agreement is checked within 30% rather than to the digit.
    doc = {"M2_argmax": (5.2, 0.16), "F1_kNN": (15.6, 1.47), "JLC": (70.1, 7.96)}
    for arm, (stream, batch) in doc.items():
        got_s = m[arm]["streaming_tta_on"]["median"]
        got_b = m[arm]["batched_tta_on"]["median"]
        assert abs(got_s - stream) / stream < 0.30, (arm, got_s)
        assert abs(got_b - batch) / batch < 0.30, (arm, got_b)

    # what the cost claim actually needs: the ordering and the ratio
    order = ("M2_argmax", "F1_kNN", "JLC")
    for regime in ("streaming_tta_on", "batched_tta_on"):
        vals = [m[a][regime]["median"] for a in order]
        assert vals == sorted(vals), (regime, vals)
    assert 8 < m["JLC"]["streaming_tta_on"]["median"] \
        / m["M2_argmax"]["streaming_tta_on"]["median"] < 20
    assert 30 < m["JLC"]["batched_tta_on"]["median"] \
        / m["M2_argmax"]["batched_tta_on"]["median"] < 80

    # the TTA column must cost more than the single view, and include the fusion
    for arm in order:
        assert m[arm]["streaming_tta_on"]["median"] > \
            1.6 * m[arm]["streaming_tta_off"]["median"]

    # the old estimate is still there, and still much smaller than the measurement
    est = tm["estimated_ms_per_frame"]
    assert est["JLC"] < m["JLC"]["streaming_tta_on"]["median"] / 4


def test_subject_spread(main_table):
    s = main_table["subject_spread_pp"]
    assert 13.0 <= min(s.values()) <= 13.7
    assert 13.0 <= max(s.values()) <= 14.0


def test_provenance_fields(main_table):
    """The JSON must say which cache and split produced it."""
    c = main_table["config"]
    assert len(c["cache_sha256"]) == 64
    assert len(c["split_sha256"]) == 64
    assert c["split"].endswith("split_official.json")


# ------------------------------------------------------------ TTA ablation ----
def test_mapping_variants(tta):
    v = tta["mpjpe_by_mapping"]["F1_kNN"]["val"]
    assert close(v["upright"], 7.66, 0.02)
    assert close(v["11_mirror_relabel"], 7.92, 0.02)
    assert close(v["01_relabel"], 30.18, 0.05)
    assert close(v["10_mirror"], 22.10, 0.05)
    assert close(v["00"], 25.19, 0.05)
    assert close(v["query_perm"], 16.94, 0.02)
    # both single-operation variants are ~3x worse; the pair is 3.4% worse
    assert 2.8 < v["01_relabel"] / v["upright"] < 4.0
    assert 2.8 < v["10_mirror"] / v["upright"] < 4.0
    assert v["11_mirror_relabel"] > v["upright"]


def test_tta_gains(tta):
    p = tta["pck_by_mapping"]
    for arm, gain in (("F1_kNN", 0.58), ("M2_argmax", 1.39), ("JLC", 0.36)):
        d = (p[arm]["test"]["tta"] - p[arm]["test"]["upright"]) * 100
        assert close(d, gain, 0.02), (arm, d)


# --------------------------------------------------------- occlusion / joint ----
def test_visibility_interaction(occlusion):
    i = occlusion["interaction"]["M2_argmax-JLC"]
    assert close(i["I_pp"], 9.51, 0.02)
    assert [round(x, 2) for x in i["ci95_pp"]] == [5.78, 13.39]
    assert (i["n_positive"], i["n_subjects"]) == (12, 12)


def test_joint_level_sign_reversal(occlusion):
    """The positive end of the reversal excludes zero; the negative end does not."""
    j = occlusion["per_joint_interaction"]
    assert close(j["j03"]["I_pp"], 36.4, 0.1)      # left hip
    assert j["j03"]["ci95_pp"][0] > 0
    assert close(j["j06"]["I_pp"], -12.8, 0.1)     # right wrist
    assert j["j06"]["ci95_pp"][0] < 0 < j["j06"]["ci95_pp"][1], \
        "the right-wrist reversal no longer straddles zero: the README must say so"


# ------------------------------------------------------------------- 2x2 ----
def test_2x2_cells_and_floor(matrix):
    c = matrix["cells"]
    assert close(c["r1n|kNN"]["pck"], 0.7462, 5e-5)
    assert close(c["r1n|argmax"]["pck"], 0.1670, 5e-5)
    assert close(c["r1n|argmax"]["mpjpe"], 20.898, 0.01)
    assert close(c["m2|argmax"]["pck"], 0.7747, 5e-5)
    assert close(c["m2|kNN"]["pck"], 0.4562, 5e-5)
    f = matrix["constant_pose_floor"]
    assert close(f["pck"], 0.2293, 5e-5)
    assert close(f["mpjpe"], 20.347, 0.01)


def test_2x2_interaction_and_its_bound(matrix):
    i = matrix["interaction"]
    assert close(i["I_pp"], 89.77, 0.02)
    assert [round(x, 2) for x in i["ci95_pp"]] == [85.98, 93.62]
    assert (i["n_positive"], i["n"]) == (21, 21)
    # the sentence the README is allowed to make: the argmax cells sit at or
    # below a constant prediction, so the amplitude is a floor effect
    f = matrix["constant_pose_floor"]
    assert matrix["cells"]["r1n|argmax"]["pck"] < f["pck"]
    assert matrix["n_test_subjects"] == 21
    assert matrix["split"] == "split_dev.json"


def test_2x2_floor_has_an_interval(matrix):
    """'Below the floor' is a per-subject paired statement, not a point claim."""
    b = matrix["constant_pose_floor"]["below_floor"]
    assert set(b) == {"r1n|argmax", "m2|argmax"}
    assert b["r1n|argmax"]["delta_vs_floor_pp"] < 0
    assert b["r1n|argmax"]["ci95_pp"][1] < 0, \
        "r1n|argmax is below the floor, so its interval must exclude 0"
    assert b["r1n|argmax"]["n_below"] >= 0.8 * b["r1n|argmax"]["n"]
    assert b["m2|argmax"]["delta_vs_floor_pp"] > 0
    assert b["m2|argmax"]["ci95_pp"][0] > 0
