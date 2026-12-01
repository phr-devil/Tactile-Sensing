"""Flip-TTA: the mapping must be an involution and must be applied as a whole."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoder import PERM, NJ                                          # noqa: E402
from models.tta import (mirror_x, relabel, flip_tta, MIRROR_RAW,             # noqa: E402
                        MIRROR_FEATURE)


def sample(n=3, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(0, 83, (n, NJ, 2))).astype(np.float32)


def test_mirror_is_an_involution():
    p = sample()
    assert np.allclose(mirror_x(mirror_x(p)), p)
    assert np.allclose(mirror_x(p, MIRROR_FEATURE)[..., 0], MIRROR_FEATURE - p[..., 0])


def test_mirror_keeps_coordinates_in_range():
    p = sample()
    q = mirror_x(p)
    assert q[..., 0].min() >= 0 and q[..., 0].max() <= MIRROR_RAW
    assert np.allclose(q[..., 1], p[..., 1])


def test_full_mapping_is_an_involution():
    """relabel(mirror(relabel(mirror(p)))) == p, i.e. the map is self-inverse."""
    p = sample()
    assert np.allclose(relabel(mirror_x(relabel(mirror_x(p)))), p)


def test_tta_of_a_perfectly_mapped_view_is_a_no_op():
    p = sample()
    mapped = relabel(mirror_x(p))
    assert np.allclose(flip_tta(p, mapped), p, atol=1e-6)


def test_tta_averages_two_views():
    """Averaging the upright view with a mapped flipped view is a plain mean."""
    p, q = sample(seed=0), sample(seed=1)
    assert np.allclose(flip_tta(p, relabel(mirror_x(q))), 0.5 * (p + q), atol=1e-5)


@pytest.mark.parametrize("variant", ["00", "10_mirror", "01_relabel"])
def test_partial_mappings_are_not_identity(variant):
    """Only the two-step mapping recovers the upright frame."""
    p = sample()
    view = relabel(mirror_x(p))
    partial = {"00": view, "10_mirror": mirror_x(view), "01_relabel": relabel(view)}[variant]
    assert not np.allclose(partial, p, atol=1e-3)


def test_head_and_neck_are_not_relabelled():
    assert PERM[12] == 12 and PERM[13] == 13
