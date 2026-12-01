"""Encoder shape, parameter count and augmentation invariants."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoder import (Encoder, PERM, NJ, POOL_H, POOL_W,  # noqa: E402
                            augment)
from models.retrieval import joint_embeddings                           # noqa: E402


def test_parameter_count():
    assert sum(p.numel() for p in Encoder(rel=False).parameters()) == 336470
    assert sum(p.numel() for p in Encoder(rel=True).parameters()) == 344726


def test_output_shapes():
    net = Encoder(rel=True).eval()
    x = torch.randn(3, 1, POOL_H, POOL_W)
    with torch.no_grad():
        z, e, ac, u = net(x)
    assert z.shape == (3, 128)
    assert e.shape == (3, NJ, 64)
    assert ac.shape == (3, NJ, 2)
    assert u.shape == (3, NJ, 64)
    assert torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(e.norm(dim=-1), torch.ones(3, NJ), atol=1e-5)


def test_descriptors_require_eval_mode():
    """BatchNorm(affine=False) uses batch statistics in train mode."""
    net = Encoder()
    net.train()
    with pytest.raises(RuntimeError, match="train"):
        joint_embeddings(net, torch.randn(4, 1, POOL_H, POOL_W), np.arange(4))


@pytest.mark.parametrize("do_shift", [True, False])
def test_flip_relabels_the_joints(do_shift):
    """Label k must carry the mirrored position of the pre-flip label PERM[k].

    Without the relabelling the sample teaches "right wrist" as "left wrist"
    under the LSP ordering; this is the assertion that pins it down. The
    expected coordinates are computed for all joints at once, so the residual
    should be a constant offset per sample (zero when no shift is applied).
    """
    torch.manual_seed(0)
    j = torch.rand(4, NJ, 2) * torch.tensor([POOL_W - 1.0, POOL_H - 1.0])
    v = torch.ones(4, NJ)
    x = torch.rand(4, 1, POOL_H, POOL_W)
    flip = torch.ones(4, dtype=torch.bool)
    _, jj, _ = augment(x, j.clone(), v.clone(), shift=do_shift, fl=flip)
    perm = torch.tensor(PERM)
    off_x = jj[..., 0] - ((POOL_W - 1) - j[:, perm, 0])          # (4, 14)
    off_y = jj[..., 1] - j[:, perm, 1]
    assert torch.allclose(off_x, off_x[:, :1].expand(4, NJ), atol=1e-4)
    assert torch.allclose(off_y, off_y[:, :1].expand(4, NJ), atol=1e-4)
    if do_shift:
        assert (off_x.abs() <= 2 + 1e-4).all() and (off_y.abs() <= 2 + 1e-4).all()
    else:
        assert torch.allclose(off_x, torch.zeros(4, NJ), atol=1e-4)
        assert torch.allclose(off_y, torch.zeros(4, NJ), atol=1e-4)


def test_no_flip_leaves_labels_alone():
    torch.manual_seed(0)
    j = torch.rand(3, NJ, 2) * torch.tensor([POOL_W - 1.0, POOL_H - 1.0])
    v = torch.ones(3, NJ)
    x = torch.rand(3, 1, POOL_H, POOL_W)
    _, jj, _ = augment(x, j.clone(), v.clone(), shift=False,
                       fl=torch.zeros(3, dtype=torch.bool))
    assert torch.allclose(jj, j, atol=1e-6)


def test_permutation_is_an_involution():
    assert sorted(PERM) == list(range(NJ))
    assert [PERM[p] for p in PERM] == list(range(NJ))
