"""Heatmap read-out: attention maps decoded by their centroid (soft-argmax).

The encoder emits one 12x6 attention map per joint. Decoding takes the centroid
of that map and rescales it to pressure-grid coordinates. Because the decoder is
linear in the map, averaging maps and averaging coordinates are the *same*
operation here; the two code paths in :func:`decode_attention` and
:func:`decode_centroids` are kept separate only so the test suite can assert
that identity (max abs difference ~5e-5).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .encoder import NJ, POOL_H, POOL_W

# feature grid (6 x 12) -> pool grid (42 x 96) -> pressure grid (84 x 192)
SCALE_X = (POOL_W - 1) / 5.0
SCALE_Y = (POOL_H - 1) / 11.0
CHUNK = 256


def attention(model, x):
    """Recompute the attention maps A2 (B, 14, H, W) and centroids ac (B, 14, 2).

    Identical to the forward pass but returns the intermediate map. The test
    suite asserts that ``ac`` matches ``model(x)[2]`` bit for bit.
    """
    h1 = model.b1(model.stem(x))
    h2 = model.b2(h1)
    h3 = model.b3(h2)
    parts = [h3]
    if model.multi:
        parts.append(F.interpolate(h2, size=h3.shape[-2:], mode="bilinear",
                                   align_corners=False))
    if model.hr:
        parts.append(F.adaptive_avg_pool2d(h1, h3.shape[-2:]))
    f = F.relu(model.proj(torch.cat(parts, 1)))
    a = torch.softmax(model.att(f).flatten(2), -1)
    h, w = f.shape[-2:]
    ys = torch.arange(h, device=x.device).float().view(1, 1, h, 1)
    xs = torch.arange(w, device=x.device).float().view(1, 1, 1, w)
    a2 = a.reshape(len(x), NJ, h, w)
    ac = torch.stack([(a2 * xs).sum((-2, -1)), (a2 * ys).sum((-2, -1))], -1)
    return a2, ac


@torch.no_grad()
def centroids(model, x, idx, flip=False, chunk=CHUNK):
    """Per-joint centroids (N, 14, 2) in feature-grid units."""
    if model.training:
        raise RuntimeError("model is in train() mode; call model.eval() first")
    out = []
    for i in range(0, len(idx), chunk):
        b = x[idx[i:i + chunk]].to(next(model.parameters()).device)
        if flip:
            b = b.flip(-1)
        out.append(model(b)[2].cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


@torch.no_grad()
def attention_maps(model, x, idx, flip=False, chunk=CHUNK):
    """Per-joint attention maps (N, 14, 12, 6)."""
    if model.training:
        raise RuntimeError("model is in train() mode; call model.eval() first")
    out = []
    for i in range(0, len(idx), chunk):
        b = x[idx[i:i + chunk]].to(next(model.parameters()).device)
        if flip:
            b = b.flip(-1)
        out.append(attention(model, b)[0].cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


def decode_centroids(ac):
    """Feature-grid centroids -> pressure-grid coordinates."""
    return np.stack([ac[..., 0] * SCALE_X * 2.0, ac[..., 1] * SCALE_Y * 2.0], -1).astype(np.float32)


def decode_attention(a):
    """Attention maps -> pressure-grid coordinates (equivalent to the above)."""
    h, w = a.shape[-2:]
    xs = np.arange(w, dtype=np.float32).reshape(1, 1, 1, w)
    ys = np.arange(h, dtype=np.float32).reshape(1, 1, h, 1)
    ac = np.stack([(a * xs).sum((-2, -1)), (a * ys).sum((-2, -1))], -1)
    return decode_centroids(ac.astype(np.float32))
