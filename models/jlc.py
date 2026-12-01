"""Local joint refinement (the "cascade" arm, JLC).

A small CNN looks at a C x C crop around each wrist / ankle and predicts a
residual from the crop centre. Four channels per crop:

    0  normalised pressure inside the window (zero outside)
    1  vertical normalised coordinate
    2  horizontal normalised coordinate
    3  downsampled full field (global context)

Only the four extremities are refined; the other ten joints come straight from
the retrieval base.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import NJ, RAW_H, RAW_W

CROP_JOINTS = (6, 11, 0, 5)     # right wrist, left wrist, right ankle, left ankle
CHUNK = 128


class LocalNet(nn.Module):
    """~195k parameters; input (B, 4, C, C) plus a one-hot joint id."""

    def __init__(self, w=32, nch=4):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(nch, w, 3, 1, 1), nn.BatchNorm2d(w), nn.ReLU(True),
            nn.Conv2d(w, w, 3, 1, 1), nn.BatchNorm2d(w), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(w, w * 2, 3, 1, 1), nn.BatchNorm2d(w * 2), nn.ReLU(True),
            nn.Conv2d(w * 2, w * 2, 3, 1, 1), nn.BatchNorm2d(w * 2), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(w * 2, w * 4, 3, 1, 1), nn.BatchNorm2d(w * 4), nn.ReLU(True),
        )
        self.h = nn.Sequential(nn.Linear(w * 4 * 2 + NJ, 128), nn.ReLU(True), nn.Linear(128, 2))

    def forward(self, x, jid=None):
        f = self.f(x)
        f = torch.cat([F.adaptive_avg_pool2d(f, 1).flatten(1),
                       F.adaptive_max_pool2d(f, 1).flatten(1)], 1)
        if jid is not None:
            f = torch.cat([f, jid], 1)
        return self.h(f)


def extract_crops(field, centres, idx, c=64):
    """Cut C x C windows centred on ``centres`` (N, 2) for frames ``idx``.

    Returns ``(X, origin)`` with ``X`` of shape (N, C, C, 4) and ``origin`` the
    integer top-left corner of each window, so predictions can be mapped back.
    Pixels outside the pressure array are zero.
    """
    half = c // 2
    n = len(idx)
    x = np.zeros((n, c, c, 4), dtype=np.float32)
    org = np.zeros((n, 2), dtype=np.float32)
    gy, gx = np.meshgrid(np.linspace(-1, 1, c), np.linspace(-1, 1, c), indexing="ij")
    for a, i in enumerate(idx):
        cx, cy = int(np.round(centres[a, 0])), int(np.round(centres[a, 1]))
        x0, y0 = cx - half, cy - half
        org[a] = (x0, y0)
        win = np.zeros((c, c), dtype=np.float32)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(RAW_W, x0 + c), min(RAW_H, y0 + c)
        if sx1 > sx0 and sy1 > sy0:
            win[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = field[i, sy0:sy1, sx0:sx1]
        x[a, :, :, 0] = win
        x[a, :, :, 1] = gy
        x[a, :, :, 2] = gx
    return x, org


def refine(model, field, context, centres, idx, joints=CROP_JOINTS, c=64):
    """Apply the local network to ``joints`` and return updated coordinates.

    ``field``   : (N, 192, 84) normalised pressure
    ``context`` : (N, C, C) downsampled global field
    ``centres`` : (N, 14, 2) base prediction
    """
    if model.training:
        raise RuntimeError("model is in train() mode; call model.eval() first")
    out = centres.copy()
    dev = next(model.parameters()).device
    for j in joints:
        xb, org = extract_crops(field, centres[:, j], idx, c)
        xb[:, :, :, 3] = context[idx]
        pred = []
        with torch.no_grad():
            for i in range(0, len(idx), CHUNK):
                t = torch.from_numpy(xb[i:i + CHUNK].transpose(0, 3, 1, 2)).to(dev)
                jid = F.one_hot(torch.full((len(t),), int(j), device=dev), NJ).float()
                pred.append(model(t, jid).cpu().numpy())
        out[:, j] = np.concatenate(pred, 0) + org
    return out
