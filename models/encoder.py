"""The convolutional encoder shared by every arm.

One backbone, four output heads. All arms in the paper differ only in which
supervision is applied to which head, never in the backbone:

    z    (B, 128)     global descriptor, used by the ranking loss
    e    (B, 14, 64)  per-joint descriptor, used by k-NN retrieval
    ac   (B, 14, 2)   per-joint attention centroid in *feature-grid* units
    u    (B, 14, 64)  per-bone displacement descriptor (rel=True arms only)

The head that is *not* supervised is exactly what the read-out matrix in the
paper exploits: a ranking objective only ever touches ``z`` and ``e``, a
soft-argmax objective only ever touches ``ac``.

Implementation note (important, see README "Numerical notes")
-------------------------------------------------------------
``neck``/``neckj``/``neckr`` are ``BatchNorm1d(affine=False)``, i.e. they
normalise with *batch* statistics in training mode. Frozen embeddings computed
while the module was still in ``train()`` mode therefore depend on which other
samples shared the batch. Always call ``model.eval()`` before extracting
features; :func:`models.retrieval.joint_embeddings` asserts this.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ geometry
NX, NY = 6, 12                 # feature-grid size produced by the backbone
NJ = 14                        # Leeds Sports Pose joint count
RAW_H, RAW_W = 192, 84         # pressure array (rows, cols)
POOL_H, POOL_W = 96, 42        # 2x2 average pooling used as network input

# LSP order:
# 0 r_ankle 1 r_knee 2 r_hip 3 l_hip 4 l_knee 5 l_ankle 6 r_wrist
# 7 r_elbow 8 r_shoulder 9 l_shoulder 10 l_elbow 11 l_wrist 12 neck 13 head
PERM = [5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 12, 13]   # left/right mirror permutation
PAR = {0: 1, 1: 2, 2: 12, 3: 12, 4: 3, 5: 4,
       6: 7, 7: 8, 8: 12, 9: 12, 10: 9, 11: 10, 13: 12}  # child -> parent (root 12)
SEG_J = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]       # joints that have a parent
LIMB = [6, 11, 0, 5]                                     # wrists and ankles


def conv_block(i, o, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """Pressure field -> (z, e, ac, u). 336,470 parameters with ``rel=False``."""

    def __init__(self, w=(32, 64), d=128, dj=64, multi=True, hr=False, rel=False):
        super().__init__()
        self.multi, self.hr, self.rel = multi, hr, rel
        self.stem = nn.Sequential(conv_block(1, 24, 3, 2, 1), conv_block(24, w[0]))  # 48x21
        self.b1 = conv_block(w[0], w[0])
        self.b2 = nn.Sequential(conv_block(w[0], w[1], 3, 2, 1), conv_block(w[1], w[1]))  # 24x11
        self.b3 = nn.Sequential(conv_block(w[1], w[1], 3, 2, 1), conv_block(w[1], w[1]))  # 12x6
        c = w[1] * 2 if multi else w[1]
        if hr:
            c = c + w[0]
        self.proj = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.fc = nn.Linear(c * 2, d)
        self.neck = nn.BatchNorm1d(d, affine=False)
        self.att = nn.Conv2d(c, NJ, 1)
        self.fcj = nn.Linear(c, dj)
        self.neckj = nn.BatchNorm1d(dj, affine=False)
        if rel:
            self.fcr = nn.Linear(c, dj)
            self.neckr = nn.BatchNorm1d(dj, affine=False)

    def forward(self, x):
        h1 = self.b1(self.stem(x))
        h2 = self.b2(h1)
        h3 = self.b3(h2)
        parts = []
        if self.multi:
            parts.append(h3)
            parts.append(F.interpolate(h2, size=h3.shape[-2:], mode="bilinear",
                                       align_corners=False))
        else:
            parts.append(h3)
        if self.hr:
            parts.append(F.adaptive_avg_pool2d(h1, h3.shape[-2:]))
        f = F.relu(self.proj(torch.cat(parts, 1)))
        g = torch.cat([f.mean((-2, -1)), F.adaptive_max_pool2d(f, 1).flatten(1)], 1)
        z = F.normalize(self.neck(self.fc(g)), dim=-1)
        A = torch.softmax(self.att(f).flatten(2), -1)                     # B,14,P
        ep = torch.einsum("bnp,bcp->bnc", A, f.flatten(2))                # B,14,C
        e = F.normalize(self.neckj(self.fcj(ep).reshape(-1, self.neckj.num_features)),
                        dim=-1).reshape(len(x), NJ, -1)
        H, W = f.shape[-2:]
        ys = torch.arange(H, device=x.device).float().view(1, 1, H, 1)
        xs = torch.arange(W, device=x.device).float().view(1, 1, 1, W)
        A2 = A.reshape(len(x), NJ, H, W)
        ac = torch.stack([(A2 * xs).sum((-2, -1)), (A2 * ys).sum((-2, -1))], -1)
        u = None
        if self.rel:
            u = F.normalize(self.neckr(self.fcr(ep).reshape(-1, self.neckr.num_features)),
                            dim=-1).reshape(len(x), NJ, -1)
        return z, e, ac, u


# ------------------------------------------------------------- augmentation
def _flip_labels(x, j, v, fl=None):
    """Mirror the field and *relabel* left/right joints.

    Forgetting this relabelling was a real defect in an earlier iteration: it
    teaches "right wrist" as "left wrist" under the LSP ordering.

    ``fl`` optionally fixes which samples are mirrored (bool tensor); used by the
    test suite so the mapping can be checked without relying on the RNG.
    """
    B = x.shape[0]
    if fl is None:
        fl = torch.rand(B, device=x.device) < 0.5
    x = torch.where(fl.view(B, 1, 1, 1), x.flip(-1), x)
    jx = torch.where(fl[:, None], (POOL_W - 1) - j[..., 0], j[..., 0])
    j = torch.stack([jx, j[..., 1]], -1)
    pm = torch.tensor(PERM, device=x.device, dtype=torch.long)[None].expand(B, -1)
    keep = torch.arange(NJ, device=x.device, dtype=torch.long)[None].expand(B, -1)
    perm = torch.where(fl[:, None], pm, keep)
    j = torch.gather(j, 1, perm[..., None].expand(-1, -1, 2))
    v = torch.gather(v, 1, perm)
    return x, j, v


def augment(x, j, v, shift=True, fl=None):
    """Flip + optional integer shift + gain jitter. Coordinates are in pool units."""
    x, j, v = _flip_labels(x, j, v, fl)
    B = x.shape[0]
    if shift:
        dx = torch.randint(-2, 3, (B,), device=x.device)
        dy = torch.randint(-2, 3, (B,), device=x.device)
        x = torch.stack([torch.roll(x[i], shifts=(int(dy[i]), int(dx[i])), dims=(1, 2))
                         for i in range(B)])
        j = j + torch.stack([dx.float(), dy.float()], -1)[:, None, :]
    x = x * torch.exp(0.10 * torch.randn(B, 1, 1, 1, device=x.device))
    return x, j, v


def augment_no_shift(x, j, v):
    """Flip + gain only. Used by both arms of the 2x2 read-out experiment."""
    return augment(x, j, v, shift=False)


# ------------------------------------------------------------------ losses
def joint_distance(j):
    """(B, B, NJ) pairwise per-joint Euclidean distance."""
    return torch.linalg.norm(j[:, None] - j[None], dim=-1)


def rank_nce(emb, dist, ok, tau=0.07, q=0.15):
    """Ranking / order-preserving contrastive loss.

    Positives are the ``q``-quantile nearest samples under ``dist``, so the
    objective only ever sees *relative* geometry. This is what makes it immune
    to the translation augmentation and unable to supervise absolute position.
    """
    B = emb.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=emb.device)
    ok = ok & (~eye)
    dv = dist[ok]
    if dv.numel() < 8:
        return emb.sum() * 0.0
    thr = torch.quantile(dv, q)
    pos = ok & (dist <= thr)
    logits = (emb @ emb.t() / tau).masked_fill(eye, -1e4)
    logq = torch.log_softmax(logits, -1)
    logsum = torch.logsumexp(logq.masked_fill(~pos, -1e4), 1)
    has = pos.any(1)
    if not bool(has.any()):
        return emb.sum() * 0.0
    return -logsum[has].mean()
