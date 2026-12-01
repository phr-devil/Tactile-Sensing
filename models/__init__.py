"""Shared building blocks for pressure-image pose estimation.

Modules
-------
encoder   : the single convolutional encoder used by every arm
retrieval : k-NN read-out over joint descriptors (retrieval arm)
heatmap   : attention / soft-argmax read-out (heatmap arm)
jlc       : local joint refinement network (cascade arm)
tta       : flip test-time augmentation with the equivariant mapping
metrics   : PCKh@0.5, MPJPE, visibility stratification, bootstrap intervals
data      : SLP cache loading, split handling, normalisation
"""

from .encoder import Encoder, PERM, PAR, NJ, RAW_H, RAW_W, POOL_H, POOL_W  # noqa: F401

__all__ = ["Encoder", "PERM", "PAR", "NJ", "RAW_H", "RAW_W", "POOL_H", "POOL_W"]
