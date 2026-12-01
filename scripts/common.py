"""Small helpers shared by the command line scripts."""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data import (load_cache, feature_image, normalise, as_tensor,  # noqa: E402
                         load_split, split_indices, default_cache)          # noqa: E402
from models.encoder import Encoder                                      # noqa: E402
from models.jlc import LocalNet                                         # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def rel_for(arm):
    """Only the d2 / e3 arms carry the bone-displacement branch."""
    return arm in ("d2", "e3")


def load_encoder(weights, arm, seed):
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=rel_for(arm))
    net.load_state_dict(torch.load(os.path.join(weights, "enc_%s_s%d.pt" % (arm, seed)),
                                   map_location="cpu"))
    return net.to(device()).eval()


def load_soft_argmax(weights, seed):
    ck = torch.load(os.path.join(weights, "mse2_m2_s%d.pt" % seed), map_location="cpu")
    net = Encoder(d=128, dj=64, multi=True, hr=False, rel=False)
    net.load_state_dict(ck["enc"])
    return net.to(device()).eval()


def load_local(weights, seed):
    net = LocalNet()
    net.load_state_dict(torch.load(os.path.join(weights, "jlc_s%d.pt" % seed),
                                  map_location="cpu"))
    return net.to(device()).eval()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def prepare(split_path, cache_path=None):
    """Load the cache, resolve the split and return normalised inputs."""
    data = load_cache(cache_path or default_cache())
    idx = split_indices(data, load_split(split_path))
    x = feature_image(data["x"])
    xn, _ = normalise(x, idx["train"])
    return data, idx, as_tensor(xn)
