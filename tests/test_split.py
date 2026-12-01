"""Split integrity: subject counts, disjointness, and the protocol they encode."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, "configs", name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def official():
    return load("split_official.json")


@pytest.fixture(scope="module")
def dev():
    return load("split_dev.json")


def test_official_split_sizes(official):
    assert len(official["train"]) == 72
    assert len(official["val"]) == 18
    assert len(official["test"]) == 12


def test_official_test_is_the_last_twelve_subjects(official):
    assert official["test"] == list(range(91, 103))


def test_official_splits_are_disjoint_and_complete(official, dev):
    for s in (official, dev):
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te == set(range(1, 103))


def test_dev_split_sizes(dev):
    assert (len(dev["train"]), len(dev["val"]), len(dev["test"])) == (60, 21, 21)


def test_every_split_subject_appears_exactly_once():
    for name in ("split_official.json", "split_dev.json"):
        s = load(name)
        ids = s["train"] + s["val"] + s["test"]
        assert len(ids) == len(set(ids))


def test_the_two_splits_overlap():
    """The official test subjects were seen during model development.

    Six of the twelve appear in the 60/21/21 development training set. The
    official-split numbers are therefore a re-estimation under the published
    protocol, not an independent confirmation on unseen subjects.
    """
    off, dev = load("split_official.json"), load("split_dev.json")
    assert len(set(off["test"]) & set(dev["train"])) == 6
    assert len(set(off["test"]) & set(dev["test"])) == 3
