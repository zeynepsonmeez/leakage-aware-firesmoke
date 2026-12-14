"""Unit tests of the core functions on small, hand-checked examples."""
import py_compile
from pathlib import Path

import numpy as np
import pytest


def test_macro_f1_perfect_and_known_value():
    from evaluate import macro_f1
    y = np.array([0, 0, 1, 1, 2, 2])
    assert macro_f1(y, y) == 1.0
    p = np.array([0, 1, 1, 1, 2, 0])
    # per-class F1: normal 0.5, smoke 0.8, fire 2/3
    assert macro_f1(y, p) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    from evaluate import macro_f1
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_hamming_distance():
    from group_images import hamming
    a = np.array([0b0000, 0b1111], dtype=np.uint64)
    b = np.array([0b0000, 0b1010, np.uint64(2**64 - 1)], dtype=np.uint64)
    assert hamming(a, b).tolist() == [[0, 2, 64], [4, 2, 60]]


def test_union_find_merges_chains_only():
    from group_images import union_find_groups
    groups = union_find_groups(6, np.array([[0, 1], [1, 2], [4, 5]]))
    assert groups[0] == groups[1] == groups[2]
    assert groups[4] == groups[5]
    assert len({groups[0], groups[3], groups[4]}) == 3


def test_group_bootstrap_keeps_groups_together():
    from evaluate import group_bootstrap_ci, macro_f1
    y = np.array([0, 0, 1, 1, 2, 2] * 10)
    groups = np.repeat(np.arange(30), 2)
    lo, hi = group_bootstrap_ci(y, y, groups, macro_f1, 50, np.random.default_rng(0))
    assert lo == hi == 1.0


def test_all_scripts_compile(root):
    for path in sorted(Path(root / "src").glob("*.py")):
        py_compile.compile(str(path), doraise=True)
