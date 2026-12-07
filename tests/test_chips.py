"""Tests for chip placement and sample rules on synthetic inputs."""

import numpy as np

from icebox_step1 import chips


def test_place_chips_greedy_non_overlapping() -> None:
    """A fully valid 30x50 area with 10 px chips and step 5 gives a 3x5 grid of chips."""
    valid = np.ones((30, 50), bool)
    corners = chips.place_chips(valid, chip_px=10, step_px=5)
    assert corners == [(r, c) for r in (0, 10, 20) for c in (0, 10, 20, 30, 40)]


def test_place_chips_skips_invalid_pixels() -> None:
    """A single invalid pixel blocks every chip that contains it; the scan then moves on."""
    valid = np.ones((20, 30), bool)
    valid[5, 5] = False
    corners = chips.place_chips(valid, chip_px=10, step_px=5)
    assert (0, 0) not in corners and (0, 10) in corners
    assert (10, 0) not in corners or all(r + 10 <= 20 for r, _ in corners)
    taken = np.zeros(valid.shape, int)
    for r, c in corners:
        taken[r : r + 10, c : c + 10] += 1
    assert taken.max() == 1 and valid[taken > 0].all()


def test_vectors_in_chip_counts_only_good_inside() -> None:
    """Only kept vectors inside [row, row+chip) x [col, col+chip) count."""
    rows = np.array([0, 5, 9, 10, 5])
    cols = np.array([0, 5, 9, 5, 10])
    keep = np.array([True, True, False, True, True])
    assert chips.vectors_in_chip(rows, cols, keep, 0, 0, chip_px=10) == 2


def test_reject_reasons() -> None:
    """Each rule gives its own reason; a good chip has none."""
    assert chips.reject_reasons(500, 500, 1.0) == []
    reasons = chips.reject_reasons(399, 400, 0.99)
    assert len(reasons) == 2 and reasons[0].startswith("past vectors 399")
