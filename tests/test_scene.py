"""Tests for the whole-scene forecast of task 17."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scene", REPO / "17_scene.py")
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)


class ColumnModel:
    """Stands in for the U-Net: drift u equals the input column index, v is 1."""

    def predict(self, x):
        """Drift from the column band."""
        out = np.ones((2, *x.shape[1:]), "float32")
        out[0] = x[1]
        return out


def test_tile_starts_cover_with_overlap():
    """Windows reach the far edge and overlap by at least `OVERLAP`."""
    for length in (1024, 1500, 2600, 5000):
        starts = scene.tile_starts(length)
        assert starts[0] == 0 and starts[-1] + scene.TILE == length
        assert all(
            b - a <= scene.TILE - scene.OVERLAP for a, b in zip(starts, starts[1:], strict=False)
        )
    assert scene.tile_starts(700) == [0]


def test_forecast_scene_blends_without_seams():
    """A position-only model gives back the same field after blending, small scenes padded."""
    for height, width in ((1500, 2300), (600, 1100)):
        x = np.zeros((7, height, width), "float32")
        x[1] = np.arange(width, dtype="float32")[None]
        drift = scene.forecast_scene(ColumnModel(), x)
        assert drift.shape == (2, height, width)
        np.testing.assert_allclose(drift[0], x[1], atol=1e-3)
        np.testing.assert_allclose(drift[1], 1.0, atol=1e-6)
