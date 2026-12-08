"""Tests for task 13: vectors of a chip from the stack's pattern-matching file."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
import rasterio

pytest.importorskip("xarray")
pytest.importorskip("scipy")

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chip_vectors", REPO / "13_chip_vectors.py")
chip_vectors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chip_vectors)


def test_stack_vectors_positions_and_units(tmp_path):
    """Vectors inside the chip are kept in chip pixels and converted to m/s like the target band."""
    trip, chip_id, size = "20190301T0425", "20190301T0425_c00", chip_vectors.chips.CHIP_PX
    (tmp_path / "06_stacks" / "pm").mkdir(parents=True)
    (tmp_path / "07_chips" / "chips" / trip).mkdir(parents=True)
    (tmp_path / "07_chips" / "vectors").mkdir(parents=True)
    rows = np.array([10.0, 600.0, 1500.0, 700.0])
    cols = np.array([20.0, 900.0, 30.0, 800.0])
    u_pix, v_pix = np.array([8.64, -4.32, 1.0, np.nan]), np.array([0.0, 8.64, 1.0, 1.0])
    np.savez(
        tmp_path / "06_stacks" / "pm" / f"{trip}_future_pm.npz",
        u=u_pix,
        v=v_pix,
        pm_rows=rows,
        pm_cols=cols,
        keep=np.array([True, True, True, True]),
        dt_seconds=86400.0,
    )
    layers = np.zeros((9, size, size), dtype="float32")
    layers[7, 10, 20], layers[7, 600, 900], layers[8, 600, 900] = 0.01, -0.005, 0.01
    with rasterio.open(
        tmp_path / "07_chips" / "chips" / trip / f"{chip_id}.tif",
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=9,
        dtype="float32",
    ) as dst:
        dst.write(layers)
    table = pd.DataFrame({"chip_id": [chip_id], "row": [0], "col": [0]})
    result = chip_vectors.stack_vectors((tmp_path, trip, table))
    assert result[0]["n_vectors"] == 2 and result[0]["field_minus_vector"] == pytest.approx(
        0, abs=1e-6
    )
    with np.load(tmp_path / "07_chips" / "vectors" / f"{chip_id}.npz") as data:
        assert data["rows"].tolist() == [10, 600] and data["cols"].tolist() == [20, 900]
        assert np.allclose(data["u"], [0.01, -0.005]) and np.allclose(data["v"], [0.0, 0.01])
