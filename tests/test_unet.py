"""Tests for the U-Net data handling, model, loss and metrics."""

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch

from icebox_unet.data import (
    ChannelStats,
    assign_split,
    block_split_days,
    chip_table,
    drift_from_target,
    input_indices,
    preprocess,
    read_chip,
    split_chips,
    target_field,
    vector_drift,
    vector_file,
)
from icebox_unet.losses import DriftLoss, divergence, strong_divergence_mask
from icebox_unet.metrics import (
    PooledMetrics,
    apply_wind_factor,
    block_mean,
    coarse_deformation,
    coarse_divergence,
    drift_metrics,
    sample_at,
    wind_factor_fit,
)
from icebox_unet.model import UNet

BOUNDS = {"hh": [-20.0, -5.0], "hv": [-35.0, -15.0]}


def test_unet_shape():
    """Output keeps the input size; sizes not divisible by 2**depth are refused."""
    model = UNet(in_channels=7, out_channels=2, base=4, depth=4)
    assert model(torch.zeros(2, 7, 32, 48)).shape == (2, 2, 32, 48)
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 7, 40, 40))


def test_divergence_of_linear_field():
    """Divergence of u = 2 col, v = -0.5 row is 1.5 inside the image."""
    rows, cols = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    field = torch.stack([2.0 * cols, -0.5 * rows])[None]
    div = divergence(field)[0, 0]
    assert torch.allclose(div[1:-1, 1:-1], torch.full((6, 6), 1.5))


def test_divergence_mask_and_fallback():
    """Mask keeps the top 10 %; a too small mask falls back to all valid pixels."""
    div = torch.arange(100.0).reshape(1, 1, 10, 10)
    valid = torch.ones_like(div, dtype=torch.bool)
    mask = strong_divergence_mask(div, valid, 0.9, 0.001)
    assert mask.sum() == 10 and mask[0, 0, -1].all()
    flat = torch.zeros_like(div)
    assert strong_divergence_mask(flat, valid, 0.9, 0.5).all()


def test_loss_zero_for_perfect_prediction():
    """A perfect prediction has zero loss."""
    y = torch.randn(2, 2, 16, 16)
    terms = DriftLoss()(y, y, torch.ones(2, 1, 16, 16, dtype=torch.bool))
    assert float(terms["loss"]) == 0.0


def test_preprocess_db_and_clip():
    """SAR goes to dB, is clipped, and zero backscatter becomes NaN."""
    layers = np.ones((9, 2, 2), dtype="float32")
    layers[0] = [[0.1, 1.0], [0.0, 1e-4]]
    layers[1] = 0.01
    x, y = preprocess(layers, BOUNDS)
    assert x[0, 0, 0] == pytest.approx(-10.0)
    assert x[0, 0, 1] == -5.0 and x[0, 1, 1] == -20.0 and np.isnan(x[0, 1, 0])
    assert np.allclose(x[1], -20.0) and y.shape == (2, 2, 2)


def test_channel_stats():
    """Merged running sums give the mean and std of all data."""
    a = np.random.default_rng(0).normal(3.0, 2.0, size=(2, 50, 50))
    stats = ChannelStats(2)
    stats.add(a[:, :25])
    other = ChannelStats(2)
    other.add(a[:, 25:])
    stats.merge(other)
    mean, std = stats.mean_std()
    assert np.allclose(mean, a.reshape(2, -1).mean(axis=1)) and np.allclose(
        std, a.reshape(2, -1).std(axis=1)
    )


def test_split_and_chip_table(tmp_path):
    """Chip paths are rebuilt from the root; overlapping split periods are refused."""
    for run, trip in (("2019-01", "20190105T0900"), ("2019-02", "20190203T1000")):
        folder = tmp_path / run / "07_chips"
        folder.mkdir(parents=True)
        pd.DataFrame(
            {
                "trip_id": [trip, trip],
                "chip_id": [f"{trip}_c00", f"{trip}_c01"],
                "kept": [True, False],
                "file": ["/old/place.tif", ""],
            }
        ).to_csv(folder / "chips_index.csv", index=False)
    chips = chip_table(tmp_path, ["2019-01", "2019-02"])
    assert len(chips) == 2 and chips["file"].iloc[0].endswith(
        "2019-01/07_chips/chips/20190105T0900/20190105T0900_c00.tif"
    )
    split = assign_split(chips, {"train": ["2019-01"], "test": ["2019-02"]})
    assert split.tolist() == ["train", "test"]
    with pytest.raises(AssertionError):
        assign_split(chips, {"train": ["2019"], "test": ["2019-02"]})


def test_read_chip(tmp_path):
    """Chip bands are read unchanged."""
    path = tmp_path / "c.tif"
    data = np.random.default_rng(1).random((9, 16, 16)).astype("float32")
    with rasterio.open(
        path, "w", driver="GTiff", width=16, height=16, count=9, dtype="float32"
    ) as dst:
        dst.write(data)
    assert np.array_equal(read_chip(path), data)


def test_metrics_and_wind_factor():
    """The wind factor fit recovers a known factor; a perfect forecast has zero error."""
    rng = np.random.default_rng(2)
    wind = rng.normal(0, 5, size=(2, 256, 256)).astype("float32")
    drift = apply_wind_factor(wind, (0.02, 25.0))
    factor = wind_factor_fit(wind.reshape(2, -1), drift.reshape(2, -1))
    assert factor == pytest.approx((0.02, 25.0), rel=1e-4)
    scores = drift_metrics(drift, drift)
    assert scores["rmse_vec"] == 0.0 and scores["corr_div"] == pytest.approx(1.0)


def test_quantile_matches_torch():
    """The divergence threshold equals torch.quantile."""
    values = torch.rand(1, 1, 37, 23)
    valid = torch.ones_like(values, dtype=torch.bool)
    mask = strong_divergence_mask(values, valid, 0.9, 0.0)
    assert torch.equal(mask, values >= torch.quantile(values.flatten(), 0.9))


def test_wind_residual_round_trip():
    """Drift minus a x wind and back gives the drift; `drift` leaves it unchanged."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(7, 8, 8)).astype("float32")
    y = rng.normal(size=(2, 8, 8)).astype("float32")
    residual = target_field(x, y, "wind_residual", (0.02, 25.0))
    assert not np.allclose(residual, y)
    assert np.allclose(drift_from_target(x, residual, "wind_residual", (0.02, 25.0)), y, atol=1e-6)
    assert target_field(x, y, "drift", (0.02, 25.0)) is y


def test_input_indices():
    """Configured inputs map to chip band positions; unknown names are refused."""
    assert input_indices({}) == list(range(7))
    names = ["future_wind_v_m_s", "past_drift_u_m_s"]
    assert input_indices({"inputs": names}) == [3, 6]
    with pytest.raises(AssertionError):
        input_indices({"inputs": ["sst"]})


def test_coarse_divergence_in_per_day():
    """A field with du/dx = 1e-6 1/s has a divergence of 0.0864 1/day on every inner block."""
    cols = np.arange(256, dtype="float64")[None, :].repeat(256, axis=0)
    field = np.stack([1e-6 * 100.0 * cols, np.zeros((256, 256))])
    div = coarse_divergence(field, block=32)
    assert div.shape == (6, 6) and np.allclose(div, 0.0864)
    assert block_mean(np.ones((1, 70, 70)), 32).shape == (1, 2, 2)


def test_block_split_keeps_gaps():
    """Splits are at least 3 days apart and their shares follow the fractions."""
    months = [f"2019-{m:02d}" for m in range(1, 13)]
    days = block_split_days(months, {"train": 0.7, "val": 0.15, "test": 0.15}, 2, True)
    train = np.array(sorted(d.toordinal() for d, s in days.items() if s == "train"))
    for name in ("val", "test"):
        other = np.array([d.toordinal() for d, s in days.items() if s == name])
        assert np.abs(other[:, None] - train[None, :]).min() >= 3
    val = np.array([d.toordinal() for d, s in days.items() if s == "val"])
    test = np.array([d.toordinal() for d, s in days.items() if s == "test"])
    assert np.abs(val[:, None] - test[None, :]).min() >= 3
    shares = {s: sum(v == s for v in days.values()) / len(days) for s in ("train", "val", "test")}
    assert (
        0.65 < shares["train"] < 0.75
        and 0.12 < shares["val"] < 0.18
        and 0.12 < shares["test"] < 0.18
    )


def test_split_chips_blocks():
    """Chips get the split of their triplet day; gap days get none."""
    chips = pd.DataFrame(
        {"trip_id": ["20190101T0500", "20190121T0700", "20190123T1000", "20190131T2300"]}
    )
    chips["month"] = "2019-01"
    split = {
        "mode": "blocks",
        "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
        "gap_days": 2,
    }
    assert split_chips(chips, split).tolist() == ["train", "", "val", "test"]


def test_pooled_metrics_match_direct_computation():
    """Pooled sums over two chips give the same skill and RMSE as one big array."""
    rng = np.random.default_rng(4)
    truth = rng.normal(0, 0.1, size=(2, 2, 16, 16))
    pred = truth + rng.normal(0, 0.02, size=truth.shape)
    pers = truth + rng.normal(0, 0.05, size=truth.shape)
    model, persistence = PooledMetrics(), PooledMetrics()
    for k in range(2):
        model.add(pred[k], truth[k])
        persistence.add(pers[k], truth[k])
    result = model.result(persistence)
    mse = np.mean(np.sum((pred - truth) ** 2, axis=1))
    mse_pers = np.mean(np.sum((pers - truth) ** 2, axis=1))
    assert result["rmse_vec"] == pytest.approx(np.sqrt(mse))
    assert result["skill_vs_persistence"] == pytest.approx(1 - mse / mse_pers)
    speed_p, speed_t = (
        np.hypot(pred[:, 0], pred[:, 1]).ravel(),
        np.hypot(truth[:, 0], truth[:, 1]).ravel(),
    )
    assert result["pearson_speed"] == pytest.approx(np.corrcoef(speed_p, speed_t)[0, 1])


def test_vector_drift_and_sampling(tmp_path):
    """Vectors fill only their pixels; sampling returns them in vector order."""
    chip = tmp_path / "2019-01" / "07_chips" / "chips" / "20190101T0500" / "c00.tif"
    path = vector_file(chip)
    assert path == tmp_path / "2019-01" / "07_chips" / "vectors" / "c00.npz"
    path.parent.mkdir(parents=True)
    np.savez(
        path,
        rows=np.array([1, 3]),
        cols=np.array([2, 0]),
        u=np.array([0.1, 0.2]),
        v=np.array([0.3, 0.4]),
    )
    field = vector_drift(chip, (4, 4))
    assert np.isfinite(field[0]).sum() == 2 and field[1, 3, 0] == pytest.approx(0.4)
    rows, cols = np.nonzero(np.isfinite(field[0]))
    assert np.allclose(sample_at(field, rows, cols)[:, :, 0], [[0.1, 0.2], [0.3, 0.4]])


def test_coarse_deformation_of_pure_divergence_and_shear():
    """Pure divergence (u = kx, v = ky) has no shear; u = ky is pure shear."""
    k = 1e-6
    rows, cols = np.mgrid[0:512, 0:512].astype("float64") * 100.0
    div, shear = coarse_deformation(np.stack([k * cols, k * rows]), block=64)
    assert np.allclose(div, 2 * k * 86400) and np.allclose(shear, 0, atol=1e-9)
    div, shear = coarse_deformation(np.stack([k * rows, np.zeros_like(rows)]), block=64)
    assert np.allclose(div, 0, atol=1e-9) and np.allclose(shear, k * 86400)
