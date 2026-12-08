"""Chip table, train/validation/test split, input preprocessing and normalisation statistics."""

import calendar
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from icebox_step1.chips import INPUT_BANDS, TARGET_BANDS
from icebox_unet.metrics import apply_wind_factor, wind_factor_fit

SAR_BANDS = ("sar_hh_gamma0", "sar_hv_gamma0")
SAR_DB_KEYS = {"sar_hh_gamma0": "hh", "sar_hv_gamma0": "hv"}
PAST = [INPUT_BANDS.index(b) for b in ("past_drift_u_m_s", "past_drift_v_m_s")]
WIND = [INPUT_BANDS.index(b) for b in ("future_wind_u_m_s", "future_wind_v_m_s")]
TARGETS = ("drift", "wind_residual")
TARGET_SOURCES = ("field", "vectors")
DB_EPS = 1e-6
FIT_CHIPS = 300
FIT_STRIDE = 16


def chip_table(chips_root: Path, runs: list[str]) -> pd.DataFrame:
    """All kept chips of the given runs."""
    frames = []
    for run in runs:
        index = chips_root / run / "07_chips" / "chips_index.csv"
        assert index.is_file(), f"missing {index}"
        table = pd.read_csv(index)
        table = table[table["kept"].astype(bool)].copy()
        table["run"] = run
        table["trip_id"] = table["trip_id"].astype(str)
        # paths are rebuilt from chips_root so that the run folders can be moved
        folder = chips_root / run / "07_chips" / "chips"
        table["file"] = [
            str(folder / t / f"{c}.tif")
            for t, c in zip(table["trip_id"], table["chip_id"], strict=True)
        ]
        frames.append(table[["run", "trip_id", "chip_id", "file"]])
    chips = pd.concat(frames, ignore_index=True)
    chips["month"] = chips["trip_id"].str[:4] + "-" + chips["trip_id"].str[4:6]
    chips["year"] = chips["trip_id"].str[:4]
    return chips


def assign_split(chips: pd.DataFrame, split: dict[str, list[str]]) -> pd.Series:
    """Split name of every chip, from lists of months (`YYYY-MM`) or years (`YYYY`)."""
    names = pd.Series("", index=chips.index, dtype="object")
    for name, periods in split.items():
        periods = [str(p) for p in periods]
        hit = chips["month"].isin(periods) | chips["year"].isin(periods)
        overlap = hit & (names != "")
        assert not overlap.any(), (
            f"periods of {name} overlap another split: {chips.loc[overlap, 'month'].unique()}"
        )
        names[hit] = name
    return names


BLOCK_ORDERS = (("train", "val", "test"), ("test", "train", "val"), ("val", "test", "train"))


def block_split_days(
    months: list[str], fractions: dict[str, float], gap_days: int, rotate: bool
) -> dict[date, str]:
    """Split name of every calendar day of the given months, in contiguous blocks per month.

    Each month is cut into one block per split, sized by `fractions`. With `rotate` the block
    order cycles through `BLOCK_ORDERS` from month to month. Wherever the split changes from one
    day to the next (also across months), `gap_days` days are left out: taken from the training
    block when one side is training, otherwise from the longer of the two blocks.
    """
    days: list[tuple[date, str]] = []
    for k, month in enumerate(sorted(set(months))):
        year, mon = int(month[:4]), int(month[5:7])
        n = calendar.monthrange(year, mon)[1]
        order = [s for s in BLOCK_ORDERS[k % 3 if rotate else 0] if fractions.get(s, 0) > 0]
        bounds = np.round(np.cumsum([fractions[s] for s in order]) * n).astype(int)
        start = 0
        for name, end in zip(order, bounds, strict=True):
            days += [(date(year, mon, 1) + timedelta(d), name) for d in range(start, end)]
            start = end
    runs: list[list[int]] = []
    for i, (day, name) in enumerate(days):
        if runs and days[runs[-1][-1]][1] == name and day - days[runs[-1][-1]][0] == timedelta(1):
            runs[-1].append(i)
        else:
            runs.append([i])
    drop: set[int] = set()
    for before, after in zip(runs, runs[1:], strict=False):
        if days[after[0]][0] - days[before[-1]][0] != timedelta(1):
            continue
        name_b, name_a = days[before[0]][1], days[after[0]][1]
        if name_b == "train" or (name_a != "train" and len(before) > len(after)):
            drop.update(before[-gap_days:] if gap_days else [])
        else:
            drop.update(after[:gap_days])
    return {d: name for i, (d, name) in enumerate(days) if i not in drop}


def assign_split_blocks(chips: pd.DataFrame, split: dict) -> pd.Series:
    """Split name of every chip from day blocks within each month (see `block_split_days`)."""
    names = block_split_days(
        chips["month"].unique().tolist(),
        split["fractions"],
        split.get("gap_days", 2),
        split.get("rotate", True),
    )
    day = pd.to_datetime(chips["trip_id"].str[:8], format="%Y%m%d").dt.date
    return day.map(names).fillna("").astype("object")


def split_chips(chips: pd.DataFrame, split: dict) -> pd.Series:
    """Split name of every chip, by month/year lists or by day blocks (`"mode": "blocks"`)."""
    return (
        assign_split_blocks(chips, split)
        if split.get("mode") == "blocks"
        else assign_split(chips, split)
    )


def read_chip(path: Path) -> np.ndarray:
    """Read the 9 bands of a chip."""
    with rasterio.open(path) as src:
        layers = src.read(out_dtype="float32")
    assert layers.shape[0] == len(INPUT_BANDS) + len(TARGET_BANDS), (
        f"{path}: {layers.shape[0]} bands"
    )
    return layers


def preprocess(
    layers: np.ndarray, sar_db_bounds: dict[str, list[float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Physical inputs and targets of one chip: SAR in dB, clipped to fixed bounds.

    Zero or negative backscatter is treated as missing (NaN) before the dB conversion.
    """
    x = layers[: len(INPUT_BANDS)].copy()
    y = layers[len(INPUT_BANDS) :].copy()
    for name in SAR_BANDS:
        i = INPUT_BANDS.index(name)
        band = x[i]
        band[band <= 0] = np.nan
        low, high = sar_db_bounds[SAR_DB_KEYS[name]]
        x[i] = np.clip(10.0 * np.log10(np.maximum(band, DB_EPS)), low, high)
    return x, y


def input_indices(config: dict) -> list[int]:
    """Positions of the configured input bands (`inputs`, default all seven) in the chip."""
    names = config.get("inputs", list(INPUT_BANDS))
    unknown = set(names) - set(INPUT_BANDS)
    assert not unknown, f"unknown input bands {sorted(unknown)}; choose from {INPUT_BANDS}"
    return [i for i, band in enumerate(INPUT_BANDS) if band in names]


def target_kind(config: dict) -> str:
    """`drift` (the network predicts the drift) or `wind_residual` (drift minus a x wind)."""
    kind = config.get("target", "drift")
    assert kind in TARGETS, f"target must be one of {TARGETS}, got {kind}"
    return kind


def target_field(
    x: np.ndarray, y: np.ndarray, kind: str, factor: tuple[float, float]
) -> np.ndarray:
    """Field the network learns, from physical inputs and drift."""
    return y if kind == "drift" else y - apply_wind_factor(x[WIND], factor)


def drift_from_target(
    x: np.ndarray, field: np.ndarray, kind: str, factor: tuple[float, float]
) -> np.ndarray:
    """Inverse of `target_field`: drift from a predicted field."""
    return field if kind == "drift" else field + apply_wind_factor(x[WIND], factor)


def target_source(config: dict) -> str:
    """`field` (the interpolated drift band) or `vectors` (tracked vectors only, task 13)."""
    source = config.get("target_source", "field")
    assert source in TARGET_SOURCES, f"target_source must be one of {TARGET_SOURCES}, got {source}"
    return source


def vector_file(chip: Path) -> Path:
    """Vector file of a chip: `<run>/07_chips/vectors/<chip_id>.npz` next to `chips/<id>/`."""
    return chip.parents[2] / "vectors" / f"{chip.stem}.npz"


def vector_drift(chip: Path, shape: tuple[int, int]) -> np.ndarray:
    """Drift that is NaN except at the tracked vectors of a chip."""
    with np.load(vector_file(chip)) as data:
        rows, cols, u, v = data["rows"], data["cols"], data["u"], data["v"]
    field = np.full((2, *shape), np.nan, dtype="float32")
    field[0, rows, cols] = u
    field[1, rows, cols] = v
    return field


def fit_wind_factor(
    files: list[str], bounds: dict[str, list[float]], seed: int = 0
) -> tuple[float, float]:
    """Complex wind factor drift = a * wind from a sample of chips, every `FIT_STRIDE`-th pixel."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(files, size=min(FIT_CHIPS, len(files)), replace=False)
    winds, drifts = [], []
    for f in sample:
        x, y = preprocess(read_chip(Path(f)), bounds)
        winds.append(x[WIND][:, ::FIT_STRIDE, ::FIT_STRIDE].reshape(2, -1))
        drifts.append(y[:, ::FIT_STRIDE, ::FIT_STRIDE].reshape(2, -1))
    return wind_factor_fit(np.concatenate(winds, axis=1), np.concatenate(drifts, axis=1))


def save_wind_factor(path: Path, factor: tuple[float, float]) -> None:
    """Write the wind factor to JSON."""
    path.write_text(json.dumps({"abs": factor[0], "angle_deg": factor[1]}), encoding="utf-8")


def load_wind_factor(path: Path) -> tuple[float, float]:
    """Read the wind factor written by `save_wind_factor`."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    return float(stored["abs"]), float(stored["angle_deg"])


class ChannelStats:
    """Running per-channel sums for pixel-weighted means and standard deviations (NaN skipped)."""

    def __init__(self, n_channels: int) -> None:
        """Start empty sums."""
        self.count = np.zeros(n_channels, dtype="float64")
        self.total = np.zeros(n_channels, dtype="float64")
        self.squares = np.zeros(n_channels, dtype="float64")

    def add(self, array: np.ndarray) -> None:
        """Add one (C, H, W) array."""
        flat = array.reshape(array.shape[0], -1).astype("float64")
        finite = np.isfinite(flat)
        self.count += finite.sum(axis=1)
        self.total += np.where(finite, flat, 0.0).sum(axis=1)
        self.squares += np.where(finite, flat**2, 0.0).sum(axis=1)

    def merge(self, other: "ChannelStats") -> None:
        """Add the sums of another accumulator."""
        self.count += other.count
        self.total += other.total
        self.squares += other.squares

    def mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and population standard deviation per channel."""
        assert (self.count > 0).all(), "a channel has no finite value"
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.squares / self.count - mean**2, 0.0))
        return mean, std


def save_norm_stats(
    path: Path, x_stats: ChannelStats, y_stats: ChannelStats, n_chips: int, target: str = "drift"
) -> dict:
    """Write mean and standard deviation of inputs and targets to JSON."""
    x_mean, x_std = x_stats.mean_std()
    y_mean, y_std = y_stats.mean_std()
    stats = {
        "n_chips": n_chips,
        "target": target,
        "inputs": {
            b: {"mean": float(m), "std": float(s)}
            for b, m, s in zip(INPUT_BANDS, x_mean, x_std, strict=True)
        },
        "targets": {
            b: {"mean": float(m), "std": float(s)}
            for b, m, s in zip(TARGET_BANDS, y_mean, y_std, strict=True)
        },
    }
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_norm_stats(
    path: Path, target: str = "drift"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read normalisation statistics in the band order of the chips."""
    stats = json.loads(path.read_text(encoding="utf-8"))
    stored = stats.get("target", "drift")
    assert stored == target, (
        f"{path} holds statistics for target {stored}, not {target}; rerun task 10"
    )
    arrays = []
    for group, bands in (("inputs", INPUT_BANDS), ("targets", TARGET_BANDS)):
        for key in ("mean", "std"):
            arrays.append(
                np.array([stats[group][b][key] for b in bands], dtype="float32").reshape(-1, 1, 1)
            )
    x_mean, x_std, y_mean, y_std = arrays
    assert (x_std > 0).all() and (y_std > 0).all(), f"{path}: zero standard deviation"
    return x_mean, x_std, y_mean, y_std
