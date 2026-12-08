"""Evaluation metrics in physical units (m/s; divergence in 1/day)."""

import warnings

import numpy as np

METRICS = (
    "rmse_u",
    "rmse_v",
    "rmse_vec",
    "mae_speed",
    "bias_speed",
    "angle_mae_deg",
    "rmse_div",
    "corr_div",
)
PIXEL_M = 100.0
DIV_BLOCK = 64
SECONDS_PER_DAY = 86400.0


def block_mean(field: np.ndarray, block: int) -> np.ndarray:
    """Mean over non-overlapping block x block squares, ignoring NaN; partial edges dropped."""
    c, h, w = field.shape
    h, w = h // block * block, w // block * block
    blocks = field[:, :h, :w].reshape(c, h // block, block, w // block, block)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(2, 4))


def coarse_divergence(
    field: np.ndarray, block: int = DIV_BLOCK, pixel_m: float = PIXEL_M
) -> np.ndarray:
    """Divergence in 1/day of the block-averaged field (central differences, inner blocks)."""
    u, v = block_mean(field, block)
    spacing = block * pixel_m
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * spacing)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * spacing)
    return (du_dx + dv_dy) * SECONDS_PER_DAY


def coarse_deformation(
    field: np.ndarray, block: int, pixel_m: float = PIXEL_M
) -> tuple[np.ndarray, np.ndarray]:
    """Divergence and maximum shear in 1/day of the block-averaged field (inner blocks)."""
    u, v = block_mean(field, block)
    spacing = 2 * block * pixel_m
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / spacing
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / spacing
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / spacing
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / spacing
    shear = np.sqrt((du_dx - dv_dy) ** 2 + (du_dy + dv_dx) ** 2)
    return (du_dx + dv_dy) * SECONDS_PER_DAY, shear * SECONDS_PER_DAY


class PooledDeformation:
    """Divergence and shear of a forecast against the reference on coarse blocks, all chips."""

    def __init__(self, block: int) -> None:
        """Start empty lists."""
        self.block = block
        self.pairs: dict[str, list[np.ndarray]] = {
            "div_p": [],
            "div_t": [],
            "shear_p": [],
            "shear_t": [],
        }

    def add(self, pred: np.ndarray, truth: np.ndarray) -> None:
        """Add one chip."""
        div_p, shear_p = coarse_deformation(pred, self.block)
        div_t, shear_t = coarse_deformation(truth, self.block)
        ok = np.isfinite(div_p) & np.isfinite(div_t)
        for key, values in (
            ("div_p", div_p),
            ("div_t", div_t),
            ("shear_p", shear_p),
            ("shear_t", shear_t),
        ):
            self.pairs[key].append(values[ok])

    def result(self) -> dict[str, float]:
        """RMSE and correlation of divergence and shear over all blocks of all chips."""
        out = {}
        for name in ("div", "shear"):
            p = np.concatenate(self.pairs[f"{name}_p"])
            t = np.concatenate(self.pairs[f"{name}_t"])
            out[f"rmse_{name}"] = float(np.sqrt(np.mean((p - t) ** 2))) if p.size else float("nan")
            out[f"corr_{name}"] = (
                float(np.corrcoef(p, t)[0, 1])
                if p.size > 2 and p.std() > 0 and t.std() > 0
                else float("nan")
            )
        return out


def sample_at(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Values of a (2, H, W) field at pixels, shaped (2, N, 1) for the pooled metrics."""
    return field[:, rows, cols][:, :, None]


def drift_metrics(pred: np.ndarray, truth: np.ndarray, min_speed: float = 0.02) -> dict[str, float]:
    """Errors of one predicted drift field against the reference.

    Divergence is compared on `DIV_BLOCK`-pixel blocks (6.4 km at 100 m), in 1/day, because
    the reference is interpolated from vectors a few kilometres apart.
    """
    ok = np.isfinite(truth).all(axis=0) & np.isfinite(pred).all(axis=0)
    du, dv = pred[0][ok] - truth[0][ok], pred[1][ok] - truth[1][ok]
    speed_p = np.hypot(pred[0][ok], pred[1][ok])
    speed_t = np.hypot(truth[0][ok], truth[1][ok])
    moving = speed_t >= min_speed
    angle = np.arctan2(pred[1][ok], pred[0][ok]) - np.arctan2(truth[1][ok], truth[0][ok])
    angle = np.abs((np.degrees(angle) + 180.0) % 360.0 - 180.0)
    div_p = coarse_divergence(np.where(ok, pred, np.nan))
    div_t = coarse_divergence(np.where(ok, truth, np.nan))
    both = np.isfinite(div_p) & np.isfinite(div_t)
    div_p, div_t = div_p[both], div_t[both]
    corr = (
        float(np.corrcoef(div_p, div_t)[0, 1])
        if div_p.size > 2 and div_p.std() > 0 and div_t.std() > 0
        else np.nan
    )
    return {
        "rmse_u": float(np.sqrt(np.mean(du**2))),
        "rmse_v": float(np.sqrt(np.mean(dv**2))),
        "rmse_vec": float(np.sqrt(np.mean(du**2 + dv**2))),
        "mae_speed": float(np.mean(np.abs(speed_p - speed_t))),
        "bias_speed": float(np.mean(speed_p - speed_t)),
        "angle_mae_deg": float(np.mean(angle[moving])) if moving.any() else float("nan"),
        "rmse_div": float(np.sqrt(np.mean((div_p - div_t) ** 2))) if div_p.size else float("nan"),
        "corr_div": float(corr),
    }


def field_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Vector RMSE between two fields over pixels finite in both."""
    ok = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
    return float(np.sqrt(np.mean((a[0][ok] - b[0][ok]) ** 2 + (a[1][ok] - b[1][ok]) ** 2)))


POOLED_KEYS = (
    "n",
    "sq_u",
    "sq_v",
    "sq_speed",
    "abs_speed",
    "angle",
    "n_angle",
    "sp",
    "st",
    "spp",
    "stt",
    "spt",
)


class PooledMetrics:
    """Pixel-pooled sums over many chips, for metrics that weigh every pixel equally.

    Skill is 1 - MSE / MSE_persistence with both MSEs pooled over all pixels, and the speed
    correlation is computed over all pixels at once.
    """

    def __init__(self, min_speed: float = 0.02) -> None:
        """Start empty sums."""
        self.min_speed = min_speed
        self.sums = dict.fromkeys(POOLED_KEYS, 0.0)

    def add(self, pred: np.ndarray, truth: np.ndarray) -> None:
        """Add one chip."""
        ok = np.isfinite(truth).all(axis=0) & np.isfinite(pred).all(axis=0)
        pu, pv = pred[0][ok].astype("float64"), pred[1][ok].astype("float64")
        tu, tv = truth[0][ok].astype("float64"), truth[1][ok].astype("float64")
        sp, st = np.hypot(pu, pv), np.hypot(tu, tv)
        angle = np.abs(
            (np.degrees(np.arctan2(pv, pu) - np.arctan2(tv, tu)) + 180.0) % 360.0 - 180.0
        )
        moving = st >= self.min_speed
        s = self.sums
        s["n"] += pu.size
        s["sq_u"] += np.sum((pu - tu) ** 2)
        s["sq_v"] += np.sum((pv - tv) ** 2)
        s["sq_speed"] += np.sum((sp - st) ** 2)
        s["abs_speed"] += np.sum(np.abs(sp - st))
        s["angle"] += np.sum(angle[moving])
        s["n_angle"] += moving.sum()
        s["sp"] += sp.sum()
        s["st"] += st.sum()
        s["spp"] += np.sum(sp * sp)
        s["stt"] += np.sum(st * st)
        s["spt"] += np.sum(sp * st)

    def mse_vector(self) -> float:
        """Pooled vector MSE, (sum du^2 + sum dv^2) / n."""
        return (self.sums["sq_u"] + self.sums["sq_v"]) / max(self.sums["n"], 1)

    def result(self, persistence: "PooledMetrics") -> dict[str, float]:
        """Metrics from the sums."""
        s, n = self.sums, max(self.sums["n"], 1)
        cov = s["spt"] / n - (s["sp"] / n) * (s["st"] / n)
        var_p = s["spp"] / n - (s["sp"] / n) ** 2
        var_t = s["stt"] / n - (s["st"] / n) ** 2
        return {
            "rmse_u": float(np.sqrt(s["sq_u"] / n)),
            "rmse_v": float(np.sqrt(s["sq_v"] / n)),
            "rmse_vec": float(np.sqrt(self.mse_vector())),
            "rmse_speed": float(np.sqrt(s["sq_speed"] / n)),
            "mae_speed": float(s["abs_speed"] / n),
            "mean_abs_angle_deg": float(s["angle"] / max(s["n_angle"], 1)),
            "pearson_speed": float(cov / np.sqrt(var_p * var_t))
            if var_p > 0 and var_t > 0
            else float("nan"),
            "skill_vs_persistence": float(1.0 - self.mse_vector() / persistence.mse_vector()),
        }


def wind_factor_fit(wind: np.ndarray, drift: np.ndarray) -> tuple[float, float]:
    """Least-squares complex wind factor: drift ~ a * wind, with a = |a| exp(i theta)."""
    w = wind[0] + 1j * wind[1]
    d = drift[0] + 1j * drift[1]
    ok = np.isfinite(w) & np.isfinite(d)
    a = np.sum(np.conj(w[ok]) * d[ok]) / np.sum(np.abs(w[ok]) ** 2)
    return float(np.abs(a)), float(np.degrees(np.angle(a)))


def apply_wind_factor(wind: np.ndarray, factor: tuple[float, float]) -> np.ndarray:
    """Drift from wind with a complex factor."""
    a = factor[0] * np.exp(1j * np.radians(factor[1]))
    d = a * (wind[0] + 1j * wind[1])
    return np.stack([d.real, d.imag]).astype("float32")
