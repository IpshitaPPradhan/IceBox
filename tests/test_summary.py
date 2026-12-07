"""Tests for the wind-drift statistics on synthetic inputs with known answers."""

import numpy as np
import pytest

from icebox_step1 import summary
from icebox_step1.config import in_shard, parse_shard


def test_turning_right_known_angle() -> None:
    """Wind towards +x, drift 40 degrees clockwise of it (y up) is turned 40 deg right."""
    angle = np.radians(-40.0)
    drift = (np.cos(angle), np.sin(angle))
    assert summary.turning_right_deg((1.0, 0.0), drift) == pytest.approx(40.0)
    assert summary.turning_right_deg((1.0, 0.0), (np.cos(-angle), np.sin(-angle))) == pytest.approx(
        -40.0
    )


def test_wind_drift_stats_image_convention() -> None:
    """Image v points down: wind +x, drift 2 % of it turned 40 deg right gives ratio 2, turn 40."""
    wind_u, wind_v = np.full((4, 4), 10.0), np.zeros((4, 4))
    angle = np.radians(40.0)
    drift_u = np.full((4, 4), 0.2 * np.cos(angle))
    drift_v = np.full((4, 4), 0.2 * np.sin(angle))  # image down = clockwise = right of +x
    stats = summary.wind_drift_stats(wind_u, wind_v, drift_u, drift_v)
    assert stats["drift_wind_ratio_pct"] == pytest.approx(2.0)
    assert stats["turning_right_deg"] == pytest.approx(40.0)


def test_wind_difference_wraps_direction() -> None:
    """Directions 170 and -170 degrees differ by -20, not 340; speeds are compared separately."""
    a = (np.cos(np.radians(170)) * 5, np.sin(np.radians(170)) * 5)
    b = (np.cos(np.radians(-170)) * 4, np.sin(np.radians(-170)) * 4)
    diff = summary.wind_difference(a, b)
    assert diff["direction_diff_deg"] == pytest.approx(-20.0)
    assert diff["speed_diff_m_s"] == pytest.approx(1.0) and diff["speed_ratio"] == pytest.approx(
        1.25
    )


def test_shards_partition_the_work() -> None:
    """Every position belongs to exactly one of N shards; no shard means everything."""
    shards = [parse_shard(f"{k}/4") for k in range(4)]
    owners = [[in_shard(p, s) for s in shards].count(True) for p in range(10)]
    assert owners == [1] * 10
    assert in_shard(3, parse_shard(None))
    with pytest.raises(AssertionError):
        parse_shard("4/4")
