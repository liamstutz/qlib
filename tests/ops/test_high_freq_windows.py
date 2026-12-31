import numpy as np
import pandas as pd
import pytest

from qlib.contrib.ops import high_freq
from qlib.data import cache
from qlib.data.base import Feature


@pytest.fixture
def volume(monkeypatch):
    monkeypatch.setattr(cache, "H", {"f": {}})
    monkeypatch.setattr(high_freq, "get_calendar_day", lambda freq: np.zeros(8))
    feature = Feature("volume")
    monkeypatch.setattr(feature, "load", lambda *args: pd.Series(np.arange(1.0, 9.0)))
    return feature


def test_day_cumsum_caches_each_trading_window(volume):
    morning = high_freq.DayCumsum(volume, "9:30", "11:29", 30)
    afternoon = high_freq.DayCumsum(volume, "13:00", "14:59", 30)

    np.testing.assert_array_equal(morning.load("A", 0, 7, "30min"), [1, 3, 6, 10, 0, 0, 0, 0])
    np.testing.assert_array_equal(afternoon.load("A", 0, 7, "30min"), [0, 0, 0, 0, 5, 11, 18, 26])
    assert str(morning) != str(high_freq.DayCumsum(volume, "9:30", "11:29", 15))


def test_cut_caches_each_boundary(volume):
    left = high_freq.Cut(volume, left=2)
    right = high_freq.Cut(volume, right=-2)
    both = high_freq.Cut(volume, left=2, right=-2)

    np.testing.assert_array_equal(left.load("A", 0, 7, "30min"), [3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(right.load("A", 0, 7, "30min"), [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(both.load("A", 0, 7, "30min"), [3, 4, 5, 6])
