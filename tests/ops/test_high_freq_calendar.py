from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.ops import high_freq


@pytest.mark.parametrize("minute_first", [True, False])
def test_calendar_projections_are_independent(monkeypatch, minute_first):
    times = pd.to_datetime(["2025-01-02 09:30", "2025-01-02 10:00", "2025-01-03 09:30", "2025-01-03 10:00"])
    calendar = Mock()
    calendar.load_calendar.return_value = times
    monkeypatch.setattr(high_freq, "Cal", calendar)
    monkeypatch.setattr(high_freq, "H", {"c": {}})

    if minute_first:
        high_freq.get_calendar_minute(freq="1min")
    else:
        high_freq.get_calendar_day(freq="1min")

    feature = Mock()
    feature.load.return_value = pd.Series([10.0, 12.0, 20.0, 21.0])
    last = high_freq.DayLast(feature)._load_internal("A", 0, 3, "1min")
    np.testing.assert_array_equal(last, [12.0, 12.0, 21.0, 21.0])
    np.testing.assert_array_equal(high_freq.get_calendar_minute(freq="1min"), [1, 0, 1, 0])
    np.testing.assert_array_equal(high_freq.get_calendar_day(freq="1min"), times.date)
    assert calendar.load_calendar.call_count == 2
