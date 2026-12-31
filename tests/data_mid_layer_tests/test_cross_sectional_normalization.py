import numpy as np
import pandas as pd
import pytest

from qlib.data.dataset.processor import CSZScoreNorm
from qlib.utils.data import robust_zscore, zscore


@pytest.mark.parametrize("method, normalize", [("zscore", zscore), ("robust", robust_zscore)])
@pytest.mark.parametrize("date_first", [True, False])
def test_normalization_keeps_duplicate_observations_in_input_order(method, normalize, date_first):
    dates = pd.to_datetime(["2025-01-03", "2025-01-02"] * 3)
    index = pd.MultiIndex.from_arrays([dates, ["X", "Y", "Z", "Y", "X", "Z"]], names=["datetime", "instrument"])
    if not date_first:
        index = index.swaplevel()
    frame = pd.DataFrame(
        {
            ("feature", "a"): [1.0, 40.0, 2.0, 10.0, 4.0, 20.0],
            ("feature", "b"): [np.nan, 2.0, 6.0, 8.0, 5.0, 3.0],
            ("label", "y"): np.arange(6),
        },
        index=index,
    )
    expected = frame.copy()
    for rows in ([0, 2, 4], [1, 3, 5]):
        expected.iloc[rows, :2] = normalize(frame.iloc[rows, :2]).to_numpy()

    result = CSZScoreNorm(fields_group="feature", method=method)(frame)

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("size", [0, 2])
def test_normalization_without_any_date_groups(size):
    index = pd.MultiIndex.from_arrays([[pd.NaT] * size, range(size)], names=["datetime", "instrument"])
    frame = pd.DataFrame({"price": np.ones(size)}, index=index)

    result = CSZScoreNorm()(frame)

    pd.testing.assert_frame_equal(result, pd.DataFrame({"price": np.full(size, np.nan)}, index=index))
