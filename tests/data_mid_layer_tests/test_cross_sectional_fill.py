import numpy as np
import pandas as pd

from qlib.data.dataset.processor import CSZFillna


def test_fill_preserves_interleaved_duplicate_rows_and_other_fields():
    index = pd.MultiIndex.from_arrays([[1, 2, 1, 2, 1], ["A", "A", "B", "A", "A"]], names=["datetime", "instrument"])
    frame = pd.DataFrame(
        {
            ("feature", "price"): [1.0, 3.0, 5.0, np.nan, np.nan],
            ("feature", "volume"): [np.nan, 6.0, np.nan, 8.0, np.nan],
            ("label", "return"): [np.nan, 1.0, 2.0, np.nan, 4.0],
        },
        index=index,
    )
    expected = frame.copy()
    expected[("feature", "price")] = [1.0, 3.0, 5.0, 3.0, 3.0]

    result = CSZFillna(fields_group="feature")(frame)

    assert result is frame
    pd.testing.assert_frame_equal(result, expected)


def test_fill_keeps_observed_values_without_a_date():
    index = pd.MultiIndex.from_arrays([["A", "B", "C", "D"], [1, np.nan, 1, np.nan]], names=["instrument", "datetime"])
    frame = pd.DataFrame({"price": [2.0, 7.0, np.nan, np.nan]}, index=index)

    result = CSZFillna()(frame)

    pd.testing.assert_frame_equal(result, pd.DataFrame({"price": [2.0, 7.0, 2.0, np.nan]}, index=index))
