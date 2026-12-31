import numpy as np
import pandas as pd
import pytest

from qlib.contrib.eva.alpha import calc_long_short_return


@pytest.mark.parametrize("dropna", [True, False])
def test_empty_long_short_returns_are_series(dropna):
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=1, tz="UTC"), ["A"]], names=["day", "stock"]
    )
    pred = pd.Series([np.nan], index=index)
    if not dropna:
        pred = pred.iloc[:0]

    spread, average = calc_long_short_return(pred, pred, date_col="day", dropna=dropna)

    for result in (spread, average):
        assert isinstance(result, pd.Series)
        assert result.empty
        assert result.index.name == "day"
        assert str(result.index.tz) == "UTC"


@pytest.mark.parametrize("dropna", [True, False])
def test_long_short_selection_keeps_first_ties_and_counts_missing_rows(dropna):
    index = pd.MultiIndex.from_product([[2, 1], list("ABCDE")], names=["datetime", "instrument"])
    pred = pd.Series([5, 5, 5, 3, 1, 1, np.nan, np.nan, np.nan, 2], index=index)
    label = pd.Series([10, 8, 4, 6, 2, 2, 12, 10, 3, 8], index=index)

    spread, average = calc_long_short_return(pred, label.iloc[::-1], quantile=0.4, dropna=dropna)

    dates = pd.Index([1, 2], name="datetime")
    # Only two predictions survive filtering on day one, so the tail size
    # falls to zero. Otherwise the two valid scores fill both tails.
    pd.testing.assert_series_equal(spread, pd.Series([np.nan if dropna else 0.0, 2.5], index=dates))
    pd.testing.assert_series_equal(average, pd.Series([5.0 if dropna else 7.0, 6.0], index=dates, name="label"))


def test_nullable_returns_keep_missing_spread():
    index = pd.MultiIndex.from_product([[1, 2], list("AB")], names=["datetime", "instrument"])
    pred = pd.Series([1, 2, 3, 4], index=index)
    label = pd.Series([np.inf, np.inf, 3, 5], index=index, dtype="Float64")

    spread, _ = calc_long_short_return(pred, label, quantile=0.5)

    assert spread.isna().tolist() == [True, False]
    assert spread.loc[2] == 1
