import numpy as np
import pandas as pd
import pytest

from qlib.contrib.eva.alpha import calc_ic


@pytest.mark.parametrize("dropna", [True, False])
def test_empty_ic_keeps_date_index(dropna):
    dates = pd.DatetimeIndex([], name="trade_date", tz="UTC")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]])
    empty = pd.Series(index=index, dtype=float)

    ic, rank_ic = calc_ic(empty, empty, date_col="trade_date", dropna=dropna)

    for result in (ic, rank_ic):
        pd.testing.assert_series_equal(result, pd.Series(index=dates, dtype=float))


@pytest.mark.parametrize("dropna", [True, False])
def test_ic_uses_pairwise_ranks_with_ties_and_missing_instruments(dropna):
    dates = pd.DatetimeIndex(["2024-04-02", "2024-04-01"], name="datetime")
    index = pd.MultiIndex.from_product([dates, list("ABCDE")], names=["datetime", "instrument"])
    pred = pd.Series([1, 2, 3, 3, 8, 5, 5, 5, 5, 5], index=index, dtype=float)
    label = pd.Series([4, np.nan, 1, 2, 3, 1, 2, 3, 4, 5], index=index).iloc[::-1]

    ic, rank_ic = calc_ic(pred, label, dropna=dropna)

    # Rank the four valid pairs only. The tied predictions share rank 2.5.
    want_ic = np.corrcoef([1, 3, 3, 8], [4, 1, 2, 3])[0, 1]
    want_rank_ic = np.corrcoef([1, 2.5, 2.5, 4], [4, 1, 2, 3])[0, 1]
    for result, value in ((ic, want_ic), (rank_ic, want_rank_ic)):
        expected = pd.Series([np.nan, value], index=dates.sort_values())
        pd.testing.assert_series_equal(result, expected.dropna() if dropna else expected)


def test_rank_ic_excludes_dates_without_pairs_when_dropping_nan():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-03-01", periods=2), ["A", "B"]], names=["datetime", "instrument"]
    )
    pred = pd.Series([1, 2, None, 4], index=index, dtype="Int64")
    label = pd.Series([4, 3, 2, None], index=index, dtype="Int64")
    _, rank_ic = calc_ic(pred, label, dropna=True)
    expected = pd.Series([-1.0], index=pd.DatetimeIndex(["2024-03-01"], name="datetime"))
    pd.testing.assert_series_equal(rank_ic, expected)
