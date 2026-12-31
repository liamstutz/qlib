import pandas as pd
import pytest

from qlib.backtest.exchange import Exchange
from qlib.backtest.high_performance_ds import NumpyQuote
from qlib.constant import REG_CN, REG_TW, REG_US


def make_quote(region, times):
    index = pd.MultiIndex.from_product([["X"], times], names=["instrument", "datetime"])
    frame = pd.DataFrame({"$volume": [10.0, 30.0], "$close": [1.0, 2.0]}, index=index)
    return NumpyQuote(frame, freq="1min", region=region)


@pytest.mark.parametrize(
    "region, start, end",
    [
        (REG_CN, "2024-05-06 11:29", "2024-05-06 13:00"),
        (REG_CN, "2024-05-06 14:59", "2024-05-07 09:30"),
        (REG_US, "2024-05-06 15:59", "2024-05-07 09:30"),
        (REG_TW, "2024-05-06 13:25", "2024-05-06 13:26"),
    ],
)
def test_quote_includes_next_bar_across_session_boundary(region, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    quote = make_quote(region, [start, end])
    before = end - pd.Timedelta(seconds=1)
    assert quote.get_data("X", start, before, "$volume", "sum") == 10
    assert quote.get_data("X", start, end, "$volume", "sum") == 40
    assert quote.get_data("X", start, end, "$close", "last") == 2
    assert list(quote.get_data("X", start, end, "$close").data) == [1, 2]


def test_short_window_without_a_bar_at_the_start():
    first = pd.Timestamp("2024-05-06 09:30")
    second = first + pd.Timedelta(minutes=1)
    quote = make_quote(REG_US, [first, second])
    start = first + pd.Timedelta(seconds=30)
    assert quote.get_data("X", start, second, "$close", "last") == 2
    assert quote.get_data("X", start, second - pd.Timedelta(seconds=1), "$close", "last") is None


def test_valid_close_after_break_prevents_false_suspension():
    start = pd.Timestamp("2024-05-06 11:29")
    end = pd.Timestamp("2024-05-06 13:00")
    index = pd.MultiIndex.from_product([["X"], [start, end]], names=["instrument", "datetime"])
    frame = pd.DataFrame({"$close": [float("nan"), 3.0]}, index=index)
    exchange = Exchange.__new__(Exchange)
    exchange.quote = NumpyQuote(frame, freq="1min", region=REG_CN)
    assert exchange.check_stock_suspended("X", start, start)
    assert not exchange.check_stock_suspended("X", start, end)
