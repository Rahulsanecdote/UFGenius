from lib.features import vwap, opening_range, relative_volume, atr, true_range
from lib.bars import normalize
import pandas as pd


def test_vwap_weights_volume(bars):
    s = bars([(1, 1, 1, 1, 100), (2, 2, 2, 2, 300)])
    assert abs(vwap(s) - 1.75) < 1e-9


def test_opening_range(bars):
    s = bars([(1, 1.1 + i * .01, .9, 1, 10) for i in range(8)])
    o = opening_range(s)
    assert abs(o["high"] - 1.15) < 1e-9 and o["low"] == .9 and o["complete"]


def test_rvol_prorated(bars):
    s = bars([(1, 1, 1, 1, 1000)] * 39)  # half day
    assert abs(relative_volume(s, 39000) - 2.0) < 1e-9
    assert relative_volume(s, 0) is None


def test_true_range_counts_gap(bars):
    s = bars([(1, 1, 1, 1, 1), (1.5, 1.6, 1.5, 1.55, 1)])
    assert abs(true_range(s).iloc[1] - 0.6) < 1e-9
    assert atr(s) > 0


def test_normalize_lowercase_csv():
    df = pd.DataFrame({"begins_at": ["2026-10-20T13:30:00Z", "2026-10-20T13:35:00Z"], "open_price": [1, 2],
                       "high_price": [1, 2], "low_price": [1, 2], "close_price": [1, 2], "volume": [5, 6]})
    n = normalize(df)
    assert list(n.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert n.index[0].hour == 9 and n.index[0].minute == 30
