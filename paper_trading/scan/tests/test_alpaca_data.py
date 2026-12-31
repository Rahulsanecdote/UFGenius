import os
import pytest
from lib import data, dilution


def test_dilution_user_agent_uses_environment():
    assert "example.com" not in dilution.UA
    assert dilution.UA == os.environ.get("SEC_USER_AGENT", "UFGenius paper trading research")


def test_alpaca_bars_to_df_market_hours_filter():
    raw = [
        {"t": "2026-10-23T12:00:00Z", "o": 10.0, "h": 10.5, "l": 9.8, "c": 10.2, "v": 1000, "vw": 10.1},  # 08:00 ET premarket
        {"t": "2026-10-23T13:35:00Z", "o": 10.2, "h": 10.8, "l": 10.1, "c": 10.7, "v": 5000, "vw": 10.5},  # 09:35 ET RTH
    ]
    df_rth = data._raw_to_df(raw, prepost=False)
    df_all = data._raw_to_df(raw, prepost=True)
    assert len(df_rth) == 1
    assert len(df_all) == 2
    assert list(df_rth.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df_rth["Close"].iloc[0] == pytest.approx(10.7)
