import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, pytest
from lib.bars import ET


def make_bars(rows, day="2026-10-20", start="09:30", freq="5min"):
    """rows: list of (o,h,l,c,v)."""
    idx = pd.date_range(pd.Timestamp(f"{day} {start}", tz=ET), periods=len(rows), freq=freq)
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


@pytest.fixture
def bars():
    return make_bars
