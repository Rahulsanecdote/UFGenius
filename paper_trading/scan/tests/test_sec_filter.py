"""2026-12-01 SEC filter regression (uses edgar_cache; skips if EDGAR is unreachable)."""
import os, sys
from datetime import datetime
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "penny"))
import sec_filter as sf


def _c(sym, day, hm):
    r = sf.check(sym, day, datetime.strptime(f"{day} {hm}", "%Y-%m-%d %H:%M").replace(tzinfo=sf.ET))
    if r.get("error"):
        pytest.skip(r["error"])
    return r


@pytest.mark.parametrize("sym,day,want", [
    ("SEER", "2026-11-30", True),   # common-stock Dutch auction self-tender
    ("RPID", "2026-11-16", True),   # Merck tender, 14D-9 to come
    ("MNDO", "2026-11-10", True),   # "MIND CTI to be acquired by Enghouse in all-cash transaction"
    ("KDK", "2026-11-23", False),   # tender for OPTIONS
    ("SKYA", "2026-11-25", False),  # tender for warrants
    ("DXLG", "2026-11-18", False),  # proxy history quoting old cash bids
    ("INTZ", "2026-11-30", False),  # dilution only -> caution, not skip
])
def test_skip(sym, day, want):
    assert _c(sym, day, "16:00")["skip"] is want


def test_no_lookahead():
    assert _c("SEER", "2026-11-30", "07:00")["skip"] is False  # SC TO-I accepted 07:10 ET
    assert _c("SEER", "2026-11-30", "07:15")["skip"] is True


def test_dilution_is_caution():
    r = _c("INTZ", "2026-11-30", "09:32")
    assert r["dilution_flag"] and not r["skip"]
