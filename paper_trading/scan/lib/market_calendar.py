"""Shim: re-export the shared NYSE calendar from /workspace/trading/market_calendar.py (stdlib only).
Use `from lib import market_calendar as mcal` (or `from .market_calendar import ...` inside lib)."""
import importlib.util as _ilu
import os as _os
import sys as _sys

_PATH = _os.environ.get("MARKET_CALENDAR_PATH", "/workspace/trading/market_calendar.py")
_mod = _sys.modules.get("market_calendar")
if _mod is None or getattr(_mod, "__file__", None) != _PATH:
    _spec = _ilu.spec_from_file_location("market_calendar", _PATH)
    _mod = _ilu.module_from_spec(_spec)
    _sys.modules["market_calendar"] = _mod
    _spec.loader.exec_module(_mod)

from market_calendar import *  # noqa: F401,F403,E402
from market_calendar import (  # noqa: E402
    ET, close_hm, open_hm, cap_hm, close_relative_hm, early_close_shift_minutes, early_closes, holiday_name,
    holidays, is_half_day, is_holiday, is_market_open, is_trading_day, next_trading_day,
    previous_trading_day, session_close, session_info, session_open,
)
