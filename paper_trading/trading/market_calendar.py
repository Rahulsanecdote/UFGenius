#!/usr/bin/env python3
"""NYSE trading-day / half-day calendar for the paper trading system (stdlib only).

Rules are hand-coded from the NYSE holiday + early-close rules and cross-checked against
pandas_market_calendars (NYSE) for 2020-2030 by tests/test_market_calendar.py
(run with the separate check venv /workspace/scan/.venv-calcheck, which has pandas_market_calendars;
the production venv does not need it). Times are America/New_York.

Main API
    is_trading_day(d)        -> bool   (weekday, not an NYSE holiday)
    is_holiday(d)            -> bool   (weekday NYSE full closure)
    is_half_day(d)           -> bool   (13:00 ET early close)
    session_open(d)          -> datetime 09:30 ET or None
    session_close(d)         -> datetime 16:00 / 13:00 ET or None
    close_hm(d)              -> "16:00" / "13:00" / None
    close_relative_hm(hm, d) -> shift a close-anchored cutoff by the early-close amount
                                ("15:50" -> "12:50" on half days, unchanged on normal days)
    cap_hm(hm, d, minutes_before_close=0) -> min(hm, close - minutes) for absolute windows
    next_trading_day(d) / previous_trading_day(d)
    holiday_name(d), session_info(d) -> dict
CLI
    python3 market_calendar.py [YYYY-MM-DD]          # JSON for the date (default today ET)
    python3 market_calendar.py --check [YYYY-MM-DD]  # exit 0 trading day, 3 closed
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Dict, Optional, Union
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
NORMAL_OPEN = "09:30"
NORMAL_CLOSE = "16:00"
EARLY_CLOSE = "13:00"

# One-off closures not covered by the standing rules (e.g. national days of mourning).
SPECIAL_CLOSURES: Dict[date, str] = {
    date(2018, 12, 5): "National Day of Mourning (G.H.W. Bush)",
    date(2025, 1, 9): "National Day of Mourning (Carter)",
}
SPECIAL_EARLY_CLOSES: Dict[date, str] = {}

DateLike = Union[date, datetime, str, None]


def _to_date(d: DateLike) -> date:
    if d is None:
        return datetime.now(ET).date()
    if isinstance(d, datetime):
        if d.tzinfo is not None:
            d = d.astimezone(ET)
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d.strip()[:10])
    # pandas Timestamp and similar
    if hasattr(d, "date"):
        return d.date()  # type: ignore[union-attr]
    raise TypeError("unsupported date: %r" % (d,))


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    off = (weekday - first.weekday()) % 7
    return first + timedelta(days=off + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def holidays(year: int) -> Dict[date, str]:
    """NYSE full-day closures that fall in calendar year `year`."""
    h: Dict[date, str] = {}
    ny = date(year, 1, 1)
    if ny.weekday() == 6:
        h[ny + timedelta(days=1)] = "New Year's Day (observed)"
    elif ny.weekday() < 5:
        h[ny] = "New Year's Day"
    # Saturday New Year's: NYSE does NOT close the prior Friday.
    if year >= 1998:
        h[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    h[_nth_weekday(year, 2, 0, 3)] = "Washington's Birthday"
    h[_easter(year) - timedelta(days=2)] = "Good Friday"
    h[_last_weekday(year, 5, 0)] = "Memorial Day"
    if year >= 2022:
        h[_observed(date(year, 6, 19))] = "Juneteenth"
    h[_observed(date(year, 7, 4))] = "Independence Day"
    h[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    h[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
    h[_observed(date(year, 12, 25))] = "Christmas Day"
    for d, name in SPECIAL_CLOSURES.items():
        if d.year == year:
            h[d] = name
    return h


@lru_cache(maxsize=None)
def early_closes(year: int) -> Dict[date, str]:
    """NYSE 13:00 ET early closes in `year`."""
    hol = holidays(year)
    e: Dict[date, str] = {}
    tg = _nth_weekday(year, 11, 3, 4)
    e[tg + timedelta(days=1)] = "Day after Thanksgiving"
    j3 = date(year, 7, 3)
    if j3.weekday() < 4 and j3 not in hol:  # Mon-Thu; July 4 is then Tue-Fri
        e[j3] = "Independence Day Eve"
    c24 = date(year, 12, 24)
    if c24.weekday() < 5 and c24 not in hol:
        e[c24] = "Christmas Eve"
    for d, name in SPECIAL_EARLY_CLOSES.items():
        if d.year == year:
            e[d] = name
    return e


def holiday_name(d: DateLike = None) -> Optional[str]:
    dd = _to_date(d)
    return holidays(dd.year).get(dd)


def is_holiday(d: DateLike = None) -> bool:
    dd = _to_date(d)
    return dd.weekday() < 5 and dd in holidays(dd.year)


def is_trading_day(d: DateLike = None) -> bool:
    dd = _to_date(d)
    return dd.weekday() < 5 and dd not in holidays(dd.year)


def is_half_day(d: DateLike = None) -> bool:
    dd = _to_date(d)
    return is_trading_day(dd) and dd in early_closes(dd.year)


def close_hm(d: DateLike = None) -> Optional[str]:
    if not is_trading_day(d):
        return None
    return EARLY_CLOSE if is_half_day(d) else NORMAL_CLOSE


def open_hm(d: DateLike = None) -> Optional[str]:
    return NORMAL_OPEN if is_trading_day(d) else None


def _at(dd: date, hm: str) -> datetime:
    h, m = (int(x) for x in hm.split(":"))
    return datetime.combine(dd, time(h, m), tzinfo=ET)


def session_open(d: DateLike = None) -> Optional[datetime]:
    dd = _to_date(d)
    return _at(dd, NORMAL_OPEN) if is_trading_day(dd) else None


def session_close(d: DateLike = None) -> Optional[datetime]:
    dd = _to_date(d)
    hm = close_hm(dd)
    return _at(dd, hm) if hm else None


def _hm_to_min(hm: str) -> int:
    h, m = hm.strip()[:5].split(":")
    return int(h) * 60 + int(m)


def _min_to_hm(x: int) -> str:
    x = max(0, min(x, 23 * 60 + 59))
    return "%02d:%02d" % divmod(x, 60)


def early_close_shift_minutes(d: DateLike = None) -> int:
    """Minutes the session is shortened by (180 on a 13:00 half day, else 0)."""
    hm = close_hm(d)
    if not hm:
        return 0
    return _hm_to_min(NORMAL_CLOSE) - _hm_to_min(hm)


def close_relative_hm(hm: str, d: DateLike = None) -> str:
    """Shift a cutoff that is anchored to the 16:00 close (EOD flatten, last entry) so it keeps
    the same distance from the actual close. 15:50 -> 12:50 on a half day."""
    return _min_to_hm(_hm_to_min(hm) - early_close_shift_minutes(d))


def cap_hm(hm: str, d: DateLike = None, minutes_before_close: int = 0) -> str:
    """Absolute window end (e.g. options entry window 12:00): keep it, but never later than
    close - minutes_before_close."""
    c = close_hm(d) or NORMAL_CLOSE
    return _min_to_hm(min(_hm_to_min(hm), _hm_to_min(c) - minutes_before_close))


def next_trading_day(d: DateLike = None) -> date:
    dd = _to_date(d) + timedelta(days=1)
    while not is_trading_day(dd):
        dd += timedelta(days=1)
    return dd


def previous_trading_day(d: DateLike = None) -> date:
    dd = _to_date(d) - timedelta(days=1)
    while not is_trading_day(dd):
        dd -= timedelta(days=1)
    return dd


def is_market_open(dt: Optional[datetime] = None) -> bool:
    dt = (dt or datetime.now(ET)).astimezone(ET) if (dt is None or dt.tzinfo) else dt.replace(tzinfo=ET)
    o, c = session_open(dt), session_close(dt)
    return bool(o and c and o <= dt < c)


def session_info(d: DateLike = None) -> dict:
    dd = _to_date(d)
    td = is_trading_day(dd)
    return {
        "date": dd.isoformat(),
        "weekday": dd.strftime("%A"),
        "trading_day": td,
        "holiday": holiday_name(dd) if dd.weekday() < 5 else None,
        "weekend": dd.weekday() >= 5,
        "half_day": is_half_day(dd),
        "half_day_reason": early_closes(dd.year).get(dd) if is_half_day(dd) else None,
        "open_et": open_hm(dd),
        "close_et": close_hm(dd),
        "flatten_et": close_relative_hm("15:50", dd) if td else None,
        "next_trading_day": next_trading_day(dd).isoformat(),
        "previous_trading_day": previous_trading_day(dd).isoformat(),
    }


def _main(argv) -> int:
    args = [a for a in argv if not a.startswith("--")]
    d = args[0] if args else None
    info = session_info(d)
    print(json.dumps(info))
    if "--check" in argv:
        return 0 if info["trading_day"] else 3
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
