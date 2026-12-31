"""Nasdaq trade-halt feed (port of UFGenius src/data/halts.py). CLI: python -m lib.halts --check TICKER"""
from __future__ import annotations
import argparse, json, os, sys, time
import xml.etree.ElementTree as ET_
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Optional
from .bars import ET

FEED_URL = "https://www.nasdaqtrader.com/rss.aspx?feed=tradehalts"
CACHE = os.environ.get("HALTS_CACHE", "/workspace/trading/.halts_cache.json")
TTL = 60
RECENT_RESUME_MIN = 15   # treat names that resumed <15 min ago as unsafe (resumption whipsaw)
REASONS = {"LUDP": "LULD volatility pause", "LUDS": "LULD straddle", "T1": "news pending",
           "T2": "news released", "T3": "news/resumption times", "T12": "info requested",
           "H10": "SEC suspension", "H4": "non-compliance", "D": "delisted", "M": "volatility pause"}


@dataclass
class Halt:
    symbol: str
    reason_code: str = ""
    halted_at: Optional[datetime] = None
    resumes_at: Optional[datetime] = None

    @property
    def reason(self):
        return REASONS.get(self.reason_code.upper(), self.reason_code or "halted")

    def is_active(self, now):
        if self.halted_at and self.halted_at > now:
            return False
        return self.resumes_at is None or self.resumes_at > now


def _ln(tag):
    return tag.rsplit("}", 1)[-1].strip().lower()


def _dt(d, t):
    d, t = (d or "").strip(), (t or "").strip()
    if not d or not t:
        return None
    for df in ("%m/%d/%Y", "%Y-%m-%d"):
        for tf in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(f"{d} {t}", f"{df} {tf}").replace(tzinfo=ET)
            except ValueError:
                pass
    return None


def parse_feed(xml_text) -> list[Halt]:
    """Accepts str or bytes. The live feed starts with a UTF-8 BOM and has millisecond halt times."""
    if isinstance(xml_text, bytes):
        xml_text = xml_text.decode("utf-8-sig", errors="replace")
    xml_text = xml_text.lstrip("\ufeff").lstrip("\u00ef\u00bb\u00bf").lstrip()
    try:
        root = ET_.fromstring(xml_text)
    except Exception:
        return []
    out = []
    for item in root.iter():
        if _ln(item.tag) != "item":
            continue
        f = {_ln(c.tag): (c.text or "").strip() for c in item}
        sym = (f.get("issuesymbol") or "").upper()
        if sym:
            out.append(Halt(sym, f.get("reasoncode", ""), _dt(f.get("haltdate"), f.get("halttime")),
                            _dt(f.get("resumptiondate"), f.get("resumptiontradetime") or f.get("resumptionquotetime"))))
    return out


def fetch(cache_path: str = CACHE, ttl: int = TTL) -> tuple[list[Halt], bool]:
    """(records, feed_ok). Never raises. Uses a small JSON cache shared by all routines."""
    try:
        st = os.stat(cache_path)
        if time.time() - st.st_mtime < ttl:
            with open(cache_path) as fh:
                rows = json.load(fh)
            return [Halt(r["symbol"], r["reason_code"],
                         datetime.fromisoformat(r["halted_at"]) if r["halted_at"] else None,
                         datetime.fromisoformat(r["resumes_at"]) if r["resumes_at"] else None) for r in rows], True
    except Exception:
        pass
    try:
        import requests
        r = requests.get(FEED_URL, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        recs = parse_feed(r.content)
    except Exception:
        return [], False
    try:
        tmp = cache_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump([{**asdict(h), "halted_at": h.halted_at.isoformat() if h.halted_at else None,
                        "resumes_at": h.resumes_at.isoformat() if h.resumes_at else None} for h in recs], fh)
        os.replace(tmp, cache_path)
    except Exception:
        pass
    return recs, True


def status(symbol: str, records: list[Halt], now: Optional[datetime] = None, feed_ok: bool = True) -> dict:
    now = now or datetime.now(ET)
    sym = symbol.upper()
    mine = [h for h in records if h.symbol == sym]
    active = [h for h in mine if h.is_active(now)]
    recent = [h for h in mine if not h.is_active(now) and h.resumes_at and now - h.resumes_at < timedelta(minutes=RECENT_RESUME_MIN)]
    today = [h for h in mine if h.halted_at and h.halted_at.date() == now.date()]
    safe = feed_ok and not active and not recent
    reason = ("halt feed unavailable - treat as unknown" if not feed_ok else
              f"HALTED: {active[0].reason}" if active else
              f"resumed {int((now - recent[0].resumes_at).total_seconds() // 60)} min ago" if recent else "not halted")
    return {"symbol": sym, "halted": bool(active), "recently_resumed": bool(recent),
            "halts_today": len(today), "feed_ok": feed_ok, "safe_to_enter": safe, "reason": reason}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.halts")
    ap.add_argument("--check", nargs="+", metavar="TICKER")
    ap.add_argument("--list", action="store_true", help="list all currently active halts")
    a = ap.parse_args(argv)
    recs, ok = fetch()
    if a.list or not a.check:
        now = datetime.now(ET)
        print(json.dumps({"feed_ok": ok, "active": sorted({h.symbol for h in recs if h.is_active(now)})}))
        return 0
    res = [status(s, recs, feed_ok=ok) for s in a.check]
    print(json.dumps(res[0] if len(res) == 1 else res))
    return 0 if all(r["safe_to_enter"] for r in res) else 2


if __name__ == "__main__":
    sys.exit(main())
