"""SEC EDGAR dilution check (informational, fail-open).
  python -m lib.dilution TICKER [--days 30] [--refresh]
Looks for S-1/S-3/F-1/F-3 (+/A, ASR, MEF), 424B*, 8-K item 3.02 (unregistered equity sale) and 8-K 1.01 that
accompany offerings, filed in the last N days. CIK map (company_tickers.json) cached daily; submissions cached 1h.
risk: high   = 424B* prospectus / 8-K 3.02 in window (offering priced or shares issued)
      medium = registration statement (S-1/S-3/F-1/F-3 incl. amendments) in window (shelf / pending offering)
      low    = none found;  unknown = lookup failed or ticker not in EDGAR map.
User-Agent from $SEC_USER_AGENT, default below (SEC requires a contact string)."""
from __future__ import annotations
import argparse, json, os, sys, tempfile, time
from datetime import date, timedelta
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE, "edgar_cache")
CIK_MAP = os.path.join(CACHE_DIR, "company_tickers.json")
UA = os.environ.get("SEC_USER_AGENT", "UFGenius paper trading research")
TIMEOUT = 8
REG = ("S-1", "S-1/A", "S-1MEF", "S-3", "S-3/A", "S-3ASR", "S-3MEF", "F-1", "F-1/A", "F-1MEF", "F-3", "F-3/A", "F-3ASR", "F-3MEF")


def _get(url):
    r = requests.get(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _cached(path, ttl, fetch):
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl:
        with open(path) as f:
            return json.load(f)
    try:
        obj = fetch()
    except Exception:
        if os.path.exists(path):          # stale cache beats nothing
            with open(path) as f:
                return json.load(f)
        raise
    _write(path, obj)
    return obj


def cik_for(ticker):
    m = _cached(CIK_MAP, 86400, lambda: _get("https://www.sec.gov/files/company_tickers.json"))
    t = ticker.upper().replace(".", "-")
    for v in m.values():
        if v["ticker"].upper() == t:
            return int(v["cik_str"]), v.get("title")
    return None, None


def classify(form, items=""):
    f = (form or "").upper()
    items = items or ""
    if f.startswith("424B"):
        return "high", "prospectus (offering priced/takedown)"
    if f in ("8-K", "8-K/A") and "3.02" in items:
        return "high", "8-K 3.02 unregistered sale of equity"
    if f in REG:
        return "medium", "registration statement" + (" (shelf)" if f.startswith(("S-3", "F-3")) else "")
    return None, None


def scan_filings(sub, cik, days=30, today=None):
    today = today or date.today()
    cutoff = (today - timedelta(days=days)).isoformat()
    r = sub.get("filings", {}).get("recent", {})
    out = []
    n = len(r.get("form", []))
    for i in range(n):
        d = r["filingDate"][i]
        if d < cutoff:
            continue
        lvl, why = classify(r["form"][i], (r.get("items") or [""] * n)[i])
        if not lvl:
            continue
        acc = r["accessionNumber"][i]
        doc = (r.get("primaryDocument") or [""] * n)[i]
        out.append({"form": r["form"][i], "date": d, "level": lvl, "why": why, "items": (r.get("items") or [""] * n)[i],
                    "link": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}" if doc else
                            f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"})
    return out


def check(ticker, days=30, refresh=False):
    ticker = ticker.upper()
    res = {"ticker": ticker, "risk": "unknown", "days": days, "filings": []}
    try:
        cik, name = cik_for(ticker)
        if cik is None:
            res["reason"] = "ticker not in EDGAR company_tickers.json (foreign/OTC/ETF?)"
            return res
        res.update(cik=cik, name=name)
        path = os.path.join(CACHE_DIR, f"sub_{cik}.json")
        sub = _cached(path, 0 if refresh else 3600, lambda: _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
        fl = scan_filings(sub, cik, days)
        res["filings"] = fl
        lv = {f["level"] for f in fl}
        res["risk"] = "high" if "high" in lv else ("medium" if "medium" in lv else "low")
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.dilution")
    ap.add_argument("ticker")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    r = check(a.ticker, a.days, a.refresh)
    print(json.dumps(r, indent=1))
    return 3 if "error" in r else 0


if __name__ == "__main__":
    sys.exit(main())
