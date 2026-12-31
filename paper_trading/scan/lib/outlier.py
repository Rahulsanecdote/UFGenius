"""OUTLIER_RUNNER + STRONG_RUNNER alerts (2026-12-07). ALERT ONLY - never an entry, never an order.

Tiers (any price, no extension cap, dollar volume >= $1M vs prior close):
  OUTLIER       chg >= 100%
  STRONG_RUNNER chg >= 50% and < 100%

Universe (widened): every row in scan/latest.csv (scan.py's own mover universe, unfiltered) PLUS live Yahoo
screens that are NOT price-banded: day_gainers / small_cap_gainers / aggressive_small_caps (count 250) and a
custom EquityQuery percentchange > 50 screen (US exchanges, sorted by % change). Live quote fields win over
the 5-min CSV row when both exist (CSV rvol, being time-of-day adjusted, is kept).

Dedupe: READ-ONLY. The parent writes reported_<day>.json["outlier_delivered_to_rahul"] after sending.
  OUTLIER keys:       "TICKER" (bare, legacy) or "TICKER|OUTLIER". A bare TICKER counts as already delivered
                      for the OUTLIER tier.
  STRONG_RUNNER keys: "TICKER|STRONG". A 50% alert must fire again if the name later crosses 100%.
  Skip STRONG_RUNNER when the bare ticker is already in penny_delivered_to_rahul (gappers already alerted),
  unless the name has crossed 100% (OUTLIER still fires). Also skip STRONG if the OUTLIER tier is already
  delivered for that ticker.
This module never writes reported_*.json.

Notes (dilution / reverse-split) run only for undelivered symbols and are budgeted so a standalone
`./py -m lib.outlier --write-handoff` stays under ~60s and fails open.

  python -m lib.outlier [--csv latest.csv] [--no-live] [--json] [--write-handoff] [--day YYYY-MM-DD] [--no-notes]
"""
from __future__ import annotations
import argparse, csv, json, os, sys, warnings
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET = ZoneInfo("America/New_York")
MIN_CHG = 100.0
MIN_DOLLARVOL = 1_000_000.0
STRONG_CHG = 50.0
TIER_OUTLIER = "OUTLIER"
TIER_STRONG = "STRONG_RUNNER"
DELIVERED_KEY = "outlier_delivered_to_rahul"
PENNY_DELIVERED_KEY = "penny_delivered_to_rahul"
EXCH = ["NMS", "NYQ", "ASE", "NGM", "NCM", "PCX", "BTS"]
LIVE_BUDGET_S = 25.0
NOTE_BUDGET_S = 20.0
NOTE_EACH_S = 8.0
DEFAULT_DEADLINE_S = 55.0


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except Exception:
        return None


def dedupe_key(sym, tier):
    return f"{sym}|OUTLIER" if tier == TIER_OUTLIER else f"{sym}|STRONG"


def rows_from_csv(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            last, pc = _f(r.get("last")), _f(r.get("pc"))
            chg = _f(r.get("chg"))
            if chg is None and last and pc:
                chg = (last / pc - 1) * 100
            dv = _f(r.get("dollarvol_m"))
            out[r["sym"]] = dict(sym=r["sym"], last=last, chg=chg, pc=pc, open=_f(r.get("open")), hod=_f(r.get("hod")),
                                 dollarvol=dv * 1e6 if dv is not None else None, rvol=_f(r.get("rvol")),
                                 asof=r.get("lastbar"), src="latest.csv", rvol_basis="time-of-day adjusted (latest.csv)")
    return out


def _screen_quotes(sid):
    import yfinance as yf
    return sid, yf.screen(sid, count=250).get("quotes", [])


def _pct_screen_quotes():
    import yfinance as yf
    from yfinance import EquityQuery as EQ
    q = EQ("and", [EQ("eq", ["region", "us"]), EQ("gt", ["percentchange", STRONG_CHG - 0.001]), EQ("is-in", ["exchange", *EXCH])])
    return "pct_screen", yf.screen(q, size=250, sortField="percentchange", sortAsc=False).get("quotes", [])


def rows_from_live(timeout_s=LIVE_BUDGET_S):
    """Unbanded Yahoo screens, run in parallel. Returns (rows, errors). Fail-open on timeout or screen errors."""
    out, errs = {}, []

    def add(q, tag):
        px, pc = _f(q.get("regularMarketPrice")), _f(q.get("regularMarketPreviousClose"))
        chg = _f(q.get("regularMarketChangePercent"))
        if chg is None and px and pc:
            chg = (px / pc - 1) * 100
        vol = _f(q.get("regularMarketVolume"))
        avg = _f(q.get("averageDailyVolume3Month"))
        s = q["symbol"]
        old = out.get(s)
        out[s] = dict(sym=s, last=px, chg=chg, pc=pc, open=_f(q.get("regularMarketOpen")), hod=_f(q.get("regularMarketDayHigh")),
                      dollarvol=(px * vol) if px and vol else None,
                      rvol=round(vol / avg, 2) if vol and avg else None, rvol_basis="full-day vol / 3M avg daily vol",
                      asof=datetime.fromtimestamp(q["regularMarketTime"], ET).isoformat(timespec="seconds") if q.get("regularMarketTime") else None,
                      name=q.get("shortName"), src=(old["src"] + "+" if old else "") + tag)

    tasks = [("day_gainers", lambda: _screen_quotes("day_gainers")),
             ("small_cap_gainers", lambda: _screen_quotes("small_cap_gainers")),
             ("aggressive_small_caps", lambda: _screen_quotes("aggressive_small_caps")),
             ("pct_screen", _pct_screen_quotes)]
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(fn): name for name, fn in tasks}
            done, not_done = wait(futs, timeout=timeout_s)
            for fut in done:
                name = futs[fut]
                try:
                    tag, quotes = fut.result()
                    for q in quotes:
                        add(q, tag)
                except Exception as e:
                    errs.append(f"{name}: {type(e).__name__}")
            for fut in not_done:
                errs.append(f"{futs[fut]}: timeout")
                fut.cancel()
    except Exception as e:
        errs.append(f"live: {type(e).__name__}")
    return out, errs


def merge(csv_rows, live_rows):
    """Live quote wins on price/chg/volume; CSV fills gaps (open, hod, rvol vs session-fraction avg)."""
    m = {}
    for s in set(csv_rows) | set(live_rows):
        c, l = csv_rows.get(s), live_rows.get(s)
        if c and l:
            r = dict(c)
            for k, v in l.items():
                if v is not None and k not in ("rvol",):
                    r[k] = v
            if c.get("rvol") is not None:
                r["rvol"], r["rvol_basis"] = c["rvol"], "time-of-day adjusted (latest.csv)"
            r["src"] = "latest.csv+" + l["src"]
            m[s] = r
        else:
            m[s] = c or l
    return m


def _tag(row, tier):
    r = dict(row)
    r["tier"] = tier
    r["dedupe_key"] = dedupe_key(row["sym"], tier)
    return r


def classify(rows):
    """Return (outliers, strongs), each item tagged with tier and dedupe_key, sorted by chg desc."""
    outliers, strongs = [], []
    for r in rows.values():
        chg, dv = r.get("chg"), r.get("dollarvol")
        if chg is None or dv is None or dv < MIN_DOLLARVOL:
            continue
        if chg >= MIN_CHG:
            outliers.append(_tag(r, TIER_OUTLIER))
        elif chg >= STRONG_CHG:
            strongs.append(_tag(r, TIER_STRONG))
    key = lambda r: -r["chg"]
    return sorted(outliers, key=key), sorted(strongs, key=key)


def delivered(day):
    """Raw set of keys in outlier_delivered_to_rahul. Read-only. Empty on a missing or unreadable file."""
    return load_dedupe(day)[0]


def load_dedupe(day):
    """Read-only. Returns (outlier_delivered keys, penny bare tickers). Never writes."""
    p = os.path.join(HERE, f"reported_{day}.json")
    try:
        rep = json.load(open(p))
    except Exception:
        return set(), set()
    outlier = {str(x) for x in (rep.get(DELIVERED_KEY) or [])}
    penny_bare = {str(x) for x in (rep.get(PENNY_DELIVERED_KEY) or []) if "|" not in str(x)}
    return outlier, penny_bare


def outlier_already(sym, outlier_keys):
    return sym in outlier_keys or f"{sym}|OUTLIER" in outlier_keys


def strong_already(sym, outlier_keys, penny_bare):
    if f"{sym}|STRONG" in outlier_keys:
        return True
    if sym in penny_bare:
        return True
    if outlier_already(sym, outlier_keys):
        return True
    return False


def pick_undelivered(outliers, strongs, outlier_keys, penny_bare):
    und = [r for r in outliers if not outlier_already(r["sym"], outlier_keys)]
    und += [r for r in strongs if not strong_already(r["sym"], outlier_keys, penny_bare)]
    return und


def note_for(sym):
    """Cheap dilution / reverse-split note. Fail-open: returns text, never raises."""
    bits = []
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from lib import dilution
        d = dilution.check(sym, days=30)
        if d.get("risk") in ("high", "medium"):
            fl = d.get("filings") or []
            bits.append("dilution %s (%s)" % (d["risk"], ", ".join(sorted({f"{f.get('form')} {f.get('date')}" for f in fl}))[:120]))
        elif d.get("risk") == "low":
            bits.append("dilution low (no S-1/S-3/F-1/F-3/424B/8-K 3.02 in 30d)")
        else:
            bits.append("dilution unknown (%s)" % (d.get("reason") or d.get("error") or "lookup failed"))
    except Exception as e:
        bits.append("dilution unknown (%s)" % type(e).__name__)
    try:
        import yfinance as yf
        sp = yf.Ticker(sym).splits
        if sp is not None and len(sp):
            cutoff = datetime.now(ET) - timedelta(days=365)
            rec = [(i, v) for i, v in sp.items() if i.to_pydatetime() >= cutoff and v < 1]
            if rec:
                i, v = rec[-1]
                bits.append("reverse split %s (ratio %s)" % (i.date(), round(float(v), 4)))
    except Exception:
        pass
    return "; ".join(bits)


def _attach_notes(undelivered, budget_s=NOTE_BUDGET_S):
    if not undelivered:
        return
    if budget_s <= 0:
        for r in undelivered:
            r.setdefault("note_text", "")
        return
    with ThreadPoolExecutor(max_workers=min(4, len(undelivered))) as ex:
        futs = {ex.submit(note_for, r["sym"]): r for r in undelivered}
        done, not_done = wait(futs, timeout=budget_s)
        for fut in done:
            r = futs[fut]
            try:
                r["note_text"] = fut.result(timeout=0)
            except Exception:
                r["note_text"] = ""
        for fut in not_done:
            futs[fut]["note_text"] = ""
            fut.cancel()


def _fmt(r):
    n = lambda v, f="%.2f": (f % v) if v is not None else "n/a"
    return dict(ticker=r["sym"], tier=r.get("tier", TIER_OUTLIER), dedupe_key=r.get("dedupe_key") or dedupe_key(r["sym"], r.get("tier", TIER_OUTLIER)),
                last=n(r.get("last")), chg_pct=n(r.get("chg"), "%.1f"), prior_close=n(r.get("pc")),
                open=n(r.get("open")), hod=n(r.get("hod")), dollar_volume_m=n((r.get("dollarvol") or 0) / 1e6, "%.1f") if r.get("dollarvol") else "n/a",
                rvol=n(r.get("rvol")), rvol_basis=r.get("rvol_basis", ""), asof=r.get("asof"), note=r.get("note_text", ""))


def handoff_text(undelivered, now=None):
    now = now or datetime.now(ET)
    keys = [r.get("dedupe_key") or dedupe_key(r["sym"], r.get("tier", TIER_OUTLIER)) for r in undelivered]
    L = ["OUTLIER / STRONG RUNNER %s ET (alert only, no paper entry). "
         "OUTLIER = chg >= %d%% vs prior close; STRONG_RUNNER = chg >= %d%% and < %d%%; both need >= $1M traded, at ANY price, no extension cap. "
         "Send Rahul a short PAPER-style alert for each. After sending, add the listed dedupe key(s) to outlier_delivered_to_rahul in reported_%s.json "
         "(setdefault the list, append, indent=2 + newline). The scanner only reads that key."
         % (now.strftime("%H:%M"), MIN_CHG, STRONG_CHG, int(MIN_CHG), now.strftime("%Y-%m-%d"))]
    for r in undelivered:
        f = _fmt(r)
        L.append("- [%(tier)s] %(ticker)s: last $%(last)s, %(chg_pct)s%% vs prior close $%(prior_close)s, open $%(open)s, HOD $%(hod)s, "
                 "dollar volume $%(dollar_volume_m)sM, rvol %(rvol)s%(rvb)s. %(note)s" % {**f, "rvb": (" (%s)" % f["rvol_basis"]) if f["rvol_basis"] else ""}
                 + (" Quote as of %s." % f["asof"] if f["asof"] else "")
                 + " alert only, no paper entry. Dedupe key: %s" % f["dedupe_key"])
    L.append("Keys to append: " + ", ".join(keys))
    return "\n".join(L)


def run(csv_path=None, live=True, day=None, notes=True, deadline_s=DEFAULT_DEADLINE_S):
    t0 = datetime.now()
    csv_path = csv_path or os.path.join(HERE, "latest.csv")
    day = day or datetime.now(ET).strftime("%Y-%m-%d")
    rows = rows_from_csv(csv_path)
    errs = []
    live_rows = {}
    if live:
        remain = max(5.0, deadline_s - (datetime.now() - t0).total_seconds() - NOTE_BUDGET_S - 2) if notes else max(5.0, deadline_s - (datetime.now() - t0).total_seconds() - 2)
        try:
            live_rows, errs = rows_from_live(timeout_s=min(LIVE_BUDGET_S, remain))
        except Exception as e:
            errs.append("live: %s" % type(e).__name__)
    rows = merge(rows, live_rows)
    flagged, strong = classify(rows)
    outlier_keys, penny_bare = load_dedupe(day)
    und = pick_undelivered(flagged, strong, outlier_keys, penny_bare)
    if notes and und:
        remain = deadline_s - (datetime.now() - t0).total_seconds()
        try:
            _attach_notes(und, budget_s=max(0.0, min(NOTE_BUDGET_S, remain - 2)))
        except Exception as e:
            errs.append("notes: %s" % type(e).__name__)
            for r in und:
                r.setdefault("note_text", "")
    return dict(day=day, universe=len(rows), flagged=flagged, strong=strong, undelivered=und, errors=errs)


def main(argv=None):
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--csv"); ap.add_argument("--no-live", action="store_true"); ap.add_argument("--json", action="store_true")
        ap.add_argument("--write-handoff", action="store_true"); ap.add_argument("--day"); ap.add_argument("--no-notes", action="store_true")
        a = ap.parse_args(argv)
        res = run(a.csv, not a.no_live, a.day, not a.no_notes)
        if a.json:
            print(json.dumps({**res, "flagged": [_fmt(r) for r in res["flagged"]], "strong": [_fmt(r) for r in res["strong"]],
                              "undelivered": [_fmt(r) for r in res["undelivered"]]}, indent=1, default=str))
        if res["undelivered"]:
            txt = handoff_text(res["undelivered"])
            if not a.json:
                print(txt)
            if a.write_handoff:
                d = os.path.join(HERE, "alert_out"); os.makedirs(d, exist_ok=True)
                p = os.path.join(d, "outlier_" + datetime.now(ET).strftime("%Y-%m-%d_%H%M%S") + ".txt")
                open(p, "w").write(txt + "\n")
        elif not a.json:
            print("OUTLIER / STRONG RUNNER: none undelivered (OUTLIER flagged: %d, STRONG_RUNNER flagged: %d)"
                  % (len(res["flagged"]), len(res["strong"])))
        if res["errors"]:
            print("outlier source errors: " + "; ".join(res["errors"]), file=sys.stderr)
    except Exception as e:
        print("outlier check failed (fail-open):", type(e).__name__, e, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
