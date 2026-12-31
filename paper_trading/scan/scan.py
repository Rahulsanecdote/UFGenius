"""Early-momentum scanner. Works from any cwd; writes <this dir>/latest.csv.
  python /workspace/scan/scan.py                 # early-mover ranking (default)
  python /workspace/scan/scan.py --mode change   # legacy sort-by-%change
Columns are the legacy set plus appended: early_fire, early_score, rvol_accel, pressing, coiled, early_why."""
import argparse, json, os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import yfinance as yf, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["early", "change"], default=os.environ.get("SCAN_MODE", "early"))
ap.add_argument("--watch", default="OPK PAG LAD GPI ABG AN INTU WMT ERIC RKLB")
args = ap.parse_args()

# 2026-12-01: NYSE holiday guard (weekday full closures). Weekends keep the old behaviour (stale-bar warning).
try:
    from lib import market_calendar as _mcal
    from datetime import datetime as _dtc
    _n = _dtc.now(_mcal.ET)
    if _n.weekday() < 5 and not _mcal.is_trading_day(_n):
        print("MARKET CLOSED: NYSE holiday (%s); no scan. Next session %s." % (_mcal.holiday_name(_n), _mcal.next_trading_day(_n)))
        sys.exit(0)
    if _mcal.is_half_day(_n):
        print("NOTE: NYSE half day, close %s ET." % _mcal.close_hm(_n), file=sys.stderr)
except SystemExit:
    raise
except Exception as _e:
    print("market calendar unavailable:", _e, file=sys.stderr)

syms = set()
for q in ["day_gainers", "most_actives", "small_cap_gainers", "aggressive_small_caps", "growth_technology_stocks"]:
    try:
        r = yf.screen(q, count=100)
        for x in r.get("quotes", []):
            syms.add(x["symbol"])
    except Exception as e:
        print("screen err", q, e, file=sys.stderr)
watch = args.watch.split()
syms |= set(watch)
syms = [s for s in syms if "." not in s and "^" not in s and (args.mode == "change" or "-" not in s)]
print("n syms", len(syms), file=sys.stderr)
# period=1d can return the previous session's bars early in the day; pull 5d and keep only the latest session per symbol
intr = yf.download(syms, period="5d", interval="5m", prepost=False, group_by="ticker", progress=False, threads=True, timeout=30)
from datetime import datetime as _dt
from zoneinfo import ZoneInfo as _ZI
TODAY_ET = _dt.now(_ZI("America/New_York")).date()
daily = yf.download(syms, period="15d", interval="1d", group_by="ticker", progress=False, threads=True, timeout=30)

early_ok = args.mode == "early"
if early_ok:
    try:
        from lib.bars import normalize
        from lib.early import evaluate_early
    except Exception as e:
        print("early lib unavailable, falling back to change mode:", e, file=sys.stderr)
        early_ok = False

out = []
for s in syms:
    try:
        d = intr[s].dropna(); dd = daily[s].dropna()
        if len(d):
            d = d[d.index.tz_convert("America/New_York").date == d.index.tz_convert("America/New_York")[-1].date()]
        if len(d) < 4 or len(dd) < 3: continue
        today = d.index[-1].date()
        prev = dd[dd.index.date < today]
        pc = prev["Close"].iloc[-1]; ph = prev["High"].iloc[-1]; h5 = prev["High"].iloc[-5:].max(); h10 = prev["High"].iloc[-10:].max()
        avgvol = prev["Volume"].iloc[-10:].mean()
        last = d["Close"].iloc[-1]; o = d["Open"].iloc[0]
        orh = d["High"].iloc[:6].max(); orl = d["Low"].iloc[:6].min()  # 30-min OR
        hod = d["High"].max(); lod = d["Low"].min()
        cum = d["Volume"].sum()
        v30 = d["Volume"].iloc[-6:].mean(); vprior = d["Volume"].iloc[:-6].mean() if len(d) > 6 else float('nan')
        nbars = len(d); frac = nbars / 78
        row = dict(sym=s, last=round(last, 2), chg=round((last / pc - 1) * 100, 2), open=round(o, 2), pc=round(pc, 2), pdh=round(ph, 2), h5=round(h5, 2), h10=round(h10, 2),
                   orh=round(orh, 2), orl=round(orl, 2), hod=round(hod, 2), lod=round(lod, 2), rvol=round(cum / (avgvol * frac), 2) if avgvol > 0 else None,
                   v30_vs_prior=round(v30 / vprior, 2) if vprior and vprior > 0 else None, dollarvol_m=round(cum * last / 1e6, 1), lastbar=str(d.index[-1]), watch=s in watch)
        if early_ok:
            v = evaluate_early(normalize(d), float(pc), prev_high=float(ph))
            row.update(early_fire=v["fire"], early_score=v.get("score", 0), rvol_accel=v.get("rvol_accel"),
                       pressing="|".join(v.get("pressing") or []), coiled=v.get("coiled"),
                       early_why="; ".join(v["reasons"])[:160])
        out.append(row)
    except Exception:
        pass
df = pd.DataFrame(out)
if df.empty:
    print("no rows", file=sys.stderr); sys.exit(1)
if early_ok:
    df = df.sort_values(["early_fire", "early_score", "chg"], ascending=[False, False, False])
else:
    df = df.sort_values("chg", ascending=False)
if "lastbar" in df and not df["lastbar"].astype(str).str.startswith(str(TODAY_ET)).any():
    print("WARNING: no bars dated today", TODAY_ET, "(market closed or stale feed)", file=sys.stderr)
df.to_csv(os.path.join(HERE, "latest.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(df.to_string(index=False))

# 2026-12-07: OUTLIER_RUNNER (alert only). chg>=100% & $vol>=$1M at ANY price, no extension cap; uses latest.csv + unbanded live screens.
# Read-only on reported_*.json (parent writes outlier_delivered_to_rahul). Never raises into the scan.
try:
    from lib import outlier as _ol
    _res = _ol.run(os.path.join(HERE, "latest.csv"))
    json.dump({"asof": str(_dt.now(_ZI("America/New_York"))),
               "flagged": [_ol._fmt(r) for r in _res["flagged"]],
               "strong": [_ol._fmt(r) for r in _res.get("strong", [])],
               "undelivered": [_ol._fmt(r) for r in _res["undelivered"]]}, open(os.path.join(HERE, "latest_outliers.json"), "w"), indent=1)
    if _res["undelivered"]:
        _txt = _ol.handoff_text(_res["undelivered"])
        os.makedirs(os.path.join(HERE, "alert_out"), exist_ok=True)
        open(os.path.join(HERE, "alert_out", "outlier_" + _dt.now(_ZI("America/New_York")).strftime("%Y-%m-%d_%H%M%S") + ".txt"), "w").write(_txt + "\n")
        print("\n=== OUTLIER_RUNNER (alert only) ===\n" + _txt)
except Exception as _e:
    print("outlier check failed:", type(_e).__name__, _e, file=sys.stderr)
