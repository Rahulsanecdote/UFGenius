"""Historical stats for our paper setups from existing backtest trade files (informational only).
  python -m lib.setup_stats BRK [--ticker T] [--price X] [--rebuild]
  python -m lib.setup_stats ORB --price 3
Sources (read-only):
  BRK  = bt_A_breakout_first.csv (1x costs) + bt_D_A_double_costs.csv (same trades, 2x costs)  [lib.check HOD breakout, first/day]
  ORB  = bt_patterns_5m_orb5_eod_base_wide4.csv (stop=min(entry-0.1ATR, entry*0.96), EOD exit == paper ORB rule);
         2x-cost R approximated as R - round_trip_cost(entry)/risk (one extra round trip of lib.backtest.Costs)
  ORB_tight = bt_patterns_5m_orb5_eod_base.csv (10% ATR stop only), extras: runners/trades_base.csv per strategy.
Precomputed to /workspace/scan/setup_stats.json (rebuilt automatically when a source file is newer).
ev_flag: 'negative' if avg R after costs <= 0 with n>=30, 'positive' if > 0 with n>=30, else 'insufficient'."""
from __future__ import annotations
import argparse, json, os, sys, tempfile
from datetime import datetime
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "setup_stats.json")
MIN_N = 30
BUCKETS = [(0, 1, "<1"), (1, 2, "1-2"), (2, 5, "2-5"), (5, 10, "5-10"), (10, 1e12, "10+")]
SOURCES = {
    "BRK": ("bt_A_breakout_first.csv", "bt_D_A_double_costs.csv"),
    "ORB": ("bt_patterns_5m_orb5_eod_base_wide4.csv", None),
    "ORB_tight": ("bt_patterns_5m_orb5_eod_base.csv", None),
}
RUNNERS = "runners/trades_base.csv"


def bucket(price):
    if price is None:
        return None
    for lo, hi, name in BUCKETS:
        if lo <= float(price) < hi:
            return name
    return None


def _rt_cost(price):
    from .backtest import Costs
    return 2 * Costs().per_side(price)


def stats(R, R2=None):
    R = pd.Series(R, dtype=float).dropna()
    n = int(len(R))
    if n == 0:
        return {"n": 0, "win_rate": None, "avg_R": None, "avg_R_2x_costs": None, "median_R": None, "se_R": None}
    out = {"n": n, "win_rate": round(float((R > 0).mean()), 3), "avg_R": round(float(R.mean()), 3),
           "median_R": round(float(R.median()), 3), "se_R": round(float(R.std(ddof=1) / n ** 0.5), 3) if n > 1 else None,
           "avg_R_2x_costs": None}
    if R2 is not None:
        R2 = pd.Series(R2, dtype=float).dropna()
        out["avg_R_2x_costs"] = round(float(R2.mean()), 3) if len(R2) else None
    return out


def _frame(setup):
    f1, f2 = SOURCES[setup]
    d = pd.read_csv(os.path.join(BASE, f1))
    if f2:
        d2 = pd.read_csv(os.path.join(BASE, f2))
        if len(d2) == len(d) and (d2["symbol"].values == d["symbol"].values).all():
            d["R2"] = d2["R"].values
        else:
            d["R2"] = d["R"] - d["entry"].map(_rt_cost) / d["risk"]
    else:
        d["R2"] = d["R"] - d["entry"].map(_rt_cost) / d["risk"]
    d["bucket"] = d["entry"].map(bucket)
    return d


def build(path=OUT):
    res = {"built_at": datetime.now().isoformat(timespec="seconds"), "min_n": MIN_N, "setups": {}, "runners": {}}
    for setup in SOURCES:
        try:
            d = _frame(setup)
        except Exception as e:
            res["setups"][setup] = {"error": f"{type(e).__name__}: {e}"}
            continue
        f1, f2 = SOURCES[setup]
        res["setups"][setup] = {
            "sources": [x for x in (f1, f2) if x], "two_x_cost_method": "file" if f2 else "approx(R - rt_cost/risk)",
            "dates": [str(d["date"].min()), str(d["date"].max())],
            "overall": stats(d["R"], d["R2"]),
            "cost_le_0.25R": stats(*(lambda m: (d.loc[m, "R"], d.loc[m, "R2"]))(d["entry"].map(_rt_cost) / d["risk"] <= 0.25)),
            "buckets": {b: stats(g["R"], g["R2"]) for b, g in d.groupby("bucket")},
            "by_symbol": {s: stats(g["R"], g["R2"]) for s, g in d.groupby("symbol")},
        }
    try:
        t = pd.read_csv(os.path.join(BASE, RUNNERS))
        res["runners"] = {s: stats(g["R"]) for s, g in t.groupby("strategy")}
    except Exception as e:
        res["runners"] = {"error": str(e)}
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)
    return res


def _stale(path):
    if not os.path.exists(path):
        return True
    m = os.path.getmtime(path)
    files = [x for v in SOURCES.values() for x in v if x] + [RUNNERS]
    return any(os.path.exists(os.path.join(BASE, x)) and os.path.getmtime(os.path.join(BASE, x)) > m for x in files)


def load(path=OUT, rebuild=False):
    if rebuild or _stale(path):
        return build(path)
    with open(path) as f:
        return json.load(f)


def ev_flag(s):
    if not s or s.get("n", 0) < MIN_N or s.get("avg_R") is None:
        return "insufficient"
    return "negative" if s["avg_R"] <= 0 else "positive"


def lookup(setup, ticker=None, price=None, data=None):
    setup = setup.upper()
    data = data or load()
    st = data["setups"].get(setup)
    if st is None or "error" in st:
        return {"setup": setup, "error": (st or {}).get("error", "unknown setup"), "ev_flag": "insufficient"}
    out = {"setup": setup, "sources": st["sources"], "dates": st["dates"], "overall": st["overall"],
           "cost_le_0.25R": st.get("cost_le_0.25R")}
    b = bucket(price)
    if b:
        out["price_bucket"] = b
        out["bucket"] = st["buckets"].get(b, stats([]))
    if ticker:
        out["ticker"] = ticker.upper()
        out["ticker_stats"] = st["by_symbol"].get(ticker.upper(), stats([]))
    # flag on the most specific level with n>=MIN_N (bucket, else overall)
    basis = "bucket" if b and out["bucket"]["n"] >= MIN_N else "overall"
    out["ev_basis"] = basis
    out["ev_flag"] = ev_flag(out["bucket"] if basis == "bucket" else out["overall"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.setup_stats")
    ap.add_argument("setup", help="BRK | ORB | ORB_tight")
    ap.add_argument("--ticker")
    ap.add_argument("--price", type=float)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = lookup(a.setup, a.ticker, a.price, load(rebuild=a.rebuild))
    except Exception as e:
        print(json.dumps({"setup": a.setup, "error": f"{type(e).__name__}: {e}"}))
        return 3
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
