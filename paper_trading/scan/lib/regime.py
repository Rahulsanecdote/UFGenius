"""Market regime / breadth check (informational).
  python -m lib.regime [--refresh]
Indices SPY/QQQ/IWM: price vs intraday VWAP, day change vs prior close, close vs 20-day SMA.
Breadth proxy: % of ~100 liquid S&P names above their 20-day SMA and % up on the day (yfinance daily bars).
Score = sum of +/-1 signals; regime risk_on (score>=4) / risk_off (<=-4) / neutral. Cached 10 min in regime_cache.json."""
from __future__ import annotations
import argparse, json, os, sys, tempfile, time
from datetime import datetime
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "regime_cache.json")
TTL = 600
INDICES = ["SPY", "QQQ", "IWM"]
BREADTH = ("AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA BRK-B JPM LLY V UNH XOM MA JNJ PG HD COST ABBV MRK CVX KO PEP "
           "ADBE CRM WMT BAC NFLX AMD TMO MCD CSCO ACN LIN ABT ORCL DHR WFC DIS TXN PM VZ INTU CMCSA AMGN NEE IBM "
           "QCOM CAT UNP HON GE AMAT LOW SPGI RTX BA GS NKE ELV PLD SBUX ISRG BKNG MDT T BLK DE AXP SYK GILD LMT "
           "ADI MDLZ TJX ICE CVS VRTX ADP C REGN SCHW CB MO PGR ZTS SO CI DUK BSX LRCX MU PFE COP SLB EOG FDX "
           "UPS TGT F GM").split()
SCORE_ON, SCORE_OFF = 4, -4


def _sign(x, thr=0.0):
    return 1 if x > thr else (-1 if x < -thr else 0)


def classify(indices: dict, breadth: dict):
    """Pure scoring. indices: {sym: {price, vwap, chg_pct, sma20}}; breadth: {pct_above_sma20, pct_up}."""
    score, reasons = 0, []
    for s, d in indices.items():
        if not d or d.get("price") is None:
            reasons.append(f"{s}: no data")
            continue
        if d.get("vwap"):
            v = _sign(d["price"] - d["vwap"]); score += v
            reasons.append(f"{s} {'above' if v > 0 else 'below' if v < 0 else 'at'} VWAP ({d['price']:.2f} vs {d['vwap']:.2f})")
        if d.get("chg_pct") is not None:
            v = _sign(d["chg_pct"], 0.15); score += v
            reasons.append(f"{s} {d['chg_pct']:+.2f}% on day")
        if d.get("sma20"):
            v = _sign(d["price"] - d["sma20"]); score += v
            reasons.append(f"{s} {'above' if v > 0 else 'below'} 20d SMA {d['sma20']:.2f}")
    for k, label in (("pct_above_sma20", "breadth: % above 20d SMA"), ("pct_up", "breadth: % up on day")):
        p = breadth.get(k)
        if p is None:
            continue
        v = 1 if p >= 60 else (-1 if p <= 40 else 0)
        score += v * 2 if k == "pct_above_sma20" else v
        reasons.append(f"{label} {p:.0f}%")
    regime = "risk_on" if score >= SCORE_ON else ("risk_off" if score <= SCORE_OFF else "neutral")
    return regime, score, reasons


def _dl(tickers, **kw):
    import warnings, yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return yf.download(tickers, progress=False, auto_adjust=False, group_by="ticker", threads=True, **kw)


def _col(df, sym):
    if isinstance(df.columns, pd.MultiIndex):
        return df[sym] if sym in df.columns.get_level_values(0) else None
    return df


def compute():
    today = pd.Timestamp.now(tz="America/New_York").normalize()
    daily = _dl(INDICES + BREADTH, period="3mo", interval="1d")
    intra = _dl(INDICES, period="1d", interval="5m")
    idx = {}
    for s in INDICES:
        d = {}
        try:
            dd = _col(daily, s).dropna(subset=["Close"])
            ii = _col(intra, s).dropna(subset=["Close"])
            price = float(ii["Close"].iloc[-1]) if len(ii) else float(dd["Close"].iloc[-1])
            dates = pd.to_datetime(dd.index).tz_localize(None) if dd.index.tz is None else dd.index.tz_convert(None)
            prior = dd[dates.normalize() < today.tz_localize(None)]
            prev_close = float(prior["Close"].iloc[-1]) if len(prior) else None
            closes = dd["Close"].copy(); closes.iloc[-1] = price
            d = {"price": round(price, 2), "prev_close": round(prev_close, 2) if prev_close else None,
                 "chg_pct": round((price / prev_close - 1) * 100, 2) if prev_close else None,
                 "sma20": round(float(closes.iloc[-20:].mean()), 2),
                 "vwap": None}
            if len(ii) and ii["Volume"].sum() > 0:
                tp = (ii["High"] + ii["Low"] + ii["Close"]) / 3
                d["vwap"] = round(float((tp * ii["Volume"]).sum() / ii["Volume"].sum()), 2)
        except Exception as e:
            d = {"error": str(e)}
        idx[s] = d
    above = up = n = 0
    for s in BREADTH:
        try:
            c = _col(daily, s)["Close"].dropna()
            if len(c) < 21:
                continue
            n += 1
            above += c.iloc[-1] > c.iloc[-20:].mean()
            up += c.iloc[-1] > c.iloc[-2]
        except Exception:
            pass
    br = {"n": n, "pct_above_sma20": round(100 * above / n, 1) if n else None, "pct_up": round(100 * up / n, 1) if n else None}
    regime, score, reasons = classify(idx, br)
    return {"regime": regime, "score": score, "reasons": reasons, "indices": idx, "breadth": br,
            "as_of": datetime.now().isoformat(timespec="seconds"), "ts": time.time()}


def get(refresh=False, path=CACHE, ttl=TTL):
    if not refresh and os.path.exists(path):
        try:
            with open(path) as f:
                c = json.load(f)
            if time.time() - c.get("ts", 0) < ttl:
                c["cached"] = True
                return c
        except Exception:
            pass
    r = compute()
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(r, f, indent=1)
    os.replace(tmp, path)
    r["cached"] = False
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.regime")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    try:
        print(json.dumps(get(a.refresh), indent=1))
    except Exception as e:
        print(json.dumps({"regime": "unknown", "error": f"{type(e).__name__}: {e}"}))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
