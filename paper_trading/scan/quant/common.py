"""Shared loaders for the 2026-11-18 quant research layer (PAPER research only; no orders, no keys)."""
import sys, os, math
sys.path.insert(0, "/workspace/scan")
import numpy as np, pandas as pd
import penny_runner as pr

Q = "/workspace/scan/quant"

def cost_side(px):
    return pr.cost_side(px)

def penny_days():
    pr._load_live_config()
    days_list, dates = pr._research_data(20, False)
    return days_list, dates

def gapper_days():
    """(sym, day, pc, adv, df) for gapper symbol-days (prior close $2-$10.5, not already in the penny set)."""
    ev = pd.read_pickle("/workspace/scan/gapper/events.pkl")
    bars = pd.read_pickle("/workspace/scan/gapper/gapper1m.pkl")
    dl = pd.read_pickle("/workspace/scan/gapper/daily_long.pkl").sort_values(["sym", "Date"])
    dl["adv"] = dl.groupby("sym")["Volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=5).mean())
    adv = {(r.sym, pd.Timestamp(r.Date).strftime("%Y-%m-%d")): r.adv for r in dl[["sym", "Date", "adv"]].itertuples()}
    out = []
    for r in ev.itertuples():
        df = bars.get((r.sym, r.day))
        if df is None or not len(df):
            continue
        out.append((r.sym, r.day, float(r.pc), float(adv.get((r.sym, r.day)) or 0.0), df))
    return out
