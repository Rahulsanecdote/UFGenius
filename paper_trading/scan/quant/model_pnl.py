"""P&L of using the OOS continuation probabilities (no in-sample information: every probability comes from a model
trained on other date blocks with a 1-day embargo). Thresholds are a-priori multiples of the TRAINING base rate, not tuned.
A) PMH_BREAK book, skip PMH signals with p50 < base rate
B) 'model book': trade any momentum event with p50 >= k x base rate (k = 1, 2, 3), exit C, same book rules
Usage: model_pnl.py [pred_col]   (default p_y50_logit)"""
import json, sys
from common import *

col = sys.argv[1] if len(sys.argv) > 1 else "p_y50_logit"
preds = pd.read_pickle(sys.argv[2] if len(sys.argv) > 2 else f"{Q}/oos_preds.pkl")
ev = pd.read_pickle(f"{Q}/events.pkl")
key = {(r.sym, r.day, r.i): (getattr(r, col), r.p_y50_clim) for r in preds.itertuples()}
days_list, dates = penny_days(); half = dates[len(dates) // 2]
orig_signals = pr.signals

def run(mode, k=1.0, setups=("PMH_BREAK",)):
    def sig(df, pc, adv, bar_min=1, setups_=None):
        sym, day = sig.cur
        if mode == "pmh_filter":
            out = []
            for s in orig_signals(df, pc, adv, bar_min, ["PMH_BREAK"]):
                p, base = key.get((sym, day, s["i"]), (np.nan, np.nan))
                if p == p and p >= k * base: out.append(s)
            return out
        if mode == "events":
            x = pr._ctx(df, pc, adv, 1); out = []
            for r in evg.get((sym, day), []):
                p, base = key.get((sym, day, r), (np.nan, np.nan))
                if p == p and p >= k * base and x["C"][r] <= pr.P["max_px"]:
                    lb = 10
                    out.append(pr._mk(df, x, r, pc, float(x["L"][max(0, r - lb): r + 1].min()), f"QMODEL_k{k}"))
            return out
        return orig_signals(df, pc, adv, bar_min, ["PMH_BREAK"])
    pr.signals = sig
    by_day = {}
    for sym, day, pc, adv, df, hp in days_list:
        sig.cur = (sym, day)
        for t in pr.run_day(sym, df, pc, adv, 100, exit_name="C_thirds50_100_trail10", setups=list(setups)):
            by_day.setdefault(day, []).append(t)
    pr.signals = orig_signals
    tr = pr._book(by_day)
    s = pr._stats(tr, half); s = {a: (float(b) if isinstance(b, (np.floating,)) else b) for a, b in s.items()}
    s["big_runners_+100%"] = sorted({t["symbol"] + " " + t["date"] for t in tr if any(e.get("reason") == "+100%" or "+100%" in str(e.get("reason")) for e in t["events"])})
    return s, tr

evg = {}
for r in ev.itertuples(): evg.setdefault((r.sym, r.day), []).append(r.i)
if __name__ == "__main__":
    out = {"pred": col}
    out["baseline_PMH_book"], base_tr = run("base")
    out["A_PMH_filter_p>=base"], _ = run("pmh_filter", 1.0)
    out["A_PMH_filter_p>=1.5base"], _ = run("pmh_filter", 1.5)
    for k in (0.0, 1.0, 2.0, 3.0):
        out[f"B_model_events_k{k}"], _ = run("events", k)
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{Q}/model_pnl_{col}.json", "w"), indent=1, default=str)
