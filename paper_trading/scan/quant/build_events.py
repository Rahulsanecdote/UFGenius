"""Build the event dataset for the continuation model.
Event = 'momentum trigger': an RTH 1-min bar (09:31-15:30) that CLOSES at a new day high (premarket included), price up >= 15%
vs prior close, >= $50K RTH dollar volume so far; at most one event per symbol per 30 minutes (first bar of each cluster).
PMH_BREAK signals are flagged (is_pmh) and always included.
Entry = next bar open + modeled cost (penny_runner.cost_side). Labels use only bars AFTER entry until 15:55:
  y50  = high reaches entry*1.5 before low touches entry*0.75 (same-bar tie counts as a loss -> conservative)
  y100 = same with entry*2.0
Features use bars up to and including the signal bar only (no look-ahead)."""
import pickle
from common import *

def feats_labels(sym, day, pc, adv, df, seg):
    x = pr._ctx(df, pc, adv, 1)
    n, rs = x["n"], x["rs"]
    if rs >= n - 2:
        return []
    O, H, L, C, V = x["O"], x["H"], x["L"], x["C"], x["V"]
    hm = x["hm"]
    lr = np.diff(np.log(np.maximum(C, 1e-6)), prepend=np.log(max(C[0], 1e-6)))
    pmh = x["pmh"]
    pm_sig = pr.sig_pmh(df, x, pc, 1)
    pmh_i = pm_sig[0]["i"] if pm_sig else -1
    cand = []
    last = -10**9
    for i in range(rs, n - 1):
        if hm[i] > "15:30":
            break
        is_p = i == pmh_i
        trig = (C[i] > x["prior_high"][i] and C[i] / pc - 1 >= 0.15 and x["cum_d"][i] >= 50_000 and hm[i] >= "09:31")
        if not (trig or is_p):
            continue
        if not is_p and i - last < 30:
            continue
        if not is_p:
            last = i
        cand.append((i, is_p))
    rows = []
    vw = x["vwap"]
    for i, is_p in cand:
        e = O[i + 1] * (1 + cost_side(O[i + 1]))
        hi_after = H[i + 1:]; lo_after = L[i + 1:]; hm_after = hm[i + 1:]
        keep = hm_after <= "15:55"
        hi_after, lo_after = hi_after[keep], lo_after[keep]
        def first(level_up):
            up = np.where(hi_after >= e * level_up)[0]; dn = np.where(lo_after <= e * 0.75)[0]
            u = up[0] if len(up) else 10**9; d = dn[0] if len(dn) else 10**9
            if u == d == 10**9: return 0
            return int(u < d)
        mins = (df.index[i] - df.index[rs]).total_seconds() / 60.0
        day_hi = float(np.max(H[: i + 1]))
        r15 = lr[max(rs + 1, i - 14): i + 1]
        cumv = float(V[rs: i + 1].sum())
        exp_v = adv * max(mins + 1, 1) / 390.0 if adv > 0 else np.nan
        rows.append(dict(
            sym=sym, day=day, seg=seg, i=i, t=hm[i], is_pmh=is_p, pc=pc, entry=e,
            f_gap=O[rs] / pc - 1, f_up=C[i] / pc - 1, f_up_open=C[i] / O[rs] - 1,
            f_logdv=np.log10(max(x["cum_d"][i], 1.0)), f_rvol=np.log10(cumv / exp_v) if exp_v and exp_v > 0 and cumv > 0 else np.nan,
            f_min=mins, f_vwap=C[i] / vw[i] - 1 if vw[i] == vw[i] and vw[i] > 0 else 0.0, f_hod=C[i] / day_hi - 1,
            f_rv15=float(np.std(r15)) if len(r15) > 2 else np.nan,
            f_mom5=C[i] / C[max(rs, i - 5)] - 1, f_pmh=(C[i] / pmh - 1) if pmh == pmh and pmh > 0 else np.nan,
            f_burst=np.log10(max(V[i], 1) / max(x["base"][i], 1)), f_logpx=np.log10(C[i]),
            f_range=(C[i] - L[rs: i + 1].min()) / max(day_hi - L[rs: i + 1].min(), 1e-9),
            y50=first(1.5), y100=first(2.0),
            # path after entry (for exit modelling): normalized OHLC through 15:55
            path=np.stack([O[i + 1:], H[i + 1:], L[i + 1:], C[i + 1:]])[:, keep] / e,
            path_hm=np.asarray(hm_after[keep]),
        ))
    return rows

if __name__ == "__main__":
    days_list, dates = penny_days()
    rows = []
    seen = set()
    for sym, day, pc, adv, df, hp in days_list:
        rows += feats_labels(sym, day, pc, adv, df, "penny"); seen.add((sym, day))
    for sym, day, pc, adv, df in gapper_days():
        if (sym, day) in seen or pc <= 2.0:
            continue
        rows += feats_labels(sym, day, pc, adv, df, "gapper")
    ev = pd.DataFrame(rows)
    ev.to_pickle(f"{Q}/events.pkl")
    print(len(ev), "events;", ev.groupby("seg").size().to_dict(), "pmh", int(ev.is_pmh.sum()))
    print(ev.groupby("seg")[["y50", "y100"]].mean())
    print("dates", ev.day.min(), ev.day.max(), ev.day.nunique())
