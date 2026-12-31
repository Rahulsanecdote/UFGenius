"""Part 3: exits from the math.
(a) Path model of post-entry 1-min log returns: Student-t fit, Hill tail index, Merton jump-diffusion (method of moments),
    Lo-MacKinlay variance ratios (is there momentum/persistence after entry?).
(b) Policy search under the Kelly/log-growth criterion: each trade uses full capital, so the objective is E[log(1+r)].
    Policies: exit C, existing exits, and a volatility-scaled chandelier trail (stop = highest high x (1 - k*sigma_1m*sqrt(10)),
    sigma from the 15 bars before entry), armed after +a, optional 1/3 scale at +50%.
    Selection by purged/embargoed date-block CV: pick the policy with the best TRAIN log-growth, score it on the TEST block."""
import json, multiprocessing as mp, warnings
warnings.filterwarnings("ignore")
from common import *
from scipy import stats
from continuation import folds

ev = pd.read_pickle(f"{Q}/events.pkl")

# ---------------- (a) path statistics
def path_stats():
    r_all, r_run = [], []
    for p in ev.path:
        c = np.log(np.maximum(p[3], 1e-6)); r = np.diff(c)
        r = r[np.isfinite(r)]
        r_all.append(r)
        hi = np.maximum.accumulate(p[1])
        k = np.where(hi >= 1.5)[0]
        if len(k) and k[0] + 5 < len(c): r_run.append(np.diff(c[k[0]:]))
    R = np.concatenate(r_all); R = R[R != 0]
    mad = stats.median_abs_deviation(R, scale="normal")
    df_t, loc_t, sc_t = stats.t.fit(R[np.abs(R) < 1.0])
    a = np.sort(np.abs(R))[::-1]; kk = int(0.05 * len(a)); hill = kk / np.sum(np.log(a[:kk] / a[kk]))
    # Merton MoM: jumps = |r| > 4 robust sigma
    J = np.abs(R) > 4 * mad
    lam = J.mean(); diff_sd = R[~J].std(); muJ = R[J].mean(); sdJ = R[J].std()
    def vr(rs, q):
        num, den = [], []
        for r in rs:
            if len(r) < 3 * q: continue
            r = r - r.mean() if len(r) else r
            s = pd.Series(r).rolling(q).sum().dropna().to_numpy()
            num.append((s ** 2).mean()); den.append(q * (r ** 2).mean())
        return float(np.mean(num) / np.mean(den)) if den else float("nan")
    ac1 = float(np.mean([pd.Series(r).autocorr(1) for r in r_all if len(r) > 30 and np.std(r) > 0]))
    return dict(n_bars=int(len(R)), sigma_1m_robust=round(float(mad), 4), sigma_1m_raw=round(float(R.std()), 4),
                excess_kurtosis=round(float(stats.kurtosis(R)), 1), skew=round(float(stats.skew(R)), 2),
                student_t_df=round(float(df_t), 2), hill_tail_index=round(float(hill), 2),
                merton=dict(jump_prob_per_min=round(float(lam), 4), diffusion_sd=round(float(diff_sd), 4), jump_mean=round(float(muJ), 4), jump_sd=round(float(sdJ), 4),
                            share_of_variance_from_jumps=round(float((R[J] ** 2).sum() / (R ** 2).sum()), 3)),
                lag1_autocorr_mean=round(ac1, 3), VR5_all=round(vr(r_all, 5), 3), VR10_all=round(vr(r_all, 10), 3), VR30_all=round(vr(r_all, 30), 3),
                VR10_after_50pct=round(vr(r_run, 10), 3), VR30_after_50pct=round(vr(r_run, 30), 3), n_runner_paths=len(r_run))

# ---------------- (b) exit policies
POL = {"C_thirds50_100_trail10": None, "B_trail15": None, "B_trail30": None, "D_be_hold_eod": None, "A_q100_trail20": None}
for k in (2, 3, 4, 6, 8):
    for a in (0.25, 0.5):
        for s in (0.0, 1 / 3):
            nm = f"Q_chand_k{k}_a{a}_s{round(s, 2)}"
            POL[nm] = dict(scales=[(0.5, s)] if s else [], be_at=a, trail_after=None, chand_k=k, chand_a=a)
for nm, X in POL.items():
    if X is not None: pr.EXITS[nm] = X

_orig_step, _orig_new = pr.step, pr.new_pos
def new_pos(sym, sig, qty, fill_px, tier, t, exit_name=None, bar_min=1):
    p = _orig_new(sym, sig, qty, fill_px, tier, t, exit_name, bar_min); p["rv"] = sig.get("rv", 0.03); p["hh"] = fill_px; return p
def step(pos, t, o, h, l, c, lows_hist, events, eod=False, vwap=None):
    X = pr.EXITS.get(pos.get("exit"))
    if X and X.get("chand_k") and pos.get("max_gain", 0) >= X["chand_a"] and not pos.get("pending_exit"):
        d = min(max(X["chand_k"] * pos["rv"] * math.sqrt(10), 0.03), 0.40)
        pos["stop"] = max(pos["stop"], pos["hh"] * (1 - d))
    done = _orig_step(pos, t, o, h, l, c, lows_hist, events, eod, vwap)
    pos["hh"] = max(pos["hh"], h)
    return done
pr.step, pr.new_pos = step, new_pos

days_list, dates = penny_days()
DL = {(s, d): (pc, adv, df) for s, d, pc, adv, df, hp in days_list}
from common import gapper_days
for s, d, pc, adv, df in gapper_days():
    DL.setdefault((s, d), (pc, adv, df))
pr.P["max_entries_per_sym"] = 99

def one(args):
    """all events as standalone trades for one policy"""
    pol = args
    rows = []
    orig = pr.signals
    for r in ev.itertuples():
        pc, adv, df = DL[(r.sym, r.day)]
        x = pr._ctx(df, pc, adv, 1)
        st = float(x["L"][max(0, r.i - 10): r.i + 1].min())
        if r.is_pmh: st = float(x["L"][x["rs"]: r.i + 1].min())
        old_px = pr.P["max_px"]; pr.P["max_px"] = 1e9
        sg = pr._mk(df, x, r.i, pc, st, "EV", rv=float(r.f_rv15) if r.f_rv15 == r.f_rv15 and r.f_rv15 > 0 else 0.03)
        pr.P["max_px"] = old_px
        pr.signals = lambda *a, **k: [sg]
        t = pr.run_day(r.sym, df, pc, adv, 100, exit_name=pol)
        pr.signals = orig
        if t:
            t = t[0]; rows.append(dict(sym=r.sym, day=r.day, i=r.i, is_pmh=r.is_pmh, seg=r.seg, pnl=t["pnl"], ret=t["pnl"] / (t["qty"] * t["fill"]),
                                       maxgain=max([e["price"] for e in t["events"]] + [0]) / t["fill"] - 1, hit100=any("+100%" in str(e["reason"]) for e in t["events"])))
        else:
            rows.append(dict(sym=r.sym, day=r.day, i=r.i, is_pmh=r.is_pmh, seg=r.seg, pnl=np.nan, ret=np.nan, maxgain=np.nan, hit100=False))
    return pol, pd.DataFrame(rows)

if __name__ == "__main__":
    out = {"path_model": path_stats()}
    print(json.dumps(out, indent=1), flush=True)
    with mp.get_context("fork").Pool(4) as pool:
        res = dict(pool.map(one, list(POL)))
    T = pd.concat({k: v.set_index(["sym", "day", "i"])["ret"] for k, v in res.items()}, axis=1).dropna()
    meta = res["C_thirds50_100_trail10"].set_index(["sym", "day", "i"]).loc[T.index]
    T.to_pickle(f"{Q}/exit_returns.pkl"); meta.to_pickle(f"{Q}/exit_meta.pkl")
    G = np.log1p(T.clip(lower=-0.99))
    out["in_sample_mean_log_growth_all_events"] = G.mean().sort_values(ascending=False).round(5).to_dict()
    out["in_sample_mean_log_growth_pmh"] = G[meta.is_pmh.values].mean().sort_values(ascending=False).round(5).to_dict()
    # CV selection
    days = T.index.get_level_values("day")
    oos_sel, oos_C, picks = [], [], []
    for train, test in folds(days):
        tr = days.isin(train); te = days.isin(test)
        best = G[tr].mean().idxmax(); picks.append(best)
        oos_sel.append(G[te][best]); oos_C.append(G[te]["C_thirds50_100_trail10"])
    a = pd.concat(oos_sel).to_numpy(); c = pd.concat(oos_C).to_numpy()
    d = a - c
    out["cv"] = dict(picks=picks, oos_mean_log_growth_selected=round(float(a.mean()), 5), oos_mean_log_growth_C=round(float(c.mean()), 5),
                     diff=round(float(d.mean()), 5), diff_t=round(float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))), 2),
                     oos_sum_ret_selected=round(float(np.expm1(a).sum()), 3), oos_sum_ret_C=round(float(np.expm1(c).sum()), 3))
    json.dump(out, open(f"{Q}/exits.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "path_model"}, indent=1))
