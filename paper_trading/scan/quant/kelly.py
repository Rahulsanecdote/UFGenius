"""Part 4: fractional Kelly sizing for PMH_BREAK from the per-trade return distribution (return on capital deployed).
f* = argmax_f E[log(1 + f r)], f in [0, 1] (no margin; f=1 = Rahul's full buying power).
Estimation risk: bootstrap distribution of f*, Bayesian-shrunk Kelly, and a drawdown-constrained cap from Monte Carlo
(60-trade paths resampled from the trade list: largest f with P(max drawdown > 30%) <= 5%)."""
import json
from common import *
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(11)
def fstar(r, hi=1.0):
    g = lambda f: -np.mean(np.log1p(f * r))
    return float(minimize_scalar(g, bounds=(0, hi), method="bounded").x)
def growth(r, f): return float(np.mean(np.log1p(f * r)))
def mc_dd(r, f, n=60, B=20000):
    S = rng.choice(r, (B, n)); eq = np.cumprod(1 + f * S, axis=1); eq = np.concatenate([np.ones((B, 1)), eq], 1)
    dd = 1 - eq / np.maximum.accumulate(eq, axis=1); mdd = dd.max(1)
    return float((mdd > 0.30).mean()), float(np.median(eq[:, -1])), float(np.percentile(eq[:, -1], 5))

days_list, dates = penny_days()
book = pr.portfolio(days_list, 100, "C_thirds50_100_trail10", ["PMH_BREAK"])
r = np.array([t["pnl"] / (t["qty"] * t["fill"]) for t in book])
out = dict(n=len(r), mean_ret=round(float(r.mean()), 4), sd_ret=round(float(r.std(ddof=1)), 4), worst=round(float(r.min()), 3), best=round(float(r.max()), 3))
out["kelly_f_unconstrained_upto3x"] = round(fstar(r, 3.0), 3)
out["kelly_f_capped_1"] = round(fstar(r, 1.0), 3)
out["mu_over_var_approx"] = round(float(r.mean() / r.var(ddof=1)), 3)
bs = np.array([fstar(rng.choice(r, len(r)), 3.0) for _ in range(4000)])
out["bootstrap_f*_pcts_5_25_50_75_95"] = [round(float(np.percentile(bs, q)), 3) for q in (5, 25, 50, 75, 95)]
out["bootstrap_P(f*=0)"] = round(float((bs < 0.01).mean()), 3)
t = r.mean() / (r.std(ddof=1) / math.sqrt(len(r)))
out["t_stat"] = round(float(t), 2)
out["shrunk_kelly_t2/(t2+1)"] = round(fstar(r, 3.0) * t * t / (t * t + 1) if t > 0 else 0.0, 3)
grid = [0.1, 0.25, 0.5, 0.75, 1.0]
out["by_fraction"] = {}
for f in grid:
    p30, med, p5 = mc_dd(r, f)
    out["by_fraction"][str(f)] = dict(log_growth_per_trade=round(growth(r, f), 4), P_maxDD_gt_30pct_over_60_trades=round(p30, 3),
                                      median_equity_x_after_60=round(med, 2), p5_equity_x_after_60=round(p5, 2))
ok = [f for f in np.linspace(0.05, 1, 20) if mc_dd(r, f, B=8000)[0] <= 0.05]
out["dd_capped_f(P(DD>30%)<=5%)"] = round(float(max(ok)), 2) if ok else 0.0
# the honest version: Kelly on the no-selection-bias sample (every PMH signal as a standalone trade)
allr = []
for sym, day, pc, adv, df, hp in days_list:
    allr += [x["pnl"] / (x["qty"] * x["fill"]) for x in pr.run_day(sym, df, pc, adv, 100, exit_name="C_thirds50_100_trail10", setups=["PMH_BREAK"])]
allr = np.array(allr)
out["all_pmh_signals"] = dict(n=len(allr), mean_ret=round(float(allr.mean()), 4), kelly_f=round(fstar(allr, 3.0), 3))
json.dump(out, open(f"{Q}/kelly.json", "w"), indent=1); print(json.dumps(out, indent=1))
