"""Part 1: statistical validation of PMH_BREAK (and the variant search that produced it).
- bootstrap (BCa-free percentile + stationary block-by-day) CIs for expectancy
- t / sign / permutation tests, Probabilistic & Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
- CSCV probability of backtest overfitting (Bailey, Borwein, Lopez de Prado, Zhu 2015) on the variant x day P&L matrix
- minimum sample size for significance."""
import json, itertools, glob
from common import *
from scipy import stats

rng = np.random.default_rng(20261118)

def boot_ci(x, B=20000, f=np.mean):
    x = np.asarray(x, float)
    bs = np.array([f(rng.choice(x, len(x), replace=True)) for _ in range(B)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean())

def psr(x, sr_star=0.0):
    x = np.asarray(x, float); T = len(x); sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x); g4 = stats.kurtosis(x, fisher=False)
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-9))
    return float(stats.norm.cdf((sr - sr_star) * math.sqrt(T - 1) / den)), sr, g3, g4

def sr0_expected_max(N, var_sr):
    g = 0.5772156649
    return math.sqrt(var_sr) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e)))

def cscv_pbo(M, S=10, metric=lambda m: m.sum(0)):
    """M: T x N matrix (rows = days). Returns PBO, logits, perf degradation pairs."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    lam, pairs = [], []
    for c in itertools.combinations(range(S), S // 2):
        isx = np.concatenate([blocks[k] for k in c]); oos = np.concatenate([blocks[k] for k in range(S) if k not in c])
        r_is = metric(M[isx]); r_oos = metric(M[oos])
        b = int(np.argmax(r_is))
        w = (stats.rankdata(r_oos)[b]) / (N + 1)
        lam.append(math.log(w / (1 - w))); pairs.append((r_is[b], r_oos[b]))
    lam = np.array(lam)
    return float((lam <= 0).mean()), lam, np.array(pairs)

def min_n(mu, sd, alpha=0.05, power=0.8):
    return int(math.ceil(((stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * sd / mu) ** 2)) if mu > 0 else None

if __name__ == "__main__":
    out = {}
    days_list, dates = penny_days(); half = dates[len(dates) // 2]
    book = pr.portfolio(days_list, 100, "C_thirds50_100_trail10", ["PMH_BREAK"])
    allt = []
    for sym, day, pc, adv, df, hp in days_list:
        allt += pr.run_day(sym, df, pc, adv, 100, exit_name="C_thirds50_100_trail10", setups=["PMH_BREAK"])
    for name, tr in (("book_19", book), ("all_pmh_signals", allt)):
        pnl = np.array([t["pnl"] for t in tr]); R = np.array([t["R"] for t in tr])
        ret = np.array([t["pnl"] / (t["qty"] * t["fill"]) for t in tr])
        lo, hi, p0 = boot_ci(pnl)
        rlo, rhi, rp0 = boot_ci(R)
        # day-block bootstrap (resample whole days -> respects same-day dependence)
        bd = pd.Series(pnl, index=[t["date"] for t in tr]).groupby(level=0).sum().reindex([d for d in dates], fill_value=0).to_numpy()
        dlo, dhi, dp0 = boot_ci(bd, f=np.sum)
        t1 = stats.ttest_1samp(pnl, 0.0, alternative="greater")
        wil = stats.wilcoxon(pnl, alternative="greater") if len(pnl) > 5 else None
        signp = stats.binomtest(int((pnl > 0).sum()), len(pnl), 0.5, alternative="greater").pvalue
        P, sr, g3, g4 = psr(ret)
        exb = np.sort(pnl)[:-1]
        out[name] = dict(n=len(pnl), total=round(pnl.sum(), 2), mean=round(pnl.mean(), 2), sd=round(pnl.std(ddof=1), 2),
                         mean_R=round(R.mean(), 3), ci95_mean_pnl=[round(lo, 2), round(hi, 2)], boot_p_mean_le_0=round(p0, 4),
                         ci95_mean_R=[round(rlo, 3), round(rhi, 3)], ci95_20day_total_dayblock=[round(dlo, 2), round(dhi, 2)],
                         dayblock_p_total_le_0=round(dp0, 4), t_p=round(t1.pvalue, 4),
                         wilcoxon_p=round(wil.pvalue, 4) if wil else None, sign_p=round(signp, 4),
                         sharpe_per_trade=round(sr, 3), skew=round(g3, 2), kurt=round(g4, 2), PSR_vs_0=round(P, 4),
                         mean_ex_best=round(exb.mean(), 2), t_p_ex_best=round(stats.ttest_1samp(exb, 0, alternative="greater").pvalue, 4),
                         min_n_for_p05_power80=min_n(pnl.mean(), pnl.std(ddof=1)), win_rate=round((pnl > 0).mean(), 3))
    # ---- variant search: count of configurations tried & variant x day matrix
    tr18 = pd.read_csv("/workspace/scan/penny/research_trades_2026-11-18.csv")
    tr18["v"] = tr18["setups"] + "|" + tr18["exit"]
    M = tr18.pivot_table(index="date", columns="v", values="pnl", aggfunc="sum").reindex(dates).fillna(0.0)
    tried = 0
    for f in glob.glob("/workspace/scan/penny/*_20261*.csv") + glob.glob("/workspace/scan/penny/*_2026-11-1*.csv"):
        if "trades" in f or "replay" in f: continue
        try: tried += len(pd.read_csv(f))
        except Exception: pass
    gap_tried = sum(len(pd.read_csv(f)) for f in glob.glob("/workspace/scan/gapper/sweep*.csv") + glob.glob("/workspace/scan/gapper/final_*.csv"))
    N_pen = max(tried + 12, M.shape[1])  # +12 fast-exit variants (2026-11-18)
    # per-trade Sharpe across variants (cross-sectional variance of SR estimates)
    srs = []
    for v, g in tr18.groupby("v"):
        r = g.pnl.to_numpy()
        if len(r) >= 5 and r.std(ddof=1) > 0: srs.append(r.mean() / r.std(ddof=1))
    var_sr = float(np.var(srs, ddof=1))
    bk = np.array([t["pnl"] / (t["qty"] * t["fill"]) for t in book])
    dsr = {}
    for N in (M.shape[1], N_pen, N_pen + gap_tried):
        s0 = sr0_expected_max(N, var_sr)
        dsr[str(N)] = dict(SR0_expected_max=round(s0, 3), DSR=round(psr(bk, s0)[0], 4))
    pbo, lam, pairs = cscv_pbo(M.to_numpy(), S=10)
    pbo_sh, _, _ = cscv_pbo(M.to_numpy(), S=10, metric=lambda m: m.mean(0) / (m.std(0) + 1e-9))
    slope = float(np.polyfit(pairs[:, 0], pairs[:, 1], 1)[0])
    out["search"] = dict(variants_in_11_18_matrix=int(M.shape[1]), penny_configs_tried_total=int(N_pen), gapper_configs_tried=int(gap_tried),
                         var_sharpe_across_variants=round(var_sr, 4), n_sr=len(srs), deflated_sharpe=dsr,
                         CSCV_PBO_total=round(pbo, 3), CSCV_PBO_sharpe=round(pbo_sh, 3), median_logit=round(float(np.median(lam)), 3),
                         IS_vs_OOS_slope=round(slope, 3), mean_OOS_of_IS_best=round(float(pairs[:, 1].mean()), 2),
                         pmh_rank_in_matrix=int((M.sum().rank(ascending=False))["PMH_BREAK|C_thirds50_100_trail10"]) if "PMH_BREAK|C_thirds50_100_trail10" in M else None)
    json.dump(out, open(f"{Q}/stats_validate.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
