"""Part 2: probabilistic continuation model P(+50% / +100% before -25%) with purged + embargoed date-blocked CV.
Models: climatology (base rate), L2 logistic regression, shallow gradient boosting. Out-of-sample Brier, log-loss, AUC, reliability.
Writes oos_preds.pkl (event-level OOS probabilities) for the P&L tests."""
import json, warnings
warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

FEATS = ["f_gap", "f_up", "f_up_open", "f_logdv", "f_rvol", "f_min", "f_vwap", "f_hod", "f_rv15", "f_mom5", "f_pmh", "f_burst", "f_logpx", "f_range"]

def folds(days, k=5, embargo=1):
    """contiguous date blocks; training excludes the test block and `embargo` trading days on each side (purge+embargo)."""
    ud = sorted(set(days)); blocks = np.array_split(np.arange(len(ud)), k)
    for b in blocks:
        test = {ud[j] for j in b}
        lo, hi = b[0] - embargo, b[-1] + embargo
        train = {ud[j] for j in range(len(ud)) if j < lo or j > hi}
        yield train, test

def models():
    return {
        "logit": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "gbm": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150,
                                                                                               min_samples_leaf=40, l2_regularization=1.0)),
    }

def reliability(y, p, bins=(0, .02, .05, .1, .2, .35, 1.0)):
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b)
        if m.sum(): rows.append(dict(bin=f"{a:.2f}-{b:.2f}", n=int(m.sum()), mean_p=round(float(p[m].mean()), 3), hit=round(float(y[m].mean()), 3)))
    return rows

def cv_eval(ev, target, feats=FEATS, extra_models=None):
    y = ev[target].to_numpy(); X = ev[feats].astype(float).to_numpy()
    P = {k: np.full(len(ev), np.nan) for k in ["clim", "logit", "gbm"]}
    for train, test in folds(ev.day):
        tr = ev.day.isin(train).to_numpy(); te = ev.day.isin(test).to_numpy()
        P["clim"][te] = y[tr].mean()
        for name, m in models().items():
            if y[tr].sum() < 3: P[name][te] = y[tr].mean(); continue
            m.fit(X[tr], y[tr]); P[name][te] = m.predict_proba(X[te])[:, 1]
    res = {}
    ok = ~np.isnan(P["clim"])
    for k, p in P.items():
        pp = np.clip(p[ok], 1e-4, 1 - 1e-4); yy = y[ok]
        res[k] = dict(brier=round(brier_score_loss(yy, pp), 5), logloss=round(log_loss(yy, pp, labels=[0, 1]), 4),
                      auc=round(roc_auc_score(yy, pp), 3) if k != "clim" else 0.5, reliability=reliability(yy, pp))
    b0 = res["clim"]["brier"]
    for k in res: res[k]["brier_skill_vs_clim"] = round(1 - res[k]["brier"] / b0, 4)
    # bootstrap (by day) CI for Brier improvement of the logit model
    d = ev.day.to_numpy()[ok]; ud = np.unique(d); rng = np.random.default_rng(7)
    se_c = (np.clip(P["clim"][ok], 0, 1) - y[ok]) ** 2; se_l = (P["logit"][ok] - y[ok]) ** 2; se_g = (P["gbm"][ok] - y[ok]) ** 2
    idx = {u: np.where(d == u)[0] for u in ud}
    dl, dg = [], []
    for _ in range(5000):
        s = np.concatenate([idx[u] for u in rng.choice(ud, len(ud))])
        dl.append(se_c[s].mean() - se_l[s].mean()); dg.append(se_c[s].mean() - se_g[s].mean())
    res["brier_gain_ci95"] = dict(logit=[round(float(np.percentile(dl, 2.5)), 5), round(float(np.percentile(dl, 97.5)), 5)], p_le_0_logit=round(float(np.mean(np.array(dl) <= 0)), 3),
                                  gbm=[round(float(np.percentile(dg, 2.5)), 5), round(float(np.percentile(dg, 97.5)), 5)], p_le_0_gbm=round(float(np.mean(np.array(dg) <= 0)), 3))
    return res, P

if __name__ == "__main__":
    ev = pd.read_pickle(f"{Q}/events.pkl")
    out = {"n_events": len(ev), "n_days": int(ev.day.nunique()), "base_rates": {t: round(float(ev[t].mean()), 4) for t in ("y50", "y100")},
           "positives": {t: int(ev[t].sum()) for t in ("y50", "y100")}}
    preds = ev[["sym", "day", "i", "seg", "is_pmh", "y50", "y100"]].copy()
    for t in ("y50", "y100"):
        r, P = cv_eval(ev, t)
        out[t] = r
        for k, p in P.items(): preds[f"p_{t}_{k}"] = p
    # full-sample logistic coefficients (standardized) for interpretation
    m = models()["logit"]; m.fit(ev[FEATS].astype(float).to_numpy(), ev["y50"].to_numpy())
    out["logit_coef_y50_std"] = {f: round(float(c), 3) for f, c in sorted(zip(FEATS, m[-1].coef_[0]), key=lambda z: -abs(z[1]))}
    preds.to_pickle(f"{Q}/oos_preds.pkl")
    json.dump(out, open(f"{Q}/continuation.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
