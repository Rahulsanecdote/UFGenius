"""Out-of-sample lift from adding point-in-time Jev probabilities to the continuation model (same purged/embargoed CV)."""
import json, warnings
warnings.filterwarnings("ignore")
from common import *
from continuation import FEATS, cv_eval
from sklearn.metrics import brier_score_loss, log_loss

ev = pd.read_pickle(f"{Q}/events.pkl")
J = json.load(open(f"{Q}/jev_features.json"))
def jf(r):
    v = J.get(f"{r.sym}|{r.day}")
    if not v or v.get("fallback"): return pd.Series(dict(j_ok=0))
    c, d = v["cat"] or {}, v["dil"] or {}
    return pd.Series(dict(j_ok=1, j_news=float(v["n_headlines"] > 0), j_hard=c.get("confirmed_hard_catalyst", np.nan), j_soft=c.get("soft_or_sympathy", np.nan),
                          j_noise=c.get("unconfirmed_or_noise", np.nan), j_neg=c.get("negative_or_offering", np.nan), j_dil_hi=d.get("high", np.nan),
                          j_dil_lo=d.get("low", np.nan), j_cont=v.get("cont"), j_trap=v.get("trap")))
ev = pd.concat([ev, ev.apply(jf, axis=1)], axis=1)
JF = ["j_news", "j_hard", "j_neg", "j_dil_hi", "j_cont", "j_trap"]
out = {"symbol_days": len(J), "jev_ok_symbol_days": sum(not v["fallback"] for v in J.values()),
       "symbol_days_with_prior_headlines": sum(v["n_headlines"] > 0 for v in J.values()),
       "fallback_reasons": pd.Series([v["reason"] for v in J.values() if v["fallback"]]).value_counts().to_dict(),
       "events_with_jev": int(ev.j_ok.sum())}
evj = ev[ev.j_ok == 1].reset_index(drop=True)
# univariate: hit rates by Jev bucket
for f in ("j_hard", "j_cont", "j_trap", "j_dil_hi"):
    q = pd.qcut(evj[f].rank(method="first"), 3, labels=["low", "mid", "high"])
    out[f"y50_by_{f}_tercile"] = evj.groupby(q)["y50"].agg(["size", "mean"]).round(3).to_dict()
out["y50_by_news"] = evj.groupby("j_news")["y50"].agg(["size", "mean"]).round(3).to_dict()
res = {}
for name, feats in (("market_only", FEATS), ("market+jev", FEATS + JF), ("jev_only", JF)):
    for t in ("y50", "y100"):
        r, P = cv_eval(evj, t, feats)
        res[f"{name}|{t}"] = {m: {k: r[m][k] for k in ("brier", "logloss", "auc", "brier_skill_vs_clim")} for m in ("clim", "logit", "gbm")}
        res[f"{name}|{t}"]["_P"] = P
# paired day-bootstrap: market+jev vs market_only (logit + gbm)
rng = np.random.default_rng(5); d = evj.day.to_numpy(); ud = np.unique(d); idx = {u: np.where(d == u)[0] for u in ud}
for t in ("y50", "y100"):
    y = evj[t].to_numpy()
    for m in ("logit", "gbm"):
        a = res[f"market_only|{t}"]["_P"][m]; b = res[f"market+jev|{t}"]["_P"][m]
        la = -(y * np.log(np.clip(a, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - a, 1e-4, 1))); lb = -(y * np.log(np.clip(b, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - b, 1e-4, 1)))
        ba = (a - y) ** 2; bb = (b - y) ** 2
        gl, gb = [], []
        for _ in range(5000):
            s = np.concatenate([idx[u] for u in rng.choice(ud, len(ud))]); gl.append(la[s].mean() - lb[s].mean()); gb.append(ba[s].mean() - bb[s].mean())
        out[f"lift_{t}_{m}"] = dict(logloss_gain=round(float(la.mean() - lb.mean()), 5), logloss_gain_ci95=[round(float(np.percentile(gl, 2.5)), 5), round(float(np.percentile(gl, 97.5)), 5)],
                                   brier_gain=round(float(ba.mean() - bb.mean()), 6), brier_gain_ci95=[round(float(np.percentile(gb, 2.5)), 6), round(float(np.percentile(gb, 97.5)), 6)],
                                   p_gain_le_0=round(float(np.mean(np.array(gl) <= 0)), 3))
# save preds for P&L (rows without Jev keep NaN -> excluded by the threshold rule, so compare on the same subset)
preds = evj[["sym", "day", "i", "seg", "is_pmh", "y50", "y100"]].copy()
for name in ("market_only", "market+jev"):
    preds[f"p_y50_{name.replace('+', '_')}"] = res[f"{name}|y50"]["_P"]["logit"]
preds["p_y50_clim"] = res["market_only|y50"]["_P"]["clim"]
preds.to_pickle(f"{Q}/oos_preds_jev.pkl")
out["cv"] = {k: {m: v for m, v in r.items() if m != "_P"} for k, r in res.items()}
json.dump(out, open(f"{Q}/jev_lift.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
