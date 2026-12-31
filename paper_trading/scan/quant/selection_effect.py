"""Why does the PMH book make +$160 while every PMH signal traded standalone loses? Test the 'first breakout of the day' effect
with a day-respecting permutation test (shuffle which signal is first within each day)."""
import json
from common import *
from scipy import stats
rng = np.random.default_rng(3)
days_list, dates = penny_days()
allt = []
for sym, day, pc, adv, df, hp in days_list:
    for t in pr.run_day(sym, df, pc, adv, 100, exit_name="C_thirds50_100_trail10", setups=["PMH_BREAK"]):
        allt.append(dict(sym=sym, day=day, ts=t["entry_ts"], pnl=t["pnl"], ret=t["pnl"] / (t["qty"] * t["fill"]), alert=t["alert"],
                         chg=t["chg_at_alert"], n_on_sym=0))
A = pd.DataFrame(allt).sort_values("ts")
A["rank_in_day"] = A.groupby("day").cumcount()
A["first_of_day"] = A.rank_in_day == 0
A["n_day"] = A.groupby("day").pnl.transform("size")
f = A[A.first_of_day]; o = A[~A.first_of_day]
obs = f.pnl.mean() - o.pnl.mean()
perm = []
multi = A[A.n_day > 1]
for _ in range(20000):
    pick = multi.groupby("day").sample(1, random_state=int(rng.integers(1e9))).index
    m = A.index.isin(pick) | (A.n_day == 1)
    perm.append(A[m].pnl.mean() - A[~m].pnl.mean())
perm = np.array(perm)
early = A.alert < "09:45"
out = dict(n_all=len(A), first_of_day=dict(n=len(f), total=round(f.pnl.sum(), 2), mean=round(f.pnl.mean(), 2)),
           later=dict(n=len(o), total=round(o.pnl.sum(), 2), mean=round(o.pnl.mean(), 2)),
           perm_p_first_better=round(float((perm >= obs).mean()), 4), days_with_multiple=int(multi.day.nunique()),
           before_0945=dict(n=int(early.sum()), total=round(A[early].pnl.sum(), 2)), after_0945=dict(n=int((~early).sum()), total=round(A[~early].pnl.sum(), 2)),
           spearman_alert_minute_vs_pnl=[round(x, 3) for x in stats.spearmanr(pd.to_datetime(A.alert, format="%H:%M").dt.hour * 60 + pd.to_datetime(A.alert, format="%H:%M").dt.minute, A.pnl)])
json.dump(out, open(f"{Q}/selection_effect.json", "w"), indent=1); print(json.dumps(out, indent=1))
