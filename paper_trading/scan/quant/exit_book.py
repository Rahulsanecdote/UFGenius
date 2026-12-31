"""Book-level check of the CV-selected exit vs exit C on PMH_BREAK (the live setup) and GAP_PMH."""
import json, sys
import exits  # registers Q_ exits + chandelier step wrapper
from common import *
pr.P["max_entries_per_sym"] = 2
days_list, dates = exits.days_list, exits.dates; half = dates[len(dates) // 2]
out = {}
for pol in ["C_thirds50_100_trail10", "Q_chand_k2_a0.25_s0.33", "Q_chand_k2_a0.25_s0.0", "Q_chand_k2_a0.5_s0.33", "Q_chand_k3_a0.25_s0.33"]:
    tr = pr.portfolio(days_list, 100, pol, ["PMH_BREAK"])
    s = {a: (float(b) if isinstance(b, np.floating) else b) for a, b in pr._stats(tr, half).items()}
    s["per_trade"] = {t["symbol"] + " " + t["date"]: t["pnl"] for t in tr}
    out[pol] = s
print(json.dumps({k: {a: b for a, b in v.items() if a != "per_trade"} for k, v in out.items()}, indent=1))
c = out["C_thirds50_100_trail10"]["per_trade"]
for pol in list(out)[1:]:
    q = out[pol]["per_trade"]
    print(pol, "diffs:", {k: round(q.get(k, 0) - c.get(k, 0), 2) for k in sorted(set(c) | set(q)) if abs(q.get(k, 0) - c.get(k, 0)) > 0.5})
json.dump(out, open(f"{Q}/exit_book.json", "w"), indent=1)
