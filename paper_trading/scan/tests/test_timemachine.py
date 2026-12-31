import numpy as np, pandas as pd
from lib.bars import ET
from lib.timemachine import full_sessions, build_pool, simulate, evaluate, history_orb


def synth(days=25, drift=0.0, seed=1):
    rng = np.random.default_rng(seed); frames = []
    dates = pd.bdate_range("2026-08-03", periods=days)
    p = 5.0
    for d in dates:
        idx = pd.date_range(pd.Timestamp(f"{d.date()} 09:30", tz=ET), periods=78, freq="5min")
        r = rng.normal(drift, 0.004, 78); c = p * np.cumprod(1 + r); o = np.r_[p, c[:-1]]
        h = np.maximum(o, c) * 1.001; l = np.minimum(o, c) * 0.999
        frames.append(pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1000}, index=idx)); p = c[-1]
    return pd.concat(frames)


def test_pool_shapes_and_flat_world():
    S = full_sessions(synth())
    assert len(S) == 25
    P = build_pool(S)
    assert P.shape == (25, 78, 4) and np.isnan(P[:, 0]).all()
    # deterministic: same seed same result
    a = simulate(P, 5.0, 4.9, 5.2, 10, 77, replays=2000, seed=3)
    b = simulate(P, 5.0, 4.9, 5.2, 10, 77, replays=2000, seed=3)
    assert a == b and abs(a["p_target"] + a["p_stop"] + a["p_neither"] - 1) < 1e-9


def test_stop_first_on_same_bar():
    P = np.ones((1, 78, 4)); P[:, :, 1] = 1.10; P[:, :, 2] = 0.90   # every bar touches both
    r = simulate(P, 1.0, 0.95, 1.05, 0, 5, replays=100, seed=0, window=0)
    assert r["p_stop"] == 1.0 and r["avg_R"] == -1.0


def test_drift_moves_odds():
    up = simulate(build_pool(full_sessions(synth(drift=0.002))), 5, 4.95, 5.10, 5, 77, 3000)
    dn = simulate(build_pool(full_sessions(synth(drift=-0.002))), 5, 4.95, 5.10, 5, 77, 3000)
    assert up["p_target"] > dn["p_target"] and up["avg_R"] > dn["avg_R"]


def test_evaluate_no_lookahead_and_min_sessions():
    b = synth(30)
    d = sorted(set(b.index.date))
    v = evaluate(b, 5.0, 4.9, 5.2, 10 * 60, as_of=d[25], replays=1000)
    assert v["ok"] and v["sessions"] == 25 and "history" in v and v["expected_R_net"] < v["avg_R"]
    assert not evaluate(b, 5.0, 4.9, 5.2, 600, as_of=d[10])["ok"]
    assert history_orb(full_sessions(b), 1, 1.0, 2.0, 77)["sessions"] == 30
