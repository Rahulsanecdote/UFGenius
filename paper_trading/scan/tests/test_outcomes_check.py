import json, pandas as pd
from lib.outcomes import grade
from lib.check import verdict, main


def test_grade(bars):
    s = bars([(1, 1.01, .99, 1, 100), (1, 1.12, 1, 1.1, 100), (1.1, 1.1, .9, .95, 100)])
    g = grade(s, s.index[0], 1.0, stop=.95, horizons=(5, 10))
    assert g["hit_1r_first"] and not g["stopped_first"] and g["ret_5m_pct"] == 10.0 and g["mfe_pct"] == 12.0


def _csv(bars, tmp_path):
    prev = bars([(1.0, 1.02, .98, 1.0, 1000)] * 3, day="2026-10-19", start="15:45")
    today = bars([(1.0, 1.02, .98, 1.0, 1000)] * 6 + [(1.0, 1.06, 1.0, 1.05, 5000)])
    df = pd.concat([prev, today]).reset_index().rename(columns={"index": "time"})
    p = tmp_path / "b.csv"
    df.to_csv(p, index=False)
    return p, pd.read_csv(p)


def test_verdict_qualifies(bars, tmp_path):
    _, df = _csv(bars, tmp_path)
    v = verdict("TEST", df)
    assert v["qualifies"], v["reasons"]
    assert v["size"]["shares"] == 8 and v["plan"]["stop"] == .99


def test_cli(bars, tmp_path, capsys):
    p, _ = _csv(bars, tmp_path)
    tp = tmp_path / "t.csv"
    tp.write_text("time,symbol,side,qty,price,stop,lane,reason,realized_pnl,running_pnl\n")
    rc = main(["TEST", "--bars", str(p), "--no-halts", "--no-breaker", "--trades", str(tp)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["qualifies"]


def test_verdict_rejects_tight_stop_costs(bars):
    prev = bars([(5.0, 5.02, 4.98, 5.0, 1000)] * 3, day="2026-10-19", start="15:45")
    today = bars([(5.0, 5.01, 4.99, 5.0, 1000)] * 6 + [(5.0, 5.03, 5.0, 5.03, 5000)])
    v = verdict("T", pd.concat([prev, today]))
    assert not v["qualifies"] and any("costs" in r for r in v["reasons"])
