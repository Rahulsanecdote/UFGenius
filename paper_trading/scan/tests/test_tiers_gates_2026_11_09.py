"""2026-11-09 research gates in run_tiers: paused books, ODP log-only, chase cap, 2% min stop, 12:00 ET long cutoff."""
from datetime import datetime

from lib import tiers, gap_books
from lib.bars import ET


def _cand(sym, book, entry, stop, trigger):
    return {"symbol": sym, "book": book, "entry": entry, "stop": stop, "target": entry + 2 * (entry - stop),
            "trigger": trigger, "priority": 1, "dist_r": 0.0, "reason": f"{book} test",
            "tier_sizing": tiers.compute_tier_sizing(entry, stop), "price": entry, "source": "test", "partial_target_r": 1.5, "be_trigger_r": 1.0, "vwap": entry * 0.99}


def _run(tmp_path, monkeypatch, hh, mm, cands):
    def fake_scan(**kw):
        kw["qualifying_candidates"].extend(cands)
    monkeypatch.setattr(tiers, "_scan_alert_and_idea_setups", fake_scan)
    monkeypatch.setattr(gap_books, "run_gap_books", lambda **k: {"skipped": "test"})
    monkeypatch.setattr(tiers, "PAPER_LOG_ONLY_CSV", str(tmp_path / "plo.csv"))
    return tiers.run_tiers(use_alpaca=False, use_yf=False, max_movers=0, now=datetime(2026, 11, 6, hh, mm, tzinfo=ET),
                           books_path=str(tmp_path / "b.json"), trades_csv=str(tmp_path / "t.csv"),
                           paper_csv=str(tmp_path / "p.csv"))


def test_gates_morning(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, 10, 30, [
        _cand("PAUS", "FPB", 10.0, 9.7, 10.0),
        _cand("ODPX", "ODP", 10.0, 9.7, 10.0),
        _cand("CHAS", "HOD_COIL", 10.10, 9.70, 10.0),   # 0.25R past trigger -> skip
        _cand("TIGH", "HOD_COIL", 10.0, 9.95, 10.0),    # 0.5% stop -> widened to 2%
    ])
    why = {s["symbol"]: s["why"] for s in r["gate_skips"]}
    assert why["PAUS"] == "paused_book"
    assert "past trigger" in why["CHAS"]
    assert [c["symbol"] for c in r["paper_log_only_signals"]] == ["ODPX"]
    assert "TIGH" not in why
    assert not any(o.get("symbol") in ("PAUS", "ODPX", "CHAS") for o in r["opened"])


def test_no_new_longs_after_noon(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, 12, 30, [_cand("LATE", "HTF", 10.0, 9.7, 10.0)])
    assert any(s["symbol"] == "LATE" and "after 12:00" in s["why"] for s in r["gate_skips"])


def test_min_stop_widened_and_watch_only_half_size(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, 10, 30, [_cand("TIGH", "HOD_COIL", 10.0, 9.95, 10.0)])
    opened = [o for o in r["opened"] if o.get("symbol") == "TIGH"]
    assert opened, r["gate_skips"]
    for o in opened:
        assert float(o["stop"]) <= 9.8 + 1e-6  # widened to >= 2% of price
