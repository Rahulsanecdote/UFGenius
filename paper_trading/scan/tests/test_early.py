from lib.early import evaluate_early, coil_present, detect_coil


def base(n=12, px=1.0, v=1000):
    return [(px, px + .02, px - .02, px, v)] * n


def test_fires_on_volume_accel_pressing_hod(bars):
    rows = base() + [(1.0, 1.03, 1.0, 1.03, 4000), (1.03, 1.05, 1.02, 1.05, 5000)]
    v = evaluate_early(bars(rows), prev_close=1.0)
    assert v["fire"], v["reasons"]
    assert "hod" in v["pressing"] and v["rvol_accel"] >= 2


def test_rejects_extended(bars):
    rows = base() + [(1.0, 1.03, 1.0, 1.03, 4000), (1.03, 1.05, 1.02, 1.05, 5000)]
    v = evaluate_early(bars(rows), prev_close=0.80)
    assert not v["fire"] and any("extended" in r for r in v["reasons"])


def test_rejects_no_volume(bars):
    rows = base() + [(1.0, 1.03, 1.0, 1.03, 1000), (1.03, 1.05, 1.02, 1.05, 1000)]
    v = evaluate_early(bars(rows), prev_close=1.0)
    assert not v["fire"] and any("volume accel" in r for r in v["reasons"])


def test_rejects_price_band(bars):
    rows = [(20, 20.2, 19.8, 20, 1000)] * 12 + [(20, 20.6, 20, 20.6, 9000)] * 2
    assert not evaluate_early(bars(rows), prev_close=20)["fire"]


def test_coil_detects_compression(bars):
    wide = [(1, 1.10, .90, 1, 1000)] * 8
    tight = [(1, 1.01, .99, 1, 500)] * 4
    s = bars(wide + tight + [(1, 1.04, 1, 1.04, 3000)])
    m = detect_coil(s)
    assert m["compression"] < .2 and m["broke_coil"] and coil_present(s)
    assert not coil_present(bars(wide * 2))
