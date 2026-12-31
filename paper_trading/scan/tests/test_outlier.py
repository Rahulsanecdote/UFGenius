import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import outlier as ol

def R(sym, chg, dv, pc=10.0):
    return dict(sym=sym, chg=chg, dollarvol=dv, pc=pc, last=pc * (1 + chg / 100))


def test_classify_thresholds_any_price():
    rows = {s["sym"]: s for s in [
        R("A", 608.5, 5.7e6, 21.2),
        R("B", 99.9, 5e6),
        R("C", 150, 9e5),
        R("D", 100, 1e6, 0.05),
        R("E", 60, 2e6),
        R("F", 49.9, 2e6),
    ]}
    outliers, strongs = ol.classify(rows)
    assert [r["sym"] for r in outliers] == ["A", "D"]
    assert [r["sym"] for r in strongs] == ["B", "E"]
    assert all(r["tier"] == "OUTLIER" and r["dedupe_key"] == r["sym"] + "|OUTLIER" for r in outliers)
    assert all(r["tier"] == "STRONG_RUNNER" and r["dedupe_key"] == r["sym"] + "|STRONG" for r in strongs)


def test_dedupe_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ol, "HERE", str(tmp_path))
    (tmp_path / "reported_2026-12-07.json").write_text(json.dumps({"outlier_delivered_to_rahul": ["AGXI"]}))
    before = (tmp_path / "reported_2026-12-07.json").read_text()
    assert ol.delivered("2026-12-07") == {"AGXI"}
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "AGXI,150.21,608.54,19.54,21.2,150.21,29.71,5.7,x\n"
        "ZZZ,3,120,2,1.36,3,5,2.0,x\n"
    )
    res = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    assert [r["sym"] for r in res["flagged"]] == ["AGXI", "ZZZ"]
    assert [r["sym"] for r in res["undelivered"]] == ["ZZZ"]
    assert res["undelivered"][0]["dedupe_key"] == "ZZZ|OUTLIER"
    assert (tmp_path / "reported_2026-12-07.json").read_text() == before


def test_bare_ticker_counts_as_outlier_delivered(tmp_path, monkeypatch):
    monkeypatch.setattr(ol, "HERE", str(tmp_path))
    (tmp_path / "reported_2026-12-07.json").write_text(json.dumps({
        "outlier_delivered_to_rahul": ["AGXI", "ELRY"],
    }))
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "AGXI,150.21,608.54,19.54,21.2,150.21,29.71,5.7,x\n"
        "ELRY,10.79,176.7,3.85,3.90,10.79,5.74,7.5,x\n"
    )
    res = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    assert [r["sym"] for r in res["flagged"]] == ["AGXI", "ELRY"]
    assert res["undelivered"] == []


def test_pipe_outlier_key_also_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(ol, "HERE", str(tmp_path))
    (tmp_path / "reported_2026-12-07.json").write_text(json.dumps({
        "outlier_delivered_to_rahul": ["NEW|OUTLIER"],
    }))
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "NEW,20,120,8,9.09,21,4,2.0,x\n"
    )
    res = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    assert res["undelivered"] == []


def test_strong_realerts_when_crossing_100(tmp_path, monkeypatch):
    monkeypatch.setattr(ol, "HERE", str(tmp_path))
    (tmp_path / "reported_2026-12-07.json").write_text(json.dumps({
        "outlier_delivered_to_rahul": ["FOO|STRONG"],
    }))
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "FOO,22,120,9,10,22,3,2.0,x\n"
    )
    res = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    assert [r["sym"] for r in res["undelivered"]] == ["FOO"]
    assert res["undelivered"][0]["tier"] == "OUTLIER"
    assert res["undelivered"][0]["dedupe_key"] == "FOO|OUTLIER"


def test_penny_bare_skips_strong_but_not_outlier(tmp_path, monkeypatch):
    monkeypatch.setattr(ol, "HERE", str(tmp_path))
    (tmp_path / "reported_2026-12-07.json").write_text(json.dumps({
        "outlier_delivered_to_rahul": [],
        "penny_delivered_to_rahul": ["VEEA", "VEEA|GAP_FLAG", "ONLYPIPE|GAP_FLAG"],
    }))
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "VEEA,9.14,62.9,5.7,5.61,9.94,20,132.0,x\n"
        "ONLYPIPE,3,60,1.8,1.875,3,4,2.0,x\n"
        "VEEA2,12,110,5,5.71,12,8,3.0,x\n"
    )
    # VEEA2 is a different symbol; add VEEA itself crossing 100 in a second run file via extra row
    # Rewrite with VEEA still at 62.9 and a separate gapper-at-100
    res = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    names = [(r["sym"], r["tier"], r["dedupe_key"]) for r in res["undelivered"]]
    assert ("VEEA", "STRONG_RUNNER", "VEEA|STRONG") not in names
    assert ("ONLYPIPE", "STRONG_RUNNER", "ONLYPIPE|STRONG") in names  # pipe-only penny key does not skip
    # now VEEA crosses 100
    (tmp_path / "latest.csv").write_text(
        "sym,last,chg,open,pc,hod,rvol,dollarvol_m,lastbar\n"
        "VEEA,12,114,5.7,5.61,12,20,132.0,x\n"
    )
    res2 = ol.run(str(tmp_path / "latest.csv"), live=False, day="2026-12-07", notes=False)
    assert [(r["sym"], r["tier"], r["dedupe_key"]) for r in res2["undelivered"]] == [("VEEA", "OUTLIER", "VEEA|OUTLIER")]
    # still did not write the reported file
    assert json.loads((tmp_path / "reported_2026-12-07.json").read_text())["outlier_delivered_to_rahul"] == []


def test_handoff_labels_tier_and_keys():
    rows = [ol._tag(R("ZZZ", 120, 2e6, 1.36), "OUTLIER"), ol._tag(R("INV", 66, 24e6, 0.131), "STRONG_RUNNER")]
    txt = ol.handoff_text(rows, now=__import__("datetime").datetime(2026, 12, 7, 13, 45, tzinfo=ol.ET))
    assert "[OUTLIER] ZZZ:" in txt and "Dedupe key: ZZZ|OUTLIER" in txt
    assert "[STRONG_RUNNER] INV:" in txt and "Dedupe key: INV|STRONG" in txt
    assert "Keys to append: ZZZ|OUTLIER, INV|STRONG" in txt
    assert "alert only, no paper entry" in txt


def test_agxi_in_current_latest_csv_flagged():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "latest.csv")
    if not os.path.exists(p):
        return
    rows = ol.rows_from_csv(p)
    if "AGXI" in rows:
        outliers, _ = ol.classify(rows)
        assert "AGXI" in [r["sym"] for r in outliers]
