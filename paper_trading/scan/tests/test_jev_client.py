"""Unit and live integration tests for TypeSafe Jev (`jev-1.14.0`) client,
`/workspace/scan/lib/filters.py`, and `/workspace/scan/lib/strategy_lab.py` wiring.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import requests

from lib import filters, jev_client, strategy_lab
from lib.bars import ET


def _sample_breakout_df(prev_close: float = 4.00) -> pd.DataFrame:
    rows = [
        ("09:30", 4.05, 4.25, 4.03, 4.22, 180000),
        ("09:35", 4.22, 4.32, 4.20, 4.30, 160000),
        ("09:40", 4.30, 4.29, 4.21, 4.23, 80000),
        ("09:45", 4.23, 4.36, 4.22, 4.35, 220000),
    ]
    recs = [
        {
            "Datetime": pd.Timestamp("2026-10-23 15:55:00", tz=ET),
            "Open": prev_close,
            "High": prev_close + 0.02,
            "Low": prev_close - 0.02,
            "Close": prev_close,
            "Volume": 100000,
        }
    ]
    for hm, o, h, l, c, v in rows:
        recs.append(
            {
                "Datetime": pd.Timestamp(f"2026-10-26 {hm}:00", tz=ET),
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": v,
            }
        )
    return pd.DataFrame(recs)


class TestJevClientAndStrategyLab(unittest.TestCase):
    def test_api_key_present_and_never_leaked(self):
        self.assertTrue(jev_client.is_configured(), "TYPESAFE_API_KEY should be configured")
        raw_key = os.environ.get("TYPESAFE_API_KEY", "")
        self.assertGreater(len(raw_key), 20)

        res = jev_client.evaluate_catalyst_and_dilution(
            "SOFI",
            [
                "SoFi Technologies Raises FY2026 Adj EPS Guidance and Reports Record Q3 Revenue Beat"
            ],
            sec_filings_summary="SEC EDGAR 30d dilution risk: low (0 filings).",
        )
        serialized = json.dumps(res)
        self.assertNotIn(raw_key, serialized)
        if jev_client.JEV_CACHE_PATH.exists():
            self.assertNotIn(raw_key, jev_client.JEV_CACHE_PATH.read_text())

    def test_live_evaluate_catalyst_and_dilution_hard_catalyst_vs_offering(self):
        # 1. Confirmed hard catalyst (earnings beat & guidance raise)
        good = jev_client.evaluate_catalyst_and_dilution(
            "SOFI",
            [
                "SoFi Boosts Full-Year Outlook As Membership Tops 17 Million; Q3 EPS and Revenue Beat Estimates",
                "SoFi Technologies Raises FY2026 Sales Guidance to $5.040B vs $4.874B Est",
            ],
            sec_filings_summary="SEC EDGAR 30d dilution risk: low (0 dilution-related filings in last 30d).",
        )
        self.assertFalse(good["fallback"])
        self.assertEqual(set(good["catalyst_quality"].keys()), set(jev_client.CATALYST_KEYS))
        self.assertEqual(set(good["dilution_risk"].keys()), set(jev_client.DILUTION_KEYS))
        self.assertGreaterEqual(good["catalyst_quality"]["confirmed_hard_catalyst"], 0.60)
        self.assertGreaterEqual(good["dilution_risk"]["low"], 0.70)
        self.assertGreaterEqual(good["continuation_score"], 0.65)

        # 2. Toxic public offering + Form 424B5 dilution
        bad = jev_client.evaluate_catalyst_and_dilution(
            "DILU",
            [
                "DILU Corp Announces Pricing of $18 Million Underwritten Public Offering of Common Stock and Warrants at $1.25 Per Share (40% Discount)"
            ],
            sec_filings_summary="SEC EDGAR 30d dilution risk: high (2 filings). Recent filings: 424B5 (2026-10-27, level=high), 8-K Item 3.02.",
        )
        self.assertFalse(bad["fallback"])
        self.assertGreaterEqual(bad["catalyst_quality"]["negative_or_offering"], 0.65)
        self.assertGreaterEqual(bad["dilution_risk"]["high"], 0.70)
        self.assertLessEqual(bad["continuation_score"], 0.30)

    def test_live_evaluate_setup_gate_allow_and_veto(self):
        # 1. Constructive setup -> allow=True
        gate_ok = jev_client.evaluate_setup_gate(
            "SOFI",
            "FPB",
            {"price": 16.40, "change_pct": 13.4, "rvol": 2.8, "spread_pct": 0.06, "regime": "risk_on"},
            headlines=[
                "SoFi Boosts Full-Year Outlook As Membership Tops 17 Million; Q3 EPS Beats"
            ],
            sec_filings_summary="SEC EDGAR 30d dilution risk: low (0 filings).",
        )
        self.assertTrue(gate_ok["allow"])
        self.assertFalse(gate_ok["veto"])
        self.assertEqual(gate_ok["decision"], "take")
        self.assertGreaterEqual(gate_ok["p_take"], 0.70)

        # 2. Offering trap setup -> allow=False (veto=True)
        gate_trap = jev_client.evaluate_setup_gate(
            "TRAP",
            "ORB_TRL",
            {"price": 2.15, "change_pct": 14.0, "rvol": 4.2, "spread_pct": 0.45, "regime": "neutral"},
            headlines=[
                "TRAP Therapeutics Prices $20M Dilutive Public Offering of Common Stock and Warrants at $1.40 Per Share; Files Form 424B5"
            ],
            sec_filings_summary="SEC EDGAR 30d dilution risk: high (Form 424B5 prospectus takedown and 8-K Item 3.02).",
        )
        self.assertFalse(gate_trap["allow"])
        self.assertTrue(gate_trap["veto"])
        self.assertIsNotNone(gate_trap["veto_reason"])
        self.assertTrue(gate_trap["p_offering_or_trap"] >= 0.60 or gate_trap["p_take"] < 0.30)

        # 3. Empty headlines default -> allow=True immediately
        gate_empty = jev_client.evaluate_setup_gate(
            "NOHL",
            "FPB",
            {"price": 5.20, "change_pct": 6.0, "rvol": 2.1, "spread_pct": 0.15, "regime": "neutral"},
            headlines=[],
            sec_filings_summary="",
        )
        self.assertTrue(gate_empty["allow"])
        self.assertFalse(gate_empty["veto"])

    def test_disk_cache_and_timeout_fail_open(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = Path(tmpdir) / "jev_cache.json"
            with mock.patch.object(jev_client, "JEV_CACHE_PATH", temp_cache):
                hl = ["Sample Biotech Announces FDA Fast Track Designation for Lead Asset"]
                r1 = jev_client.evaluate_catalyst_and_dilution("BIOT", hl)
                self.assertFalse(r1["cached"])
                self.assertTrue(temp_cache.exists())

                # Second identical call hits local JSON cache without network round-trip
                r2 = jev_client.evaluate_catalyst_and_dilution("BIOT", hl)
                self.assertTrue(r2["cached"])
                self.assertEqual(r1["catalyst_quality"], r2["catalyst_quality"])

                # Simulate network timeout on uncached prompt -> fail-open allow=True
                with mock.patch("requests.post", side_effect=requests.Timeout("timed out")):
                    gate_timeout = jev_client.evaluate_setup_gate(
                        "TMOUT",
                        "FPB",
                        {"price": 4.5, "change_pct": 8.0, "rvol": 3.0, "spread_pct": 0.2},
                        headlines=["Uncached headline triggering timeout path"],
                        use_cache=False,
                    )
                    self.assertTrue(gate_timeout["allow"])
                    self.assertFalse(gate_timeout["veto"])
                    self.assertTrue(gate_timeout["fallback"])
                    self.assertEqual(gate_timeout["fallback_reason"], "timeout")

    def test_filters_score_news_and_check_dilution(self):
        s_good = filters.score_News(
            "SOFI",
            headlines=["SoFi Raises FY2026 Guidance After Record Q3 Revenue Beat"],
            use_jev=True,
            auto_fetch_headlines=False,
        )
        self.assertIn("catalyst_quality", s_good)
        self.assertIn("dilution_risk", s_good)
        self.assertIn("continuation_score", s_good)
        self.assertTrue(s_good["allow"])
        self.assertGreater(s_good["score"], 60.0)

        with mock.patch(
            "lib.dilution.check",
            return_value={"ticker": "OFFR", "risk": "low", "days": 30, "filings": []},
        ):
            d_bad = filters.check_dilution(
                "OFFR",
                headlines=[
                    "OFFR Bio Announces Pricing of $15 Million Registered Direct Offering and Warrant Inducement at $1.10/Share"
                ],
                use_jev=True,
            )
            self.assertEqual(d_bad["risk"], "high")
            self.assertGreaterEqual(d_bad["jev_dilution_risk"]["high"], 0.65)

    def test_strategy_lab_check_symbol_jev_veto_and_pass(self):
        # 2026-11-09: evaluate detectors with paused books unpaused (live config pauses most books)
        import copy
        from unittest import mock
        _orig = strategy_lab.load_lab_config
        def _cfg(*a, **k):
            c = copy.deepcopy(_orig(*a, **k))
            for b in c.get("books", {}).values():
                if b.get("paused"):
                    b["active"] = True
                    b["paused"] = False
            return c
        with mock.patch.object(strategy_lab, "load_lab_config", _cfg):
            self._jev_veto_and_pass_body()

    def _jev_veto_and_pass_body(self):
        df = _sample_breakout_df(prev_close=4.00)

        # 1. Constructive headline -> qualifies=True with jev_p_take, jev_catalyst, jev_dilution
        res_ok = strategy_lab.check_symbol(
            "GOOD",
            df,
            prev_close=4.00,
            cash=30.0,
            max_risk=0.60,
            include_extras=False,
            headlines=["GOOD Corp Beats Q3 Earnings and Raises Full-Year Revenue Guidance"],
            run_jev=True,
        )
        self.assertTrue(res_ok["qualifies"])
        self.assertFalse(res_ok["jev_veto"])
        self.assertIn("jev_p_take", res_ok)
        self.assertIn("jev_catalyst", res_ok)
        self.assertIn("jev_dilution", res_ok)
        self.assertGreaterEqual(res_ok["jev_p_take"], 0.70)

        # 2. Dilutive offering headline -> gated out (qualifies=False, jev_veto=True, size=0)
        res_veto = strategy_lab.check_symbol(
            "DUMP",
            df,
            prev_close=4.00,
            cash=30.0,
            max_risk=0.60,
            include_extras=False,
            headlines=[
                "DUMP Inc. Announces Pricing of $12 Million Public Offering of Common Stock and Warrants at $2.50 Per Share; Form 424B5 Filed"
            ],
            run_jev=True,
        )
        self.assertFalse(res_veto["qualifies"])
        self.assertTrue(res_veto["jev_veto"])
        self.assertEqual(res_veto["size"], 0)
        self.assertIn("jev_veto", res_veto["reason"])

    def test_strategy_lab_jev_check_cli_subcommand(self):
        out = strategy_lab.run_jev_check(
            "SOFI",
            book="FPB",
            headlines=["SoFi Boosts Full-Year Outlook As Membership Tops 17 Million"],
        )
        self.assertEqual(out["symbol"], "SOFI")
        self.assertEqual(out["book"], "FPB")
        self.assertTrue(out["allow"])
        self.assertFalse(out["jev_veto"])
        self.assertIn("jev_p_take", out)
        self.assertIn("jev_catalyst", out)
        self.assertIn("jev_dilution", out)


class TestExistingPytestSuiteBridge(unittest.TestCase):
    """Bridge so `py -m unittest discover -s /workspace/scan/tests` also runs the
    existing pytest-style test modules (`test_all`, `test_alpaca_data`, `test_extras`,
    `test_strategy_lab`).
    """

    def test_run_existing_pytest_modules(self):
        if "PYTEST_CURRENT_TEST" in os.environ:
            return
        import pytest

        test_dir = Path(__file__).resolve().parent
        files = sorted(
            str(f) for f in test_dir.glob("test_*.py") if f.name != "test_jev_client.py"
        )
        rc = pytest.main(["-q", "-W", "ignore::ResourceWarning"] + files)
        self.assertEqual(int(rc), 0, f"pytest suite failed with exit code {rc}")


if __name__ == "__main__":
    unittest.main()
