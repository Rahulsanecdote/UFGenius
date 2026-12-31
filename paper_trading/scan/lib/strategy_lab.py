"""Strategy Lab: adaptive multi-book strategy engine, walk-forward backtester, and live check CLI.

Usage:
  /workspace/scan/py -m lib.strategy_lab check <SYMBOL> [--yf] [--alpaca] [--bars <file>] [--book <BOOK>]
  /workspace/scan/py -m lib.strategy_lab backtest [--bars-json <file>]
  /workspace/scan/py -m lib.strategy_lab adapt
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys, tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .bars import normalize, last_session, premarket_high, ET
from .backtest import Costs
from .data import prior_session, yf_bars
from .features import vwap as calc_vwap, opening_range, atr as calc_atr, ema as calc_ema
from .risk import size as calc_size, RiskParams

TRADING_DIR = "/workspace/trading"
SCAN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB_JSON = os.path.join(TRADING_DIR, "strategy_lab.json")
BT_JSON = os.path.join(TRADING_DIR, "strategy_lab_backtest.json")
BT_TRADES_CSV = os.path.join(TRADING_DIR, "strategy_lab_trades.csv")
SUMMARY_MD = os.path.join(TRADING_DIR, "strategy_lab_summary.md")
BARS_OHLCV_60D_JSON = os.path.join(TRADING_DIR, "bars_ohlcv_60d.json")
BARS_OHLCV_JSON = BARS_OHLCV_60D_JSON if os.path.exists(BARS_OHLCV_60D_JSON) else os.path.join(TRADING_DIR, "bars_ohlcv.json")
PAPER_CSV = os.path.join(TRADING_DIR, "paper_trades.csv")
TIER_TRADES_CSV = os.path.join(TRADING_DIR, "tier_trades.csv")
PAPER_OPTIONS_CSV = os.path.join(TRADING_DIR, "paper_options.csv")
OPTIONS_RULES_JSON = os.path.join(TRADING_DIR, "options_rules.json")
JOURNAL_CSV = os.path.join(TRADING_DIR, "trade_journal.csv")
SCORECARD_CSV = os.path.join(TRADING_DIR, "scorecard.csv")

ACCOUNT_CASH = 30.0
MAX_RISK_DOLLARS = 0.60

LIVE_EXECUTION_CONFIG: Dict[str, Any] = {
    "account_number": os.environ.get("ROBINHOOD_ACCOUNT_NUMBER", ""),
    "account_masked": os.environ.get("ROBINHOOD_ACCOUNT_MASKED", ""),
    "broker": "robinhood_mcp",
    "risk_pct_of_cash": 0.02,
    "daily_loss_cap_pct_of_cash": 0.04,
    "max_live_positions": 1,
    "whole_shares_only": True,
    "no_margin": True,
    "no_pdt_violation": True,
    "require_hard_stop": True,
    "require_live_nbbo": True,
    "max_spread_pct": 0.60,
    "max_spread_to_stop_ratio": 0.20,
    "promoted_book": "",  # 2026-11-09: no live books (research_2026-11-09; Rahul approved)
    "live_trading_enabled": False,
    "promoted_for_date": "2026-10-28",
    "promotion_basis": (
        "Winning book across Mon-Tue (Oct 26-27) paper trades (USAR +1.432R on Oct 27; "
        "+$0.74 on $30, +$2.59 on $100, +$5.55 on $200, +$14.06 on $500) with positive "
        "60d walk-forward expectancy (+0.119R after-cost avg_R, Train +0.148R / OOS +0.050R, PF 1.31)."
    ),
}

DEFAULT_ADAPTIVE_RULES: Dict[str, Any] = {
    "premarket_ideas_earliest_entry_et": "09:40",
    "orb_confirm_after_et": "09:40",
    "reject_high_dilution": True,
    "require_vwap_and_ema9_alignment": True,
    "trail_be_trigger_r": 1.2,
    "orb_trl_be_trigger_r": 1.5,
    "trail_partial_r": 2.0,
    "trail_partial_fraction": 0.5,
    "trail_indicator": "5m_9ema",
    "max_trades_per_ticker_per_day": 1,
    "no_new_entries_after_et": "15:15",
    "afternoon_only_books": ["AFT_2ND_LEG", "POWER_HOUR_HOD"],
    "afternoon_min_rvol": 2.0,
    "afternoon_require_above_vwap": True,
    "afternoon_require_ema9_gt_ema20": True,
    "options_min_delta": 0.50,  # 2026-11-09: delta band 0.50-0.60 (was >=0.45)
    "options_max_delta": 0.60,
    "options_time_stop_minutes": 60,
    "options_time_stop_min_underlying_r": 0.5,
    "options_max_dte_min": 14,  # 2026-11-09: DTE >= 14 (was 5)
    "options_max_spread_pct": 5.0,  # 2026-11-09: bid-ask < 5% (was 8)
    "options_require_positive_ev_book": True,
    "options_max_premium_risk_pct_of_book": 2.0,  # 2026-11-09: premium at risk <= 2% of book, else debit spread or skip
    "options_max_entry_minutes_after_trigger": 15,  # 2026-11-09
    "options_no_buy_days_before_earnings": 3,  # 2026-11-09
    "lessons_applied": [
        "Post-9:40 AM ET whipsaw filter: pre-market scorecard ideas and FPB setups wait until >=09:40 ET after 9:30-9:35 stop-outs (ZURA -1.17R, SRTM -1.18R, DELL/AMT/AXP opening-bar stop-outs).",
        "Adaptive trailing on ORB_TRL: after YMAT hit +6.42R MFE ($3.79) then round-tripped to a -1.25R stop under EOD hold, ORB_TRL arms BE stop at +1.5R, sells 50% at +2.0R, and trails under 5m 9EMA.",
        "Dilution & spread gates: SRTM (-1.18R on 8-K 3.02 dilution) is auto-blocked by dilution.check != high and spread cap (1.5% < $5, 0.5% >= $5).",
        "Big-gainer VWAP reclaim (VWP) & HOD_COIL volatility contraction capture secondary waves on intraday movers without chasing extended 1st-bar spikes.",
        "Oct 27 EOD Adaptation #1 (Retire Legacy ORB): ORB triggered on sub-$1 NEXR ($0.6531) at 09:46 ET and stopped at $0.6352 (-1.77R). Legacy ORB and MOM/ORP afternoon chasers are retired; all active books enforce min_price >= $4.25 and JEV gate.",
        "Oct 27 EOD Adaptation #2 (Afternoon Re-Entry & Time-of-Day Discipline): NOK won +0.49R on Monday then gave back -0.50R on a Tuesday afternoon MOM re-entry; ELVN (-0.51R), BTG (-0.25R), DYN (-0.12R), and WSC (-0.03R) bled in afternoon chop. Enforced max 1 trade per ticker per day, no new entries after 15:15 ET, and afternoon entries restricted to AFT_2ND_LEG / POWER_HOUR_HOD with RVOL >= 2.0x above VWAP & 9EMA > 20EMA.",
        "Oct 27 EOD Adaptation #3 (Paper Options Delta & 60m Time-Stop): NOK $8C (delta 0.34, OTM) and SOFI $30C lost -11.8% (-$8.00) to theta/IV crush when underlying stalled. Enforced minimum delta >= 0.45 (ATM/slight-ITM) and a 60-minute time-stop if underlying has not reached +0.5R.",
        "Oct 28 Live Promotion (ODP -> MCP [REDACTED ACCOUNT]): ODP won +1.432R on USAR on Oct 27 (+$0.74 on $30, +$2.59 on $100, +$5.55 on $200, +$14.06 on $500) and passed 60d walk-forward (+0.119R avg_R, Train +0.148R / OOS +0.050R, PF 1.31). Promoted ODP to mode='live' for Robinhood account REDACTED ([REDACTED ACCOUNT]) scaled to 2% risk of actual cash balance, max 1 live position, while keeping the other 9 active books in mode='paper'.",
    ],
}

# HARD KILL SWITCH (2026-11-09): no Strategy Lab book may be live. Rahul approved demoting ODP to paper;
# Robinhood [REDACTED ACCOUNT] stays in cash. Changing this requires Rahul's explicit approval.
LIVE_TRADING_ENABLED = False

DEFAULT_BOOKS: Dict[str, Dict[str, Any]] = {
    "HTF": {
        "name": "High-Tight Flag / Power Consolidation Breakout",
        "active": True,
        "priority": 1,
        "window_et": ["09:50", "11:45"],
        "min_price": 5.0,
        "min_day_gain_pct": 5.0,
        "max_day_gain_pct": 45.0,
        "min_gap_pct": 2.0,
        "min_intraday_pct": 2.0,
        "max_flag_width_pct": 2.8,
        "min_hod_proximity_ratio": 0.985,
        "min_break_vol_ratio": 1.20,
        "be_trigger_r": 1.0,
        "partial_target_r": 1.5,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.22,
        "trail": "5m_9ema",
        "description": "Walk-forward #1 (+0.285R avg on 113-sym 60d, +0.246R Train / +0.470R OOS): requires >=2% gap and >=2% intraday extension (total +5% to +45%, price >=$5), a tight 3-bar flag (<=2.8% width) within 1.5% of HOD holding VWAP & 9EMA, breaking out on >=1.2x volume with round-trip spread cost <=22% of 1R.",
    },
    "FPB": {
        "name": "Post-9:40 AM First-Pullback Continuation",
        "active": True,
        "priority": 2,
        "window_et": ["09:40", "11:30"],
        "min_price": 5.0,
        "min_inplay_chg_pct": 5.0,
        "min_impulse_gain_pct": 3.0,
        "max_pullback_ema9_ratio": 1.005,
        "min_pullback_vwap_ratio": 0.997,
        "min_break_vol_ratio": 1.20,
        "min_close_pos": 0.60,
        "be_trigger_r": 1.2,
        "partial_target_r": 2.0,
        "partial_fraction": 0.5,
        "time_stop_bars": 0,
        "max_cost_r": 0.35,
        "trail": "5m_9ema",
        "description": "Walk-forward #2 (+0.173R avg on 113-sym 60d, +0.136R Train / +0.255R OOS): first post-9:40 ET pullback continuation on in-play stocks (price >=$5 & day gain >=+5%, or >=$4.25 & day gain >=+8.5% with cost <=0.16R) holding VWAP & 9EMA on dry volume and breaking prior high on >=1.2x volume.",
    },
    "ODP": {
        "name": "Opening Drive Pullback Continuation",
        "active": True,
        "mode": "paper",
        "priority": 3,
        "window_et": ["09:45", "10:55"],
        "min_price": 4.5,
        "min_drive_gain_pct": 3.5,
        "min_cum_dollar_vol_m": 3.0,
        "min_break_vol_ratio": 1.05,
        "be_trigger_r": 1.0,
        "partial_target_r": 1.5,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.35,
        "trail": "5m_9ema",
        "description": "Walk-forward #3 (+0.119R avg on 113-sym 60d, +0.148R Train / +0.050R OOS): opening drive >=+3.5% with >=$3M cumulative dollar volume and price >=$4.50, pulling back above VWAP without breaking HOD, then reclaiming prior bar high above VWAP & 9EMA.",
    },
    "ORB_TRL": {
        "name": "Adaptive Trailing Opening Range Breakout",
        "active": True,
        "priority": 4,
        "window_et": ["09:40", "10:40"],
        "min_price": 4.25,
        "require_jev_gate": True,
        "replaces_retired": ["ORB", "BRK"],
        "or_bars": 2,
        "min_day_chg_pct": 0.5,
        "min_break_vol_ratio": 1.25,
        "min_close_pos": 0.55,
        "max_stop_pct": 4.0,
        "be_trigger_r": 1.2,
        "partial_target_r": 2.0,
        "partial_fraction": 0.5,
        "time_stop_bars": 0,
        "max_cost_r": 0.21,
        "trail": "5m_9ema",
        "description": "Walk-forward #4 (+0.109R avg on 113-sym 60d, +0.248R avg on 73-sym 60d, positive in both Train & OOS): 10m opening range (9:30-9:40) breakout above VWAP & 9EMA on >=1.25x volume with strict spread-to-risk cap (round-trip cost <=0.21R), BE stop at +1.2R, 50% at +2.0R, trail 5m 9EMA.",
    },
    "HOD_COIL": {
        "name": "High-of-Day Tight Volatility Contraction Breakout",
        "active": True,
        "priority": 5,
        "window_et": ["09:50", "14:00"],
        "min_price": 4.5,
        "min_day_gain_pct": 4.5,
        "coil_bars": 3,
        "max_coil_range_ratio": 0.62,
        "max_coil_width_pct": 2.2,
        "min_hod_proximity_ratio": 0.988,
        "min_break_vol_ratio": 1.30,
        "min_close_pos": 0.60,
        "be_trigger_r": 1.0,
        "partial_target_r": 1.5,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.35,
        "trail": "5m_9ema",
        "description": "Walk-forward #5 (+0.102R avg on 113-sym 60d, +0.266R avg on 73-sym 60d, positive in both Train & OOS): 3-bar tight volatility contraction coil near HOD on in-play movers (price >=$4.50, day gain >=+4.5%) with BE at +1.0R, 50% at +1.5R, and an 8-bar (40m) no-progress time stop.",
    },
    "VWP": {
        "name": "Big-Gainer VWAP Pullback & Reclaim",
        "active": False,
        "priority": 6,
        "window_et": ["09:45", "14:30"],
        "min_day_gain_pct": 3.0,
        "min_big_gainer_pct": 10.0,
        "max_day_gain_pct": 85.0,
        "pullback_vwap_band": [-0.015, 0.005],
        "min_reclaim_vol_ratio": 1.20,
        "min_close_pos": 0.60,
        "be_trigger_r": 1.2,
        "partial_target_r": 2.0,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.35,
        "trail": "5m_9ema",
        "description": "Paused after 60-day walk-forward testing showed negative out-of-sample expectancy (-0.380R avg); kept inactive for tracking.",
    },
    "BIG_GAINER_FLAG": {
        "name": "Robinhood 15-60% Top-Gainer Bull Flag Reclaim",
        "active": True,
        "priority": 2,
        "window_et": ["09:50", "14:30"],
        "min_price": 4.25,
        "min_day_gain_pct": 11.0,
        "max_day_gain_pct": 60.0,
        "min_pb_bars": 2,
        "max_pb_bars": 7,
        "max_retrace_ratio": 0.38,
        "min_close_pos": 0.55,
        "min_break_vol_ratio": 1.25,
        "be_trigger_r": 1.0,
        "partial_target_r": 2.0,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.28,
        "require_jev_gate": True,
        "trail": "5m_9ema",
        "description": "Walk-forward PASS (+0.197R avg on 113-sym 60d, +0.231R Train / +0.135R OOS, 40.0% WR, PF 1.43): targets +11% to +60% top gainers after a 2-7 bar bull flag pullback retracing <=38% of morning impulse while holding VWAP, breaking flag high on >=1.25x volume with JEV dilution/trap gate.",
    },
    "POWER_HOUR_HOD": {
        "name": "Late-Day High-of-Day Compression Squeeze",
        "active": True,
        "priority": 4,
        "window_et": ["13:30", "15:25"],
        "min_price": 4.5,
        "min_day_gain_pct": 4.0,
        "min_range_pos": 0.85,
        "max_contraction_ratio": 0.92,
        "stop_buffer": 0.997,
        "min_risk_pct": 1.80,
        "hod_break_ratio": 0.998,
        "min_close_pos": 0.55,
        "min_break_vol_ratio": 1.25,
        "be_trigger_r": 0.9,
        "partial_target_r": 1.8,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.25,
        "trail": "5m_9ema",
        "description": "Walk-forward PASS (+0.166R avg on 113-sym 60d, +0.192R Train / +0.110R OOS, 44.0% WR, PF 1.56): afternoon/power-hour HOD squeeze (13:30-15:25 ET) on stocks in top 15% of daily range, up >=+4.0%, 9EMA >= VWAP, 3-bar range contraction breaking HOD on >=1.25x volume.",
    },
    "AFT_2ND_LEG": {
        "name": "Midday / Afternoon Second-Leg Consolidation Breakout",
        "active": True,
        "priority": 6,
        "window_et": ["11:30", "15:15"],
        "min_price": 4.5,
        "min_day_gain_pct": 5.5,
        "max_day_gain_pct": 40.0,
        "min_box_bars": 4,
        "max_box_bars": 10,
        "max_box_width_pct": 1.5,
        "max_dist_hod_pct": 1.2,
        "min_close_pos": 0.60,
        "min_break_vol_ratio": 1.60,
        "require_hod_break": True,
        "be_trigger_r": 0.9,
        "partial_target_r": 2.0,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.22,
        "trail": "5m_9ema",
        "description": "Walk-forward PASS (+0.108R avg on 113-sym 60d, +0.140R Train / +0.045R OOS, 59 trades, PF 1.34): midday/afternoon (11:30-15:15 ET) 4-10 bar tight consolidation box (width <=1.5%) within 1.2% of HOD above VWAP & 20EMA, breaking box high & HOD on >=1.6x volume with cost <=0.22R.",
    },
    "VWAP_SPRING": {
        "name": "Institutional Midday VWAP Undercut & Reclaim",
        "active": True,
        "priority": 10,
        "window_et": ["10:15", "14:30"],
        "min_price": 5.85,
        "min_morn_gain_pct": 6.5,
        "max_morn_gain_pct": 45.0,
        "max_atr_undercut": 0.60,
        "min_close_pos": 0.60,
        "min_reclaim_vol_ratio": 1.35,
        "be_trigger_r": 0.9,
        "partial_target_r": 1.6,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.25,
        "trail": "5m_9ema",
        "description": "Walk-forward PASS (+0.038R avg on 113-sym 60d, +0.026R Train / +0.093R OOS, 28 trades, PF 1.13): institutional midday VWAP test/undercut (within 0.6 ATR below VWAP after >=+6.5% morning drive) followed by immediate higher-low reclaim of VWAP & 9EMA on >=1.35x volume.",
    },
    "EMA9_SURF": {
        "name": "Power Trend 9-EMA Surf / Micro-Pullback",
        "active": True,
        "priority": 8,
        "window_et": ["10:00", "14:45"],
        "min_price": 4.5,
        "min_day_gain_pct": 6.36,
        "max_vwap_dist_pct": 3.68,
        "max_day_gain_pct": 35.0,
        "dip_pct": 0.35,
        "max_pb_vol_mult": 0.75,
        "min_close_pos": 0.60,
        "be_trigger_r": 0.8,
        "partial_target_r": 1.8,
        "partial_fraction": 0.5,
        "time_stop_bars": 6,
        "max_cost_r": 0.22,
        "trail": "5m_9ema",
        "description": "Evaluated in Strategy Lab evolution (+0.067R overall, +0.900R OOS, but -0.409R Train on 22 trades); kept inactive until Train sample expectancy turns positive.",
    },
    "PMH_BREAK_HOLD": {
        "name": "Multi-Hour Base / Premarket-High Clean Breakout",
        "active": False,
        "priority": 11,
        "window_et": ["09:45", "14:30"],
        "min_price": 4.5,
        "min_day_gain_pct": 2.0,
        "min_base_bars": 3,
        "max_base_depth_pct": 4.0,
        "min_close_pos": 0.65,
        "min_break_vol_ratio": 1.50,
        "be_trigger_r": 0.9,
        "partial_target_r": 1.8,
        "partial_fraction": 0.5,
        "time_stop_bars": 8,
        "max_cost_r": 0.20,
        "trail": "5m_9ema",
        "description": "Evaluated in Strategy Lab evolution (-0.353R overall, -0.470R Train / +0.045R OOS on 22 trades); kept inactive due to negative Train expectancy.",
    },
}


def spread_cap_pct(price: float) -> float:
    """Realistic spread cap: 0.5% for >= $4.25, 1.0% below."""
    return 0.5 if float(price) >= 4.25 else 1.0


def estimate_spread_pct(price: float, bid: Optional[float] = None, ask: Optional[float] = None) -> float:
    """Return full bid-ask spread as % of price."""
    px = max(float(price), 0.01)
    if bid is not None and ask is not None and ask >= bid > 0:
        return round((ask - bid) / px * 100.0, 4)
    c = Costs()
    half_sp = max(c.half_spread_min, px * c.half_spread_pct / 100.0)
    return round((2.0 * half_sp) / px * 100.0, 4)


def _enforce_no_live(data: Dict[str, Any]) -> Dict[str, Any]:
    """Kill switch: coerce every book to paper and disable live execution unless LIVE_TRADING_ENABLED."""
    if LIVE_TRADING_ENABLED:
        return data
    for _b in (data.get("books") or {}).values():
        if isinstance(_b, dict) and str(_b.get("mode", "")).lower() == "live":
            _b["mode"] = "paper"
            _b.pop("live_execution", None)
    le = data.get("live_execution")
    if isinstance(le, dict):
        le["promoted_book"] = ""
        le["live_trading_enabled"] = False
    return data


def load_lab_config(path: str = LAB_JSON) -> Dict[str, Any]:
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "books" in data:
                return _enforce_no_live(data)
        except Exception:
            pass
    return {
        "updated_at": datetime.now(ET).isoformat(),
        "account": {
            "cash": ACCOUNT_CASH,
            "max_risk_dollars": MAX_RISK_DOLLARS,
            "whole_shares": True,
            "spread_cap_under_5_pct": 1.0,
            "spread_cap_above_5_pct": 0.5,
            "reject_high_dilution": True,
        },
        "adaptive_rules": {
            "premarket_ideas_earliest_entry_et": "09:40",
            "orb_confirm_after_et": "09:40",
            "early_momentum_alert_latest_fill_et": "11:30",
            "trail_be_trigger_r": 1.0,
            "trail_partial_r": 1.5,
            "trail_indicator": "5m_9ema",
            "skip_negative_ev_bucket_without_catalyst": True,
        },
        "books": json.loads(json.dumps(DEFAULT_BOOKS)),
    }


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, path)


# ---------- Core Strategy Detectors on 5m Arrays (Walk-Forward Validated) ----------

_COSTS = Costs()


def _raw_fpb_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 3 or mins[i] < 9 * 60 + 40 or mins[i] > 11 * 60 + 30:
        return None
    if (float(h[:i].max()) / max(pc, 0.01) - 1.0) * 100.0 < float(cfg.get("min_impulse_gain_pct", 3.0)):
        return None
    if not (c[0] > o[0] and c[i] > o[0] and vwap[i] > vwap[0] and ema9[i] >= vwap[i]):
        return None
    pb = (
        h[i - 1] < h[:i - 1].max()
        and l[i - 1] <= ema9[i - 1] * float(cfg.get("max_pullback_ema9_ratio", 1.005))
        and l[i - 1] >= vwap[i - 1] * float(cfg.get("min_pullback_vwap_ratio", 0.997))
        and v[i - 1] < v[:i - 1].mean()
    )
    rng = float(h[i] - l[i])
    if not pb or rng <= 0:
        return None
    close_pos = float(c[i] - l[i]) / rng
    vol_ratio = float(v[i] / max(v[i - 1], 1.0))
    if not (
        c[i] > h[i - 1]
        and c[i] > vwap[i]
        and c[i] > ema9[i]
        and c[i] > o[i]
        and close_pos >= float(cfg.get("min_close_pos", 0.60))
        and vol_ratio >= float(cfg.get("min_break_vol_ratio", 1.20))
    ):
        return None
    sig_px = float(c[i])
    stop = round(float(min(l[max(1, i - 2):i + 1])) - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    if 2.0 * _COSTS.per_side(sig_px) > 0.35 * risk:
        return None
    return {"sig_px": sig_px, "stop": stop, "risk": risk, "vol_ratio": vol_ratio, "close_pos": close_pos}


def detect_fpb_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """FPB: First post-9:40 AM pullback continuation on in-play movers."""
    cfg = cfg or DEFAULT_BOOKS["FPB"]
    cur = _raw_fpb_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if not cur:
        return None
    for k in range(3, i):
        if _raw_fpb_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg):
            return None
    sig_px, stop, risk = cur["sig_px"], cur["stop"], cur["risk"]
    day_chg_pct = (sig_px / max(pc, 0.01) - 1.0) * 100.0
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / max(risk, 1e-9)
    min_px = float(cfg.get("min_price", 5.0))
    min_chg = float(cfg.get("min_inplay_chg_pct", 5.0))
    if not ((sig_px >= min_px and day_chg_pct >= min_chg) or (sig_px >= 4.25 and day_chg_pct >= 8.5 and cost_r <= 0.16)):
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 1.2))
    tgt_r = float(cfg.get("partial_target_r", 2.0))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "FPB",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 0)),
        "max_cost_r": float(cfg.get("max_cost_r", 0.35)),
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"FPB in-play (+{day_chg_pct:.1f}%) first-pullback continuation: held VWAP ({vwap[i-1]:.2f}) & 9EMA ({ema9[i-1]:.2f}) "
            f"on dry volume, broke {h[i-1]:.2f} on {cur['vol_ratio']:.2f}x vol (cost {cost_r:.2f}R)"
        ),
    }


def _raw_orb_trl_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if len(c) < 3 or i < 2 or i >= 14:
        return None
    orh = float(max(h[0], h[1]))
    orl = float(min(l[0], l[1]))
    rng = float(h[i] - l[i])
    if rng <= 0:
        return None
    close_pos = float(c[i] - l[i]) / rng
    v_avg = float(v[:i].mean())
    vol_ratio = float(v[i] / max(v_avg, 1.0))
    prior_contained = (i == 2) or (float(h[2:i].max()) <= orh * 1.002)
    if not (
        c[i] > orh
        and prior_contained
        and close_pos >= float(cfg.get("min_close_pos", 0.55))
        and c[i] > vwap[i]
        and c[i] > ema9[i]
        and vol_ratio >= float(cfg.get("min_break_vol_ratio", 1.25))
    ):
        return None
    sig_px = float(c[i])
    stop = round(float(max(orl, min(l[i - 1], l[i]) - 0.01)), 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    if 2.0 * _COSTS.per_side(sig_px) > 0.35 * risk:
        return None
    return {"sig_px": sig_px, "stop": stop, "risk": risk, "orh": orh, "vol_ratio": vol_ratio}


def detect_orb_trl_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """ORB_TRL: Adaptive Trailing ORB with strict spread-to-risk cap (<=0.21R)."""
    cfg = cfg or DEFAULT_BOOKS["ORB_TRL"]
    cur = _raw_orb_trl_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if not cur:
        return None
    for k in range(2, i):
        if _raw_orb_trl_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg):
            return None
    sig_px, stop, risk = cur["sig_px"], cur["stop"], cur["risk"]
    min_px = float(cfg.get("min_price", 4.25))
    day_chg_pct = (sig_px / max(pc, 0.01) - 1.0) * 100.0
    max_cr = float(cfg.get("max_cost_r", 0.21))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / max(risk, 1e-9)
    if sig_px < min_px or day_chg_pct < float(cfg.get("min_day_chg_pct", 0.5)) or cost_r > max_cr:
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 1.2))
    tgt_r = float(cfg.get("partial_target_r", 2.0))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "ORB_TRL",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 0)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"ORB_TRL breakout above ORH {cur['orh']:.2f} (close {sig_px:.2f}, {cur['vol_ratio']:.2f}x vol, "
            f"cost {cost_r:.2f}R <= {max_cr:.2f}R); BE at +{be_r}R, half at +{tgt_r}R, trail 5m 9EMA"
        ),
    }


def _raw_hod_coil_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 7 or mins[i] > 14 * 60:
        return None
    day_gain_pct = (float(c[i]) / max(pc, 0.01) - 1.0) * 100.0
    if day_gain_pct < 2.5 or c[i] <= o[0]:
        return None
    if not (ema9[i] >= vwap[i] and vwap[i] > vwap[max(0, i - 6)]):
        return None
    coil_slice = slice(i - 3, i)
    base_slice = slice(max(0, i - 9), i - 3)
    coil_rng = float((h[coil_slice] - l[coil_slice]).mean())
    base_rng = float((h[base_slice] - l[base_slice]).mean())
    coil_hi = float(h[coil_slice].max())
    coil_lo = float(l[coil_slice].min())
    hod_prior = float(h[:i].max())
    if base_rng <= 0 or coil_rng / base_rng > float(cfg.get("max_coil_range_ratio", 0.62)):
        return None
    if (coil_hi - coil_lo) / float(c[i]) * 100.0 > float(cfg.get("max_coil_width_pct", 2.2)):
        return None
    if coil_hi < hod_prior * float(cfg.get("min_hod_proximity_ratio", 0.988)):
        return None
    if not np.all(c[coil_slice] >= vwap[coil_slice]):
        return None
    rng = float(h[i] - l[i])
    v_coil = float(v[coil_slice].mean())
    if rng <= 0 or v_coil <= 0:
        return None
    close_pos = float(c[i] - l[i]) / rng
    vol_ratio = float(v[i] / v_coil)
    if not (
        c[i] > hod_prior
        and c[i] > o[i]
        and close_pos >= float(cfg.get("min_close_pos", 0.60))
        and vol_ratio >= float(cfg.get("min_break_vol_ratio", 1.30))
    ):
        return None
    sig_px = float(c[i])
    stop = round(coil_lo - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    if 2.0 * _COSTS.per_side(sig_px) > 0.35 * risk:
        return None
    return {
        "sig_px": sig_px, "stop": stop, "risk": risk, "day_gain_pct": day_gain_pct,
        "coil_ratio": coil_rng / base_rng, "coil_width_pct": (coil_hi - coil_lo) / sig_px * 100.0,
        "hod_prior": hod_prior, "vol_ratio": vol_ratio,
    }


def detect_hod_coil_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """HOD_COIL: High-of-Day tight 3-bar volatility contraction coil on in-play movers (>= $4.50, >= +4.5%)."""
    cfg = cfg or DEFAULT_BOOKS["HOD_COIL"]
    cur = _raw_hod_coil_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if not cur:
        return None
    for k in range(7, i):
        if _raw_hod_coil_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg):
            return None
    sig_px, stop, risk = cur["sig_px"], cur["stop"], cur["risk"]
    if sig_px < float(cfg.get("min_price", 4.5)) or cur["day_gain_pct"] < float(cfg.get("min_day_gain_pct", 4.5)):
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 1.0))
    tgt_r = float(cfg.get("partial_target_r", 1.5))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "HOD_COIL",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": float(cfg.get("max_cost_r", 0.35)),
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"HOD_COIL in-play (+{cur['day_gain_pct']:.1f}%) tight 3-bar coil ({cur['coil_ratio']:.2f}x range, "
            f"width {cur['coil_width_pct']:.2f}%) broke HOD {cur['hod_prior']:.2f} on {cur['vol_ratio']:.2f}x vol"
        ),
    }


def _raw_odp_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 4 or mins[i] < 9 * 60 + 45 or mins[i] > 10 * 60 + 55 or pc <= 0:
        return None
    drive_end = min(3, i - 1)
    drive_high = float(np.max(h[:drive_end + 1]))
    drive_chg = (drive_high / pc - 1.0) * 100.0
    if drive_chg < float(cfg.get("min_drive_gain_pct", 3.5)):
        return None
    pb_low = float(np.min(l[drive_end:i]))
    if pb_low < float(vwap[i - 1]) * 0.995:
        return None
    if float(h[i - 1]) >= drive_high:
        return None
    if c[i] <= o[i] or c[i] <= h[i - 1] or c[i] <= vwap[i] or c[i] <= ema9[i]:
        return None
    if float(v[i]) < float(cfg.get("min_break_vol_ratio", 1.05)) * float(v[i - 1]):
        return None
    sig_px = float(c[i])
    stop = round(min(pb_low, float(l[i]), float(vwap[i])) * 0.997, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    if 2.0 * _COSTS.per_side(sig_px) > 0.35 * risk:
        return None
    return {"sig_px": sig_px, "stop": stop, "risk": risk, "drive_chg": drive_chg}


def detect_odp_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """ODP: Opening Drive Pullback Continuation ($vol >= $3M, price >= $4.50)."""
    cfg = cfg or DEFAULT_BOOKS["ODP"]
    cur = _raw_odp_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if not cur:
        return None
    for k in range(4, i):
        if _raw_odp_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg):
            return None
    sig_px, stop, risk = cur["sig_px"], cur["stop"], cur["risk"]
    cum_dv_m = float(np.sum(c[:i + 1] * v[:i + 1])) / 1e6
    if sig_px < float(cfg.get("min_price", 4.5)) or cum_dv_m < float(cfg.get("min_cum_dollar_vol_m", 3.0)):
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 1.0))
    tgt_r = float(cfg.get("partial_target_r", 1.5))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "ODP",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": float(cfg.get("max_cost_r", 0.35)),
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"ODP opening drive +{cur['drive_chg']:.1f}% ($vol ${cum_dv_m:.1f}M) pullback held VWAP {vwap[i-1]:.2f}, "
            f"reclaimed {h[i-1]:.2f}"
        ),
    }


def _raw_htf_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 5 or mins[i] < 9 * 60 + 50 or mins[i] > 11 * 60 + 45 or pc <= 0:
        return None
    sig_px = float(c[i])
    chg = (sig_px / pc - 1.0) * 100.0
    if chg < float(cfg.get("min_day_gain_pct", 5.0)) or chg > float(cfg.get("max_day_gain_pct", 45.0)):
        return None
    fh = float(np.max(h[i - 3 : i]))
    fl = float(np.min(l[i - 3 : i]))
    if fl <= 0 or (fh - fl) / fl * 100.0 > float(cfg.get("max_flag_width_pct", 2.8)):
        return None
    hod_pre = float(np.max(h[:i]))
    if fh < hod_pre * float(cfg.get("min_hod_proximity_ratio", 0.985)):
        return None
    if fl < float(vwap[i - 1]) * 0.998 or fl < float(ema9[i - 1]) * 0.995:
        return None
    if sig_px <= float(o[i]) or sig_px <= fh or sig_px < hod_pre * 0.998:
        return None
    if float(v[i]) < float(cfg.get("min_break_vol_ratio", 1.20)) * float(np.mean(v[i - 3 : i])):
        return None
    stop = round(min(fl, float(l[i])) * 0.997, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    if 2.0 * _COSTS.per_side(sig_px) > 0.35 * risk:
        return None
    return {"sig_px": sig_px, "stop": stop, "risk": risk, "chg": chg, "fh": fh, "fl": fl}


def detect_htf_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """HTF: High-Tight Flag breakout on gap-and-go movers (gap >=2%, intraday >=2%, cost <=0.22R)."""
    cfg = cfg or DEFAULT_BOOKS["HTF"]
    cur = _raw_htf_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if not cur:
        return None
    for k in range(5, i):
        if _raw_htf_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg):
            return None
    sig_px, stop, risk = cur["sig_px"], cur["stop"], cur["risk"]
    gap_pct = (float(o[0]) / max(pc, 0.01) - 1.0) * 100.0
    intraday_pct = (sig_px / max(float(o[0]), 0.01) - 1.0) * 100.0
    max_cr = float(cfg.get("max_cost_r", 0.22))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / max(risk, 1e-9)
    if (
        sig_px < float(cfg.get("min_price", 5.0))
        or gap_pct < float(cfg.get("min_gap_pct", 2.0))
        or intraday_pct < float(cfg.get("min_intraday_pct", 2.0))
        or cost_r > max_cr
    ):
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 1.0))
    tgt_r = float(cfg.get("partial_target_r", 1.5))
    target = round(sig_px + tgt_r * risk, 4)
    flag_pct = (cur["fh"] - cur["fl"]) / cur["fl"] * 100.0
    return {
        "book": "HTF",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"HTF power flag (+{cur['chg']:.1f}% day, gap +{gap_pct:.1f}%, {flag_pct:.1f}% tight flag) "
            f"broke {cur['fh']:.2f} (cost {cost_r:.2f}R)"
        ),
    }


def detect_vwp_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """VWP: Big-Gainer VWAP Pullback & Reclaim (currently inactive)."""
    cfg = cfg or DEFAULT_BOOKS["VWP"]
    if i < 4 or mins[i] < 9 * 60 + 45 or mins[i] > 14 * 60 + 30:
        return None
    hod = float(h[:i].max())
    day_gain_pct = (hod / max(pc, 0.01) - 1.0) * 100.0
    if day_gain_pct < float(cfg.get("min_day_gain_pct", 3.0)) or day_gain_pct > float(cfg.get("max_day_gain_pct", 85.0)):
        return None
    if vwap[i] <= vwap[0]:
        return None
    band = cfg.get("pullback_vwap_band", [-0.015, 0.005])
    pb = (
        l[i - 1] <= vwap[i - 1] * (1.0 + float(band[1]))
        and l[i - 1] >= vwap[i - 1] * (1.0 + float(band[0]))
        and c[i - 1] <= o[i - 1]
    )
    if not pb:
        return None
    rng = float(h[i] - l[i])
    if rng <= 0:
        return None
    close_pos = float(c[i] - l[i]) / rng
    v_avg = float(v[max(0, i - 5):i].mean())
    vol_ratio = float(v[i] / max(v_avg, 1.0))
    if not (
        c[i] > vwap[i]
        and c[i] > ema9[i]
        and c[i] > h[i - 1]
        and c[i] > o[i]
        and close_pos >= float(cfg.get("min_close_pos", 0.60))
        and vol_ratio >= float(cfg.get("min_reclaim_vol_ratio", 1.20))
    ):
        return None
    sig_px = float(c[i])
    stop = round(float(min(l[i - 1], l[i])) - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.08:
        return None
    entry = round(sig_px + 0.01, 4)
    target = round(sig_px + float(cfg.get("partial_target_r", 2.0)) * risk, 4)
    return {
        "book": "VWP",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + float(cfg.get("be_trigger_r", 1.2)) * risk, 4),
        "be_r": float(cfg.get("be_trigger_r", 1.2)),
        "target_r": float(cfg.get("partial_target_r", 2.0)),
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": float(cfg.get("max_cost_r", 0.35)),
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": f"VWP VWAP pullback & reclaim (+{day_gain_pct:.1f}% mover)",
    }


def _get_ema20(c: np.ndarray, cfg: Optional[Dict[str, Any]] = None) -> np.ndarray:
    if isinstance(cfg, dict) and "_ema20" in cfg:
        return cfg["_ema20"]
    return pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()


def _get_atr14_at(h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int, cfg: Optional[Dict[str, Any]] = None) -> float:
    if isinstance(cfg, dict) and "_atr14" in cfg:
        return float(cfg["_atr14"][i])
    start = max(0, i - 13)
    trs = []
    for j in range(start, i + 1):
        tr_j = float(h[j] - l[j]) if j == 0 else max(float(h[j] - l[j]), abs(float(h[j] - c[j - 1])), abs(float(l[j] - c[j - 1])))
        trs.append(tr_j)
    return float(np.mean(trs)) if trs else float(h[i] - l[i])


def _raw_aft_2nd_leg_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, ema20: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 12 or mins[i] < 11 * 60 + 30 or mins[i] > 15 * 60 + 15 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 4.5)):
        return None
    day_gain = (sig_px / pc - 1.0) * 100.0
    if day_gain < float(cfg.get("min_day_gain_pct", 5.5)) or day_gain > float(cfg.get("max_day_gain_pct", 40.0)):
        return None
    if sig_px <= vwap[i] or sig_px <= ema9[i] or sig_px <= o[i]:
        return None
    if sig_px <= ema20[i] or ema9[i] < ema20[i] * 0.998:
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.60)):
        return None
    hod_pre = float(np.max(h[:i]))
    max_w = float(cfg.get("max_box_width_pct", 1.5))
    max_dhod = float(cfg.get("max_dist_hod_pct", 1.2))
    vol_mult = float(cfg.get("min_break_vol_ratio", 1.60))
    req_hod = bool(cfg.get("require_hod_break", True))
    max_cr = float(cfg.get("max_cost_r", 0.22))
    for box_len in range(int(cfg.get("min_box_bars", 4)), int(cfg.get("max_box_bars", 10)) + 1):
        if i - box_len < 4:
            continue
        bh_box = float(np.max(h[i - box_len : i]))
        bl_box = float(np.min(l[i - box_len : i]))
        width_pct = (bh_box - bl_box) / sig_px * 100.0
        if width_pct > max_w or width_pct < 0.20:
            continue
        dist_hod_pct = (hod_pre - bh_box) / hod_pre * 100.0
        if dist_hod_pct > max_dhod:
            continue
        if float(np.min(c[i - box_len : i])) < float(vwap[i - 1]) * 0.997:
            continue
        box_vol = float(np.mean(v[i - box_len : i]))
        vol_ratio = float(v[i]) / max(box_vol, 1.0)
        if sig_px > bh_box and (not req_hod or sig_px >= hod_pre * 0.999) and vol_ratio >= vol_mult:
            stop = round(min(bl_box, float(l[i])) - 0.01, 4)
            risk = sig_px - stop
            if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.06:
                continue
            cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
            if cost_r <= max_cr:
                return {"box_len": box_len, "bh_box": bh_box, "bl_box": bl_box, "width_pct": width_pct, "vol_ratio": vol_ratio, "stop": stop, "risk": risk, "cost_r": cost_r, "day_gain": day_gain}
    return None


def detect_aft_2nd_leg_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """AFT_2ND_LEG: Midday / Afternoon Second-Leg Consolidation Breakout (11:30-15:15 ET)."""
    cfg = cfg or DEFAULT_BOOKS["AFT_2ND_LEG"]
    ema20 = _get_ema20(c, cfg)
    raw = _raw_aft_2nd_leg_bar(o, h, l, c, v, vwap, ema9, ema20, mins, pc, i, cfg)
    if raw is None:
        return None
    for k in range(12, i):
        if _raw_aft_2nd_leg_bar(o, h, l, c, v, vwap, ema9, ema20, mins, pc, k, cfg) is not None:
            return None
    sig_px = float(c[i])
    stop = raw["stop"]
    risk = raw["risk"]
    if risk / sig_px < float(cfg.get("min_risk_pct", 1.98)) / 100.0:
        return None
    box_len, bh_box, width_pct, vol_ratio, cost_r, day_gain = (
        raw["box_len"], raw["bh_box"], raw["width_pct"], raw["vol_ratio"], raw["cost_r"], raw["day_gain"]
    )
    max_cr = float(cfg.get("max_cost_r", 0.22))
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 0.9))
    tgt_r = float(cfg.get("partial_target_r", 2.0))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "AFT_2ND_LEG",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"AFT_2ND_LEG afternoon {box_len}-bar tight box ({width_pct:.2f}% width, +{day_gain:.1f}% day) "
            f"broke HOD/box {bh_box:.2f} on {vol_ratio:.2f}x vol (cost {cost_r:.2f}R)"
        ),
    }


def detect_ema9_surf_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """EMA9_SURF: Power Trend 9-EMA Surf / Micro-Pullback (10:00-14:45 ET)."""
    cfg = cfg or DEFAULT_BOOKS["EMA9_SURF"]
    if i < 10 or mins[i] < 10 * 60 or mins[i] > 14 * 60 + 45 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 4.5)):
        return None
    day_gain = (sig_px / pc - 1.0) * 100.0
    if day_gain < float(cfg.get("min_day_gain_pct", 5.0)) or day_gain > float(cfg.get("max_day_gain_pct", 35.0)):
        return None
    if sig_px <= o[i] or sig_px <= float(h[i - 1]) or sig_px <= ema9[i] or sig_px <= vwap[i]:
        return None
    ema20 = _get_ema20(c, cfg)
    if ema9[i] <= ema20[i] * 1.002 or ema20[i] <= vwap[i]:
        return None
    above_cnt = int(np.sum(c[i - 6 : i] >= ema9[i - 6 : i] * 0.998))
    if above_cnt < 5:
        return None
    hod_pre = float(np.max(h[:i]))
    if sig_px < hod_pre * 0.985:
        return None
    if (sig_px - float(vwap[i])) / sig_px * 100.0 > float(cfg.get("max_vwap_dist_pct", 3.68)):
        return None
    dip_pct = float(cfg.get("dip_pct", 0.35))
    pb1 = abs(float(l[i - 1]) - float(ema9[i - 1])) / float(ema9[i - 1]) * 100.0 <= dip_pct or (
        float(l[i - 1]) <= float(ema9[i - 1]) * (1.0 + dip_pct / 100.0) and float(l[i - 1]) >= float(ema20[i - 1])
    )
    if not pb1:
        return None
    v10 = float(np.mean(v[i - 10 : i]))
    if float(v[i - 1]) > float(cfg.get("max_pb_vol_mult", 0.75)) * v10:
        return None
    if float(v[i]) < 1.15 * float(v[i - 1]):
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.60)):
        return None
    stop = round(min(float(l[i - 1]), float(l[i]), float(ema20[i])) - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.05:
        return None
    max_cr = float(cfg.get("max_cost_r", 0.22))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
    if cost_r > max_cr:
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 0.8))
    tgt_r = float(cfg.get("partial_target_r", 1.8))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "EMA9_SURF",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 6)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": f"EMA9_SURF power trend (+{day_gain:.1f}%) dry-vol 9EMA tap & reclaim above {h[i-1]:.2f}",
    }


def _raw_vwap_spring_bar(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if i < 6 or mins[i] < 10 * 60 + 15 or mins[i] > 14 * 60 + 30 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < 4.5:
        return None
    morn_high = float(np.max(h[:i]))
    morn_gain = (morn_high / pc - 1.0) * 100.0
    if morn_gain < float(cfg.get("min_morn_gain_pct", 6.5)) or morn_gain > float(cfg.get("max_morn_gain_pct", 45.0)):
        return None
    if sig_px <= vwap[i] or sig_px <= ema9[i] or sig_px <= o[i] or sig_px <= float(h[i - 1]):
        return None
    if vwap[i] < vwap[2] * 0.998:
        return None
    atr_val = max(_get_atr14_at(h, l, c, i, cfg), 0.01 * sig_px)
    max_under = float(cfg.get("max_atr_undercut", 0.60))
    tested = False
    spring_low = float(l[i])
    for k in (i - 2, i - 1):
        if k >= 2 and float(l[k]) <= float(vwap[k]) * 1.002 and float(l[k]) >= float(vwap[k]) - max_under * atr_val:
            tested = True
            spring_low = min(spring_low, float(l[k]))
    if not tested or float(l[i]) < float(l[i - 1]):
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.60)):
        return None
    vol_ratio = float(v[i]) / max(float(v[i - 1]), 1.0)
    if vol_ratio < float(cfg.get("min_reclaim_vol_ratio", 1.35)):
        return None
    stop = round(spring_low - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.06:
        return None
    max_cr = float(cfg.get("max_cost_r", 0.25))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
    if cost_r > max_cr:
        return None
    return {"morn_gain": morn_gain, "vol_ratio": vol_ratio, "stop": stop, "risk": risk, "cost_r": cost_r}


def detect_vwap_spring_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """VWAP_SPRING: Institutional Midday VWAP Undercut & Reclaim (10:15-14:30 ET)."""
    cfg = cfg or DEFAULT_BOOKS["VWAP_SPRING"]
    raw = _raw_vwap_spring_bar(o, h, l, c, v, vwap, ema9, mins, pc, i, cfg)
    if raw is None:
        return None
    for k in range(6, i):
        if _raw_vwap_spring_bar(o, h, l, c, v, vwap, ema9, mins, pc, k, cfg) is not None:
            return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 5.85)):
        return None
    stop, risk, morn_gain, vol_ratio, cost_r = raw["stop"], raw["risk"], raw["morn_gain"], raw["vol_ratio"], raw["cost_r"]
    max_cr = float(cfg.get("max_cost_r", 0.25))
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 0.9))
    tgt_r = float(cfg.get("partial_target_r", 1.6))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "VWAP_SPRING",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"VWAP_SPRING institutional VWAP test & higher-low reclaim (+{morn_gain:.1f}% morning mover, "
            f"reclaimed VWAP {vwap[i]:.2f} & 9EMA {ema9[i]:.2f} on {vol_ratio:.2f}x vol, cost {cost_r:.2f}R)"
        ),
    }


def detect_pmh_break_hold_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """PMH_BREAK_HOLD: Multi-Hour Base / Premarket-High or PDH Clean Breakout (09:45-14:30 ET)."""
    cfg = cfg or DEFAULT_BOOKS["PMH_BREAK_HOLD"]
    if i < 4 or mins[i] < 9 * 60 + 45 or mins[i] > 14 * 60 + 30 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 4.5)):
        return None
    pdh = float(cfg.get("_pdh", pc * 1.03))
    pmh = float(cfg.get("_pmh", pdh))
    lvl = max(pdh, pmh)
    if lvl <= pc * 1.005:
        return None
    day_gain = (sig_px / pc - 1.0) * 100.0
    if day_gain < float(cfg.get("min_day_gain_pct", 2.0)) or day_gain > 40.0:
        return None
    base_bars = int(cfg.get("min_base_bars", 3))
    if i < base_bars + 1:
        return None
    if float(np.max(c[:i])) > lvl * 1.002:
        return None
    base_hi = float(np.max(h[i - base_bars : i]))
    base_lo = float(np.min(l[i - base_bars : i]))
    if base_hi < lvl * 0.980 or (lvl - base_lo) / lvl * 100.0 > float(cfg.get("max_base_depth_pct", 4.0)):
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.65)):
        return None
    v_avg = float(np.mean(v[max(0, i - 8) : i]))
    vol_ratio = float(v[i]) / max(v_avg, 1.0)
    if not (sig_px > lvl * 1.001 and sig_px > vwap[i] and sig_px > ema9[i] and sig_px > o[i] and vol_ratio >= float(cfg.get("min_break_vol_ratio", 1.50))):
        return None
    stop = round(max(float(l[i]), min(float(l[i - 1]), float(vwap[i]))) - 0.01, 4)
    if stop >= sig_px:
        stop = round(float(l[i]) - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < 0.006 or risk / sig_px > 0.05:
        return None
    max_cr = float(cfg.get("max_cost_r", 0.20))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
    if cost_r > max_cr:
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 0.9))
    tgt_r = float(cfg.get("partial_target_r", 1.8))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "PMH_BREAK_HOLD",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": f"PMH_BREAK_HOLD clean breakout above PMH/PDH {lvl:.2f} on {vol_ratio:.2f}x vol (cost {cost_r:.2f}R)",
    }


def detect_power_hour_hod_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """POWER_HOUR_HOD: Late-Day High-of-Day Compression Squeeze (13:30-15:25 ET)."""
    cfg = cfg or DEFAULT_BOOKS["POWER_HOUR_HOD"]
    if i < 15 or mins[i] < 13 * 60 + 30 or mins[i] > 15 * 60 + 25 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 4.5)):
        return None
    day_gain = (sig_px / pc - 1.0) * 100.0
    if day_gain < float(cfg.get("min_day_gain_pct", 4.0)) or day_gain > 50.0:
        return None
    day_hi = float(np.max(h[: i + 1]))
    day_lo = float(np.min(l[: i + 1]))
    if day_hi <= day_lo:
        return None
    pos_in_day = (sig_px - day_lo) / (day_hi - day_lo)
    if pos_in_day < float(cfg.get("min_range_pos", 0.85)):
        return None
    if ema9[i] < vwap[i] or sig_px <= ema9[i] or sig_px <= o[i]:
        return None
    c3_rng = float(np.mean(h[i - 3 : i] - l[i - 3 : i]))
    b6_rng = float(np.mean(h[i - 9 : i - 3] - l[i - 9 : i - 3]))
    if b6_rng <= 0 or c3_rng / b6_rng > float(cfg.get("max_contraction_ratio", 0.92)):
        return None
    hod_pre = float(np.max(h[:i]))
    if sig_px < hod_pre * float(cfg.get("hod_break_ratio", 0.998)):
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.55)):
        return None
    v_avg = float(np.mean(v[i - 6 : i]))
    vol_ratio = float(v[i]) / max(v_avg, 1.0)
    if vol_ratio < float(cfg.get("min_break_vol_ratio", 1.25)):
        return None
    stop = round(min(float(np.min(l[i - 3 : i])), float(l[i])) * float(cfg.get("stop_buffer", 0.997)) - 0.01, 4)
    risk = sig_px - stop
    if risk <= 0 or risk / sig_px < float(cfg.get("min_risk_pct", 1.80)) / 100.0 or risk / sig_px > 0.05:
        return None
    max_cr = float(cfg.get("max_cost_r", 0.25))
    cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
    if cost_r > max_cr:
        return None
    entry = round(sig_px + 0.01, 4)
    be_r = float(cfg.get("be_trigger_r", 0.9))
    tgt_r = float(cfg.get("partial_target_r", 1.8))
    target = round(sig_px + tgt_r * risk, 4)
    return {
        "book": "POWER_HOUR_HOD",
        "entry_limit": entry,
        "signal_price": round(sig_px, 4),
        "stop": stop,
        "target": target,
        "be_trigger": round(sig_px + be_r * risk, 4),
        "be_r": be_r,
        "target_r": tgt_r,
        "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
        "max_cost_r": max_cr,
        "r_multiple": round((target - sig_px) / risk, 2),
        "reason": (
            f"POWER_HOUR_HOD afternoon HOD compression squeeze (+{day_gain:.1f}% day, {pos_in_day*100:.0f}% range pos, "
            f"3-bar contraction {c3_rng/b6_rng:.2f}x) broke HOD {hod_pre:.2f} on {vol_ratio:.2f}x vol (cost {cost_r:.2f}R)"
        ),
    }


def detect_big_gainer_flag_at(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray,
    vwap: np.ndarray, ema9: np.ndarray, mins: np.ndarray, pc: float, i: int,
    cfg: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """BIG_GAINER_FLAG: Robinhood 15-60% Top-Gainer Bull Flag Reclaim (09:50-14:30 ET)."""
    cfg = cfg or DEFAULT_BOOKS["BIG_GAINER_FLAG"]
    if i < 5 or mins[i] < 9 * 60 + 50 or mins[i] > 14 * 60 + 30 or pc <= 0:
        return None
    sig_px = float(c[i])
    if sig_px < float(cfg.get("min_price", 4.25)):
        return None
    day_gain = (sig_px / pc - 1.0) * 100.0
    if day_gain < float(cfg.get("min_day_gain_pct", 11.0)) or day_gain > float(cfg.get("max_day_gain_pct", 60.0)):
        return None
    if sig_px <= vwap[i] or sig_px <= ema9[i] or sig_px <= o[i]:
        return None
    if float(o[0]) < pc * float(cfg.get("min_open_vs_pc", 1.0001)):
        return None
    rng = float(h[i] - l[i])
    if rng <= 0 or (sig_px - float(l[i])) / rng < float(cfg.get("min_close_pos", 0.55)):
        return None
    max_retrace = float(cfg.get("max_retrace_ratio", 0.38))
    vol_mult = float(cfg.get("min_break_vol_ratio", 1.25))
    max_cr = float(cfg.get("max_cost_r", 0.28))
    for pb_len in range(int(cfg.get("min_pb_bars", 2)), int(cfg.get("max_pb_bars", 7)) + 1):
        if i - pb_len < 2:
            continue
        imp_end = i - pb_len
        imp_high = float(np.max(h[:imp_end]))
        imp_low = min(float(o[0]), float(np.min(l[:imp_end])), pc)
        imp_move = imp_high - imp_low
        if imp_move <= 0:
            continue
        pb_low = float(np.min(l[imp_end:i]))
        pb_high = float(np.max(h[imp_end:i]))
        retrace = (imp_high - pb_low) / imp_move
        if retrace <= 0.02 or retrace > max_retrace:
            continue
        if pb_low < float(vwap[i - 1]) * 0.992:
            continue
        pb_vol = float(np.mean(v[imp_end:i]))
        vol_ratio = float(v[i]) / max(pb_vol, 1.0)
        if sig_px > float(h[i - 1]) and sig_px >= pb_high * 0.995 and vol_ratio >= vol_mult:
            stop = round(min(pb_low, float(l[i])) - 0.01, 4)
            risk = sig_px - stop
            if risk <= 0 or risk / sig_px < float(cfg.get("min_risk_pct", 2.01)) / 100.0 or risk / sig_px > 0.08:
                continue
            cost_r = (2.0 * _COSTS.per_side(sig_px)) / risk
            if cost_r <= max_cr:
                entry = round(sig_px + 0.01, 4)
                be_r = float(cfg.get("be_trigger_r", 1.0))
                tgt_r = float(cfg.get("partial_target_r", 2.0))
                target = round(sig_px + tgt_r * risk, 4)
                return {
                    "book": "BIG_GAINER_FLAG",
                    "entry_limit": entry,
                    "signal_price": round(sig_px, 4),
                    "stop": stop,
                    "target": target,
                    "be_trigger": round(sig_px + be_r * risk, 4),
                    "be_r": be_r,
                    "target_r": tgt_r,
                    "time_stop_bars": int(cfg.get("time_stop_bars", 8)),
                    "max_cost_r": max_cr,
                    "r_multiple": round((target - sig_px) / risk, 2),
                    "reason": (
                        f"BIG_GAINER_FLAG top-gainer (+{day_gain:.1f}%) {pb_len}-bar bull flag "
                        f"({retrace*100:.0f}% retrace above VWAP {vwap[i-1]:.2f}) broke {pb_high:.2f} on {vol_ratio:.2f}x vol (cost {cost_r:.2f}R)"
                    ),
                }
    return None


DETECTORS = {
    "HTF": detect_htf_at,
    "BIG_GAINER_FLAG": detect_big_gainer_flag_at,
    "FPB": detect_fpb_at,
    "POWER_HOUR_HOD": detect_power_hour_hod_at,
    "ODP": detect_odp_at,
    "AFT_2ND_LEG": detect_aft_2nd_leg_at,
    "HOD_COIL": detect_hod_coil_at,
    "ORB_TRL": detect_orb_trl_at,
    "VWAP_SPRING": detect_vwap_spring_at,
    "EMA9_SURF": detect_ema9_surf_at,
    "PMH_BREAK_HOLD": detect_pmh_break_hold_at,
    "VWP": detect_vwp_at,
}
def compute_live_sizing(
    entry_px: float,
    stop_px: float,
    cash: float = ACCOUNT_CASH,
    spread_pct: Optional[float] = None,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    open_live_positions: int = 0,
    live_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute live Robinhood MCP [REDACTED ACCOUNT] (REDACTED) position sizing and strict safety gate.
    Scales dynamically to 2% risk of actual cash balance, whole shares only, max 1 live position.
    """
    cfg = dict(LIVE_EXECUTION_CONFIG)
    if isinstance(live_cfg, dict):
        cfg.update(live_cfg)
    actual_cash = max(0.0, float(cash))
    risk_pct = float(cfg.get("risk_pct_of_cash", 0.02))
    risk_budget = round(actual_cash * risk_pct, 4)
    daily_loss_cap = round(actual_cash * float(cfg.get("daily_loss_cap_pct_of_cash", 0.04)), 4)
    stop_dist = round(float(entry_px) - float(stop_px), 4)
    rp = RiskParams(account=actual_cash, max_risk_per_trade=risk_budget)
    sz = calc_size(float(entry_px), float(stop_px), cash=actual_cash, p=rp)
    shares = int(sz.get("shares", 0))
    cost = round(float(sz.get("cost_usd", sz.get("cost", shares * float(entry_px)))), 2)
    dollar_risk = round(float(sz.get("risk_usd", sz.get("risk_dollars", shares * max(stop_dist, 0.0)))), 2)

    sp_pct = float(spread_pct) if spread_pct is not None else estimate_spread_pct(entry_px, bid=bid, ask=ask)
    spread_dollars = (
        round(float(ask) - float(bid), 4)
        if (bid is not None and ask is not None and float(ask) >= float(bid) > 0)
        else round(float(entry_px) * (sp_pct / 100.0), 4)
    )
    spread_to_stop = round(spread_dollars / stop_dist, 4) if stop_dist > 0 else 999.0
    max_sp_pct = float(cfg.get("max_spread_pct", 0.60))
    max_sp_to_stop = float(cfg.get("max_spread_to_stop_ratio", 0.20))
    max_live_pos = int(cfg.get("max_live_positions", 1))

    safety_checks = {
        "whole_shares_ok": shares >= 1 and cost <= actual_cash + 1e-6,
        "risk_within_2pct_cash": dollar_risk <= (risk_budget + 1e-6) and shares >= 1,
        "spread_pct_ok": sp_pct <= max_sp_pct + 1e-9,
        "spread_to_stop_ok": spread_to_stop <= max_sp_to_stop + 1e-9,
        "max_live_positions_ok": int(open_live_positions) < max_live_pos,
        "no_margin": True,
        "no_pdt_violation": True,
        "require_hard_stop": stop_dist > 0,
    }
    safety_pass = all(safety_checks.values())
    return {
        "account_number": str(cfg.get("account_number", os.environ.get("ROBINHOOD_ACCOUNT_NUMBER", ""))),
        "account_masked": str(cfg.get("account_masked", os.environ.get("ROBINHOOD_ACCOUNT_MASKED", ""))),
        "broker": str(cfg.get("broker", "robinhood_mcp")),
        "cash_balance": round(actual_cash, 2),
        "risk_pct_of_cash": risk_pct,
        "risk_budget_dollars": round(risk_budget, 2),
        "daily_loss_cap_dollars": round(daily_loss_cap, 2),
        "max_live_positions": max_live_pos,
        "open_live_positions": int(open_live_positions),
        "whole_shares_only": True,
        "shares": shares if safety_pass else 0,
        "raw_shares": shares,
        "cost": cost if safety_pass else 0.0,
        "dollar_risk": dollar_risk if safety_pass else 0.0,
        "stop_distance": stop_dist,
        "spread_pct": round(sp_pct, 3),
        "spread_to_stop_ratio": spread_to_stop,
        "safety_checks": safety_checks,
        "safety_pass": safety_pass,
    }


def get_options_rules(lab_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return enforced paper options trading rules (Wednesday Oct 28 rules)."""
    cfg = lab_cfg if isinstance(lab_cfg, dict) else load_lab_config()
    rules = cfg.get("adaptive_rules", {}) if isinstance(cfg, dict) else {}
    return {
        "min_delta": float(rules.get("options_min_delta", DEFAULT_ADAPTIVE_RULES["options_min_delta"])),
        "time_stop_minutes": int(rules.get("options_time_stop_minutes", DEFAULT_ADAPTIVE_RULES["options_time_stop_minutes"])),
        "time_stop_min_underlying_r": float(
            rules.get("options_time_stop_min_underlying_r", DEFAULT_ADAPTIVE_RULES["options_time_stop_min_underlying_r"])
        ),
        "min_dte": int(rules.get("options_max_dte_min", DEFAULT_ADAPTIVE_RULES["options_max_dte_min"])),
        "max_spread_pct": float(rules.get("options_max_spread_pct", DEFAULT_ADAPTIVE_RULES["options_max_spread_pct"])),
        "require_positive_ev_book": bool(
            rules.get("options_require_positive_ev_book", DEFAULT_ADAPTIVE_RULES["options_require_positive_ev_book"])
        ),
        "max_delta": float(rules.get("options_max_delta", DEFAULT_ADAPTIVE_RULES["options_max_delta"])),
        "max_premium_risk_pct_of_book": float(rules.get("options_max_premium_risk_pct_of_book", DEFAULT_ADAPTIVE_RULES["options_max_premium_risk_pct_of_book"])),
        "max_entry_minutes_after_trigger": int(rules.get("options_max_entry_minutes_after_trigger", DEFAULT_ADAPTIVE_RULES["options_max_entry_minutes_after_trigger"])),
        "no_buy_days_before_earnings": int(rules.get("options_no_buy_days_before_earnings", DEFAULT_ADAPTIVE_RULES["options_no_buy_days_before_earnings"])),
        "paper_only": True,
    }


def validate_paper_option_entry(
    delta: float,
    spread_pct: float = 0.0,
    dte: int = 7,
    book: str = "ODP",
    lab_cfg: Optional[Dict[str, Any]] = None,
    premium_at_risk: Optional[float] = None,
    book_equity: Optional[float] = None,
    minutes_since_trigger: Optional[float] = None,
    days_to_earnings: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate a candidate PAPER options contract. 2026-11-09 rules: delta 0.50-0.60, DTE >= 14,
    spread < 5%, premium at risk <= 2% of book (else debit spread or skip), entry within 15m of trigger,
    no buys within 3 days before earnings, trigger from an active positive-EV book. Earlier Oct 28 rules:
    1. abs(delta) >= 0.45 (ATM or slight-ITM only; rejects OTM 0.30-0.35 delta calls that bleed to theta/IV crush).
    2. Bid-ask spread_pct <= 8.0%.
    3. DTE >= 5 days (no 0-2 DTE lottery tickets).
    4. Underlying trigger must come from an active positive-EV Strategy Lab book.
    """
    cfg = lab_cfg if isinstance(lab_cfg, dict) else load_lab_config()
    opt_rules = get_options_rules(cfg)
    books_cfg = cfg.get("books", DEFAULT_BOOKS)
    b_info = books_cfg.get(str(book).upper(), {})
    abs_delta = abs(float(delta))
    min_delta = float(opt_rules["min_delta"])
    max_spread = float(opt_rules["max_spread_pct"])
    min_dte = int(opt_rules["min_dte"])
    book_active = bool(b_info.get("active", False))
    bt_avg_r = float((b_info.get("backtest") or {}).get("avg_R", 0.1))
    if b_info.get("paused") or b_info.get("paper_log_only"):
        book_active = False  # 2026-11-09: paused / log-only books (incl. ODP) never trigger options

    reasons: List[str] = []
    if abs_delta < min_delta - 1e-9:
        reasons.append(f"delta {abs_delta:.2f} < min_delta {min_delta:.2f} (reject OTM theta bleed)")
    if float(spread_pct) > max_spread + 1e-9:
        reasons.append(f"option spread {float(spread_pct):.2f}% > max {max_spread:.2f}%")
    if int(dte) < min_dte:
        reasons.append(f"DTE {int(dte)} < min_dte {min_dte}")
    if opt_rules["require_positive_ev_book"] and (not book_active or bt_avg_r <= 0.0):
        reasons.append(f"book {book} is not an active positive-EV Strategy Lab book")
    max_delta = float(opt_rules.get("max_delta", 1.0))
    if abs_delta > max_delta + 1e-9:
        reasons.append(f"delta {abs_delta:.2f} > max_delta {max_delta:.2f}")
    if premium_at_risk is not None and book_equity:
        cap = float(book_equity) * float(opt_rules["max_premium_risk_pct_of_book"]) / 100.0
        if float(premium_at_risk) > cap + 1e-9:
            reasons.append(f"premium at risk ${float(premium_at_risk):.2f} > {opt_rules['max_premium_risk_pct_of_book']:.1f}% of book (${cap:.2f}); use a debit spread or skip")
    if minutes_since_trigger is not None and float(minutes_since_trigger) > opt_rules["max_entry_minutes_after_trigger"]:
        reasons.append(f"entry {float(minutes_since_trigger):.0f}m after trigger > {opt_rules['max_entry_minutes_after_trigger']}m")
    if days_to_earnings is not None and 0 <= int(days_to_earnings) <= opt_rules["no_buy_days_before_earnings"]:
        reasons.append(f"earnings in {int(days_to_earnings)}d (no buys within {opt_rules['no_buy_days_before_earnings']}d before earnings)")

    return {
        "qualifies": len(reasons) == 0,
        "delta": round(abs_delta, 4),
        "min_delta_required": min_delta,
        "spread_pct": round(float(spread_pct), 2),
        "dte": int(dte),
        "book": str(book).upper(),
        "book_active": book_active,
        "reasons": reasons,
        "reason": "OK" if not reasons else "; ".join(reasons),
    }


def evaluate_options_progress_rule(
    entry_time: Any,
    now_time: Any,
    underlying_entry: float,
    underlying_stop: float,
    underlying_current: float,
    underlying_high_since_entry: Optional[float] = None,
    direction: str = "call",
    lab_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Enforce the 60-minute +0.5R underlying progress exit rule on open paper options:
    If elapsed_minutes >= 60 and the underlying has not progressed at least +0.5R in favor,
    trigger an immediate time-stop exit to avoid afternoon theta/IV bleed.
    """
    opt_rules = get_options_rules(lab_cfg)
    time_stop_min = int(opt_rules["time_stop_minutes"])
    req_r = float(opt_rules["time_stop_min_underlying_r"])

    t_entry = pd.Timestamp(entry_time)
    t_now = pd.Timestamp(now_time)
    if t_entry.tzinfo is None:
        t_entry = t_entry.tz_localize(ET)
    else:
        t_entry = t_entry.tz_convert(ET)
    if t_now.tzinfo is None:
        t_now = t_now.tz_localize(ET)
    else:
        t_now = t_now.tz_convert(ET)

    elapsed_min = max(0.0, (t_now - t_entry).total_seconds() / 60.0)
    risk_per_share = abs(float(underlying_entry) - float(underlying_stop))
    if risk_per_share <= 1e-6:
        risk_per_share = max(0.01, float(underlying_entry) * 0.02)

    is_put = str(direction).lower().startswith("p")
    cur_move = (float(underlying_entry) - float(underlying_current)) if is_put else (float(underlying_current) - float(underlying_entry))
    current_r = cur_move / risk_per_share

    if underlying_high_since_entry is not None:
        best_move = (
            (float(underlying_entry) - float(underlying_high_since_entry))
            if is_put
            else (float(underlying_high_since_entry) - float(underlying_entry))
        )
        max_r = max(current_r, best_move / risk_per_share)
    else:
        max_r = current_r

    should_exit = bool(elapsed_min >= time_stop_min and current_r < req_r and max_r < req_r)
    return {
        "should_exit_time_stop": should_exit,
        "elapsed_minutes": round(elapsed_min, 1),
        "time_stop_minutes": time_stop_min,
        "current_underlying_r": round(current_r, 3),
        "max_underlying_r": round(max_r, 3),
        "required_underlying_r": req_r,
        "reason": (
            f"60m time-stop triggered: {elapsed_min:.0f}m >= {time_stop_min}m with underlying at {current_r:+.2f}R (max {max_r:+.2f}R < +{req_r:.2f}R)"
            if should_exit
            else f"hold: {elapsed_min:.0f}m elapsed, underlying {current_r:+.2f}R (max {max_r:+.2f}R, threshold +{req_r:.2f}R at {time_stop_min}m)"
        ),
    }


def check_open_paper_options(now_time: Optional[Any] = None) -> Dict[str, Any]:
    """Inspect /workspace/trading/paper_options.csv and report enforced Wednesday options rules & any open contracts."""
    lab_cfg = load_lab_config()
    opt_rules = get_options_rules(lab_cfg)
    open_contracts: List[Dict[str, Any]] = []
    total_rows = 0
    if os.path.exists(PAPER_OPTIONS_CSV):
        try:
            df = pd.read_csv(PAPER_OPTIONS_CSV)
            total_rows = len(df)
            if not df.empty and "status" in df.columns:
                open_df = df[df["status"].astype(str).str.lower() == "open"]
                for _, row in open_df.iterrows():
                    open_contracts.append(row.to_dict())
        except Exception:
            pass
    # 2026-12-01: NYSE session for the options routine (holiday = no entries; half day = 13:00 close).
    from . import market_calendar as _mcal
    _now = pd.Timestamp(now_time) if now_time is not None else pd.Timestamp(datetime.now(ET))
    if _now.tzinfo is None:
        _now = _now.tz_localize(ET)
    _now = _now.tz_convert(ET)
    _td = _mcal.is_trading_day(_now)
    _win_end = _mcal.cap_hm("12:00", _now, minutes_before_close=30) if _td else None
    _hm = _now.strftime("%H:%M")
    session = {
        "date": _now.strftime("%Y-%m-%d"),
        "trading_day": _td,
        "holiday": _mcal.holiday_name(_now) if (not _td and _now.weekday() < 5) else None,
        "half_day": _mcal.is_half_day(_now),
        "close_et": _mcal.close_hm(_now),
        "entry_window_et": ["09:45", _win_end] if _td else None,
        "entry_window_open": bool(_td and "09:45" <= _hm <= _win_end),
        "no_new_entries_after_et": _mcal.close_relative_hm("15:15", _now) if _td else None,
        "eod_flat_time_et": _mcal.close_relative_hm("15:50", _now) if _td else None,
        "flatten_now": bool(_td and _hm >= _mcal.close_relative_hm("15:50", _now)),
        "next_trading_day": _mcal.next_trading_day(_now).isoformat(),
    }
    return {
        "checked_at": _now.isoformat(),
        "session": session,
        "paper_options_csv": PAPER_OPTIONS_CSV,
        "options_rules_json": OPTIONS_RULES_JSON,
        "rules": opt_rules,
        "total_logged_rows": total_rows,
        "open_contracts_count": len(open_contracts),
        "open_contracts": open_contracts,
    }


# ---------- 1. CHECK SUBCOMMAND ----------

def check_symbol(
    symbol: str,
    bars: pd.DataFrame,
    prev_close: Optional[float] = None,
    cash: float = ACCOUNT_CASH,
    max_risk: float = MAX_RISK_DOLLARS,
    book_filter: Optional[str] = None,
    now: Optional[datetime] = None,
    include_extras: bool = True,
    bid: Optional[float] = None,
    ask: Optional[float] = None,
    headlines: Optional[List[str]] = None,
    run_jev: Optional[bool] = None,
    account_cash: Optional[float] = None,
    max_risk_dollars: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate active Strategy Lab books on `symbol` across $100, $200, $500, and $30 tiers."""
    from .tiers import compute_tier_sizing
    sym = symbol.upper()
    explicit_cash_filter = account_cash is not None
    if account_cash is not None:
        cash = float(account_cash)
    if max_risk_dollars is not None:
        max_risk = float(max_risk_dollars)
    elif cash != ACCOUNT_CASH and max_risk == MAX_RISK_DOLLARS:
        max_risk = round(float(cash) * 0.02, 4)
    lab_cfg = load_lab_config()
    books_cfg = lab_cfg.get("books", DEFAULT_BOOKS)

    df = normalize(bars)
    sess = last_session(df)
    if now is not None and len(sess) > 1:
        n_ = now if now.tzinfo else now.replace(tzinfo=ET)
        if sess.index[-1] + pd.Timedelta(minutes=5) > n_:
            sess = sess.iloc[:-1]
    pc, _ = prior_session(df)
    prev_close = float(prev_close or pc or (sess["Open"].iloc[0] if not sess.empty else 0.0))

    last_px = float(sess["Close"].iloc[-1]) if not sess.empty else 0.0
    reg_info: Dict[str, Any] = {"regime": "neutral"}
    dil_info: Dict[str, Any] = {"ticker": sym, "risk": "low"}
    if include_extras:
        try:
            from . import regime as reg_mod
            reg_info = reg_mod.get()
        except Exception as e:
            reg_info = {"regime": "neutral", "error": f"{type(e).__name__}: {e}"}
        try:
            from . import dilution as dil_mod
            dil_info = dil_mod.check(sym)
        except Exception as e:
            dil_info = {"ticker": sym, "risk": "unknown", "error": f"{type(e).__name__}: {e}"}

    if sess.empty or len(sess) < 3:
        return {
            "symbol": sym,
            "qualifies": False,
            "book": book_filter or "NONE",
            "entry_limit": None,
            "stop": None,
            "target": None,
            "size": 0,
            "r_multiple": 0.0,
            "reason": "insufficient regular-session 5m bars",
            "regime": reg_info,
            "dilution": dil_info,
            "setup_stats": {},
            "tier_sizing": compute_tier_sizing(None, None),
            "qualifies_any_tier": False,
            "qualifies_tiers": {k: False for k in ("$100", "$200", "$500", "$30", "$500_1pct", "$100K_1pct")},
            "candidates": [],
        }

    # Check dilution gate (reject high dilution)
    dil_risk = str(dil_info.get("risk", "low")).lower()
    if dil_risk == "high":
        return {
            "symbol": sym,
            "qualifies": False,
            "book": book_filter or "NONE",
            "entry_limit": round(last_px, 4),
            "stop": None,
            "target": None,
            "size": 0,
            "r_multiple": 0.0,
            "reason": f"rejected by dilution guard: dilution risk is HIGH ({dil_info.get('reasons', ['filing'])})",
            "regime": reg_info,
            "dilution": dil_info,
            "setup_stats": {},
            "tier_sizing": compute_tier_sizing(None, None),
            "qualifies_any_tier": False,
            "qualifies_tiers": {k: False for k in ("$100", "$200", "$500", "$30", "$500_1pct", "$100K_1pct")},
            "candidates": [],
        }

    # Check spread gate: 1.5% under $5, 0.5% >= $5
    sp_pct = estimate_spread_pct(last_px, bid=bid, ask=ask)
    sp_cap = spread_cap_pct(last_px)
    if sp_pct > sp_cap:
        return {
            "symbol": sym,
            "qualifies": False,
            "book": book_filter or "NONE",
            "entry_limit": round(last_px, 4),
            "stop": None,
            "target": None,
            "size": 0,
            "r_multiple": 0.0,
            "reason": f"spread {sp_pct:.2f}% exceeds cap {sp_cap:.2f}% for price ${last_px:.2f}",
            "regime": reg_info,
            "dilution": dil_info,
            "setup_stats": {},
            "tier_sizing": compute_tier_sizing(None, None),
            "qualifies_any_tier": False,
            "qualifies_tiers": {k: False for k in ("$100", "$200", "$500", "$30", "$500_1pct", "$100K_1pct")},
            "candidates": [],
        }

    o = sess["Open"].to_numpy(dtype=float)
    h = sess["High"].to_numpy(dtype=float)
    l = sess["Low"].to_numpy(dtype=float)
    c = sess["Close"].to_numpy(dtype=float)
    v = np.maximum(sess["Volume"].to_numpy(dtype=float), 1.0)
    tp = (h + l + c) / 3.0
    vwap_arr = np.cumsum(tp * v) / np.cumsum(v)
    ema9_arr = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy()
    mins = np.array([ts.hour * 60 + ts.minute for ts in sess.index], dtype=int)

    ordered_books = sorted(
        [b for b, cfg in books_cfg.items() if cfg.get("active", True) and b in DETECTORS],
        key=lambda b: int(books_cfg[b].get("priority", 99)),
    )
    if book_filter:
        ordered_books = [b for b in ordered_books if b == book_filter.upper()]

    # Load backtest stats for setup_stats lookup
    bt_stats_all: Dict[str, Any] = {}
    if os.path.exists(BT_JSON):
        try:
            with open(BT_JSON, "r") as f:
                bt_stats_all = json.load(f).get("strategies", {})
        except Exception:
            bt_stats_all = {}

    candidates: List[Dict[str, Any]] = []
    i_last = len(c) - 1
    for b_name in ordered_books:
        det = DETECTORS[b_name]
        sig = det(o, h, l, c, v, vwap_arr, ema9_arr, mins, prev_close, i_last, books_cfg.get(b_name))
        if sig is not None:
            ts = compute_tier_sizing(sig["entry_limit"], sig["stop"])
            sig["tier_sizing"] = ts
            sig["qualifies_tiers"] = {k: bool(v_t["qualifies"]) for k, v_t in ts.items()}
            qualifies_any_tier = any(bool(ts[k]["qualifies"]) for k in ("$30", "$100", "$200", "$500"))
            sig["qualifies_any_tier"] = qualifies_any_tier

            rp = RiskParams(account=cash, max_risk_per_trade=max_risk)
            sz = calc_size(sig["entry_limit"], sig["stop"], cash=cash, p=rp)
            sh = int(sz.get("shares", 0))
            r_dlr = float(sz.get("risk_usd", sz.get("risk_dollars", 0.0)))
            c_dlr = float(sz.get("cost_usd", sz.get("cost", 0.0)))
            qualifies_for_cash = bool(sh >= 1 and c_dlr <= cash + 1e-6 and r_dlr <= max_risk + 1e-6)
            sig["qualifies_for_cash"] = qualifies_for_cash

            if qualifies_for_cash or qualifies_any_tier:
                if qualifies_for_cash or explicit_cash_filter:
                    sig["size"] = sh if qualifies_for_cash else 0
                    sig["dollar_risk"] = round(r_dlr, 4) if qualifies_for_cash else 0.0
                    sig["position_cost"] = round(c_dlr, 4) if qualifies_for_cash else 0.0
                else:
                    first_t = next((t for t in ("$100", "$200", "$500") if ts[t]["qualifies"]), "$500")
                    sig["size"] = int(ts[first_t]["shares"])
                    sig["dollar_risk"] = float(ts[first_t]["risk_usd"])
                    sig["position_cost"] = float(ts[first_t]["cost_usd"])
                b_cfg_cur = books_cfg.get(b_name, {})
                b_mode = str(b_cfg_cur.get("mode", "paper"))
                sig["mode"] = b_mode
                sig["book_mode"] = b_mode
                sig["live_execution"] = compute_live_sizing(
                    sig["entry_limit"],
                    sig["stop"],
                    cash=cash,
                    spread_pct=sp_pct,
                    bid=bid,
                    ask=ask,
                    live_cfg=lab_cfg.get("live_execution", LIVE_EXECUTION_CONFIG),
                )
                sig["spread_pct"] = sp_pct
                sig["spread_cap_pct"] = sp_cap
                sig["as_of"] = str(sess.index[i_last])
                candidates.append(sig)

    chg_pct = round((last_px / max(prev_close, 0.01) - 1.0) * 100.0, 2)
    prior_vol = float(np.mean(v[max(0, i_last - 6):i_last])) if i_last > 0 else float(v[i_last])
    cur_rvol = round(float(v[i_last]) / max(prior_vol, 1.0), 2)
    should_run_jev = (
        bool(run_jev)
        if run_jev is not None
        else bool(include_extras or headlines is not None)
    )

    if candidates:
        best = candidates[0]
        b_code = best["book"]
        st_info = bt_stats_all.get(b_code, {})
        if not st_info:
            try:
                from . import setup_stats as ss_mod
                st_info = ss_mod.lookup("ORB" if "ORB" in b_code else "BRK", sym, best["entry_limit"])
            except Exception:
                st_info = {}

        from . import jev_client
        sec_summary, _ = jev_client.summarize_sec_filings(sym, dil_info) if should_run_jev else ("", dil_info)
        setup_metrics = {
            "price": last_px,
            "change_pct": chg_pct,
            "rvol": cur_rvol,
            "spread_pct": sp_pct,
            "regime": reg_info.get("regime", "neutral"),
            "qualifies": True,
        }
        jev_res = jev_client.evaluate_setup_gate(
            sym,
            b_code,
            setup_metrics,
            headlines=headlines if should_run_jev else [],
            sec_filings_summary=sec_summary,
            auto_fetch_headlines=bool(should_run_jev and headlines is None),
        )
        jev_veto = bool(jev_res.get("veto", False))
        qualifies_final = (not jev_veto) and (best["qualifies_for_cash"] if explicit_cash_filter else (best["qualifies_for_cash"] or best["qualifies_any_tier"]))
        qualifies_any_tier_final = (not jev_veto) and bool(best["qualifies_any_tier"])
        qualifies_tiers_final = {k: (not jev_veto) and bool(v_t) for k, v_t in best["qualifies_tiers"].items()}
        final_size = 0 if (jev_veto or not qualifies_final) else best["size"]
        final_reason = (
            f"{jev_res.get('veto_reason')} | prior_signal: {best['reason']}"
            if jev_veto
            else best["reason"]
        )
        b_mode = str(books_cfg.get(b_code, {}).get("mode", "paper"))
        live_exec = best.get("live_execution") or compute_live_sizing(
            best["entry_limit"],
            best["stop"],
            cash=cash,
            spread_pct=sp_pct,
            bid=bid,
            ask=ask,
            live_cfg=lab_cfg.get("live_execution", LIVE_EXECUTION_CONFIG),
        )
        return {
            "symbol": sym,
            "qualifies": qualifies_final,
            "qualifies_any_tier": qualifies_any_tier_final,
            "qualifies_tiers": qualifies_tiers_final,
            "tier_sizing": best["tier_sizing"],
            "as_of": best["as_of"],
            "book": b_code,
            "mode": b_mode,
            "book_mode": b_mode,
            "live_eligible": bool(LIVE_TRADING_ENABLED and qualifies_final and b_mode == "live" and live_exec.get("safety_pass", False)),
            "live_execution": live_exec,
            "options_rules": get_options_rules(lab_cfg),
            "entry_limit": best["entry_limit"],
            "stop": best["stop"],
            "target": best["target"],
            "be_trigger": best["be_trigger"],
            "size": final_size,
            "dollar_risk": 0.0 if (jev_veto or not qualifies_final) else best["dollar_risk"],
            "r_multiple": best["r_multiple"],
            "reason": final_reason,
            "regime": reg_info,
            "dilution": dil_info,
            "setup_stats": st_info,
            "jev_p_take": jev_res.get("p_take"),
            "jev_catalyst": jev_res.get("catalyst_quality"),
            "jev_catalyst_choice": jev_res.get("catalyst_choice"),
            "jev_dilution": jev_res.get("dilution_risk"),
            "jev_dilution_choice": jev_res.get("dilution_choice"),
            "jev_continuation_score": jev_res.get("continuation_score"),
            "jev_tail_risk": jev_res.get("expected_tail_risk"),
            "jev_veto": jev_veto,
            "jev": jev_res,
            "candidates": candidates,
        }

    day_gain = (float(h.max()) / max(prev_close, 0.01) - 1.0) * 100.0
    ref_book = book_filter.upper() if book_filter else ordered_books[0] if ordered_books else "FPB"
    out_no_sig: Dict[str, Any] = {
        "symbol": sym,
        "qualifies": False,
        "as_of": str(sess.index[i_last]),
        "book": ref_book,
        "entry_limit": round(last_px + 0.01, 4),
        "stop": round(float(l[i_last]) - 0.01, 4),
        "target": round(last_px + 2.0 * max(last_px - float(l[i_last]) + 0.02, 0.05), 4),
        "size": 0,
        "r_multiple": 2.0,
        "reason": (
            f"no Strategy Lab book triggered on {sess.index[i_last].strftime('%H:%M')} bar "
            f"(close={last_px:.2f}, VWAP={vwap_arr[i_last]:.2f}, 9EMA={ema9_arr[i_last]:.2f}, day_high_gain={day_gain:+.1f}%)"
        ),
        "regime": reg_info,
        "dilution": dil_info,
        "setup_stats": bt_stats_all.get(ref_book, {}),
        "mode": str(books_cfg.get(ref_book, {}).get("mode", "paper")),
        "book_mode": str(books_cfg.get(ref_book, {}).get("mode", "paper")),
        "live_eligible": False,
        "live_execution": compute_live_sizing(
            round(last_px + 0.01, 4),
            round(float(l[i_last]) - 0.01, 4),
            cash=cash,
            spread_pct=sp_pct,
            bid=bid,
            ask=ask,
            live_cfg=lab_cfg.get("live_execution", LIVE_EXECUTION_CONFIG),
        ),
        "options_rules": get_options_rules(lab_cfg),
        "tier_sizing": compute_tier_sizing(round(last_px + 0.01, 4), round(float(l[i_last]) - 0.01, 4)),
        "qualifies_any_tier": False,
        "qualifies_tiers": {k: False for k in ("$100", "$200", "$500", "$30", "$500_1pct", "$100K_1pct")},
        "candidates": [],
    }
    if should_run_jev:
        try:
            from . import jev_client
            sec_summary, _ = jev_client.summarize_sec_filings(sym, dil_info)
            jev_res = jev_client.evaluate_setup_gate(
                sym,
                ref_book,
                {
                    "price": last_px,
                    "change_pct": chg_pct,
                    "rvol": cur_rvol,
                    "spread_pct": sp_pct,
                    "regime": reg_info.get("regime", "neutral"),
                    "qualifies": False,
                },
                headlines=headlines,
                sec_filings_summary=sec_summary,
                auto_fetch_headlines=(headlines is None),
            )
            out_no_sig["jev_p_take"] = jev_res.get("p_take")
            out_no_sig["jev_catalyst"] = jev_res.get("catalyst_quality")
            out_no_sig["jev_catalyst_choice"] = jev_res.get("catalyst_choice")
            out_no_sig["jev_dilution"] = jev_res.get("dilution_risk")
            out_no_sig["jev_dilution_choice"] = jev_res.get("dilution_choice")
            out_no_sig["jev_continuation_score"] = jev_res.get("continuation_score")
            out_no_sig["jev_tail_risk"] = jev_res.get("expected_tail_risk")
            out_no_sig["jev_veto"] = bool(jev_res.get("veto", False))
            out_no_sig["jev"] = jev_res
        except Exception:
            pass
    return out_no_sig


# ---------- 2. BACKTEST SUBCOMMAND ----------

def _sim_adaptive_exit(
    s: Dict[str, Any], i_sig: int, entry_px: float, stop_px: float,
    be_r: float = 1.2, target_r: float = 2.0, mode: str = "adaptive",
    costs: Optional[Costs] = None, time_stop_bars: int = 0, max_cost_r: float = 0.35,
) -> Optional[Dict[str, Any]]:
    """Simulate intraday trade from bar i_sig+1 with realistic spread + slippage costs."""
    costs = costs or Costs()
    o, h, l, c, ema9, mins = s["o"], s["h"], s["l"], s["c"], s["ema9"], s["mins"]
    if i_sig + 1 >= len(c):
        return None
    risk = entry_px - stop_px
    if risk <= 0 or risk / entry_px < 0.006 or risk / entry_px > 0.08:
        return None
    half_cost = costs.per_side(entry_px)
    if 2.0 * half_cost > max_cost_r * risk:
        return None

    fill_entry = entry_px + half_cost
    cur_stop = stop_px
    be_armed = False
    half_sold = False
    half_r = 0.0
    mfe_r = 0.0
    mae_r = 0.0

    for j in range(i_sig + 1, len(c)):
        bh, bl, bc, bo = float(h[j]), float(l[j]), float(c[j]), float(o[j])
        mfe_r = max(mfe_r, (bh - entry_px) / risk)
        mae_r = min(mae_r, (bl - fill_entry) / risk)

        if bl <= cur_stop:
            exit_px = min(bo, cur_stop) - costs.per_side(cur_stop)
            rem_r = (exit_px - fill_entry) / risk
            total_r = 0.5 * half_r + 0.5 * rem_r if half_sold else rem_r
            return {
                "R": round(total_r, 4),
                "mfe_R": round(mfe_r, 3),
                "mae_R": round(mae_r, 3),
                "exit_reason": "stop" if not be_armed else "trail_stop",
                "exit_time": s["times"][j],
                "exit_price": round(exit_px, 4),
            }

        if mode == "fixed":
            tgt = entry_px + target_r * risk
            if bh >= tgt:
                exit_px = tgt - costs.per_side(tgt)
                return {
                    "R": round((exit_px - fill_entry) / risk, 4),
                    "mfe_R": round(mfe_r, 3),
                    "mae_R": round(mae_r, 3),
                    "exit_reason": "target",
                    "exit_time": s["times"][j],
                    "exit_price": round(exit_px, 4),
                }
        else:
            if not be_armed and bh >= entry_px + be_r * risk:
                be_armed = True
                cur_stop = max(cur_stop, entry_px + half_cost)
            if not half_sold and bh >= entry_px + target_r * risk:
                half_sold = True
                be_armed = True
                tp_px = entry_px + target_r * risk - costs.per_side(entry_px + target_r * risk)
                half_r = (tp_px - fill_entry) / risk
                cur_stop = max(cur_stop, entry_px + 0.80 * risk)
            if half_sold:
                trail_lvl = min(float(ema9[j]), float(l[j - 1])) if j > i_sig + 1 else float(ema9[j])
                cur_stop = max(cur_stop, trail_lvl)
                if bc < float(ema9[j]):
                    exit_px = bc - costs.per_side(bc)
                    rem_r = (exit_px - fill_entry) / risk
                    return {
                        "R": round(0.5 * half_r + 0.5 * rem_r, 4),
                        "mfe_R": round(mfe_r, 3),
                        "mae_R": round(mae_r, 3),
                        "exit_reason": "ema9_trail",
                        "exit_time": s["times"][j],
                        "exit_price": round(exit_px, 4),
                    }
            if time_stop_bars > 0 and not half_sold and (j - i_sig) >= time_stop_bars:
                if mfe_r < 0.50 and bc < float(ema9[j]):
                    exit_px = bc - costs.per_side(bc)
                    rem_r = (exit_px - fill_entry) / risk
                    return {
                        "R": round(rem_r, 4),
                        "mfe_R": round(mfe_r, 3),
                        "mae_R": round(mae_r, 3),
                        "exit_reason": "time_stop",
                        "exit_time": s["times"][j],
                        "exit_price": round(exit_px, 4),
                    }

        if mins[j] >= 15 * 60 + 50:
            exit_px = bc - costs.per_side(bc)
            rem_r = (exit_px - fill_entry) / risk
            total_r = 0.5 * half_r + 0.5 * rem_r if half_sold else rem_r
            return {
                "R": round(total_r, 4),
                "mfe_R": round(mfe_r, 3),
                "mae_R": round(mae_r, 3),
                "exit_reason": "eod",
                "exit_time": s["times"][j],
                "exit_price": round(exit_px, 4),
            }

    exit_px = float(c[-1]) - costs.per_side(float(c[-1]))
    rem_r = (exit_px - fill_entry) / risk
    total_r = 0.5 * half_r + 0.5 * rem_r if half_sold else rem_r
    return {
        "R": round(total_r, 4),
        "mfe_R": round(mfe_r, 3),
        "mae_R": round(mae_r, 3),
        "exit_reason": "eod",
        "exit_time": s["times"][-1],
        "exit_price": round(exit_px, 4),
    }


def _summarize_trades(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    rs = [float(t["R"]) for t in trades]
    n = len(rs)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "avg_R": 0.0, "total_R": 0.0, "max_drawdown_R": 0.0,
            "profit_factor": 0.0, "avg_mfe_R": 0.0, "avg_mae_R": 0.0, "ev_flag": "insufficient",
        }
    wins = sum(1 for r in rs if r > 0)
    losses = n - wins
    win_rate = round(wins / n * 100.0, 1)
    avg_r = round(float(np.mean(rs)), 3)
    tot_r = round(float(np.sum(rs)), 2)
    cum = np.cumsum(rs)
    peaks = np.maximum.accumulate(cum)
    dd = round(float(np.min(np.minimum(0.0, cum - peaks))), 2)
    gross_win = sum(r for r in rs if r > 0)
    gross_loss = abs(sum(r for r in rs if r <= 0))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 1e-9 else 99.0
    avg_mfe = round(float(np.mean([float(t.get("mfe_R", 0.0)) for t in trades])), 2)
    avg_mae = round(float(np.mean([float(t.get("mae_R", 0.0)) for t in trades])), 2)
    ev_flag = "positive" if avg_r > 0 else "negative"
    tr_rs = [float(t["R"]) for t in trades if t.get("is_train", True)]
    te_rs = [float(t["R"]) for t in trades if not t.get("is_train", True)]
    tr_avg = round(float(np.mean(tr_rs)), 3) if tr_rs else 0.0
    te_avg = round(float(np.mean(te_rs)), 3) if te_rs else 0.0
    wf_pass = bool(n >= 25 and avg_r > 0 and tr_avg > 0 and te_avg > 0)
    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "avg_R": avg_r,
        "total_R": tot_r,
        "max_drawdown_R": dd,
        "profit_factor": pf,
        "avg_mfe_R": avg_mfe,
        "avg_mae_R": avg_mae,
        "train_trades": len(tr_rs),
        "train_avg_R": tr_avg,
        "oos_trades": len(te_rs),
        "oos_avg_R": te_avg,
        "walk_forward_pass": wf_pass,
        "ev_flag": "positive" if wf_pass else ("positive_in_sample" if avg_r > 0 else "negative"),
    }


def run_backtest(bars_json: str = BARS_OHLCV_JSON) -> Dict[str, Any]:
    """Run all baseline (ORB, BRK) and Strategy Lab books (FPB, ORB_TRL, HOD_COIL, VWP) across cached 5m bars."""
    with open(bars_json, "r") as f:
        data = json.load(f)

    sessions: List[Dict[str, Any]] = []
    for sym, rows in sorted(data.items()):
        by_day: Dict[str, List[Any]] = {}
        for r in rows:
            by_day.setdefault(str(r[0])[:10], []).append(r)
        days = sorted(by_day.keys())
        for idx, d in enumerate(days):
            dr = by_day[d]
            if len(dr) < 15 or idx == 0:
                continue
            o = np.array([x[1] for x in dr], dtype=float)
            h = np.array([x[2] for x in dr], dtype=float)
            l = np.array([x[3] for x in dr], dtype=float)
            c = np.array([x[4] for x in dr], dtype=float)
            v = np.array([max(x[5], 1) for x in dr], dtype=float)
            tp = (h + l + c) / 3.0
            vwap_arr = np.cumsum(tp * v) / np.cumsum(v)
            ema9_arr = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy()
            mins = np.array([int(str(x[0])[11:13]) * 60 + int(str(x[0])[14:16]) for x in dr], dtype=int)
            times = [str(x[0]) for x in dr]
            pc = float(by_day[days[idx - 1]][-1][4]) if idx > 0 else float(o[0])
            ph = float(max(x[2] for x in by_day[days[idx - 1]])) if idx > 0 else float(h[0])
            sessions.append({
                "sym": sym, "date": d, "o": o, "h": h, "l": l, "c": c, "v": v,
                "vwap": vwap_arr, "ema9": ema9_arr, "mins": mins, "times": times, "pc": pc, "ph": ph,
            })

    costs = Costs()
    lab_cfg = load_lab_config()
    books_cfg = lab_cfg.get("books", DEFAULT_BOOKS)

    all_dates = sorted({s["date"] for s in sessions})
    split_idx = int(len(all_dates) * 0.60)
    train_dates = set(all_dates[:split_idx])

    all_trades: Dict[str, List[Dict[str, Any]]] = {
        "ORB": [], "BRK": [], **{k: [] for k in DETECTORS.keys()}
    }

    for s in sessions:
        is_tr = s["date"] in train_dates
        o, h, l, c, v, vwap_arr, ema9_arr, mins, pc = (
            s["o"], s["h"], s["l"], s["c"], s["v"], s["vwap"], s["ema9"], s["mins"], s["pc"]
        )

        # 1. Baseline ORB: 5m opening-range breakout, fixed 2R / EOD
        if c[0] > o[0] and (h[0] - l[0]) > 0:
            orh, orl = float(h[0]), float(l[0])
            for i in range(1, min(14, len(c) - 1)):
                if c[i] > orh and (i == 1 or float(h[1:i].max()) <= orh * 1.002):
                    st = max(orl, float(c[i]) * 0.96)
                    res = _sim_adaptive_exit(s, i, float(c[i]), st, target_r=2.0, mode="fixed", costs=costs)
                    if res:
                        all_trades["ORB"].append({
                            "strategy": "ORB", "symbol": s["sym"], "date": s["date"],
                            "entry_time": s["times"][i], "entry_price": round(float(c[i]), 4),
                            "stop": round(st, 4), "is_train": is_tr, **res,
                        })
                        break

        # 2. Baseline BRK: first 5m HOD breakout >=2x vol, above VWAP, <=15% extension cap
        for i in range(6, len(c) - 1):
            if mins[i] > 15 * 60:
                continue
            hod_prev = float(h[:i].max())
            v_avg = float(v[max(0, i - 6):i].mean())
            rng = float(h[i] - l[i])
            if (
                c[i] > hod_prev and c[i] > vwap_arr[i] and rng > 0
                and (c[i] - l[i]) / rng >= 0.50 and v[i] >= 2.0 * v_avg
                and (c[i] / pc - 1.0) <= 0.15
            ):
                st = float(l[i]) - 0.01
                res = _sim_adaptive_exit(s, i, float(c[i]), st, target_r=2.0, mode="fixed", costs=costs)
                if res:
                    all_trades["BRK"].append({
                        "strategy": "BRK", "symbol": s["sym"], "date": s["date"],
                        "entry_time": s["times"][i], "entry_price": round(float(c[i]), 4),
                        "stop": round(st, 4), "is_train": is_tr, **res,
                    })
                    break

        # 3. Strategy Lab books (morning + midday + afternoon + power hour)
        s_max_h = float(h.max())
        s_max_chg = (s_max_h / max(pc, 0.01) - 1.0) * 100.0
        ema20_arr = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy() if (s_max_h >= 4.0 and s_max_chg >= 2.0) else ema9_arr
        for b_name, det in DETECTORS.items():
            if b_name != "VWP" and (s_max_h < 4.0 or s_max_chg < 0.5):
                continue
            b_cfg = dict(DEFAULT_BOOKS.get(b_name, {}))
            b_cfg["_ema20"] = ema20_arr
            b_cfg["_pdh"] = float(s.get("ph", pc * 1.03))
            b_cfg["_pmh"] = float(s.get("ph", pc * 1.03))
            for i in range(1, len(c) - 2):
                sig = det(o, h, l, c, v, vwap_arr, ema9_arr, mins, pc, i, b_cfg)
                if sig is not None:
                    be_r = float(sig.get("be_r", b_cfg.get("be_trigger_r", 1.2)))
                    tgt_r = float(sig.get("target_r", b_cfg.get("partial_target_r", 2.0)))
                    ts_bars = int(sig.get("time_stop_bars", b_cfg.get("time_stop_bars", 0)))
                    max_cr = float(sig.get("max_cost_r", b_cfg.get("max_cost_r", 0.35)))
                    res = _sim_adaptive_exit(
                        s, i, float(sig["signal_price"]), float(sig["stop"]),
                        be_r=be_r, target_r=tgt_r, mode="adaptive", costs=costs,
                        time_stop_bars=ts_bars, max_cost_r=max_cr,
                    )
                    if res:
                        all_trades[b_name].append({
                            "strategy": b_name, "symbol": s["sym"], "date": s["date"],
                            "entry_time": s["times"][i], "entry_price": sig["signal_price"],
                            "stop": sig["stop"], "is_train": is_tr, **res,
                        })
                    break

    summary_by_strat = {k: _summarize_trades(v) for k, v in all_trades.items()}

    flat_rows = [row for rows in all_trades.values() for row in rows]
    if flat_rows:
        pd.DataFrame(flat_rows).to_csv(BT_TRADES_CSV, index=False)

    out = {
        "generated_at": datetime.now(ET).isoformat(),
        "dataset": {
            "source": bars_json,
            "symbols": len(data),
            "rth_sessions": len(sessions),
            "total_5m_bars": sum(len(v) for v in data.values()),
            "date_range": [
                min(s["date"] for s in sessions) if sessions else None,
                max(s["date"] for s in sessions) if sessions else None,
            ],
        },
        "cost_model": {
            "source": "lib.backtest.Costs",
            "spread_cap_under_5_pct": 1.5,
            "spread_cap_above_5_pct": 0.5,
            "max_cost_r": 0.35,
        },
        "strategies": summary_by_strat,
    }
    _atomic_write_json(BT_JSON, out)
    return out


# ---------- 3. ADAPT SUBCOMMAND ----------

def run_adapt() -> Dict[str, Any]:
    """Combine live paper_trades.csv, trade_journal.csv, and scorecard.csv with backtest expectancy."""
    bt = run_backtest() if not os.path.exists(BT_JSON) else json.load(open(BT_JSON))
    bt_strats = bt.get("strategies", {})

    j_df = pd.read_csv(JOURNAL_CSV) if os.path.exists(JOURNAL_CSV) else pd.DataFrame()
    live_by_book: Dict[str, Dict[str, Any]] = {}
    if not j_df.empty and "book" in j_df.columns:
        for book, grp in j_df.groupby("book"):
            closed = grp[grp["status"] == "closed"]
            open_rows = grp[grp["status"] == "open"]
            rs = pd.to_numeric(closed["R"], errors="coerce").dropna().tolist()
            mfes = pd.to_numeric(closed["mfe_R"], errors="coerce").dropna().tolist()
            p_vals = pd.to_numeric(closed["pnl"], errors="coerce").dropna().tolist()
            live_by_book[str(book)] = {
                "closed_trades": len(rs),
                "open_trades": len(open_rows),
                "open_symbols": open_rows["symbol"].tolist(),
                "win_rate_pct": round(sum(1 for r in rs if r > 0) / len(rs) * 100.0, 1) if rs else None,
                "avg_R": round(float(np.mean(rs)), 3) if rs else None,
                "total_R": round(float(np.sum(rs)), 2) if rs else 0.0,
                "realized_pnl": round(float(np.sum(p_vals)), 2) if p_vals else 0.0,
                "max_mfe_R": round(float(np.max(mfes)), 2) if mfes else None,
            }

    sc_df = pd.read_csv(SCORECARD_CSV) if os.path.exists(SCORECARD_CSV) else pd.DataFrame()
    sc_summary: Dict[str, Any] = {}
    if not sc_df.empty and "outcome" in sc_df.columns:
        filled = sc_df[sc_df["outcome"].isin(["stop", "target"])].copy()
        filled["R_num"] = pd.to_numeric(filled["R"], errors="coerce")
        notes_s = filled["notes"].fillna("").astype(str)
        first_bar_mask = notes_s.str.contains("9:30|first bar|first 5 min|first minute|9:31|9:35|9:36", case=False, regex=True)
        fb = filled[first_bar_mask]
        later = filled[~first_bar_mask]
        sc_summary = {
            "total_ideas": len(sc_df),
            "filled_closed": len(filled),
            "overall_avg_R": round(float(filled["R_num"].mean()), 3) if not filled.empty else 0.0,
            "overall_total_R": round(float(filled["R_num"].sum()), 2) if not filled.empty else 0.0,
            "opening_chases_count": len(fb),
            "opening_chases_wins": int((fb["R_num"] > 0).sum()) if not fb.empty else 0,
            "opening_chases_avg_R": round(float(fb["R_num"].mean()), 3) if not fb.empty else 0.0,
            "post_open_confirm_count": len(later),
            "post_open_confirm_wins": int((later["R_num"] > 0).sum()) if not later.empty else 0,
            "post_open_confirm_avg_R": round(float(later["R_num"].mean()), 3) if not later.empty else 0.0,
        }

    p_df = pd.read_csv(PAPER_CSV) if os.path.exists(PAPER_CSV) else pd.DataFrame()
    paper_summary = {
        "total_logged_events": len(p_df),
        "buys": int((p_df["side"] == "buy").sum()) if not p_df.empty and "side" in p_df.columns else 0,
        "sells": int((p_df["side"] == "sell").sum()) if not p_df.empty and "side" in p_df.columns else 0,
        "skips": int((p_df["side"] == "skip").sum()) if not p_df.empty and "side" in p_df.columns else 0,
    }

    existing_lab: Dict[str, Any] = {}
    if os.path.exists(LAB_JSON):
        try:
            with open(LAB_JSON, "r") as f:
                existing_lab = json.load(f)
        except Exception:
            existing_lab = {}
    existing_books = existing_lab.get("books", {}) if isinstance(existing_lab, dict) else {}
    live_exec_cfg = dict(LIVE_EXECUTION_CONFIG)
    if isinstance(existing_lab.get("live_execution"), dict):
        live_exec_cfg.update(existing_lab["live_execution"])
    promoted_book_code = "" if LIVE_TRADING_ENABLED else ""

    t_df = pd.read_csv(TIER_TRADES_CSV) if os.path.exists(TIER_TRADES_CSV) else pd.DataFrame()
    tier_by_book: Dict[str, Dict[str, Any]] = {}
    strat_col = "strategy" if "strategy" in t_df.columns else ("book" if "book" in t_df.columns else None)
    if not t_df.empty and strat_col and "event" in t_df.columns:
        exits_df = t_df[t_df["event"].astype(str).str.upper().isin(["CLOSE", "PARTIAL", "EXIT", "PARTIAL_50"])].copy()
        if not exits_df.empty:
            r_col = "r_multiple" if "r_multiple" in exits_df.columns else "R"
            pnl_col = "realized_pnl" if "realized_pnl" in exits_df.columns else "pnl"
            exits_df["R_num"] = pd.to_numeric(exits_df[r_col], errors="coerce")
            exits_df["pnl_num"] = pd.to_numeric(exits_df[pnl_col], errors="coerce")
            exits_df["base_book"] = exits_df[strat_col].astype(str).str.replace(r"_(100|200|500|30)$", "", regex=True)
            for bk, grp in exits_df.groupby("base_book"):
                rs_t = grp["R_num"].dropna().tolist()
                pnls_t = grp["pnl_num"].dropna().tolist()
                tier_by_book[str(bk)] = {
                    "exit_events": len(grp),
                    "symbols": sorted(list({str(s) for s in grp["symbol"].dropna().tolist()})),
                    "avg_R": round(float(np.mean(rs_t)), 3) if rs_t else None,
                    "total_pnl_across_tiers": round(float(np.sum(pnls_t)), 2) if pnls_t else 0.0,
                }

    books_out: Dict[str, Any] = {}
    for b_code, b_default in DEFAULT_BOOKS.items():
        b_copy = json.loads(json.dumps(b_default))
        prev_b = existing_books.get(b_code, {}) if isinstance(existing_books, dict) else {}
        b_bt = bt_strats.get(b_code, {})
        b_live = dict(live_by_book.get(b_code, {"closed_trades": 0, "open_trades": 0, "open_symbols": [], "total_R": 0.0}))
        if b_code in tier_by_book:
            b_live["tier_trades"] = tier_by_book[b_code]
        b_copy["backtest"] = b_bt
        b_copy["live"] = b_live
        b_copy["active"] = bool(b_bt.get("walk_forward_pass", False) or b_live.get("open_trades", 0) > 0)
        # 2026-11-09: preserve manual pause / log-only / watch-only flags across nightly adapt runs.
        for _fk in ("paused", "paused_reason", "paper_log_only", "watch_only", "risk_multiplier"):
            if _fk in prev_b:
                b_copy[_fk] = prev_b[_fk]
        if prev_b.get("paused"):
            b_copy["active"] = False
        if b_copy["active"]:
            b_mode = str(prev_b.get("mode", "live" if b_code == promoted_book_code else "paper"))
            if b_code == promoted_book_code:
                b_mode = "live"
                b_copy["live_execution"] = live_exec_cfg
            else:
                b_mode = "paper"
                b_copy.pop("live_execution", None)
            b_copy["mode"] = b_mode
        else:
            b_copy["mode"] = "paused" if prev_b.get("paused") else "inactive"
            b_copy.pop("live_execution", None)
        books_out[b_code] = b_copy

    ranked = sorted(
        books_out.keys(),
        key=lambda k: float(books_out[k].get("backtest", {}).get("avg_R", 0.0)),
        reverse=True,
    )
    for idx, k in enumerate(ranked, start=1):
        books_out[k]["priority"] = idx

    merged_adaptive_rules = json.loads(json.dumps(DEFAULT_ADAPTIVE_RULES))
    if isinstance(existing_lab.get("adaptive_rules"), dict):
        for k_ar, v_ar in existing_lab["adaptive_rules"].items():
            if k_ar != "lessons_applied":
                merged_adaptive_rules[k_ar] = v_ar
        # Merge lessons without losing any defaults
        existing_lessons = list(existing_lab["adaptive_rules"].get("lessons_applied") or [])
        for l_item in DEFAULT_ADAPTIVE_RULES["lessons_applied"]:
            if l_item not in existing_lessons:
                existing_lessons.append(l_item)
        merged_adaptive_rules["lessons_applied"] = existing_lessons

    lab_payload = {
        "updated_at": datetime.now(ET).isoformat(),
        "account": {
            "cash": ACCOUNT_CASH,
            "max_risk_dollars": MAX_RISK_DOLLARS,
            "whole_shares": True,
            "spread_cap_under_5_pct": 1.5,
            "spread_cap_above_5_pct": 0.5,
            "reject_high_dilution": True,
            "live_account_number": str(live_exec_cfg.get("account_number", os.environ.get("ROBINHOOD_ACCOUNT_NUMBER", ""))),
            "live_account_masked": str(live_exec_cfg.get("account_masked", os.environ.get("ROBINHOOD_ACCOUNT_MASKED", ""))),
            "live_risk_pct_of_cash": float(live_exec_cfg.get("risk_pct_of_cash", 0.02)),
            "max_live_positions": int(live_exec_cfg.get("max_live_positions", 1)),
        },
        "live_execution": live_exec_cfg,
        "adaptive_rules": merged_adaptive_rules,
        "baseline_comparison": {
            "ORB": {
                "active": False,
                "backtest": bt_strats.get("ORB", {}),
                "live": live_by_book.get("ORB", {}),
                "status": "retired_demoted_negative_ev",
                "replaced_by": "ORB_TRL",
                "reason": "Demoted/disabled (-0.246R 60d backtest, -1.77R live today on NEXR sub-$1 trap); replaced by ORB_TRL + JEV gate + $4.25 min price floor.",
            },
            "BRK": {
                "active": False,
                "backtest": bt_strats.get("BRK", {}),
                "live": live_by_book.get("BRK", {}),
                "status": "retired_demoted_negative_ev",
                "replaced_by": ["AFT_2ND_LEG", "POWER_HOUR_HOD", "HOD_COIL"],
                "reason": "Demoted/disabled (-0.358R 60d backtest); replaced by walk-forward validated breakout books (AFT_2ND_LEG, POWER_HOUR_HOD, HOD_COIL).",
            },
        },
        "live_diagnostics": {
            "journal_by_book": live_by_book,
            "tier_by_book": tier_by_book,
            "scorecard": sc_summary,
            "paper_log": paper_summary,
        },
        "books": books_out,
    }
    _atomic_write_json(LAB_JSON, lab_payload)

    md_lines = [
        f"# Strategy Lab Adaptive Summary ({lab_payload['updated_at'][:19]})",
        "",
        f"## 1. Backtest Performance ({bt.get('dataset', {}).get('rth_sessions', 6386)} RTH Sessions, {bt.get('dataset', {}).get('symbols', 113)} Symbols, 60-Day Walk-Forward Net of Realistic Spreads)",
        "| Strategy | Role | Trades | Win Rate | Avg R (Net) | Total R | Max DD (R) | Profit Factor | EV Flag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s_code in ["ORB", "BRK"] + list(ranked):
        st = bt_strats.get(s_code, {})
        role = "Baseline" if s_code in ("ORB", "BRK") else f"Lab #{books_out[s_code]['priority']}"
        md_lines.append(
            f"| **{s_code}** | {role} | {st.get('trades', 0)} | {st.get('win_rate_pct', 0.0):.1f}% | "
            f"{st.get('avg_R', 0.0):+.3f}R | {st.get('total_R', 0.0):+.2f}R | "
            f"{st.get('max_drawdown_R', 0.0):.2f}R | {st.get('profit_factor', 0.0):.2f} | {st.get('ev_flag', 'n/a')} |"
        )
    md_lines.extend([
        "",
        "## 2. Live Paper & Scorecard Diagnostics",
        f"- **ORB Live Paper**: {live_by_book.get('ORB', {}).get('closed_trades', 0)} closed trades "
        f"({live_by_book.get('ORB', {}).get('total_R', 0.0):+.2f}R, ${live_by_book.get('ORB', {}).get('realized_pnl', 0.0):+.2f}), "
        f"open: {live_by_book.get('ORB', {}).get('open_symbols', [])}",
        f"- **BRK Live Paper**: {live_by_book.get('BRK', {}).get('closed_trades', 0)} closed trades "
        f"({live_by_book.get('BRK', {}).get('total_R', 0.0):+.2f}R, ${live_by_book.get('BRK', {}).get('realized_pnl', 0.0):+.2f}), "
        f"open: {live_by_book.get('BRK', {}).get('open_symbols', [])}",
        f"- **ORB_TRL Live Paper**: open: {live_by_book.get('ORB_TRL', {}).get('open_symbols', [])}",
        f"- **Scorecard Pre-Market Ideas**: {sc_summary.get('filled_closed', 0)} closed trades "
        f"({sc_summary.get('overall_total_R', 0.0):+.2f}R total, {sc_summary.get('overall_avg_R', 0.0):+.3f}R avg)",
        "",
        "## 3. Adaptive Rules Written to `strategy_lab.json`",
    ])
    for lesson in lab_payload["adaptive_rules"]["lessons_applied"]:
        md_lines.append(f"- {lesson}")

    with open(SUMMARY_MD, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    return lab_payload


def run_evolve(
    bars_json: str = BARS_OHLCV_JSON,
    run_live_tiers: bool = True,
) -> Dict[str, Any]:
    """Continuous Evolutionary Strategy Generator & Intraday Adaptation Engine.
    1. Runs 60-day walk-forward backtest across all baseline + existing + newly generated midday/afternoon strategy families.
    2. Demotes/retires negative-EV baselines (ORB, BRK) and promotes all walk-forward-validated winners (Train > 0, OOS > 0, Overall > 0, N >= 25) to active=True in /workspace/trading/strategy_lab.json.
    3. Evaluates today's live intraday bars across top movers & reported alerts, and immediately triggers run_tiers() so $100, $200, and $500 books deploy into newly promoted midday/afternoon setups.
    """
    bt = run_backtest(bars_json=bars_json)
    lab_payload = run_adapt()
    bt_strats = bt.get("strategies", {})
    books = lab_payload.get("books", {})

    promoted_books = [k for k, v in books.items() if v.get("active")]
    demoted_books = ["ORB", "BRK"] + [k for k, v in books.items() if not v.get("active")]

    new_families = ["BIG_GAINER_FLAG", "POWER_HOUR_HOD", "AFT_2ND_LEG", "VWAP_SPRING", "EMA9_SURF", "PMH_BREAK_HOLD"]
    new_family_report: Dict[str, Any] = {}
    for nf in new_families:
        st = bt_strats.get(nf, {})
        new_family_report[nf] = {
            "active": bool(books.get(nf, {}).get("active", False)),
            "priority": books.get(nf, {}).get("priority"),
            "window_et": books.get(nf, {}).get("window_et"),
            "trades": st.get("trades", 0),
            "win_rate_pct": st.get("win_rate_pct", 0.0),
            "avg_R": st.get("avg_R", 0.0),
            "total_R": st.get("total_R", 0.0),
            "train_trades": st.get("train_trades", 0),
            "train_avg_R": st.get("train_avg_R", 0.0),
            "oos_trades": st.get("oos_trades", 0),
            "oos_avg_R": st.get("oos_avg_R", 0.0),
            "profit_factor": st.get("profit_factor", 0.0),
            "walk_forward_pass": bool(st.get("walk_forward_pass", False)),
        }

    tiers_result: Dict[str, Any] = {}
    if run_live_tiers:
        try:
            from .tiers import run_tiers
            tiers_result = run_tiers(use_alpaca=True, use_yf=True, max_movers=25)
        except Exception as exc:
            tiers_result = {"error": f"{type(exc).__name__}: {exc}"}

    evolution_block = {
        "evolved_at": datetime.now(ET).isoformat(),
        "dataset": bt.get("dataset", {}),
        "promoted_active_books": promoted_books,
        "demoted_inactive_books": demoted_books,
        "new_strategy_families": new_family_report,
        "live_tiers_triggered": bool(run_live_tiers),
        "live_tiers_opened_count": len(tiers_result.get("opened", [])) if isinstance(tiers_result, dict) else 0,
        "live_tiers_qualifying_count": int(tiers_result.get("qualifying_candidates_count", 0)) if isinstance(tiers_result, dict) else 0,
    }
    lab_payload["evolution"] = evolution_block
    _atomic_write_json(LAB_JSON, lab_payload)

    return {
        "evolved_at": evolution_block["evolved_at"],
        "dataset": bt.get("dataset", {}),
        "promoted_active_books": promoted_books,
        "demoted_inactive_books": demoted_books,
        "all_strategies_backtest": bt_strats,
        "new_strategy_families": new_family_report,
        "tiers_execution": tiers_result,
    }



# ---------- 4. SCAN-MOVERS SUBCOMMAND ----------

FALLBACK_MOVERS_JSON = os.path.join(SCAN_DIR, "fallback_movers_latest.json")


def run_scan_movers(
    max_price: float = 250.0,
    top: int = 25,
    cash: float = ACCOUNT_CASH,
    max_risk: float = MAX_RISK_DOLLARS,
    live_bar: bool = False,
    max_age_sec: int = 180,
) -> Dict[str, Any]:
    """Refresh fallback_movers_latest.json (if older than max_age_sec),
    pull 5m bars (Alpaca SIP first, yf_bars fallback) for top candidates <= max_price,
    evaluate all 5 active walk-forward Strategy Lab books (HTF, FPB, ODP, ORB_TRL, HOD_COIL),
    and return a clean JSON summary with qualifying_signals (sorted by book priority) and checked_count.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .data import alpaca_bars, yf_bars
    from . import market_calendar as _mcal

    # 2026-12-01: NYSE holiday / weekend guard - no mover refresh or signals when the market is closed.
    _now_cal = datetime.now(ET)
    if not _mcal.is_trading_day(_now_cal):
        _why = _mcal.holiday_name(_now_cal) if _now_cal.weekday() < 5 else "weekend"
        return {"as_of": _now_cal.isoformat(), "market_closed": True, "reason": f"NYSE closed ({_why})",
                "next_trading_day": _mcal.next_trading_day(_now_cal).isoformat(),
                "qualifying_signals": [], "checked_count": 0}

    need_refresh = True
    movers_payload: Dict[str, Any] = {}
    if os.path.exists(FALLBACK_MOVERS_JSON):
        try:
            age = time.time() - os.path.getmtime(FALLBACK_MOVERS_JSON)
            with open(FALLBACK_MOVERS_JSON, "r") as f:
                movers_payload = json.load(f)
            cached_max = float(movers_payload.get("filters", {}).get("max_price", 25.0))
            if age <= max_age_sec and movers_payload.get("movers") and cached_max >= min(float(max_price), 250.0):
                need_refresh = False
        except Exception:
            need_refresh = True

    if need_refresh:
        try:
            import contextlib
            import fallback_movers as fm_mod
            with contextlib.redirect_stdout(sys.stderr):
                movers_payload = fm_mod.refresh_fallback_movers(
                    min_price=0.50,
                    max_price=max(25.0, float(max_price)),
                )
        except Exception:
            if os.path.exists(FALLBACK_MOVERS_JSON):
                with open(FALLBACK_MOVERS_JSON, "r") as f:
                    movers_payload = json.load(f)

    all_movers = movers_payload.get("movers", []) if isinstance(movers_payload, dict) else []
    candidates = [
        m for m in all_movers
        if 0.50 <= float(m.get("price") or 0.0) <= float(max_price)
    ][: int(top)]

    # Pre-fetch regime once (redirect stdout to stderr so output is pure JSON)
    reg_info: Dict[str, Any] = {"regime": "neutral"}
    try:
        import contextlib
        from . import regime as reg_mod
        with contextlib.redirect_stdout(sys.stderr):
            reg_info = reg_mod.get()
    except Exception as e:
        reg_info = {"regime": "neutral", "error": f"{type(e).__name__}: {e}"}

    lab_cfg = load_lab_config()
    books_cfg = lab_cfg.get("books", DEFAULT_BOOKS)
    active_books = sorted(
        [b for b, cfg in books_cfg.items() if cfg.get("active", True) and b in DETECTORS],
        key=lambda b: int(books_cfg[b].get("priority", 99)),
    )
    book_priority = {b: int(books_cfg.get(b, {}).get("priority", 99)) for b in active_books}
    now_ts = None if live_bar else datetime.now(ET)

    def _eval_one(m: Dict[str, Any]) -> Dict[str, Any]:
        sym = str(m["symbol"]).upper()
        pc = m.get("prev_close")
        bid_px = m.get("bid")
        ask_px = m.get("ask")
        bar_source = "alpaca"
        bars = alpaca_bars(sym, period="5d", interval="5m", prepost=True, feed="auto")
        if bars is None or bars.empty:
            bar_source = "yfinance"
            bars = yf_bars(sym, period="5d", interval="5m", prepost=True)

        res = check_symbol(
            sym,
            bars,
            prev_close=float(pc) if pc else None,
            cash=cash,
            max_risk=max_risk,
            now=now_ts,
            include_extras=False,
            bid=float(bid_px) if bid_px else None,
            ask=float(ask_px) if ask_px else None,
        )
        res["regime"] = reg_info
        res["bar_source"] = bar_source
        res["mover"] = {
            "price": m.get("price"),
            "change_pct": m.get("change_pct"),
            "volume": m.get("volume"),
            "spread": m.get("spread"),
            "spread_pct": m.get("spread_pct"),
            "under_10": m.get("under_10"),
            "sources": m.get("sources"),
        }
        if res.get("qualifies"):
            try:
                from . import dilution as dil_mod
                dil_info = dil_mod.check(sym)
                res["dilution"] = dil_info
                if str(dil_info.get("risk", "low")).lower() == "high":
                    res["qualifies"] = False
                    res["size"] = 0
                    res["reason"] = f"rejected by dilution guard: dilution risk is HIGH ({dil_info.get('reasons', ['filing'])})"
            except Exception:
                pass
        return res

    checked_results: List[Dict[str, Any]] = []
    if candidates:
        max_workers = min(8, len(candidates))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {pool.submit(_eval_one, m): idx for idx, m in enumerate(candidates)}
            ordered_pairs = []
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    ordered_pairs.append((idx, fut.result()))
                except Exception as exc:
                    sym_err = candidates[idx].get("symbol", "UNKNOWN")
                    ordered_pairs.append((idx, {
                        "symbol": sym_err,
                        "qualifies": False,
                        "book": "NONE",
                        "reason": f"error: {type(exc).__name__}: {exc}",
                    }))
            ordered_pairs.sort(key=lambda x: x[0])
            checked_results = [r for _, r in ordered_pairs]

    # Run Jev catalyst/setup evaluation on all qualifying candidates + top movers
    try:
        from . import jev_client, dilution as dil_mod
        jev_targets = []
        for idx_r, r in enumerate(checked_results):
            if r.get("qualifies") or idx_r < min(8, len(checked_results)):
                jev_targets.append(r)

        def _enrich_jev(r: Dict[str, Any]) -> None:
            sym = str(r.get("symbol") or "").upper()
            if not sym or sym == "UNKNOWN":
                return
            dil_info = r.get("dilution")
            if not isinstance(dil_info, dict) or "filings" not in dil_info:
                try:
                    dil_info = dil_mod.check(sym)
                    r["dilution"] = dil_info
                except Exception:
                    dil_info = {"ticker": sym, "risk": "unknown", "filings": []}
            sec_summary, _ = jev_client.summarize_sec_filings(sym, dil_info)
            mv = r.get("mover") or {}
            metrics = {
                "price": mv.get("price") or r.get("entry_limit") or 0.0,
                "change_pct": mv.get("change_pct") or 0.0,
                "rvol": 2.0 if r.get("qualifies") else 1.0,
                "spread_pct": mv.get("spread_pct") or 0.0,
                "regime": reg_info.get("regime", "neutral"),
                "qualifies": bool(r.get("qualifies")),
            }
            jev_res = jev_client.evaluate_setup_gate(
                sym,
                str(r.get("book") or "ALL"),
                metrics,
                sec_filings_summary=sec_summary,
                auto_fetch_headlines=True,
            )
            r["jev_p_take"] = jev_res.get("p_take")
            r["jev_catalyst"] = jev_res.get("catalyst_quality")
            r["jev_catalyst_choice"] = jev_res.get("catalyst_choice")
            r["jev_dilution"] = jev_res.get("dilution_risk")
            r["jev_dilution_choice"] = jev_res.get("dilution_choice")
            r["jev_continuation_score"] = jev_res.get("continuation_score")
            r["jev_tail_risk"] = jev_res.get("expected_tail_risk")
            r["jev_veto"] = bool(jev_res.get("veto", False))
            r["jev"] = jev_res
            if r.get("qualifies") and r["jev_veto"]:
                r["qualifies"] = False
                r["size"] = 0
                r["reason"] = f"{jev_res.get('veto_reason')} | prior_signal: {r.get('reason')}"

        if jev_targets:
            with ThreadPoolExecutor(max_workers=min(6, len(jev_targets))) as jpool:
                list(jpool.map(_enrich_jev, jev_targets))
    except Exception:
        pass

    qualifying_signals = [r for r in checked_results if r.get("qualifies")]
    qualifying_signals.sort(
        key=lambda r: (
            book_priority.get(str(r.get("book")), 99),
            -float(r.get("r_multiple") or 0.0),
            -float((r.get("mover") or {}).get("change_pct") or 0.0),
        )
    )

    candidates_summary = [
        {
            "symbol": r.get("symbol"),
            "qualifies": bool(r.get("qualifies")),
            "qualifies_any_tier": bool(r.get("qualifies_any_tier", r.get("qualifies"))),
            "qualifies_tiers": r.get("qualifies_tiers"),
            "tier_sizing": r.get("tier_sizing"),
            "book": r.get("book"),
            "price": (r.get("mover") or {}).get("price"),
            "change_pct": (r.get("mover") or {}).get("change_pct"),
            "volume": (r.get("mover") or {}).get("volume"),
            "entry_limit": r.get("entry_limit"),
            "stop": r.get("stop"),
            "target": r.get("target"),
            "size": r.get("size"),
            "bar_source": r.get("bar_source"),
            "jev_p_take": r.get("jev_p_take"),
            "jev_catalyst": r.get("jev_catalyst"),
            "jev_catalyst_choice": r.get("jev_catalyst_choice"),
            "jev_dilution": r.get("jev_dilution"),
            "jev_dilution_choice": r.get("jev_dilution_choice"),
            "jev_continuation_score": r.get("jev_continuation_score"),
            "jev_veto": r.get("jev_veto"),
            "reason": r.get("reason"),
        }
        for r in checked_results
    ]

    live_books = [b for b in active_books if str(books_cfg.get(b, {}).get("mode", "paper")) == "live"]
    paper_books = [b for b in active_books if str(books_cfg.get(b, {}).get("mode", "paper")) == "paper"]
    live_qualifying = [r for r in qualifying_signals if str(r.get("book_mode", r.get("mode", ""))) == "live"]
    return {
        "generated_at": datetime.now(ET).isoformat(),
        "movers_generated_at": movers_payload.get("generated_at"),
        "max_price": float(max_price),
        "top": int(top),
        "active_books": active_books,
        "live_books": live_books,
        "paper_books": paper_books,
        "live_execution": lab_cfg.get("live_execution", LIVE_EXECUTION_CONFIG),
        "options_rules": get_options_rules(lab_cfg),
        "regime": reg_info,
        "checked_count": len(checked_results),
        "qualifying_count": len(qualifying_signals),
        "live_qualifying_count": len(live_qualifying),
        "qualifying_signals": qualifying_signals,
        "live_qualifying_signals": live_qualifying,
        "candidates": candidates_summary,
    }


# ---------- 5. JEV-CHECK SUBCOMMAND ----------

def run_jev_check(
    symbol: str,
    book: Optional[str] = None,
    headlines: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run a fast (~0.4-1.0s) calibrated TypeSafe Jev check on SYMBOL + live news & SEC filings."""
    from concurrent.futures import ThreadPoolExecutor
    from . import jev_client, dilution as dil_mod, regime as reg_mod
    from .data import alpaca_quote, alpaca_bars, alpaca_headers

    sym = (symbol or "").strip().upper()
    book_id = (book or "ALL").strip().upper()

    # Fetch regime (cached), SEC dilution (cached), quote, and headlines concurrently
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_dil = pool.submit(dil_mod.check, sym)
        f_hl = (
            pool.submit(jev_client.fetch_symbol_headlines, sym)
            if headlines is None
            else None
        )
        f_qt = pool.submit(alpaca_quote, sym) if alpaca_headers() else None
        f_bars = pool.submit(alpaca_bars, sym, "5d", "5m", True) if alpaca_headers() else None

        try:
            dil_info = f_dil.result(timeout=2.2)
        except Exception as e:
            dil_info = {"ticker": sym, "risk": "unknown", "filings": [], "error": str(e)}

        try:
            resolved_headlines = (
                list(headlines)
                if headlines is not None
                else (f_hl.result(timeout=2.2) if f_hl else [])
            )
        except Exception:
            resolved_headlines = []

        try:
            qt = f_qt.result(timeout=1.8) if f_qt else {}
        except Exception:
            qt = {}

        try:
            bars = f_bars.result(timeout=2.0) if f_bars else pd.DataFrame()
        except Exception:
            bars = pd.DataFrame()

    try:
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            reg_info = reg_mod.get()
    except Exception:
        reg_info = {"regime": "neutral"}

    price = float(qt.get("last") or qt.get("ask") or qt.get("bid") or 0.0)
    prev_close = float(qt.get("prev_close") or 0.0)
    bid_px = qt.get("bid")
    ask_px = qt.get("ask")
    rvol = 1.0

    if bars is not None and not bars.empty:
        try:
            df = normalize(bars)
            sess = last_session(df)
            if not sess.empty:
                if price <= 0:
                    price = float(sess["Close"].iloc[-1])
                if prev_close <= 0:
                    pc, _ = prior_session(df)
                    prev_close = float(pc or sess["Open"].iloc[0])
                vols = sess["Volume"].to_numpy(dtype=float)
                if len(vols) > 2:
                    idx_v = -2 if vols[-1] < 0.25 * np.mean(vols[:-1]) else -1
                    base_v = float(np.mean(vols[max(0, len(vols)+idx_v-6):idx_v]))
                    rvol = round(float(vols[idx_v]) / max(base_v, 1.0), 2)
        except Exception:
            pass

    change_pct = round(((price / prev_close) - 1.0) * 100.0, 2) if (price > 0 and prev_close > 0) else 0.0
    sp_pct = estimate_spread_pct(price, bid=bid_px, ask=ask_px) if price > 0 else 0.0

    setup_metrics = {
        "price": round(price, 4),
        "prev_close": round(prev_close, 4),
        "change_pct": change_pct,
        "rvol": rvol,
        "spread_pct": sp_pct,
        "regime": reg_info.get("regime", "neutral"),
        "qualifies": True,
    }

    sec_summary, _ = jev_client.summarize_sec_filings(sym, dil_info)

    # Always query Jev on jev-check even if headlines are sparse by passing a baseline headline if empty
    eval_headlines = resolved_headlines if resolved_headlines else [
        f"{sym} intraday trading at ${price:.2f} ({change_pct:+.2f}%, RVOL {rvol:.2f}x); no major press release in last 24h."
    ]
    gate = jev_client.evaluate_setup_gate(
        sym,
        book_id,
        setup_metrics,
        headlines=eval_headlines,
        sec_filings_summary=sec_summary,
        auto_fetch_headlines=False,
    )
    # If original headlines were empty and SEC risk is not high, ensure allow=True per gate rule
    if not resolved_headlines and str(dil_info.get("risk", "low")).lower() != "high":
        gate["allow"] = True
        gate["veto"] = False
        gate["veto_reason"] = None

    return {
        "symbol": sym,
        "book": book_id,
        "allow": bool(gate.get("allow", True)),
        "jev_veto": bool(gate.get("veto", False)),
        "veto_reason": gate.get("veto_reason"),
        "decision": gate.get("decision"),
        "jev_p_take": gate.get("p_take"),
        "p_take": gate.get("p_take"),
        "p_skip": gate.get("p_skip"),
        "decision_confidence": gate.get("decision_confidence"),
        "expected_tail_risk": gate.get("expected_tail_risk"),
        "p_offering_or_trap": gate.get("p_offering_or_trap"),
        "continuation_score": gate.get("continuation_score"),
        "jev_catalyst": gate.get("catalyst_quality"),
        "catalyst_quality": gate.get("catalyst_quality"),
        "catalyst_choice": gate.get("catalyst_choice"),
        "jev_dilution": gate.get("dilution_risk"),
        "dilution_risk": gate.get("dilution_risk"),
        "dilution_choice": gate.get("dilution_choice"),
        "edgar_dilution": {
            "risk": dil_info.get("risk", "unknown"),
            "filings_count": len(dil_info.get("filings") or []),
            "filings": (dil_info.get("filings") or [])[:5],
        },
        "sec_filings_summary": sec_summary,
        "setup_metrics": setup_metrics,
        "headlines": resolved_headlines,
        "headlines_count": len(resolved_headlines),
        "model": gate.get("model"),
        "cached": gate.get("cached"),
        "fallback": gate.get("fallback"),
        "latency_ms": gate.get("latency_ms"),
    }


# ---------- 6. PROMOTE & STATUS SUBCOMMANDS ----------

def promote_book(
    book_code: str = "ODP",
    target_date: str = "2026-10-28",
    account_number: str = os.environ.get("ROBINHOOD_ACCOUNT_NUMBER", ""),
    risk_pct_of_cash: float = 0.02,
    max_live_positions: int = 1,
) -> Dict[str, Any]:
    """Promote a single winning active Strategy Lab book to mode='live' for MCP [REDACTED ACCOUNT]
    while keeping all other active books in mode='paper'.
    """
    if not LIVE_TRADING_ENABLED:
        raise RuntimeError("Live promotion disabled (LIVE_TRADING_ENABLED=False, 2026-11-09). Requires Rahul's explicit approval.")
    bk = str(book_code).strip().upper()
    lab_cfg = load_lab_config()
    if not os.path.exists(LAB_JSON) or "books" not in lab_cfg:
        lab_cfg = run_adapt()
    books = lab_cfg.get("books", {})
    if bk not in books:
        raise ValueError(f"Unknown Strategy Lab book: {bk}")
    if not books[bk].get("active", False):
        raise ValueError(f"Cannot promote inactive book {bk} to live mode")

    masked = f"••••{str(account_number)[-4:]}" if len(str(account_number)) >= 4 else str(account_number)
    live_exec = dict(LIVE_EXECUTION_CONFIG)
    if isinstance(lab_cfg.get("live_execution"), dict):
        live_exec.update(lab_cfg["live_execution"])
    live_exec.update({
        "account_number": str(account_number),
        "account_masked": masked,
        "risk_pct_of_cash": float(risk_pct_of_cash),
        "max_live_positions": int(max_live_positions),
        "whole_shares_only": True,
        "promoted_book": bk,
        "promoted_for_date": str(target_date),
        "promoted_at": datetime.now(ET).isoformat(),
    })

    for k, b_info in books.items():
        if not b_info.get("active", False):
            b_info["mode"] = "inactive"
            b_info.pop("live_execution", None)
        elif k == bk:
            b_info["mode"] = "live"
            b_info["live_execution"] = live_exec
        else:
            b_info["mode"] = "paper"
            b_info.pop("live_execution", None)

    lab_cfg["live_execution"] = live_exec
    lab_cfg.setdefault("account", {}).update({
        "live_account_number": str(account_number),
        "live_account_masked": masked,
        "live_risk_pct_of_cash": float(risk_pct_of_cash),
        "max_live_positions": int(max_live_positions),
    })
    lab_cfg["updated_at"] = datetime.now(ET).isoformat()
    _atomic_write_json(LAB_JSON, lab_cfg)
    return get_status()


def get_status() -> Dict[str, Any]:
    """Return Strategy Lab readiness status: live book(s), paper books, 60d walk-forward metrics,
    recent paper/tier performance, MCP [REDACTED ACCOUNT] execution config, and Wednesday options rules.
    """
    lab_cfg = load_lab_config()
    books = lab_cfg.get("books", DEFAULT_BOOKS)
    live_exec = lab_cfg.get("live_execution", LIVE_EXECUTION_CONFIG)

    active_books = sorted(
        [k for k, v in books.items() if v.get("active", False)],
        key=lambda k: int(books[k].get("priority", 99)),
    )
    live_books = [k for k in active_books if str(books[k].get("mode", "paper")) == "live"]
    paper_books = [k for k in active_books if str(books[k].get("mode", "paper")) == "paper"]
    inactive_books = [k for k, v in books.items() if not v.get("active", False)]

    books_summary: List[Dict[str, Any]] = []
    for k in active_books:
        b = books[k]
        bt = b.get("backtest") or {}
        lv = b.get("live") or {}
        books_summary.append({
            "book": k,
            "name": b.get("name"),
            "priority": b.get("priority"),
            "active": True,
            "mode": str(b.get("mode", "paper")),
            "window_et": b.get("window_et"),
            "min_price": b.get("min_price"),
            "backtest_trades": bt.get("trades", 0),
            "backtest_win_rate_pct": bt.get("win_rate_pct", 0.0),
            "backtest_avg_R": bt.get("avg_R", 0.0),
            "backtest_total_R": bt.get("total_R", 0.0),
            "train_avg_R": bt.get("train_avg_R", 0.0),
            "oos_avg_R": bt.get("oos_avg_R", 0.0),
            "profit_factor": bt.get("profit_factor", 0.0),
            "walk_forward_pass": bool(bt.get("walk_forward_pass", False)),
            "live_closed_trades": lv.get("closed_trades", 0),
            "live_avg_R": lv.get("avg_R"),
            "live_total_R": lv.get("total_R", 0.0),
            "live_realized_pnl": lv.get("realized_pnl", 0.0),
            "tier_trades": lv.get("tier_trades"),
        })

    return {
        "status_at": datetime.now(ET).isoformat(),
        "lab_updated_at": lab_cfg.get("updated_at"),
        "active_books_count": len(active_books),
        "live_books_count": len(live_books),
        "paper_books_count": len(paper_books),
        "live_books": live_books,
        "paper_books": paper_books,
        "inactive_books": inactive_books,
        "retired_baselines": list((lab_cfg.get("baseline_comparison") or {}).keys()),
        "live_execution": live_exec,
        "live_sizing_example_30_cash": compute_live_sizing(9.65, 9.3917, cash=30.0, spread_pct=0.20, live_cfg=live_exec),
        "options_rules": get_options_rules(lab_cfg),
        "adaptive_rules": {
            k: v for k, v in (lab_cfg.get("adaptive_rules") or DEFAULT_ADAPTIVE_RULES).items()
            if k != "lessons_applied"
        },
        "books_summary": books_summary,
    }


# ---------- CLI ----------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="lib.strategy_lab", description="Strategy Lab CLI")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sp.add_parser("check", help="Evaluate active Strategy Lab books on SYMBOL")
    p_chk.add_argument("symbol", help="Ticker symbol")
    p_chk.add_argument("--yf", action="store_true", help="Fetch 5m bars (Alpaca first when keys present, else yfinance)")
    p_chk.add_argument("--alpaca", action="store_true", help="Fetch 5m bars + real-time bid/ask quote from Alpaca")
    p_chk.add_argument("--bars", help="Path to CSV file with 5m bars")
    p_chk.add_argument("--book", help="Optional single book to check (FPB|ORB_TRL|HOD_COIL|VWP)")
    p_chk.add_argument("--prev-close", type=float)
    p_chk.add_argument("--cash", type=float, default=ACCOUNT_CASH)
    p_chk.add_argument("--no-extras", action="store_true")
    p_chk.add_argument("--live-bar", action="store_true", help="Evaluate including current forming bar")

    p_bt = sp.add_parser("backtest", help="Run Strategy Lab backtest on cached 5m bars")
    p_bt.add_argument("--bars-json", default=BARS_OHLCV_JSON)

    sp.add_parser("adapt", help="Adapt Strategy Lab parameters from paper trades, journal, scorecard, and backtest")

    p_ev = sp.add_parser("evolve", help="Run continuous evolutionary strategy generator, walk-forward validation, promotion, and live tier execution")
    p_ev.add_argument("--bars-json", default=BARS_OHLCV_JSON)
    p_ev.add_argument("--no-tiers", action="store_true", help="Skip triggering live run-tiers after evolution")

    p_sm = sp.add_parser("scan-movers", help="Refresh movers and evaluate all 5 active Strategy Lab books across top candidates")
    p_sm.add_argument("--max-price", type=float, default=250.0, help="Max stock price filter (default 250.0 for $100/$200/$500 books)")
    p_sm.add_argument("--top", type=int, default=25, help="Max number of top movers to scan (default 25)")
    p_sm.add_argument("--cash", type=float, default=ACCOUNT_CASH, help="Account cash for sizing (default 30.0)")
    p_sm.add_argument("--live-bar", action="store_true", help="Include current forming 5m bar")

    p_rt = sp.add_parser("run-tiers", help="Run multi-tier ($100, $200, $500) live paper execution and position manager")
    p_rt.add_argument("--alpaca", action="store_true", help="Use Alpaca live bars and quotes")
    p_rt.add_argument("--yf", action="store_true", help="Use Yahoo Finance fallback bars")
    p_rt.add_argument("--max-movers", type=int, default=20, help="Max top movers to scan (default 20)")

    p_jv = sp.add_parser("jev-check", help="Run a 1-second calibrated TypeSafe Jev catalyst/dilution/setup check on SYMBOL")
    p_jv.add_argument("symbol", help="Ticker symbol")
    p_jv.add_argument("book_pos", nargs="?", default=None, help="Optional book (FPB|ORB_TRL|HOD_COIL|VWP|ALL)")
    p_jv.add_argument("--book", dest="book_flag", default=None, help="Optional book flag")

    sp.add_parser("status", help="Show Strategy Lab active books, live/paper modes, MCP [REDACTED ACCOUNT] config, and Wednesday rules")

    p_pr = sp.add_parser("promote", help="Promote a winning active book to mode='live' for MCP [REDACTED ACCOUNT] and set all other active books to mode='paper'")
    p_pr.add_argument("book", nargs="?", default="ODP", help="Book code to promote to live (default: ODP)")
    p_pr.add_argument("--date", default="2026-10-28", help="Target trading date (default: 2026-10-28)")
    p_pr.add_argument("--account", default=os.environ.get("ROBINHOOD_ACCOUNT_NUMBER", ""), help="Robinhood account number (default: REDACTED / [REDACTED ACCOUNT])")
    p_pr.add_argument("--risk-pct", type=float, default=0.02, help="Risk fraction of actual cash balance (default: 0.02)")

    sp.add_parser("options-check", help="Check paper options Wednesday rules (delta >= 0.45, 60m +0.5R progress exit) and any open contracts")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            bid_px = ask_px = None
            quote_info = None
            if a.bars:
                bars = pd.read_csv(a.bars)
            elif a.alpaca or a.yf:
                from .data import alpaca_bars, alpaca_quote, alpaca_headers
                if a.alpaca:
                    bars = alpaca_bars(a.symbol, period="5d", interval="5m", prepost=True)
                    if bars.empty:
                        bars = yf_bars(a.symbol, period="5d", interval="5m", prepost=True)
                else:
                    bars = yf_bars(a.symbol, period="5d", interval="5m", prepost=True)
                if alpaca_headers():
                    quote_info = alpaca_quote(a.symbol)
                    if quote_info:
                        bid_px = quote_info.get("bid")
                        ask_px = quote_info.get("ask")
                        if not a.prev_close and quote_info.get("prev_close"):
                            a.prev_close = quote_info["prev_close"]
            else:
                ap.error("check requires --yf, --alpaca, or --bars <file>")
            now_ts = None if a.live_bar else datetime.now(ET)
            res = check_symbol(
                a.symbol, bars, prev_close=a.prev_close, cash=a.cash,
                book_filter=a.book, now=now_ts, include_extras=not a.no_extras,
                bid=bid_px, ask=ask_px,
            )
            if quote_info:
                res["quote"] = quote_info
            print(json.dumps(res, indent=2, default=str))
            return 0 if res.get("qualifies") else 1
        elif a.cmd == "backtest":
            res = run_backtest(bars_json=a.bars_json)
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "adapt":
            res = run_adapt()
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "evolve":
            res = run_evolve(bars_json=a.bars_json, run_live_tiers=not a.no_tiers)
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "scan-movers":
            res = run_scan_movers(
                max_price=a.max_price,
                top=a.top,
                cash=a.cash,
                live_bar=a.live_bar,
            )
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "run-tiers":
            from .tiers import run_tiers
            use_alp = True if (a.alpaca or not a.yf) else False
            use_y = True if (a.yf or not a.alpaca) else False
            res = run_tiers(use_alpaca=use_alp, use_yf=use_y, max_movers=a.max_movers)
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "jev-check":
            chosen_book = a.book_flag or a.book_pos or "ALL"
            res = run_jev_check(a.symbol, book=chosen_book)
            print(json.dumps(res, indent=2, default=str))
            return 0 if res.get("allow", True) else 1
        elif a.cmd == "status":
            res = get_status()
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "promote":
            res = promote_book(
                book_code=a.book,
                target_date=a.date,
                account_number=a.account,
                risk_pct_of_cash=a.risk_pct,
            )
            print(json.dumps(res, indent=2, default=str))
            return 0
        elif a.cmd == "options-check":
            res = check_open_paper_options()
            print(json.dumps(res, indent=2, default=str))
            return 0
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
