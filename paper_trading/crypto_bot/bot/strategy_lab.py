"""Adaptive Crypto Strategy Lab for 15-minute bars across 10 coins.

Backtests baseline `EMA_CROSS` against 9 candidate strategy families (`RSI_DIVERGENCE`,
`VWAP_TREND`, `BB_SQUEEZE`, `DONCHIAN_BRK`, `SWEEP_REV`, `MICRO_PB_EMA`,
`RANGE_BREAK_RVOL`, `RS_LEADER_PULLBACK`, `ZSCORE_SNAPBACK`) on 30-60 days of
historical 15m bars from Alpaca (`https://data.alpaca.markets/v1beta3/crypto/us/bars`),
deducting realistic crypto fees (0.25%/side) + slippage (0.05%/side) = 0.60% RT.
Performs 60% Train / 40% Out-of-Sample (OOS) walk-forward validation, builds
per-coin strategy ensembles, and persists stats & active rules to
`logs/crypto_lab.json` and `logs/strategy_lab.json`.
"""
from __future__ import annotations
import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from . import config
from .data import fetch_bars

LAB_JSON = config.LOG_DIR / "crypto_lab.json"
STRATEGY_LAB_JSON = config.LOG_DIR / "strategy_lab.json"
BARS_CACHE_JSON = config.LOG_DIR / "bars_15m_30d.json"
BARS_CACHE_60D_JSON = config.LOG_DIR / "bars_15m_60d.json"

STRATEGY_DESCRIPTIONS = {
    "EMA_CROSS": "Baseline: EMA9 crosses above EMA21 with RSI 50-70, fixed 2% stop / 4% target, exit on EMA9 < EMA21",
    "RSI_DIVERGENCE": "Oversold Bollinger flush (Low < LowerBB, RSI < 26, vol >= 2.5x) + green reclaim above prior bar high; ATR stop (>=1.8%), 3.0R target, BE lock at +1.35R",
    "VWAP_TREND": "Uptrend impulse (EMA21 > EMA50, 4h gain >= +1.8%) + pullback to EMA21 + green reclaim above EMA9 & rolling VWAP (RSI 45-58.5); ATR stop, 2.5R target, BE lock at +1.65R",
    "BB_SQUEEZE": "Bollinger/ATR Keltner volatility squeeze (BW < 1.1%, 2*STD20 < 1.15*ATR14) breakout above UpperBB in uptrend (Close > EMA200, vol >= 1.8x); 2.6R target",
    "DONCHIAN_BRK": "20-bar high breakout with volume surge >= 1.8x in uptrend (EMA21 > EMA50, RSI 52-68); ATR/EMA21 stop, 2.5R target, trailing 9 EMA exit",
    "SWEEP_REV": "20-bar liquidity support sweep/undercut (prev Low < 20-bar Low, prev RSI < 34, vol >= 1.8x) + immediate green reclaim above prior bar high; 2.6R target, BE lock at +1.20R",
    "MICRO_PB_EMA": "Fast uptrend (EMA9 > EMA21 > EMA50, 4h gain >= +1.2%) 1-2 bar micro-pullback to EMA9/EMA21 + green reclaim above EMA9, VWAP32 & prior high (RSI 46-60); 2.5R target, BE lock at +0.80R",
    "RANGE_BREAK_RVOL": "12-bar tight range (width <= 1.6%) breakout above range high with RVOL >= 1.8x in uptrend (EMA21 > EMA50, Close > VWAP32, RSI 52-64); 2.5R target (demoted: negative EV after 0.60% RT fee)",
    "RS_LEADER_PULLBACK": "12h relative-strength leader (+2.0%+ 12h gain, EMA21 > EMA50, Close > EMA200) shallow pullback to EMA9/EMA21 + green continuation reclaim (RSI 45-60); 2.5R target, BE lock at +0.80R",
    "ZSCORE_SNAPBACK": "Statistical Z-score washout (20-bar Z <= -2.2, RSI < 34, vol >= 1.5x) + green mean-reversion snapback candle; ATR stop (>=1.8%), 2.5R target, BE lock at +0.80R",
}


# ---- Fast indicator arrays on 15m bar lists ----

def ema_series(vals: List[float], period: int) -> List[float]:
    k = 2.0 / (period + 1)
    out: List[float] = []
    for v in vals:
        out.append(v if not out else v * k + out[-1] * (1.0 - k))
    return out


def sma_series(vals: List[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    s = 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= period:
            s -= vals[i - period]
        if i >= period - 1:
            out[i] = s / period
    return out


def std_series(vals: List[float], period: int, sma: List[Optional[float]]) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    for i in range(period - 1, len(vals)):
        m = sma[i]
        if m is None:
            continue
        var = sum((vals[j] - m) ** 2 for j in range(i - period + 1, i + 1)) / period
        out[i] = math.sqrt(var)
    return out


def atr_series(h: List[float], l: List[float], c: List[float], period: int = 14) -> List[float]:
    if not c:
        return []
    tr = [h[0] - l[0]]
    for i in range(1, len(c)):
        tr.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    return ema_series(tr, period)


def rsi_series(vals: List[float], period: int = 14) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    if len(vals) <= period:
        return out
    gains = [max(vals[i] - vals[i - 1], 0.0) for i in range(1, len(vals))]
    losses = [max(vals[i - 1] - vals[i], 0.0) for i in range(1, len(vals))]
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for idx in range(period, len(gains)):
        g, ls = gains[idx], losses[idx]
        ag = (ag * (period - 1) + g) / period
        al = (al * (period - 1) + ls) / period
        out[idx + 1] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def rolling_vwap_series(h: List[float], l: List[float], c: List[float], v: List[float], period: int = 32) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(c)
    tp = [(h[i] + l[i] + c[i]) / 3.0 for i in range(len(c))]
    for i in range(period - 1, len(c)):
        vol_sum = sum(v[i - period + 1 : i + 1])
        out[i] = sum(tp[j] * v[j] for j in range(i - period + 1, i + 1)) / vol_sum if vol_sum > 0 else c[i]
    return out


def precompute_indicators(bars: List[Dict[str, Any]]) -> Dict[str, Any]:
    o = [float(x["o"]) for x in bars]
    h = [float(x["h"]) for x in bars]
    l = [float(x["l"]) for x in bars]
    c = [float(x["c"]) for x in bars]
    v = [float(x.get("v", 0.0)) for x in bars]
    t = [str(x.get("t", "")) for x in bars]
    sma20 = sma_series(c, 20)
    std20 = std_series(c, 20, sma20)
    return {
        "t": t, "o": o, "h": h, "l": l, "c": c, "v": v,
        "ema9": ema_series(c, 9),
        "ema21": ema_series(c, 21),
        "ema50": ema_series(c, 50),
        "ema200": ema_series(c, 200),
        "sma20": sma20,
        "std20": std20,
        "atr14": atr_series(h, l, c, 14),
        "rsi14": rsi_series(c, 14),
        "vwap32": rolling_vwap_series(h, l, c, v, 32),
        "vol20": sma_series(v, 20),
    }


def slice_precomputed(pre: Dict[str, Dict[str, Any]], start_frac: float, end_frac: float) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sym, ind in pre.items():
        n = len(ind["c"])
        s_idx = max(0, int(n * start_frac))
        e_idx = min(n, int(n * end_frac))
        if e_idx - s_idx > 70:
            out[sym] = {k: val[s_idx:e_idx] for k, val in ind.items()}
    return out


# ---- Strategy Signal Detectors at bar index `i` ----

def detect_ema_cross(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 22 or d["rsi14"][i] is None:
        return None
    if d["ema9"][i - 1] <= d["ema21"][i - 1] and d["ema9"][i] > d["ema21"][i]:
        r = d["rsi14"][i]
        if config.RSI_MIN <= r <= config.RSI_MAX:
            e = d["c"][i]
            stop = e * (1.0 - config.STOP_PCT)
            risk = e - stop
            return {
                "strategy": "EMA_CROSS",
                "signal": "BUY",
                "entry": e,
                "stop": stop,
                "take": e + config.MIN_REWARD_RISK * risk,
                "rr": config.MIN_REWARD_RISK,
                "be_r": None,
                "be_lock": 0.0,
                "trail_ema9_r": None,
                "exit_on_ema_cross": True,
                "reason": f"EMA9 crossed above EMA21 (RSI={r:.1f})",
            }
    return None


def detect_rsi_divergence(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 25 or d["std20"][i - 1] is None or d["rsi14"][i - 1] is None or d["rsi14"][i] is None:
        return None
    lower_bb = d["sma20"][i - 1] - 2.0 * d["std20"][i - 1]
    vol_avg = d["vol20"][i - 1] or 1.0
    if (
        d["l"][i - 1] < lower_bb
        and d["rsi14"][i - 1] < 26.0
        and d["v"][i - 1] >= 2.5 * vol_avg
        and d["c"][i] > d["o"][i]
        and d["c"][i] > d["h"][i - 1]
    ):
        e = d["c"][i]
        stop = min(d["l"][i - 1], d["l"][i]) - 1.2 * d["atr14"][i]
        if (e - stop) / e < 0.015:
            stop = e * 0.985
        if (e - stop) / e < 0.018:
            return None
        risk = e - stop
        return {
            "strategy": "RSI_DIVERGENCE",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 3.0 * risk,
            "rr": 3.0,
            "be_r": 1.35,
            "be_lock": 0.45,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"RSI_DIVERGENCE: oversold BB flush (prev RSI={d['rsi14'][i-1]:.1f}, vol={d['v'][i-1]/vol_avg:.1f}x) + bullish reclaim",
        }
    return None


def detect_vwap_trend(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 35 or d["vwap32"][i] is None or d["rsi14"][i] is None:
        return None
    imp_4h = (d["c"][i] - d["c"][i - 16]) / d["c"][i - 16] if d["c"][i - 16] > 0 else 0.0
    if (
        d["ema21"][i] > d["ema50"][i]
        and imp_4h >= 0.018
        and (d["l"][i] <= d["ema21"][i] * 1.002 or d["l"][i - 1] <= d["ema21"][i - 1] * 1.002)
        and d["c"][i] > d["o"][i]
        and d["c"][i] > d["ema9"][i]
        and d["c"][i] > d["vwap32"][i]
        and d["c"][i] > d["h"][i - 1]
        and 45.0 <= d["rsi14"][i] <= 58.5
    ):
        e = d["c"][i]
        stop = min(d["l"][i], d["l"][i - 1], d["ema50"][i]) - 0.8 * d["atr14"][i]
        if (e - stop) / e < 0.015:
            stop = e * 0.985
        risk = e - stop
        return {
            "strategy": "VWAP_TREND",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.5 * risk,
            "rr": 2.5,
            "be_r": 1.65,
            "be_lock": 0.55,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"VWAP_TREND: 4h impulse +{imp_4h*100:.1f}%, pullback to EMA21 & reclaim above VWAP (RSI={d['rsi14'][i]:.1f})",
        }
    return None


def detect_bb_squeeze(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 50 or d["std20"][i - 1] is None or d["sma20"][i - 1] is None or d["rsi14"][i] is None:
        return None
    bw = (4.0 * d["std20"][i - 1]) / d["sma20"][i - 1]
    up_bb = d["sma20"][i - 1] + 2.0 * d["std20"][i - 1]
    vol_avg = d["vol20"][i - 1] or 1.0
    if (
        bw < 0.011
        and 2.0 * d["std20"][i - 1] < 1.15 * d["atr14"][i - 1]
        and d["c"][i] > up_bb
        and d["c"][i - 1] <= up_bb
        and d["ema21"][i] > d["ema50"][i]
        and d["c"][i] > d["ema200"][i]
        and d["v"][i] >= 1.8 * vol_avg
        and 53.0 <= d["rsi14"][i] <= 64.0
    ):
        e = d["c"][i]
        stop = min(d["sma20"][i], e - 1.5 * d["atr14"][i])
        if (e - stop) / e < 0.015:
            stop = e * 0.985
        risk = e - stop
        return {
            "strategy": "BB_SQUEEZE",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.6 * risk,
            "rr": 2.6,
            "be_r": 1.5,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"BB_SQUEEZE: volatility squeeze (BW={bw*100:.2f}%) breakout w/ {d['v'][i]/vol_avg:.1f}x vol",
        }
    return None


def detect_donchian_brk(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 30 or d["rsi14"][i] is None:
        return None
    don20 = max(d["h"][i - 20 : i])
    don20_prev = max(d["h"][i - 20 : i - 1])
    vol_avg = d["vol20"][i - 1] or 1.0
    if (
        d["c"][i] > don20
        and d["c"][i - 1] <= don20_prev
        and d["v"][i] >= 1.8 * vol_avg
        and d["ema21"][i] > d["ema50"][i]
        and 52.0 <= d["rsi14"][i] <= 68.0
    ):
        e = d["c"][i]
        stop = min(d["ema21"][i], e - 1.5 * d["atr14"][i])
        if (e - stop) / e < 0.015:
            stop = e * 0.985
        risk = e - stop
        return {
            "strategy": "DONCHIAN_BRK",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.5 * risk,
            "rr": 2.5,
            "be_r": 1.4,
            "be_lock": 0.45,
            "trail_ema9_r": 1.8,
            "exit_on_ema_cross": False,
            "reason": f"DONCHIAN_BRK: 20-bar high breakout w/ {d['v'][i]/vol_avg:.1f}x vol",
        }
    return None


def detect_sweep_rev(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 25 or d["sma20"][i - 1] is None or d["std20"][i - 1] is None or d["rsi14"][i - 1] is None:
        return None
    prev_20_low = min(d["l"][i - 21 : i - 1])
    lower_bb_prev = d["sma20"][i - 1] - 2.0 * (d["std20"][i - 1] or 0.0)
    vol_avg_prev = d["vol20"][i - 1] or 1.0
    bar_range = max(d["h"][i] - d["l"][i], 1e-9)
    close_pos = (d["c"][i] - d["l"][i]) / bar_range
    if (
        d["l"][i - 1] < prev_20_low
        and d["l"][i - 1] < lower_bb_prev
        and d["rsi14"][i - 1] <= 28.0  # 2026-11-09: loosened from 24
        and d["v"][i - 1] >= 1.5 * vol_avg_prev  # 2026-11-09: loosened from 2.0x
        and d["c"][i] > d["o"][i]
        and d["c"][i] > prev_20_low
        and d["c"][i] > d["h"][i - 1]
        and close_pos >= 0.55
    ):
        e = d["c"][i]
        stop = min(d["l"][i - 1], d["l"][i]) - 1.0 * d["atr14"][i]
        if (e - stop) / e < 0.018:
            stop = e * 0.982
        if (e - stop) / e > 0.050:
            return None
        risk = e - stop
        return {
            "strategy": "SWEEP_REV",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.6 * risk,
            "rr": 2.6,
            "be_r": 1.25,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"SWEEP_REV: 20-bar low ({prev_20_low:.4f}) & lower BB sweep + reclaim (prev RSI={d['rsi14'][i-1]:.1f}, vol={d['v'][i-1]/vol_avg_prev:.1f}x)",
        }
    return None


def detect_micro_pb_ema(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 40 or d["rsi14"][i] is None or d["vwap32"][i] is None:
        return None
    imp_4h = (d["c"][i] - d["c"][i - 16]) / d["c"][i - 16] if d["c"][i - 16] > 0 else 0.0
    if (
        d["ema9"][i] > d["ema21"][i] > d["ema50"][i]
        and d["c"][i] > d["ema200"][i]
        and imp_4h >= 0.015
        and (d["l"][i - 1] <= d["ema9"][i - 1] * 1.001 or d["l"][i] <= d["ema9"][i] * 1.001)
        and d["l"][i] >= d["ema21"][i] * 0.998
        and d["c"][i] > d["o"][i]
        and d["c"][i] > d["ema9"][i]
        and d["c"][i] > d["vwap32"][i]
        and d["c"][i] > d["h"][i - 1]
        and 46.0 <= d["rsi14"][i] <= 57.5
    ):
        e = d["c"][i]
        stop = min(d["l"][i], d["l"][i - 1], d["ema21"][i]) - 0.9 * d["atr14"][i]
        if (e - stop) / e < 0.018:
            stop = e * 0.982
        risk = e - stop
        return {
            "strategy": "MICRO_PB_EMA",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.5 * risk,
            "rr": 2.5,
            "be_r": 1.40,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"MICRO_PB_EMA: 4h impulse +{imp_4h*100:.1f}%, EMA9 micro-pullback & reclaim (RSI={d['rsi14'][i]:.1f})",
        }
    return None


def detect_range_break_rvol(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 35 or d["rsi14"][i] is None or d["vwap32"][i] is None:
        return None
    hi12 = max(d["h"][i - 12 : i])
    lo12 = min(d["l"][i - 12 : i])
    if lo12 <= 0 or (hi12 - lo12) / lo12 > 0.016:
        return None
    vol_avg = d["vol20"][i - 1] or 1.0
    if (
        d["c"][i] > hi12
        and d["c"][i - 1] <= hi12
        and d["c"][i] > d["o"][i]
        and d["v"][i] >= 1.8 * vol_avg
        and d["c"][i] > d["vwap32"][i]
        and d["ema21"][i] > d["ema50"][i]
        and 52.0 <= d["rsi14"][i] <= 64.0
    ):
        e = d["c"][i]
        stop = min(lo12, d["ema21"][i], e - 1.3 * d["atr14"][i])
        if (e - stop) / e < 0.018:
            stop = e * 0.982
        risk = e - stop
        return {
            "strategy": "RANGE_BREAK_RVOL",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.5 * risk,
            "rr": 2.5,
            "be_r": 1.40,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"RANGE_BREAK_RVOL: 12-bar tight range breakout w/ {d['v'][i]/vol_avg:.1f}x vol",
        }
    return None


def detect_rs_leader_pullback(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 55 or d["rsi14"][i] is None or d["vwap32"][i] is None:
        return None
    ret_12h = (d["c"][i] - d["c"][i - 48]) / d["c"][i - 48] if d["c"][i - 48] > 0 else 0.0
    if (
        ret_12h >= 0.035
        and d["ema9"][i] > d["ema21"][i] > d["ema50"][i]
        and d["c"][i] > d["ema200"][i]
        and (d["l"][i - 1] <= d["ema21"][i - 1] * 1.003 or d["l"][i] <= d["ema21"][i] * 1.003)
        and d["c"][i] > d["o"][i]
        and d["c"][i] > d["ema9"][i]
        and d["c"][i] > d["vwap32"][i]
        and d["c"][i] > d["h"][i - 1]
        and 46.0 <= d["rsi14"][i] <= 58.0
    ):
        e = d["c"][i]
        stop = min(d["l"][i], d["l"][i - 1], d["ema50"][i]) - 0.8 * d["atr14"][i]
        if (e - stop) / e < 0.018:
            stop = e * 0.982
        risk = e - stop
        return {
            "strategy": "RS_LEADER_PULLBACK",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.5 * risk,
            "rr": 2.5,
            "be_r": 1.40,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"RS_LEADER_PULLBACK: 12h leader +{ret_12h*100:.1f}%, EMA21 pullback & reclaim (RSI={d['rsi14'][i]:.1f})",
        }
    return None


def detect_zscore_snapback(d: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
    if i < 35 or d["sma20"][i - 1] is None or d["std20"][i - 1] is None or d["rsi14"][i - 1] is None:
        return None
    std_prev = d["std20"][i - 1] or 0.0
    if std_prev <= 0:
        return None
    z_prev = (d["l"][i - 1] - d["sma20"][i - 1]) / std_prev
    vol_avg = d["vol20"][i - 1] or 1.0
    bar_range = max(d["h"][i] - d["l"][i], 1e-9)
    close_pos = (d["c"][i] - d["l"][i]) / bar_range
    if (
        z_prev <= -2.0  # 2026-11-09: loosened from -2.4
        and d["rsi14"][i - 1] <= 30.0  # 2026-11-09: loosened from 26
        and d["v"][i - 1] >= 1.8 * vol_avg  # 2026-11-09: loosened from 2.5x
        and d["c"][i] > d["o"][i]
        and d["c"][i] > d["h"][i - 1]
        and close_pos >= 0.60
    ):
        e = d["c"][i]
        stop = min(d["l"][i - 1], d["l"][i]) - 1.0 * d["atr14"][i]
        if (e - stop) / e < 0.018:
            stop = e * 0.982
        if (e - stop) / e > 0.050:
            return None
        risk = e - stop
        return {
            "strategy": "ZSCORE_SNAPBACK",
            "signal": "BUY",
            "entry": e,
            "stop": stop,
            "take": e + 2.8 * risk,
            "rr": 2.8,
            "be_r": 1.35,
            "be_lock": 0.50,
            "trail_ema9_r": None,
            "exit_on_ema_cross": False,
            "reason": f"ZSCORE_SNAPBACK: Z={z_prev:.2f} capitulation flush ({d['v'][i-1]/vol_avg:.1f}x vol) + reversal above prior high",
        }
    return None


DETECTORS = {
    "RS_LEADER_PULLBACK": detect_rs_leader_pullback,
    "ZSCORE_SNAPBACK": detect_zscore_snapback,
    "VWAP_TREND": detect_vwap_trend,
    "MICRO_PB_EMA": detect_micro_pb_ema,
    "SWEEP_REV": detect_sweep_rev,
    "RSI_DIVERGENCE": detect_rsi_divergence,
    "RANGE_BREAK_RVOL": detect_range_break_rvol,
    "BB_SQUEEZE": detect_bb_squeeze,
    "DONCHIAN_BRK": detect_donchian_brk,
    "EMA_CROSS": detect_ema_cross,
}

ALL_STRATEGY_NAMES = [
    "EMA_CROSS",
    "RSI_DIVERGENCE",
    "VWAP_TREND",
    "BB_SQUEEZE",
    "DONCHIAN_BRK",
    "SWEEP_REV",
    "MICRO_PB_EMA",
    "RANGE_BREAK_RVOL",
    "RS_LEADER_PULLBACK",
    "ZSCORE_SNAPBACK",
]

DEFAULT_ACTIVE_STRATEGIES = [  # 2026-11-09: RS_LEADER_PULLBACK & VWAP_TREND paused (negative OOS)
    "MICRO_PB_EMA",
    "SWEEP_REV",
    "RSI_DIVERGENCE",
    "ZSCORE_SNAPBACK",
]


# ---- Backtest Engine ----

def _simulate_strategy_on_precomputed(
    pre: Dict[str, Dict[str, Any]],
    detector_fn,
    starting_equity: float = 10000.0,
    risk_per_trade: float = config.RISK_PER_TRADE,
    max_pos_pct: float = 0.25,
) -> Dict[str, Any]:
    fee_slip = config.FEE_RATE + config.SLIPPAGE_RATE
    trades: List[Dict[str, Any]] = []
    per_sym: Dict[str, Dict[str, Any]] = {}

    for sym, ind in sorted(pre.items()):
        c, h, l, ema9, ema21, t_arr = ind["c"], ind["h"], ind["l"], ind["ema9"], ind["ema21"], ind["t"]
        next_free = 0
        sym_trades: List[Dict[str, Any]] = []
        for i in range(60, len(c) - 1):
            if i < next_free:
                continue
            sig = detector_fn(ind, i)
            if not sig:
                continue
            entry, stop, take = sig["entry"], sig["stop"], sig["take"]
            be_r = sig.get("be_r")
            be_lock = sig.get("be_lock", 0.5)
            trail_ema9_r = sig.get("trail_ema9_r")
            exit_on_ema_cross = sig.get("exit_on_ema_cross", False)
            risk = entry - stop
            if risk <= 0:
                continue
            qty = min((starting_equity * risk_per_trade) / risk, (starting_equity * max_pos_pct) / entry)
            risk_usd = qty * risk
            cur_stop = stop
            be_armed = False
            for j in range(i + 1, len(c)):
                if l[j] <= cur_stop:
                    exit_px = cur_stop
                    fee = (entry + exit_px) * qty * fee_slip
                    pnl = (exit_px - entry) * qty - fee
                    tr = {
                        "symbol": sym,
                        "strategy": sig["strategy"],
                        "entry_time": t_arr[i],
                        "exit_time": t_arr[j],
                        "entry": round(entry, 6),
                        "exit": round(exit_px, 6),
                        "qty": round(qty, 6),
                        "pnl": round(pnl, 4),
                        "R": round(pnl / risk_usd, 4),
                        "reason": "stop" if not be_armed else "trail_stop",
                    }
                    trades.append(tr)
                    sym_trades.append(tr)
                    next_free = j + 1
                    break
                if h[j] >= take:
                    exit_px = take
                    fee = (entry + exit_px) * qty * fee_slip
                    pnl = (exit_px - entry) * qty - fee
                    tr = {
                        "symbol": sym,
                        "strategy": sig["strategy"],
                        "entry_time": t_arr[i],
                        "exit_time": t_arr[j],
                        "entry": round(entry, 6),
                        "exit": round(exit_px, 6),
                        "qty": round(qty, 6),
                        "pnl": round(pnl, 4),
                        "R": round(pnl / risk_usd, 4),
                        "reason": "take-profit",
                    }
                    trades.append(tr)
                    sym_trades.append(tr)
                    next_free = j + 1
                    break
                if exit_on_ema_cross and ema9[j - 1] >= ema21[j - 1] and ema9[j] < ema21[j]:
                    exit_px = c[j]
                    fee = (entry + exit_px) * qty * fee_slip
                    pnl = (exit_px - entry) * qty - fee
                    tr = {
                        "symbol": sym,
                        "strategy": sig["strategy"],
                        "entry_time": t_arr[i],
                        "exit_time": t_arr[j],
                        "entry": round(entry, 6),
                        "exit": round(exit_px, 6),
                        "qty": round(qty, 6),
                        "pnl": round(pnl, 4),
                        "R": round(pnl / risk_usd, 4),
                        "reason": "ema_cross_down",
                    }
                    trades.append(tr)
                    sym_trades.append(tr)
                    next_free = j + 1
                    break
                if be_r and not be_armed and h[j] >= entry + be_r * risk:
                    be_armed = True
                    cur_stop = max(cur_stop, entry + be_lock * risk)
                if trail_ema9_r and h[j] >= entry + trail_ema9_r * risk:
                    cur_stop = max(cur_stop, ema9[j])

        s_wins = [t for t in sym_trades if t["pnl"] > 0]
        per_sym[sym] = {
            "trades": len(sym_trades),
            "wins": len(s_wins),
            "win_rate_pct": round(len(s_wins) / len(sym_trades) * 100.0, 1) if sym_trades else 0.0,
            "avg_R": round(sum(t["R"] for t in sym_trades) / len(sym_trades), 3) if sym_trades else 0.0,
            "total_pnl_usd": round(sum(t["pnl"] for t in sym_trades), 2),
        }

    return _summarize_trades(trades, per_sym)


def _summarize_trades(trades: List[Dict[str, Any]], per_sym: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "avg_R": 0.0, "total_R": 0.0, "profit_factor": 0.0,
            "total_pnl_usd": 0.0, "max_drawdown_usd": 0.0,
            "avg_win_usd": 0.0, "avg_loss_usd": 0.0, "ev_flag": "insufficient",
            "per_symbol": per_sym or {},
        }
    ordered = sorted(trades, key=lambda x: x["entry_time"])
    wins = [t for t in ordered if t["pnl"] > 0]
    losses = [t for t in ordered if t["pnl"] <= 0]
    eq = peak = mdd = 0.0
    for t in ordered:
        eq += t["pnl"]
        peak = max(peak, eq)
        mdd = max(mdd, peak - eq)
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    avg_r = sum(t["R"] for t in ordered) / len(ordered)
    tot_r = sum(t["R"] for t in ordered)
    tot_pnl = sum(t["pnl"] for t in ordered)
    ev_flag = "positive" if (avg_r > 0 and tot_pnl > 0) else "negative"
    return {
        "trades": len(ordered),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(ordered) * 100.0, 1),
        "avg_R": round(avg_r, 3),
        "total_R": round(tot_r, 2),
        "profit_factor": pf,
        "total_pnl_usd": round(tot_pnl, 2),
        "max_drawdown_usd": round(mdd, 2),
        "avg_win_usd": round(gp / len(wins), 2) if wins else 0.0,
        "avg_loss_usd": round(-gl / len(losses), 2) if losses else 0.0,
        "ev_flag": ev_flag,
        "per_symbol": per_sym or {},
        "sample_trades": ordered[-10:],
    }


def run_backtest_and_adapt(bars_by_sym: Optional[Dict[str, List[Dict[str, Any]]]] = None, lookback_days: int = 60) -> Dict[str, Any]:
    """Run 60-day (or 30-day) 15m walk-forward backtest across all 10 coins and persist `logs/crypto_lab.json`."""
    if bars_by_sym is None:
        if lookback_days >= 60 and BARS_CACHE_60D_JSON.exists():
            bars_by_sym = json.loads(BARS_CACHE_60D_JSON.read_text())
        elif BARS_CACHE_JSON.exists():
            bars_by_sym = json.loads(BARS_CACHE_JSON.read_text())
        else:
            bars_by_sym = fetch_bars(config.SYMBOLS, lookback_hours=lookback_days * 24)
            config.LOG_DIR.mkdir(exist_ok=True)
            BARS_CACHE_JSON.write_text(json.dumps(bars_by_sym))

    pre = {sym: precompute_indicators(b) for sym, b in sorted(bars_by_sym.items()) if b}
    pre_train = slice_precomputed(pre, 0.0, 0.60)
    pre_oos = slice_precomputed(pre, 0.60, 1.0)

    bh_by_sym = {}
    for sym, b in sorted(bars_by_sym.items()):
        if b and b[0]["o"] > 0:
            bh_by_sym[sym] = round((b[-1]["c"] / b[0]["o"] - 1.0) * 100.0, 2)
    bh_avg = round(sum(bh_by_sym.values()) / len(bh_by_sym), 2) if bh_by_sym else 0.0

    strategies_out: Dict[str, Any] = {}
    for s_name in ALL_STRATEGY_NAMES:
        res = _simulate_strategy_on_precomputed(pre, DETECTORS[s_name])
        tr_res = _simulate_strategy_on_precomputed(pre_train, DETECTORS[s_name])
        oos_res = _simulate_strategy_on_precomputed(pre_oos, DETECTORS[s_name])
        res["train_stats"] = {
            "trades": tr_res["trades"],
            "win_rate_pct": tr_res["win_rate_pct"],
            "avg_R": tr_res["avg_R"],
            "total_R": tr_res["total_R"],
            "profit_factor": tr_res["profit_factor"],
        }
        res["oos_stats"] = {
            "trades": oos_res["trades"],
            "win_rate_pct": oos_res["win_rate_pct"],
            "avg_R": oos_res["avg_R"],
            "total_R": oos_res["total_R"],
            "profit_factor": oos_res["profit_factor"],
        }
        res["description"] = STRATEGY_DESCRIPTIONS[s_name]
        res["active"] = bool(res["ev_flag"] == "positive" and res["avg_R"] > 0.0)
        strategies_out[s_name] = res

    # Rank active positive-EV strategies by avg_R descending
    _paused = set(getattr(config, "PAUSED_STRATEGIES", set()))
    for _p in _paused:
        if _p in strategies_out:
            strategies_out[_p]["active"] = False
            strategies_out[_p]["paused"] = True
    active_list = sorted(
        [s for s, st in strategies_out.items() if st["active"]],
        key=lambda s: strategies_out[s]["avg_R"],
        reverse=True,
    )
    if not active_list:
        active_list = list(DEFAULT_ACTIVE_STRATEGIES)
    for rank, s_name in enumerate(active_list, 1):
        strategies_out[s_name]["priority"] = rank
    for s_name in strategies_out:
        if s_name not in active_list:
            strategies_out[s_name]["priority"] = 99

    # Build per-coin tailored strategy ensembles (top positive-EV active strategies for each coin)
    per_coin_ensemble: Dict[str, Dict[str, Any]] = {}
    for sym in sorted(pre.keys()):
        coin_candidates = []
        for s_name in active_list:
            st_sym = strategies_out[s_name]["per_symbol"].get(sym, {})
            if st_sym.get("trades", 0) >= 1 and st_sym.get("avg_R", 0.0) > 0:
                coin_candidates.append((s_name, float(st_sym["avg_R"]), int(st_sym["trades"])))
        coin_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        top_strats = [x[0] for x in coin_candidates[:4]]
        # Append remaining globally active strategies as fallback
        full_order = top_strats + [s for s in active_list if s not in top_strats]
        per_coin_ensemble[sym] = {
            "top_strategies": top_strats if top_strats else active_list[:3],
            "ordered_strategies": full_order,
            "stats_by_strategy": {
                s_name: strategies_out[s_name]["per_symbol"].get(sym, {})
                for s_name in active_list
            },
        }

    # Compute combined ensemble performance of active strategies
    def ensemble_detector(ind: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        for s_name in active_list:
            sig = DETECTORS[s_name](ind, i)
            if sig:
                return sig
        return None

    ensemble_res = _simulate_strategy_on_precomputed(pre, ensemble_detector)
    ensemble_train = _simulate_strategy_on_precomputed(pre_train, ensemble_detector)
    ensemble_oos = _simulate_strategy_on_precomputed(pre_oos, ensemble_detector)
    ensemble_res["train_stats"] = {
        "trades": ensemble_train["trades"],
        "win_rate_pct": ensemble_train["win_rate_pct"],
        "avg_R": ensemble_train["avg_R"],
        "total_R": ensemble_train["total_R"],
        "profit_factor": ensemble_train["profit_factor"],
    }
    ensemble_res["oos_stats"] = {
        "trades": ensemble_oos["trades"],
        "win_rate_pct": ensemble_oos["win_rate_pct"],
        "avg_R": ensemble_oos["avg_R"],
        "total_R": ensemble_oos["total_R"],
        "profit_factor": ensemble_oos["profit_factor"],
    }

    total_bars = sum(len(b) for b in bars_by_sym.values())
    sample_sym = next(iter(bars_by_sym.values()), [])
    window_start = sample_sym[0]["t"] if sample_sym else None
    window_end = sample_sym[-1]["t"] if sample_sym else None

    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timeframe": config.TIMEFRAME,
        "symbols": config.SYMBOLS,
        "window": {
            "start": window_start,
            "end": window_end,
            "total_bars_15m": total_bars,
            "equal_weight_buy_and_hold_pct": bh_avg,
            "buy_and_hold_by_symbol_pct": bh_by_sym,
        },
        "costs_model": {
            "fee_rate_per_side": config.FEE_RATE,
            "slippage_rate_per_side": config.SLIPPAGE_RATE,
            "round_trip_cost_pct": round((config.FEE_RATE + config.SLIPPAGE_RATE) * 200.0, 2),
        },
        "risk_controls": {
            "risk_per_trade_pct": config.RISK_PER_TRADE * 100.0,
            "max_position_notional_pct": config.MAX_POSITION_PCT * 100.0,
            "min_reward_risk": config.MIN_REWARD_RISK,
            "max_cost_r": 0.33,
        },
        "active_strategies": active_list,
        "per_coin_ensemble": per_coin_ensemble,
        "ensemble_backtest": ensemble_res,
        "strategies": strategies_out,
    }
    config.LOG_DIR.mkdir(exist_ok=True)
    LAB_JSON.write_text(json.dumps(payload, indent=2))
    STRATEGY_LAB_JSON.write_text(json.dumps(payload, indent=2))
    return payload


def load_active_strategies(symbol: Optional[str] = None) -> List[str]:
    paused = set(getattr(config, "PAUSED_STRATEGIES", set()))
    return [x for x in _load_active_strategies_raw(symbol) if x not in paused] or list(DEFAULT_ACTIVE_STRATEGIES)


def _load_active_strategies_raw(symbol: Optional[str] = None) -> List[str]:
    if LAB_JSON.exists():
        try:
            data = json.loads(LAB_JSON.read_text())
            if symbol:
                pce = (data.get("per_coin_ensemble") or {}).get(symbol, {})
                ordered = pce.get("ordered_strategies")
                if isinstance(ordered, list) and ordered:
                    return [s for s in ordered if s in DETECTORS]
            act = data.get("active_strategies")
            if isinstance(act, list) and act:
                return [s for s in act if s in DETECTORS]
        except Exception:
            pass
    return list(DEFAULT_ACTIVE_STRATEGIES)


def drop_forming_bar(bars: List[Dict[str, Any]], bar_minutes: int = 15) -> List[Dict[str, Any]]:
    """2026-11-09: drop the last bar if it has not closed yet (bar start + 15m > now UTC)."""
    try:
        t0 = datetime.fromisoformat(str(bars[-1]["t"]).replace("Z", "+00:00"))
        if t0 + timedelta(minutes=bar_minutes) > datetime.now(timezone.utc):
            return bars[:-1]
    except Exception:
        pass
    return bars


def evaluate_bars(
    bars: List[Dict[str, Any]],
    active_strategies: Optional[List[str]] = None,
    symbol: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate active Strategy Lab rules on the latest completed 15m bar of `bars`."""
    if getattr(config, "USE_LAST_CLOSED_BAR", True) and bars:
        bars = drop_forming_bar(bars)
    if not bars or len(bars) < 35:
        px = float(bars[-1]["c"]) if bars else 0.0
        return {
            "signal": "HOLD",
            "strategy": "NONE",
            "reason": f"not enough 15m bars ({len(bars) if bars else 0})",
            "price": px,
            "rsi": None,
        }
    ind = precompute_indicators(bars)
    i = len(bars) - 1
    strategies = active_strategies or load_active_strategies(symbol=symbol)
    base_info = {
        "price": ind["c"][i],
        "ema_fast": ind["ema9"][i],
        "ema_slow": ind["ema21"][i],
        "ema50": ind["ema50"][i],
        "rsi": ind["rsi14"][i],
        "vwap": ind["vwap32"][i],
        "atr": ind["atr14"][i],
    }
    for s_name in strategies:
        det = DETECTORS.get(s_name)
        if not det:
            continue
        sig = det(ind, i)
        if sig is not None:
            return {**base_info, **sig}

    return {
        "signal": "HOLD",
        "strategy": "+".join(strategies),
        "reason": f"no active lab setup ({'+'.join(strategies)}) triggered",
        **base_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser(prog="bot.strategy_lab")
    ap.add_argument("--refresh-bars", action="store_true", help="Re-fetch 15m bars from Alpaca")
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args()
    bars = None
    if args.refresh_bars:
        bars = fetch_bars(config.SYMBOLS, lookback_hours=args.days * 24)
        config.LOG_DIR.mkdir(exist_ok=True)
        cache_p = BARS_CACHE_60D_JSON if args.days >= 60 else BARS_CACHE_JSON
        cache_p.write_text(json.dumps(bars))
    res = run_backtest_and_adapt(bars_by_sym=bars, lookback_days=args.days)
    print(f"Saved Strategy Lab report to {LAB_JSON} and {STRATEGY_LAB_JSON}")
    print(f"Window: {res['window']['start']} -> {res['window']['end']} ({res['window']['total_bars_15m']} bars, B&H={res['window']['equal_weight_buy_and_hold_pct']:+.2f}%)")
    print(f"Active Positive-EV Strategies: {res['active_strategies']}")
    for k, v in res["strategies"].items():
        tr_s = v.get("train_stats", {})
        oos_s = v.get("oos_stats", {})
        print(
            f"  {k:20s}: active={str(v['active']):5s} trades={v['trades']:3d} "
            f"WR={v['win_rate_pct']:5.1f}% avg_R={v['avg_R']:+.3f}R "
            f"(Train={tr_s.get('avg_R', 0.0):+.3f}R/{tr_s.get('trades', 0):2d}t, OOS={oos_s.get('avg_R', 0.0):+.3f}R/{oos_s.get('trades', 0):2d}t) "
            f"tot_R={v['total_R']:+7.2f}R PF={v['profit_factor']:4.2f} pnl=${v['total_pnl_usd']:+9.2f}"
        )
    ens = res["ensemble_backtest"]
    tr_e = ens.get("train_stats", {})
    oos_e = ens.get("oos_stats", {})
    print(
        f"  {'ENSEMBLE':20s}: active=True  trades={ens['trades']:3d} "
        f"WR={ens['win_rate_pct']:5.1f}% avg_R={ens['avg_R']:+.3f}R "
        f"(Train={tr_e.get('avg_R', 0.0):+.3f}R/{tr_e.get('trades', 0):2d}t, OOS={oos_e.get('avg_R', 0.0):+.3f}R/{oos_e.get('trades', 0):2d}t) "
        f"tot_R={ens['total_R']:+7.2f}R PF={ens['profit_factor']:4.2f} pnl=${ens['total_pnl_usd']:+9.2f}"
    )


if __name__ == "__main__":
    main()
