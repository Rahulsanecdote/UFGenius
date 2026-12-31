# Candlestick / small-cap setup backtest — 2026-10-21
Universe: same 136 symbols (median price $0.50-$10) from scan journals/trades, yfinance 5m RTH, 2026-07-29..2026-10-21 (59 sessions).
IS/OOS split at 2026-09-10. Costs: per side max($0.005, 0.15%) + 0.05% slippage. First trade per symbol per day.
Entry next bar open (market) or buy-stop fill at max(level, open). Stop hit on same bar as target counts as the stop. Code: lib/patterns.py, lib/pbt.py; tests tests/test_patterns.py.
Variants: f90 = setup only in first 90 min; rvol3 = cumulative RVOL>=3 at signal; gap5 = gap>=5%; wide4 = stop at least 4% below entry.
Full table: bt_patterns_5m_SUMMARY.csv (1m, last ~5 sessions: bt_patterns_1m_SUMMARY.csv). Per-trade: bt_patterns_{5m|1m}_<setup>_<mode>_<variant>.csv

Key rows (avg R after costs, se = standard error):
| setup | variant | n | win% | avgR (se) | maxDD R | OOS avgR (n) | $30 P&L |
|---|---|---|---|---|---|---|---|
| hod_breakout (current) | base | 1933 | 30.7 | -0.42 (.02) | -806 | -0.39 (1015) | -244 |
| hod_breakout | f90_rvol3_wide4 | 84 | 40.5 | -0.07 (.09) | -8.5 | +0.01 (45) | -3.10 |
| orb5 long, EOD exit | base (10% ATR stop) | 2041 | 9.2 | -0.91 (.03) | -1851 | -0.93 | -365 |
| orb5 long, EOD exit | f90_rvol3_wide4 | 765 | 36.6 | -0.06 (.04) | -65 | +0.00 (388) | -18.23 |
| orb5 long, EOD exit | base_wide4 | 2041 | 37.3 | -0.10 (.02) | -214 | -0.06 | -88 |
| bull_flag | f90_rvol3_wide4 | 18 | 55.6 | +0.04 (.22) | -3.8 | -0.06 (7) | +0.94 |
| vwap_reclaim | base | 3230 | 31.3 | -0.41 (.02) | -1331 | -0.44 | -428 |
| hammer/engulf @VWAP | base_wide4 | 1672 | 38.9 | -0.08 (.01) | -148 | -0.10 | -60 |
| red_to_green | f90_rvol3_wide4 | 7 | 42.9 | +0.20 (.34) | -1.3 | +0.56 (4) | +0.73 |

Verdict: no setup shows a statistically positive after-cost edge. Tight (pattern-bar) stops lose 0.3-0.9R purely to spread+slippage.
Wider >=4% stops push every setup toward ~0R (costs shrink relative to R); RVOL>=3 / first-90-min helps a little; gap>=5% leaves too few trades in this universe.
1m bars were not better than 5m (most setups worse; more noise triggers). Last-week ORB-wide4 was positive at both resolutions (+0.05..+0.18R) but 60-day says ~0 -> regime noise.
Caveats: hindsight-selected universe (names that later appeared in scans), yfinance bars (no quotes/real spread), 59 sessions only, long-only.
