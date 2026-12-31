# Strategy Lab Adaptive Summary (2026-10-27T22:22:40)

## 1. Backtest Performance (6386 RTH Sessions, 113 Symbols, 60-Day Walk-Forward Net of Realistic Spreads)
| Strategy | Role | Trades | Win Rate | Avg R (Net) | Total R | Max DD (R) | Profit Factor | EV Flag |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **ORB** | Baseline | 1085 | 36.9% | -0.213R | -230.85R | -231.02R | 0.64 | negative |
| **BRK** | Baseline | 507 | 30.2% | -0.369R | -187.23R | -186.30R | 0.50 | negative |
| **HTF** | Lab #1 | 35 | 42.9% | +0.285R | +9.96R | -3.73R | 2.27 | positive |
| **POWER_HOUR_HOD** | Lab #2 | 25 | 52.0% | +0.216R | +5.41R | -2.98R | 1.71 | positive |
| **AFT_2ND_LEG** | Lab #3 | 44 | 36.4% | +0.182R | +8.02R | -2.91R | 1.70 | positive |
| **FPB** | Lab #4 | 77 | 46.8% | +0.173R | +13.32R | -3.95R | 1.37 | positive |
| **BIG_GAINER_FLAG** | Lab #5 | 53 | 41.5% | +0.146R | +7.75R | -4.13R | 1.43 | positive |
| **ODP** | Lab #6 | 57 | 42.1% | +0.119R | +6.77R | -5.40R | 1.31 | positive |
| **EMA9_SURF** | Lab #7 | 25 | 36.0% | +0.107R | +2.68R | -3.57R | 1.27 | positive |
| **HOD_COIL** | Lab #8 | 54 | 40.7% | +0.102R | +5.48R | -5.97R | 1.25 | positive |
| **ORB_TRL** | Lab #9 | 86 | 39.5% | +0.098R | +8.40R | -7.87R | 1.23 | positive |
| **VWAP_SPRING** | Lab #10 | 25 | 36.0% | +0.072R | +1.81R | -3.45R | 1.25 | positive |
| **VWP** | Lab #11 | 164 | 19.5% | -0.325R | -53.26R | -58.18R | 0.50 | negative |
| **PMH_BREAK_HOLD** | Lab #12 | 13 | 7.7% | -0.731R | -9.50R | -8.86R | 0.10 | negative |

## 2. Live Paper & Scorecard Diagnostics
- **ORB Live Paper**: 5 closed trades (-4.88R, $-2.95), open: []
- **BRK Live Paper**: 4 closed trades (+0.26R, $+0.10), open: []
- **ORB_TRL Live Paper**: open: []
- **Scorecard Pre-Market Ideas**: 16 closed trades (-0.96R total, -0.060R avg)

## 3. Adaptive Rules Written to `strategy_lab.json`
- Post-9:40 AM ET whipsaw filter: pre-market scorecard ideas and FPB setups wait until >=09:40 ET after 9:30-9:35 stop-outs (ZURA -1.17R, SRTM -1.18R, DELL/AMT/AXP opening-bar stop-outs).
- Adaptive trailing on ORB_TRL: after YMAT hit +6.42R MFE ($3.79) then round-tripped to a -1.25R stop under EOD hold, ORB_TRL arms BE stop at +1.5R, sells 50% at +2.0R, and trails under 5m 9EMA.
- Dilution & spread gates: SRTM (-1.18R on 8-K 3.02 dilution) is auto-blocked by dilution.check != high and spread cap (1.5% < $5, 0.5% >= $5).
- Big-gainer VWAP reclaim (VWP) & HOD_COIL volatility contraction capture secondary waves on intraday movers without chasing extended 1st-bar spikes.
- 2026-10-27 stale-alert fix: the 5 alerts filled within 1-9 min of firing (GRAL, VSH, DYN, WSC +2R targets; ELVN +0.41R) were +8.4R on real 1m bars, but tier MOM entries came at 13:09 (2+ hours late, $0.15-0.47 above trigger) and netted about -0.55R. MOM now only enters within 30 min of trigger and at most 0.35R above it; 60d test of taking the same breakout 60 min late was -0.27R/trade.
- 2026-10-27 late-day gate: AEYE 14:49 (-1.06R) and BTG 15:09 (-0.25R) lost; no new MOM entries after 14:30, no tier entries after 14:45, BIG_GAINER_FLAG window cut to 14:00.
- 2026-10-27 give-back: WSC reached +0.95R MFE and closed -0.03R, DYN +1.44R then -0.12R; MOM takes 50% at +1.0R and moves rest to breakeven.
- 2026-10-27 options: SOFI 17C (0.41 delta, 10 DTE) bled -27% over 3 hours with no underlying progress; require delta >=0.45 and exit if underlying hasn't made +0.5R within 60 min.
- 2026-10-27 EARLY_MOM_HOD (systematic version of the early-momentum alert) backtested negative after costs on 60d (-0.21R base, best variant -0.14R); not promoted. MOM stays alert-driven paper only, no size increase.
- Oct 27 EOD Adaptation #1 (Retire Legacy ORB): ORB triggered on sub-$1 NEXR ($0.6531) at 09:46 ET and stopped at $0.6352 (-1.77R). Legacy ORB and MOM/ORP afternoon chasers are retired; all active books enforce min_price >= $4.25 and JEV gate.
- Oct 27 EOD Adaptation #2 (Afternoon Re-Entry & Time-of-Day Discipline): NOK won +0.49R on Monday then gave back -0.50R on a Tuesday afternoon MOM re-entry; ELVN (-0.51R), BTG (-0.25R), DYN (-0.12R), and WSC (-0.03R) bled in afternoon chop. Enforced max 1 trade per ticker per day, no new entries after 15:15 ET, and afternoon entries restricted to AFT_2ND_LEG / POWER_HOUR_HOD with RVOL >= 2.0x above VWAP & 9EMA > 20EMA.
- Oct 27 EOD Adaptation #3 (Paper Options Delta & 60m Time-Stop): NOK $8C (delta 0.34, OTM) and SOFI $30C lost -11.8% (-$8.00) to theta/IV crush when underlying stalled. Enforced minimum delta >= 0.45 (ATM/slight-ITM) and a 60-minute time-stop if underlying has not reached +0.5R.
- Oct 28 Live Promotion (ODP -> MCP [REDACTED ACCOUNT]): ODP won +1.432R on USAR on Oct 27 (+$0.74 on $30, +$2.59 on $100, +$5.55 on $200, +$14.06 on $500) and passed 60d walk-forward (+0.119R avg_R, Train +0.148R / OOS +0.050R, PF 1.31). Promoted ODP to mode='live' for Robinhood account REDACTED ([REDACTED ACCOUNT]) scaled to 2% risk of actual cash balance, max 1 live position, while keeping the other 9 active books in mode='paper'.

## 2026-11-09 Adaptation (research_2026-11-09.md, Rahul approved, applied 09:32–09:45 ET)
- **No live books.** The research found ODP at -0.30R/trade (n=100, PF 0.47) on an unbiased gapper universe, and 0 of 288 variants were positive in both halves. ODP is demoted from live to paper, in log-only mode: signals go to lab_daily/paper_log_only_signals.csv and no tier positions are opened. [REDACTED ACCOUNT] stays in cash. `LIVE_TRADING_ENABLED = False` in lib/strategy_lab.py: `live_eligible` is always False, `promote_book` raises an error, and load_lab_config coerces any live book back to paper. Re-enabling needs Rahul's explicit approval, after a strategy shows ≥60 realistic-universe trades at ≥ +0.10R in both halves.
- **Paused:** BIG_GAINER_FLAG, FPB, ORB_TRL, VWAP_SPRING, EMA9_SURF, AFT_2ND_LEG, MOM. These flags survive the nightly run_adapt.
- **Watch-only at half size (1% risk):** HOD_COIL, HTF, POWER_HOUR_HOD.
- **Stock entry rules (all books):**
  - Skip an entry more than 0.15R past the trigger.
  - Stop must be ≥2% of price (it is widened if tighter).
  - No new longs after 12:00 ET (POWER_HOUR_HOD is exempt).
  - The 20-minute stagnation scratch is removed. The 40m time stop, 14:45 cutoff and 15:50 EOD stay.
- **New paper-only books at 1% risk** (lib/gap_books.py, logged to tier_trades.csv as GAP_FADE_SHORT_{100,200,500} and EARNINGS_GAP_LONG_*):
  - GAP_FADE_SHORT: gap ≥4%, top-5 by 15-minute RVOL, sell-stop at OR15 low, stop at OR15 high, 2R target or 15:50 exit, entries 09:45–12:00. Research result: +0.12R, PF 1.5.
  - EARNINGS_GAP_LONG: earnings gap ≥4%, buy-stop at OR15 high, stop at OR15 low, 2R target or 15:50 exit, entries 09:45–11:00. Research result: +0.03R, PF 1.12, marginal.
- **Crypto (paper only):**
  - Signals use the last closed 15m bar, with 96h of history loaded.
  - Limit entry at the signal-bar close with no chasing; fees assume 0.15% maker.
  - RS_LEADER_PULLBACK and VWAP_TREND are paused.
  - SWEEP_REV loosened to RSI ≤28 and prior-bar volume ≥1.5x.
  - ZSCORE_SNAPBACK loosened to z ≤ -2.0, RSI ≤30 and volume ≥1.8x.
  - Research: the proposed 4-strategy set came out +0.133R OOS (+0.228R with maker fees), against -0.045R for the old ensemble.
- **Paper options:**
  - Delta 0.50–0.60, DTE ≥14, spread ≤5%.
  - Premium at risk ≤2% of the book; otherwise use a debit spread or skip.
  - Enter within 15 minutes of the trigger.
  - No buys within 3 days before earnings.
  - Paused or log-only books (including ODP) never trigger options.
