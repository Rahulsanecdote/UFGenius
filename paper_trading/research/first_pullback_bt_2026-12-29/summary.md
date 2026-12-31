# First-pullback long on runner alerts: backtest (research only)

Prepared Dec 29, 2026 for Rahul. This was research only. No trading rules, routines, or configs were changed, and no orders were placed. LIVE_TRADING_ENABLED is still False.

## Verdict: not promising as specified. The one mildly positive variant is inconclusive.

- **Base setup** (3% pullback, no VWAP filter, managed exit of half at +2R, breakeven, then a trail under the prior 5-minute low): 216 trades on completed sessions from Dec 1 to Dec 28. Before costs it averaged **+0.019R** per trade (+4.07R total). After slippage it averaged **-0.098R** (-21.14R total), with a 36.1% win rate and a max drawdown of -36.46R.
- **Best variant** (3% pullback, no VWAP filter, fixed +1R target): after costs it averaged **+0.059R** per trade (+12.64R total) with a 55.1% win rate. That is only about 0.9 standard errors above zero. It was +0.133R per trade before Dec 14 and -0.002R from Dec 14 on. It lost money on sub-$1 names (-0.180R per trade, 77 trades).
- Across all 12 variants, net average R ranged from -0.188R to +0.059R. Only the two fixed-1R variants without the VWAP filter were positive after costs, and both were only slightly positive. Before costs, 7 of 12 variants were positive, all by small amounts. Costs of roughly 0.05–0.12R per trade are what turn most of them negative.
- The VWAP filter cut the trade count about in half (216 to 119) and made results worse in every pairing.
- Price bucket, base setup after costs: under $1 averaged -0.222R (77 trades), $1–5 averaged -0.126R (107), and over $5 averaged +0.294R (32). The over-$5 result leans on ELRY on Dec 7 (+5.80R). Without ELRY, the base setup averages -0.125R.
- Entry time, base setup after costs: entries before 10:30 averaged -0.151R (96 trades), and entries after 10:30 averaged -0.055R (120).
- Stability: the base setup averaged +0.037R before Dec 14 and -0.208R from Dec 14 on.
- Sample size: about 4 weeks and 216 trades sounds like a lot, but the trades are noisy (standard deviation about 1.3R). The confidence interval on the base average runs from roughly -0.28R to +0.08R. Nothing here shows a reliable edge.
- Dec 29 so far (partial session, left out of the stats): SEED entered at 09:48 and stopped out (-1.08R). SNTI entered at 09:50 and stopped out under the managed exit (-1.07R), but hit +1R under the fixed-1R exit (+0.92R).

## Comparison with the ORP paper trades
ORP trades are copied across the $100, $200, and $500 tier books, so each idea is counted once per tier.
- Since Dec 15, the $500 book had 4 ORP trades, all losers or scratches: MRNA -1.07R, OXY -0.09R, MP -0.35R, MSTR -0.07R. That is -1.58R and -$14.04 in total. The $200 book had 3 of those trades (-0.51R, -$0.91), and the $100 book had 1 (OXY, -0.01R).
- Over ORP's full history from Oct 27, the $500 book had 11 closed ORP trades totaling -3.15R (-$25.22). The $200 book had 8 totaling -2.30R, and the $100 book had 4 totaling -1.02R.
- The first-pullback base setup lost less per trade than ORP has recently (-0.10R vs about -0.40R per ORP trade in the $500 book since Dec 15). But ORP has only 4 ideas in that stretch, and the first-pullback setup still lost money after costs. It is not a demonstrated improvement.

## Caveats
- Universe: I included every runner the scanners flagged, including names that appear only in the scanner's alert_out files and not in the delivered lists. 7 verified names were scanner-only, and 4 of them produced trades. Limiting to delivered names barely changes the result: the base setup averages -0.080R over 212 trades, and fixed-1R averages +0.070R.
- Prior close: Yahoo daily history is adjusted for later reverse splits, while the 1-minute bars are as-traded. Where the two differed, the prior close was rescaled to the as-traded basis. Each adjustment is noted in universe_verified.csv.
- Slippage is modeled as a flat percentage. Real fills on thin runners can be worse, especially through halts. Trading halts are not modeled.
- Fill assumptions: if the entry bar opened above the trigger, the fill is the open. On the entry bar itself, only the stop is checked.




## Universe
- Candidate (date, ticker) pairs from Dec 1 to Dec 29, 2026: **410**. Sources were reported_*.json (outlier_delivered_to_rahul, penny_delivered_to_rahul, penny_runner), alert_out/outlier_* files (stale quotes whose 'Quote as of' date was not the file date were dropped, and the Dec 25 holiday files were skipped), and gapper/flagged_*.json.
- Verified as truly up 50% or more intraday against the official prior-session close (Yahoo daily bars, rescaled where Yahoo daily history is adjusted for later reverse splits but the 1-minute bars are as-traded): **254**.
- Excluded: **156**. See universe_verified.csv for the reason on each row.
  - Not up 50% or more at the regular-session high: 153. No Yahoo intraday or prior-close data: 3.
  - Missing data: OMH 2026-12-01, WLDSW 2026-12-16, RGTIW 2026-12-18. OMH on Dec 1: Yahoo now shows OMH history only from Dec 21 (the ticker looks reused). WLDSW and RGTIW are warrants with no intraday bars.
  - RFL on Dec 28 reached only +40.4% over the Dec 24 close of $0.883, so it is excluded. RFL on Dec 24 reached +42.5% and is also excluded. NXTC never appeared as a candidate after stale-quote filtering.
  - Reverse splits: YMAT on Dec 7 split 1:10 that day. Its prior-day 1-minute prices are on the pre-split basis, so the daily close was used, giving +11.4%, and it is excluded. Split-day names kept after checking: TRUG Dec 1, CHSN Dec 3, AZI Dec 18, WFF Dec 18.
- Dropped because the first alert came after 15:45 ET, so no entry was possible: ASPI 2026-12-02 (15:59), BIYA 2026-12-14 (16:02), ENRD 2026-12-15 (15:46), GVAI 2026-12-16 (16:01), AIFC 2026-12-18 (15:49), NWCL 2026-12-18 (15:55), XRXDW 2026-12-21 (15:46).
- AGXI and ELRY on Dec 7 are in outlier_delivered_to_rahul but have no recorded alert time, so entries were allowed from 9:40.
- All 254 verified names had Yahoo 1-minute bars. No 2-minute or 5-minute fallback was needed.
- Entries are allowed only from the later of 9:40 and the first alert time, so the backtest never trades a name before the scanner flagged it.
- Dec 29 is a partial session (data through about 10:07 ET). Its trades are listed separately and left out of the headline stats.

## Rules tested
- Pullback: 3% or 5% off the high of day, then at least 2 bars that do not make a new low. Entry is a buy-stop above the pullback high. Stop is the pullback low minus 1 tick. Only the first triggered pullback of the day is used. A gap of more than 0.15R past the entry skips the trade.
- The stock must already be up 30% or more from the prior close (high of day so far) at entry. Entries run from 9:40 to 15:45 ET.
- VWAP filter: the pullback low must be at or above VWAP, and the pullback high must be at or above VWAP on the bar before the trigger.
- Exits: managed means sell half at +2R, move the stop to breakeven, trail the rest under the prior 5-minute low, and go flat at 15:55 (or at the 13:00 early close on Dec 24). fix1 and fix2 are fixed targets at +1R and +2R with the initial stop. If one bar touches both the stop and the target, it counts as the stop. On the entry bar only the stop is checked.
- Costs: slippage on each side is 0.5% under $1, 0.25% from $1 to $5, and 0.1% above $5. R is measured against the actual fill-to-stop risk, which includes entry slippage.
- 12 variants in total: 2 pullback depths × VWAP on/off × 3 exits.

## Results by variant (completed sessions Dec 1–28)

| variant | costs | n | win rate | avg R | total R | max DD (R) | best | worst |
|---|---|---|---|---|---|---|---|---|
| pb3_novwap_managed | gross | 216 | 38.9% | +0.019 | +4.07 | -20.13 | ELRY 2026-12-07 +5.90R | IMCC 2026-12-08 -1.40R |
| pb3_novwap_managed | net | 216 | 36.1% | -0.098 | -21.14 | -36.46 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix1 | gross | 216 | 55.6% | +0.112 | +24.21 | -13.31 | DPU 2026-12-28 +1.19R | IMCC 2026-12-08 -1.40R |
| pb3_novwap_fix1 | net | 216 | 55.1% | +0.059 | +12.64 | -14.89 | DPU 2026-12-28 +1.16R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix2 | gross | 216 | 38.9% | +0.046 | +9.92 | -20.40 | AIIO 2026-12-11 +2.14R | IMCC 2026-12-08 -1.40R |
| pb3_novwap_fix2 | net | 216 | 36.1% | -0.084 | -18.04 | -30.35 | EUDA 2026-12-18 +2.06R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_managed | gross | 119 | 37.0% | +0.017 | +2.07 | -13.02 | GPRO 2026-12-23 +3.33R | IMCC 2026-12-08 -1.40R |
| pb3_vwap_managed | net | 119 | 31.9% | -0.160 | -18.99 | -24.61 | GPRO 2026-12-23 +2.80R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix1 | gross | 119 | 52.1% | +0.062 | +7.32 | -7.00 | WIMI 2026-12-17 +1.67R | IMCC 2026-12-08 -1.40R |
| pb3_vwap_fix1 | net | 119 | 50.4% | -0.025 | -2.99 | -9.22 | WIMI 2026-12-17 +1.58R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix2 | gross | 119 | 37.0% | +0.069 | +8.25 | -13.17 | AIIO 2026-12-11 +2.14R | IMCC 2026-12-08 -1.40R |
| pb3_vwap_fix2 | net | 119 | 31.9% | -0.133 | -15.78 | -22.88 | EUDA 2026-12-18 +2.06R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_managed | gross | 214 | 36.4% | -0.052 | -11.09 | -29.51 | ELRY 2026-12-07 +5.90R | IMCC 2026-12-08 -1.40R |
| pb5_novwap_managed | net | 214 | 35.0% | -0.131 | -28.06 | -43.42 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix1 | gross | 214 | 54.2% | +0.089 | +19.04 | -18.31 | EMAT 2026-12-01 +1.20R | IMCC 2026-12-08 -1.40R |
| pb5_novwap_fix1 | net | 214 | 53.3% | +0.027 | +5.82 | -19.87 | DPU 2026-12-28 +1.16R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix2 | gross | 214 | 36.4% | -0.025 | -5.36 | -26.22 | AIIO 2026-12-11 +2.14R | IMCC 2026-12-08 -1.40R |
| pb5_novwap_fix2 | net | 214 | 35.0% | -0.112 | -23.97 | -36.78 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_managed | gross | 114 | 34.2% | -0.077 | -8.78 | -21.06 | WIMI 2026-12-17 +2.75R | IMCC 2026-12-08 -1.40R |
| pb5_vwap_managed | net | 114 | 31.6% | -0.188 | -21.46 | -27.06 | WIMI 2026-12-17 +2.68R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix1 | gross | 114 | 50.9% | +0.039 | +4.43 | -10.00 | WIMI 2026-12-17 +1.67R | IMCC 2026-12-08 -1.40R |
| pb5_vwap_fix1 | net | 114 | 49.1% | -0.047 | -5.38 | -10.86 | WIMI 2026-12-17 +1.58R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix2 | gross | 114 | 34.2% | -0.015 | -1.75 | -19.88 | AIIO 2026-12-11 +2.14R | IMCC 2026-12-08 -1.40R |
| pb5_vwap_fix2 | net | 114 | 31.6% | -0.143 | -16.29 | -27.49 | IMCC 2026-12-17 +2.04R | IMCC 2026-12-08 -1.47R |

## Splits (net of costs, completed sessions)

| variant | slice | n | win rate | avg R | total R | max DD (R) | best | worst |
|---|---|---|---|---|---|---|---|---|
| pb3_novwap_managed | <$1 | 77 | 31.2% | -0.222 | -17.08 | -21.20 | TOPP 2026-12-10 +2.85R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_managed | $1-5 | 107 | 37.4% | -0.126 | -13.45 | -20.40 | EHGO 2026-12-23 +3.10R | RGP 2026-12-24 -1.19R |
| pb3_novwap_managed | >$5 | 32 | 43.8% | +0.294 | +9.39 | -5.13 | ELRY 2026-12-07 +5.80R | DPU 2026-12-28 -1.14R |
| pb3_novwap_managed | entry before 10:30 | 96 | 32.3% | -0.151 | -14.48 | -22.89 | CCTG 2026-12-03 +3.30R | IMCC 2026-12-17 -1.13R |
| pb3_novwap_managed | entry after 10:30 | 120 | 39.2% | -0.055 | -6.66 | -17.04 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_managed | first half (before 2026-12-14) | 97 | 40.2% | +0.037 | +3.60 | -14.22 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_managed | second half (from 2026-12-14) | 119 | 32.8% | -0.208 | -24.74 | -26.06 | EHGO 2026-12-23 +3.10R | RGP 2026-12-24 -1.19R |
| pb3_novwap_fix1 | <$1 | 77 | 42.9% | -0.180 | -13.90 | -14.99 | OPTT 2026-12-17 +1.05R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix1 | $1-5 | 107 | 63.6% | +0.221 | +23.63 | -10.04 | WFF 2026-12-07 +1.09R | SKIL 2026-12-17 -1.08R |
| pb3_novwap_fix1 | >$5 | 32 | 56.2% | +0.091 | +2.91 | -4.87 | DPU 2026-12-28 +1.16R | AZI 2026-12-18 -1.04R |
| pb3_novwap_fix1 | entry before 10:30 | 96 | 53.1% | +0.026 | +2.46 | -10.64 | WFF 2026-12-07 +1.09R | IMCC 2026-12-17 -1.13R |
| pb3_novwap_fix1 | entry after 10:30 | 120 | 56.7% | +0.085 | +10.18 | -7.17 | DPU 2026-12-28 +1.16R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix1 | first half (before 2026-12-14) | 97 | 58.8% | +0.133 | +12.92 | -5.47 | WFF 2026-12-07 +1.09R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix1 | second half (from 2026-12-14) | 119 | 52.1% | -0.002 | -0.28 | -14.89 | DPU 2026-12-28 +1.16R | IMCC 2026-12-17 -1.13R |
| pb3_novwap_fix2 | <$1 | 77 | 31.2% | -0.178 | -13.73 | -18.79 | AMBR 2026-12-01 +1.97R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix2 | $1-5 | 107 | 37.4% | -0.094 | -10.01 | -16.94 | EUDA 2026-12-18 +2.06R | RGP 2026-12-24 -1.19R |
| pb3_novwap_fix2 | >$5 | 32 | 43.8% | +0.178 | +5.69 | -6.03 | AIIO 2026-12-11 +2.01R | DPU 2026-12-28 -1.14R |
| pb3_novwap_fix2 | entry before 10:30 | 96 | 32.3% | -0.135 | -12.98 | -19.57 | YAAS 2026-12-14 +2.00R | IMCC 2026-12-17 -1.13R |
| pb3_novwap_fix2 | entry after 10:30 | 120 | 39.2% | -0.042 | -5.06 | -14.13 | EUDA 2026-12-18 +2.06R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix2 | first half (before 2026-12-14) | 97 | 40.2% | +0.031 | +3.02 | -12.90 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb3_novwap_fix2 | second half (from 2026-12-14) | 119 | 32.8% | -0.177 | -21.06 | -26.03 | EUDA 2026-12-18 +2.06R | RGP 2026-12-24 -1.19R |
| pb3_vwap_managed | <$1 | 41 | 26.8% | -0.266 | -10.91 | -11.26 | GPRO 2026-12-23 +2.80R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_managed | $1-5 | 57 | 35.1% | -0.076 | -4.35 | -13.11 | WIMI 2026-12-17 +2.68R | RGP 2026-12-24 -1.19R |
| pb3_vwap_managed | >$5 | 21 | 33.3% | -0.178 | -3.74 | -6.22 | OCC 2026-12-17 +1.93R | DPU 2026-12-28 -1.14R |
| pb3_vwap_managed | entry before 10:30 | 25 | 28.0% | -0.177 | -4.43 | -7.75 | GLAS 2026-12-01 +2.43R | AVAT 2026-12-17 -1.10R |
| pb3_vwap_managed | entry after 10:30 | 94 | 33.0% | -0.155 | -14.56 | -16.87 | GPRO 2026-12-23 +2.80R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_managed | first half (before 2026-12-14) | 59 | 33.9% | -0.105 | -6.17 | -16.28 | GLAS 2026-12-01 +2.43R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_managed | second half (from 2026-12-14) | 60 | 30.0% | -0.214 | -12.82 | -21.55 | GPRO 2026-12-23 +2.80R | RGP 2026-12-24 -1.19R |
| pb3_vwap_fix1 | <$1 | 41 | 41.5% | -0.224 | -9.17 | -9.70 | CHGA 2026-12-07 +0.97R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix1 | $1-5 | 57 | 57.9% | +0.142 | +8.09 | -6.68 | WIMI 2026-12-17 +1.58R | HTCR 2026-12-23 -1.09R |
| pb3_vwap_fix1 | >$5 | 21 | 47.6% | -0.091 | -1.91 | -3.04 | DPU 2026-12-28 +1.16R | ABTC 2026-12-01 -1.04R |
| pb3_vwap_fix1 | entry before 10:30 | 25 | 52.0% | +0.006 | +0.14 | -4.17 | CNEY 2026-12-10 +1.04R | AVAT 2026-12-17 -1.10R |
| pb3_vwap_fix1 | entry after 10:30 | 94 | 50.0% | -0.033 | -3.13 | -7.60 | WIMI 2026-12-17 +1.58R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix1 | first half (before 2026-12-14) | 59 | 49.2% | -0.037 | -2.17 | -9.22 | CNEY 2026-12-10 +1.04R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix1 | second half (from 2026-12-14) | 60 | 51.7% | -0.014 | -0.82 | -7.59 | WIMI 2026-12-17 +1.58R | AVAT 2026-12-17 -1.10R |
| pb3_vwap_fix2 | <$1 | 41 | 26.8% | -0.244 | -10.01 | -10.01 | IMCC 2026-12-17 +2.04R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix2 | $1-5 | 57 | 35.1% | -0.063 | -3.60 | -12.33 | EUDA 2026-12-18 +2.06R | RGP 2026-12-24 -1.19R |
| pb3_vwap_fix2 | >$5 | 21 | 33.3% | -0.103 | -2.17 | -6.22 | AIIO 2026-12-11 +2.01R | DPU 2026-12-28 -1.14R |
| pb3_vwap_fix2 | entry before 10:30 | 25 | 28.0% | -0.197 | -4.91 | -7.80 | MBX 2026-12-09 +1.98R | AVAT 2026-12-17 -1.10R |
| pb3_vwap_fix2 | entry after 10:30 | 94 | 33.0% | -0.116 | -10.87 | -16.75 | EUDA 2026-12-18 +2.06R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix2 | first half (before 2026-12-14) | 59 | 33.9% | -0.070 | -4.12 | -15.49 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb3_vwap_fix2 | second half (from 2026-12-14) | 60 | 30.0% | -0.194 | -11.66 | -22.88 | EUDA 2026-12-18 +2.06R | RGP 2026-12-24 -1.19R |
| pb5_novwap_managed | <$1 | 75 | 29.3% | -0.290 | -21.71 | -24.64 | TOPP 2026-12-10 +2.85R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_managed | $1-5 | 106 | 36.8% | -0.138 | -14.59 | -20.98 | EHGO 2026-12-23 +3.10R | RGP 2026-12-24 -1.19R |
| pb5_novwap_managed | >$5 | 33 | 42.4% | +0.250 | +8.24 | -6.16 | ELRY 2026-12-07 +5.80R | ABTC 2026-12-01 -1.16R |
| pb5_novwap_managed | entry before 10:30 | 95 | 31.6% | -0.178 | -16.91 | -22.89 | CCTG 2026-12-03 +3.30R | IMCC 2026-12-17 -1.13R |
| pb5_novwap_managed | entry after 10:30 | 119 | 37.8% | -0.094 | -11.15 | -23.36 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_managed | first half (before 2026-12-14) | 96 | 39.6% | +0.021 | +2.01 | -14.21 | ELRY 2026-12-07 +5.80R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_managed | second half (from 2026-12-14) | 118 | 31.4% | -0.255 | -30.07 | -32.61 | EHGO 2026-12-23 +3.10R | RGP 2026-12-24 -1.19R |
| pb5_novwap_fix1 | <$1 | 75 | 41.3% | -0.207 | -15.50 | -16.45 | OPTT 2026-12-17 +1.05R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix1 | $1-5 | 106 | 60.4% | +0.166 | +17.56 | -13.16 | WFF 2026-12-07 +1.09R | EMAT 2026-12-01 -1.14R |
| pb5_novwap_fix1 | >$5 | 33 | 57.6% | +0.114 | +3.76 | -5.89 | DPU 2026-12-28 +1.16R | AZI 2026-12-18 -1.04R |
| pb5_novwap_fix1 | entry before 10:30 | 95 | 52.6% | +0.016 | +1.52 | -10.64 | WFF 2026-12-07 +1.09R | IMCC 2026-12-17 -1.13R |
| pb5_novwap_fix1 | entry after 10:30 | 119 | 53.8% | +0.036 | +4.30 | -10.27 | DPU 2026-12-28 +1.16R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix1 | first half (before 2026-12-14) | 96 | 58.3% | +0.131 | +12.58 | -5.47 | WFF 2026-12-07 +1.09R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix1 | second half (from 2026-12-14) | 118 | 49.2% | -0.057 | -6.76 | -19.87 | DPU 2026-12-28 +1.16R | IMCC 2026-12-17 -1.13R |
| pb5_novwap_fix2 | <$1 | 75 | 29.3% | -0.231 | -17.32 | -20.55 | AMBR 2026-12-01 +1.97R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix2 | $1-5 | 106 | 36.8% | -0.106 | -11.20 | -18.32 | YAAS 2026-12-14 +2.00R | RGP 2026-12-24 -1.19R |
| pb5_novwap_fix2 | >$5 | 33 | 42.4% | +0.138 | +4.55 | -7.05 | AIIO 2026-12-11 +2.01R | ABTC 2026-12-01 -1.16R |
| pb5_novwap_fix2 | entry before 10:30 | 95 | 31.6% | -0.157 | -14.91 | -19.57 | YAAS 2026-12-14 +2.00R | IMCC 2026-12-17 -1.13R |
| pb5_novwap_fix2 | entry after 10:30 | 119 | 37.8% | -0.076 | -9.06 | -19.28 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix2 | first half (before 2026-12-14) | 96 | 39.6% | +0.017 | +1.67 | -12.89 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb5_novwap_fix2 | second half (from 2026-12-14) | 118 | 31.4% | -0.217 | -25.64 | -31.95 | YAAS 2026-12-14 +2.00R | RGP 2026-12-24 -1.19R |
| pb5_vwap_managed | <$1 | 39 | 23.1% | -0.398 | -15.54 | -15.54 | BZAI 2026-12-15 +2.08R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_managed | $1-5 | 53 | 37.7% | -0.020 | -1.04 | -11.06 | WIMI 2026-12-17 +2.68R | RGP 2026-12-24 -1.19R |
| pb5_vwap_managed | >$5 | 22 | 31.8% | -0.222 | -4.88 | -7.24 | OCC 2026-12-17 +1.93R | ABTC 2026-12-01 -1.16R |
| pb5_vwap_managed | entry before 10:30 | 24 | 25.0% | -0.286 | -6.87 | -7.74 | CNEY 2026-12-10 +2.23R | AVAT 2026-12-17 -1.10R |
| pb5_vwap_managed | entry after 10:30 | 90 | 33.3% | -0.162 | -14.59 | -20.93 | WIMI 2026-12-17 +2.68R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_managed | first half (before 2026-12-14) | 57 | 35.1% | -0.095 | -5.39 | -13.19 | CNEY 2026-12-10 +2.23R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_managed | second half (from 2026-12-14) | 57 | 28.1% | -0.282 | -16.06 | -27.06 | WIMI 2026-12-17 +2.68R | RGP 2026-12-24 -1.19R |
| pb5_vwap_fix1 | <$1 | 39 | 38.5% | -0.276 | -10.77 | -10.85 | CHGA 2026-12-07 +0.97R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix1 | $1-5 | 53 | 56.6% | +0.122 | +6.45 | -5.91 | WIMI 2026-12-17 +1.58R | EMAT 2026-12-01 -1.14R |
| pb5_vwap_fix1 | >$5 | 22 | 50.0% | -0.048 | -1.06 | -3.99 | DPU 2026-12-28 +1.16R | UCAR 2026-12-28 -1.03R |
| pb5_vwap_fix1 | entry before 10:30 | 24 | 50.0% | -0.033 | -0.80 | -4.17 | CNEY 2026-12-10 +1.04R | AVAT 2026-12-17 -1.10R |
| pb5_vwap_fix1 | entry after 10:30 | 90 | 48.9% | -0.051 | -4.58 | -9.27 | WIMI 2026-12-17 +1.58R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix1 | first half (before 2026-12-14) | 57 | 50.9% | -0.003 | -0.18 | -8.16 | CNEY 2026-12-10 +1.04R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix1 | second half (from 2026-12-14) | 57 | 47.4% | -0.091 | -5.21 | -10.58 | WIMI 2026-12-17 +1.58R | AVAT 2026-12-17 -1.10R |
| pb5_vwap_fix2 | <$1 | 39 | 23.1% | -0.349 | -13.60 | -13.60 | IMCC 2026-12-17 +2.04R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix2 | $1-5 | 53 | 37.7% | +0.012 | +0.64 | -11.65 | MYSE 2026-12-08 +1.97R | RGP 2026-12-24 -1.19R |
| pb5_vwap_fix2 | >$5 | 22 | 31.8% | -0.151 | -3.32 | -7.24 | AIIO 2026-12-11 +2.01R | ABTC 2026-12-01 -1.16R |
| pb5_vwap_fix2 | entry before 10:30 | 24 | 25.0% | -0.285 | -6.85 | -7.80 | MBX 2026-12-09 +1.98R | AVAT 2026-12-17 -1.10R |
| pb5_vwap_fix2 | entry after 10:30 | 90 | 33.3% | -0.105 | -9.44 | -21.36 | IMCC 2026-12-17 +2.04R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix2 | first half (before 2026-12-14) | 57 | 35.1% | -0.037 | -2.13 | -11.44 | AIIO 2026-12-11 +2.01R | IMCC 2026-12-08 -1.47R |
| pb5_vwap_fix2 | second half (from 2026-12-14) | 57 | 28.1% | -0.248 | -14.16 | -27.49 | IMCC 2026-12-17 +2.04R | RGP 2026-12-24 -1.19R |

## Dec 29 partial-session trades (not in the stats above)
- pb3_novwap_managed: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, -1.07R net (stop)
- pb3_novwap_fix1: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, +0.92R net (target_1R)
- pb3_novwap_fix2: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, -1.07R net (stop)
- pb5_novwap_managed: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, -1.07R net (stop)
- pb5_novwap_fix1: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, +0.92R net (target_1R)
- pb5_novwap_fix2: SEED entry 09:48, -1.08R net (stop); SNTI entry 09:50, -1.07R net (stop)

## Statistical honesty
- pb3_novwap_managed: net avg -0.098R over 216 trades, standard error about 0.091R, so roughly -1.1 standard errors from zero.
- pb3_novwap_fix1: net avg +0.059R over 216 trades, standard error about 0.066R, so roughly +0.9 standard errors from zero.
- pb3_vwap_managed: net avg -0.160R over 119 trades, standard error about 0.121R, so roughly -1.3 standard errors from zero.
- With 12 variants, the best one is expected to look better than the truth by chance. Treat any single positive variant with suspicion.


## Files
- build_universe.py builds candidates.csv, the list of (date, ticker, first alert time).
- fetch_data.py downloads and caches the Yahoo daily and 1-minute bars in cache/.
- verify.py checks each name against the prior close and writes universe_verified.csv.
- backtest.py runs the simulation and writes trades.csv (all variants) and summary.json.
- make_summary.py builds the tables.
- summary.md is this report.
