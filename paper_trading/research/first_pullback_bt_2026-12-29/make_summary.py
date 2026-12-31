#!/usr/bin/env python3
import json, csv, math, statistics, collections
OUT = '/workspace/research/first_pullback_bt_2026-12-29'
S = json.load(open(f'{OUT}/summary.json'))
U = list(csv.DictReader(open(f'{OUT}/universe_verified.csv')))
T = list(csv.DictReader(open(f'{OUT}/trades.csv')))

def fmt(st):
    if not st or st.get('n', 0) == 0: return '0 | – | – | – | – | – | –'
    return f"{st['n']} | {st['win_rate']}% | {st['avg_R']:+.3f} | {st['total_R']:+.2f} | {st['max_dd_R']:.2f} | {st['best']} | {st['worst']}"

def se(st):
    if st.get('n', 0) < 2: return None
    return st['sd_R'] / math.sqrt(st['n']) * math.sqrt(st['n'] / (st['n'] - 1))

L = []
L.append('# First-pullback long on runner alerts: backtest (research only)')
L.append('')
L.append('Run on Dec 29, 2026. No trading rules, routines, or configs were changed, and no orders were placed. LIVE_TRADING_ENABLED is still False.')
L.append('')
inc = [u for u in U if u['status'] == 'included']
exc = [u for u in U if u['status'] != 'included']
L.append('## Universe')
L.append(f"- Candidate (date, ticker) pairs from Dec 1 to Dec 29, 2026: **{len(U)}**. Sources were reported_*.json (outlier_delivered_to_rahul, penny_delivered_to_rahul, penny_runner), alert_out/outlier_* files (stale quotes whose 'Quote as of' date was not the file date were dropped, and the Dec 25 holiday files were skipped), and gapper/flagged_*.json.")
L.append(f"- Verified as truly up 50% or more intraday against the official prior-session close (Yahoo daily bars, rescaled where Yahoo daily history is adjusted for later reverse splits but the 1-minute bars are as-traded): **{len(inc)}**.")
L.append(f"- Excluded: **{len(exc)}**. See universe_verified.csv for the reason on each row.")
reasons = collections.Counter('no data' if 'no intraday' in u['reason'] or 'unavailable' in u['reason'] else 'below 50%' for u in exc)
L.append(f"  - Not up 50% or more at the regular-session high: {reasons['below 50%']}. No Yahoo intraday or prior-close data: {reasons['no data']}.")
nod = [f"{u['ticker']} {u['date']}" for u in exc if 'no intraday' in u['reason'] or 'unavailable' in u['reason']]
L.append(f"  - Missing data: {', '.join(nod)}. OMH on Dec 1: Yahoo now shows OMH history only from Dec 21 (the ticker looks reused). WLDSW and RGTIW are warrants with no intraday bars.")
L.append("  - RFL on Dec 28 reached only +40.4% over the Dec 24 close of $0.883, so it is excluded. RFL on Dec 24 reached +42.5% and is also excluded. NXTC never appeared as a candidate after stale-quote filtering.")
L.append("  - Reverse splits: YMAT on Dec 7 split 1:10 that day. Its prior-day 1-minute prices are on the pre-split basis, so the daily close was used, giving +11.4%, and it is excluded. Split-day names kept after checking: TRUG Dec 1, CHSN Dec 3, AZI Dec 18, WFF Dec 18.")
late = S['late_alert_excluded']
L.append(f"- Dropped because the first alert came after 15:45 ET, so no entry was possible: {', '.join(f'{t} {d} ({h})' for d, t, h in late)}.")
L.append("- AGXI and ELRY on Dec 7 are in outlier_delivered_to_rahul but have no recorded alert time, so entries were allowed from 9:40.")
L.append("- All 254 verified names had Yahoo 1-minute bars. No 2-minute or 5-minute fallback was needed.")
L.append("- Entries are allowed only from the later of 9:40 and the first alert time, so the backtest never trades a name before the scanner flagged it.")
L.append("- Dec 29 is a partial session (data through about 10:07 ET). Its trades are listed separately and left out of the headline stats.")
L.append('')
L.append('## Rules tested')
L.append('- Pullback: 3% or 5% off the high of day, then at least 2 bars that do not make a new low. Entry is a buy-stop above the pullback high. Stop is the pullback low minus 1 tick. Only the first triggered pullback of the day is used. A gap of more than 0.15R past the entry skips the trade.')
L.append('- The stock must already be up 30% or more from the prior close (high of day so far) at entry. Entries run from 9:40 to 15:45 ET.')
L.append('- VWAP filter: the pullback low must be at or above VWAP, and the pullback high must be at or above VWAP on the bar before the trigger.')
L.append('- Exits: managed means sell half at +2R, move the stop to breakeven, trail the rest under the prior 5-minute low, and go flat at 15:55 (or at the 13:00 early close on Dec 24). fix1 and fix2 are fixed targets at +1R and +2R with the initial stop. If one bar touches both the stop and the target, it counts as the stop. On the entry bar only the stop is checked.')
L.append('- Costs: slippage on each side is 0.5% under $1, 0.25% from $1 to $5, and 0.1% above $5. R is measured against the actual fill-to-stop risk, which includes entry slippage.')
L.append('- 12 variants in total: 2 pullback depths × VWAP on/off × 3 exits.')
L.append('')
L.append('## Results by variant (completed sessions Dec 1–28)')
L.append('')
L.append('| variant | costs | n | win rate | avg R | total R | max DD (R) | best | worst |')
L.append('|---|---|---|---|---|---|---|---|---|')
for v, vs in S['variants'].items():
    L.append(f"| {v} | gross | {fmt(vs['gross_closed'])} |")
    L.append(f"| {v} | net | {fmt(vs['net_closed'])} |")
L.append('')
L.append('## Splits (net of costs, completed sessions)')
L.append('')
L.append('| variant | slice | n | win rate | avg R | total R | max DD (R) | best | worst |')
L.append('|---|---|---|---|---|---|---|---|---|')
for v, vs in S['variants'].items():
    for k, lab in [('net_<$1', '<$1'), ('net_$1-5', '$1-5'), ('net_>$5', '>$5'), ('net_before_1030', 'entry before 10:30'), ('net_after_1030', 'entry after 10:30'),
                   ('net_first_half', f"first half (before {vs['split_date']})"), ('net_second_half', f"second half (from {vs['split_date']})")]:
        L.append(f"| {v} | {lab} | {fmt(vs[k])} |")
L.append('')
L.append('## Dec 29 partial-session trades (not in the stats above)')
for v, vs in S['variants'].items():
    if vs['partial_day_trades']:
        L.append(f"- {v}: " + '; '.join(f"{t} entry {h}, {r:+.2f}R net ({why})" for t, h, r, why in vs['partial_day_trades']))
L.append('')
# significance
L.append('## Statistical honesty')
for v in ['pb3_novwap_managed', 'pb3_novwap_fix1', 'pb3_vwap_managed']:
    st = S['variants'][v]['net_closed']
    e = se(st)
    L.append(f"- {v}: net avg {st['avg_R']:+.3f}R over {st['n']} trades, standard error about {e:.3f}R, so roughly {st['avg_R']/e:+.1f} standard errors from zero.")
L.append('- With 12 variants, the best one is expected to look better than the truth by chance. Treat any single positive variant with suspicion.')
L.append('')
open(f'{OUT}/summary_tables.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
