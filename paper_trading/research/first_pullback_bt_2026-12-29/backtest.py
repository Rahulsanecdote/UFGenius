#!/usr/bin/env python3
"""First-pullback long backtest on verified runner alerts (research only; reads cached Yahoo bars).

Setup (no lookahead), evaluated bar by bar on regular-session 1-minute bars with volume > 0:
  anchor   = latest bar that made a new high of day (HOD).
  pullback = after the anchor, price trades at least pb% below the anchor HOD.
  hold     = after the pullback low, >= 2 later bars that do not make a new low.
  pb_high  = highest high from the pullback-low bar through the previous bar.
  trigger  = a bar trades above pb_high -> buy-stop at pb_high.
  reset    = a new HOD cancels the pullback; a break below the pullback low restarts the low.
Entry window: bar start >= max(9:40, first alert time) and <= 15:45; HOD so far >= 1.30 x prior close.
VWAP filter (optional): pullback low >= VWAP at the low bar, and pb_high >= VWAP on the bar before trigger.
Skip if the trigger bar opens more than 0.15R above the entry level. Stop = pullback low - 1 tick.
Only the first triggered (or gap-skipped) pullback of the day is used.
"""
import json, os, sys, csv, math, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_data import bars_of

OUT = os.path.dirname(os.path.abspath(__file__))

def tick(p):
    return 0.0001 if p < 1 else 0.01

def slip_rate(p):
    if p < 1: return 0.005
    if p <= 5: return 0.0025
    return 0.001

def bucket(p):
    return '<$1' if p < 1 else ('$1-5' if p <= 5 else '>$5')

def load(sym, d):
    b = bars_of(json.load(open(f'{OUT}/cache/1m_{sym}_{d}.json')), d) or []
    b = [x for x in b if x['v'] > 0 and '09:30' <= x['t'] < '16:00']
    # VWAP from typical price
    pv = vv = 0.0
    for x in b:
        tp = (x['h'] + x['l'] + x['c']) / 3
        pv += tp * x['v']; vv += x['v']
        x['vwap'] = pv / vv if vv else None
    for x in b:
        x['partial'] = d == '2026-12-29'
    return b

def five_min_key(t):
    h, m = int(t[:2]), int(t[3:])
    m0 = 30 + ((h * 60 + m) - (9 * 60 + 30)) // 5 * 5
    return m0

def find_entry(bars, pc, pb, vwap_filter, earliest):
    """Return dict with entry info, or None. Also returns skip info."""
    hod = None; anchor_hod = None
    state = 'seek'  # seek -> pulled -> armed
    pb_low = None; pb_low_i = None; hold = 0; pb_low_vwap_ok = True
    skipped = []
    for i, x in enumerate(bars):
        new_hod = hod is None or x['h'] > hod
        if new_hod:
            hod = x['h']; anchor_hod = hod
            state = 'seek'; pb_low = None; hold = 0
            continue  # the HOD bar itself is not part of the pullback
        # trigger check first (uses pb_high built from bars before this one)
        if state == 'armed' and x['t'] >= earliest and x['t'] <= '15:45':
            prev_highs = [bars[j]['h'] for j in range(pb_low_i, i)]
            pb_high = max(prev_highs)
            vwap_ok = True
            if vwap_filter:
                vwap_ok = pb_low_vwap_ok and (bars[i-1]['vwap'] is None or pb_high >= bars[i-1]['vwap'])
            if x['h'] > pb_high and vwap_ok and hod >= 1.30 * pc:
                stop = pb_low - tick(pb_low)
                R = pb_high - stop
                if R <= 0:
                    pass
                elif x['o'] > pb_high + 0.15 * R:
                    return {'skipped_gap': True, 'time': x['t'], 'level': pb_high, 'open': x['o'], 'stop': stop,
                            'i': i, 'pb_low': pb_low, 'pb_high': pb_high}
                else:
                    raw = max(pb_high, x['o'])
                    return {'skipped_gap': False, 'time': x['t'], 'level': pb_high, 'raw_entry': raw, 'stop': stop,
                            'i': i, 'pb_low': pb_low, 'pb_high': pb_high, 'hod_pct': (hod / pc - 1) * 100}
        # update pullback state with this bar
        if state == 'seek':
            if x['l'] <= anchor_hod * (1 - pb):
                state = 'pulled'; pb_low = x['l']; pb_low_i = i; hold = 0
                pb_low_vwap_ok = (x['vwap'] is None) or (x['l'] >= x['vwap'])
        elif state in ('pulled', 'armed'):
            if x['l'] < pb_low:
                pb_low = x['l']; pb_low_i = i; hold = 0; state = 'pulled'
                pb_low_vwap_ok = (x['vwap'] is None) or (x['l'] >= x['vwap'])
            else:
                hold += 1
                if hold >= 2:
                    state = 'armed'
    return None

def simulate_exit(bars, i0, entry, stop, mode, cost):
    """mode: 'managed' (half at 2R, BE, trail prior 5m low), 'fix1', 'fix2'.
    Returns (R_multiple, exit_desc, exit_time). Entry bar itself is checked for the stop only."""
    s_in = slip_rate(entry) if cost else 0.0
    fill = entry * (1 + s_in)
    risk = fill - stop
    if risk <= 0:
        return None
    def sell(px):
        return px * (1 - (slip_rate(px) if cost else 0.0))
    tgt_mult = {'managed': 2.0, 'fix1': 1.0, 'fix2': 2.0}[mode]
    target = fill + tgt_mult * risk
    # entry bar: stop only (conservative)
    x = bars[i0]
    if x['l'] <= stop:
        px = min(stop, x['o'])
        return (sell(px) - fill) / risk, 'stop_entry_bar', x['t']
    half_done = False
    realized = 0.0
    cur_stop = stop
    # 5-min aggregation for trailing
    last_completed_5m_low = None
    cur_key = five_min_key(x['t']); cur_low = x['l']
    session_end = bars[-1]['t']
    partial_today = session_end < '15:55' and bars[-1]['t'] >= '15:40' and False
    for j in range(i0 + 1, len(bars)):
        x = bars[j]
        k = five_min_key(x['t'])
        if k != cur_key:
            last_completed_5m_low = cur_low
            cur_key = k; cur_low = x['l']
        else:
            cur_low = min(cur_low, x['l'])
        # flat by 15:55 (or at the last bar of an early-close / partial session)
        if x['t'] >= '15:55':
            px = x['o']
            r = (sell(px) - fill) / risk
            if half_done:
                return 0.5 * 2.0 + 0.5 * r, 'eod_after_half', x['t']
            return r, 'eod', x['t']
        if mode == 'managed' and half_done and last_completed_5m_low is not None:
            cur_stop = max(cur_stop, last_completed_5m_low)
        hit_stop = x['l'] <= cur_stop
        hit_tgt = (not half_done or mode != 'managed') and x['h'] >= target
        if hit_stop:  # stop first if both touched
            px = min(cur_stop, x['o'])
            r = (sell(px) - fill) / risk
            if half_done:
                return 0.5 * 2.0 + 0.5 * r, 'trail_stop', x['t']
            return r, 'stop', x['t']
        if hit_tgt:
            px = max(target, x['o'])
            r = (sell(px) - fill) / risk
            if mode == 'managed':
                half_done = True
                cur_stop = max(cur_stop, fill)  # breakeven
                # if same bar then drops to breakeven, handled next bars
                continue
            return r, f'target_{tgt_mult:.0f}R', x['t']
    # end of data
    x = bars[-1]
    r = (sell(x['c']) - fill) / risk
    if session_end < '15:50':
        return ((0.5 * 2.0 + 0.5 * r) if half_done else r), ('open_at_data_end' if bars[-1].get('partial') else 'early_close'), x['t']
    return ((0.5 * 2.0 + 0.5 * r) if half_done else r), 'session_close', x['t']

VARIANTS = []
for pb in (0.03, 0.05):
    for vf in (False, True):
        for mode in ('managed', 'fix1', 'fix2'):
            VARIANTS.append((pb, vf, mode))

def vname(pb, vf, mode):
    return f"pb{int(pb*100)}_{'vwap' if vf else 'novwap'}_{mode}"

def stats(trades, key):
    rs = [t[key] for t in trades]
    if not rs:
        return {'n': 0}
    wins = [r for r in rs if r > 0]
    eq = 0; peak = 0; mdd = 0
    for r in rs:
        eq += r; peak = max(peak, eq); mdd = min(mdd, eq - peak)
    srt = sorted(trades, key=lambda t: t[key])
    return {'n': len(rs), 'win_rate': round(100 * len(wins) / len(rs), 1), 'avg_R': round(statistics.mean(rs), 3),
            'median_R': round(statistics.median(rs), 3), 'total_R': round(sum(rs), 2), 'max_dd_R': round(mdd, 2),
            'best': f"{srt[-1]['ticker']} {srt[-1]['date']} {srt[-1][key]:+.2f}R",
            'worst': f"{srt[0]['ticker']} {srt[0]['date']} {srt[0][key]:+.2f}R",
            'sd_R': round(statistics.pstdev(rs), 3) if len(rs) > 1 else None}

def main():
    uni = [r for r in csv.DictReader(open(f'{OUT}/universe_verified.csv')) if r['status'] == 'included']
    all_trades = []
    no_setup = collections.defaultdict(list)
    gap_skips = collections.defaultdict(list)
    late_alert = []
    for u in uni:
        d, s = u['date'], u['ticker']
        pc = float(u['prev_close'])
        fat = u['first_alert_time'] or '09:30'
        if fat > '15:45':
            late_alert.append((d, s, fat)); continue
        earliest = max('09:40', fat)
        bars = load(s, d)
        for pb in (0.03, 0.05):
            for vf in (False, True):
                e = find_entry(bars, pc, pb, vf, earliest)
                tag = f"pb{int(pb*100)}_{'vwap' if vf else 'novwap'}"
                if e is None:
                    no_setup[tag].append((d, s)); continue
                if e['skipped_gap']:
                    gap_skips[tag].append((d, s, e['time'])); continue
                for mode in ('managed', 'fix1', 'fix2'):
                    row = {'variant': vname(pb, vf, mode), 'date': d, 'ticker': s, 'first_alert': fat,
                           'entry_time': e['time'], 'entry_level': round(e['level'], 4), 'raw_entry': round(e['raw_entry'], 4),
                           'stop': round(e['stop'], 4), 'pb_low': round(e['pb_low'], 4), 'pb_high': round(e['pb_high'], 4),
                           'prev_close': pc, 'hod_pct_at_entry': round(e['hod_pct'], 1),
                           'price_bucket': bucket(e['raw_entry']),
                           'entry_period': 'before_1030' if e['time'] < '10:30' else 'after_1030',
                           'stop_pct': round((e['raw_entry'] - e['stop']) / e['raw_entry'] * 100, 2)}
                    ok = True
                    for cost, key in ((False, 'R_gross'), (True, 'R_net')):
                        res = simulate_exit(bars, e['i'], e['raw_entry'], e['stop'], mode, cost)
                        if res is None:
                            ok = False; break
                        row[key] = round(res[0], 3); row['exit_reason' + ('' if cost else '_gross')] = res[1]; row['exit_time'] = res[2]
                    if ok:
                        row['partial_day'] = d == '2026-12-29'
                        all_trades.append(row)
    all_trades.sort(key=lambda t: (t['variant'], t['date'], t['entry_time']))
    keys = ['variant', 'date', 'ticker', 'first_alert', 'entry_time', 'entry_level', 'raw_entry', 'stop', 'stop_pct', 'pb_low', 'pb_high',
            'prev_close', 'hod_pct_at_entry', 'price_bucket', 'entry_period', 'exit_time', 'exit_reason', 'exit_reason_gross',
            'R_gross', 'R_net', 'partial_day']
    with open(f'{OUT}/trades.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(all_trades)
    summary = {'late_alert_excluded': late_alert, 'variants': {}}
    for pb, vf, mode in VARIANTS:
        v = vname(pb, vf, mode)
        tr = [t for t in all_trades if t['variant'] == v]
        closed = [t for t in tr if not t['partial_day']]
        part = [t for t in tr if t['partial_day']]
        tag = f"pb{int(pb*100)}_{'vwap' if vf else 'novwap'}"
        vs = {'no_setup': len(no_setup[tag]), 'gap_skipped': len(gap_skips[tag]),
              'gross_all': stats(tr, 'R_gross'), 'net_all': stats(tr, 'R_net'),
              'gross_closed': stats(closed, 'R_gross'), 'net_closed': stats(closed, 'R_net'),
              'partial_day_trades': [(t['ticker'], t['entry_time'], t['R_net'], t['exit_reason']) for t in part]}
        for b in ('<$1', '$1-5', '>$5'):
            vs[f'net_{b}'] = stats([t for t in closed if t['price_bucket'] == b], 'R_net')
            vs[f'gross_{b}'] = stats([t for t in closed if t['price_bucket'] == b], 'R_gross')
        for p in ('before_1030', 'after_1030'):
            vs[f'net_{p}'] = stats([t for t in closed if t['entry_period'] == p], 'R_net')
        # halves by date for stability
        ds = sorted({t['date'] for t in closed})
        mid = ds[len(ds)//2] if ds else None
        vs['net_first_half'] = stats([t for t in closed if t['date'] < mid], 'R_net')
        vs['net_second_half'] = stats([t for t in closed if t['date'] >= mid], 'R_net')
        vs['split_date'] = mid
        vs['tight_stop_lt2pct'] = sum(1 for t in closed if t['stop_pct'] < 2)
        summary['variants'][v] = vs
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
    for v, vs in summary['variants'].items():
        print(v, 'closed net', vs['net_closed'], '| gross', vs['gross_closed'].get('avg_R'), vs['gross_closed'].get('total_R'),
              '| nosetup', vs['no_setup'], 'gapskip', vs['gap_skipped'], '| partial', vs['partial_day_trades'])
    print('late alerts excluded', late_alert)

if __name__ == '__main__':
    main()
