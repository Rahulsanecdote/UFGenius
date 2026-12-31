#!/usr/bin/env python3
"""Verify each candidate runner against the official prior-session close (Yahoo)."""
import json, sys, os, csv, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_data import intraday, daily, bars_of, ET

OUT = os.path.dirname(os.path.abspath(__file__))
HOLIDAYS = {'2026-12-25'}

def daily_series(sym):
    j = daily(sym)
    res = (j.get('chart') or {}).get('result') or [None]
    res = res[0]
    out = []
    if res and res.get('timestamp'):
        q = res['indicators']['quote'][0]
        for i, t in enumerate(res['timestamp']):
            out.append({'d': dt.datetime.fromtimestamp(t, ET).strftime('%Y-%m-%d'), 'c': q['close'][i],
                        'h': q['high'][i], 'o': q['open'][i]})
    splits = []
    if res:
        for k, v in ((res.get('events') or {}).get('splits') or {}).items():
            splits.append((dt.datetime.fromtimestamp(v['date'], ET).strftime('%Y-%m-%d'), v['splitRatio']))
    return out, splits

def load_bars(sym, d):
    for iv in ('1m', '2m', '5m'):
        b = bars_of(intraday(sym, d, iv), d)
        if b:
            nz = [x for x in b if x['v'] > 0 and '09:30' <= x['t'] < '16:00']
            if nz:
                return nz, iv
    return None, None

def prev_trading_day(d):
    x = dt.date.fromisoformat(d) - dt.timedelta(days=1)
    while x.weekday() >= 5 or x.isoformat() in HOLIDAYS:
        x -= dt.timedelta(days=1)
    return x.isoformat()

def prev_session_1m_close(sym, d):
    p = prev_trading_day(d)
    for _ in range(5):
        nz, iv = load_bars(sym, p)
        if nz:
            return nz[-1]['c'], p, iv
        p = prev_trading_day(p)
    return None, None, None

def main():
    rows = json.load(open(f'{OUT}/candidates.json'))
    res = []
    for r in rows:
        s, d = r['ticker'], r['date']
        o = dict(r)
        nz, iv = load_bars(s, d)
        o['interval'] = iv
        if not nz:
            o.update(status='excluded', reason='no intraday data on Yahoo (1m/2m/5m)')
            res.append(o); continue
        ds, splits = daily_series(s)
        prev = [x for x in ds if x['d'] < d and x['c'] is not None]
        today = [x for x in ds if x['d'] == d]
        m_high = max(x['h'] for x in nz)
        m_close = nz[-1]['c']
        pc = None; pc_src = None; factor = 1.0
        notes = []
        if prev:
            pc_daily = prev[-1]['c']
            # split adjustment: Yahoo daily history is adjusted for later reverse splits, 1m bars are as-traded.
            if today and today[0]['h'] and m_high:
                hr = today[0]['h'] / m_high
                if hr > 1.15 or hr < 0.87:
                    factor = hr
                    notes.append(f'daily bars split-adjusted x{hr:.2f} vs as-traded 1m; prior close rescaled')
            pc = pc_daily / factor
            pc_src = f"daily close {prev[-1]['d']}"
            # sanity: compare with prior session 1m last trade when factor != 1 or always cheap
            p1, pd_, _ = prev_session_1m_close(s, d)
            if p1 and abs(pc / p1 - 1) > 0.08:
                notes.append(f'prior-session 1m last {p1:.4f} ({pd_}) differs from daily prior close {pc:.4f} (kept daily; prior 1m may be on a different split basis)')
        else:
            p1, pd_, _ = prev_session_1m_close(s, d)
            if p1:
                pc = p1; pc_src = f'prior session {pd_} last 1m trade (daily history missing on Yahoo)'
        if pc is None:
            o.update(status='excluded', reason='prior close unavailable on Yahoo')
            res.append(o); continue
        hi_pct = (m_high / pc - 1) * 100
        last_pct = (m_close / pc - 1) * 100
        # time when +50% and +30% first reached (non-zero-volume bars)
        t50 = next((x['t'] for x in nz if x['h'] >= 1.5 * pc), '')
        t30 = next((x['t'] for x in nz if x['h'] >= 1.3 * pc), '')
        sp_today = [x for x in splits if x[0] == d]
        if sp_today:
            notes.append(f'reverse/forward split effective {d}: {sp_today[0][1]}')
        o.update(prev_close=round(pc, 4), prev_close_src=pc_src, rth_high=m_high, high_pct=round(hi_pct, 1),
                 last_pct=round(last_pct, 1), first_50pct_time=t50, first_30pct_time=t30,
                 dollar_vol=round(sum(x['c'] * x['v'] for x in nz)), notes='; '.join(notes))
        if hi_pct >= 50:
            o.update(status='included', reason='')
        else:
            o.update(status='excluded', reason=f'RTH high only {hi_pct:.1f}% over prior close (<50%)')
        if s == 'NXTC':
            o.update(status='excluded', reason='NXTC stale quote (excluded by rule)')
        res.append(o)
    json.dump(res, open(f'{OUT}/universe_verified.json', 'w'), indent=1)
    keys = ['date', 'ticker', 'first_alert_time', 'first_alert_src', 'sources', 'status', 'reason', 'prev_close',
            'prev_close_src', 'rth_high', 'high_pct', 'last_pct', 'first_30pct_time', 'first_50pct_time', 'dollar_vol', 'interval', 'notes']
    with open(f'{OUT}/universe_verified.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(res)
    inc = [x for x in res if x['status'] == 'included']
    print('candidates', len(res), 'included', len(inc), 'excluded', len(res) - len(inc))
    for x in res:
        if x['status'] != 'included' or x.get('notes'):
            print(x['date'], x['ticker'], x['status'], x['reason'], '| pc', x.get('prev_close'), x.get('prev_close_src'), '| hi%', x.get('high_pct'), '|', x.get('notes', ''))

if __name__ == '__main__':
    main()
