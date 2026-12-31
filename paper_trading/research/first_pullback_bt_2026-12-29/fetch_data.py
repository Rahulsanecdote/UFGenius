#!/usr/bin/env python3
"""Fetch Yahoo daily (3mo, with split events) and intraday bars for candidate runners. Caches to cache/."""
import json, os, time, urllib.request, datetime as dt, sys
from zoneinfo import ZoneInfo
ET = ZoneInfo('America/New_York')
OUT = '/workspace/research/first_pullback_bt_2026-12-29'
C = f'{OUT}/cache'
UA = {'User-Agent': 'Mozilla/5.0'}

def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            err = e
            time.sleep(2 + 3 * i)
    return {'error': str(err)}

def daily(sym):
    p = f'{C}/daily_{sym}.json'
    if os.path.exists(p): return json.load(open(p))
    j = get(f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1d&range=3mo&events=div,splits')
    if 'error' not in j:
        json.dump(j, open(p, 'w'))
    time.sleep(0.25)
    return j

def intraday(sym, date, interval):
    p = f'{C}/{interval}_{sym}_{date}.json'
    if os.path.exists(p): return json.load(open(p))
    d0 = dt.datetime.fromisoformat(date + 'T00:00:00').replace(tzinfo=ET)
    p1 = int(d0.timestamp()); p2 = int((d0 + dt.timedelta(days=1)).timestamp())
    j = get(f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval={interval}&period1={p1}&period2={p2}&includePrePost=false')
    if 'error' not in j:
        json.dump(j, open(p, 'w'))
    time.sleep(0.25)
    return j

def bars_of(j, date):
    try:
        res = j['chart']['result'][0]
    except Exception:
        return None
    ts = res.get('timestamp') or []
    q = res['indicators']['quote'][0]
    out = []
    for i, t in enumerate(ts):
        d = dt.datetime.fromtimestamp(t, ET)
        if d.strftime('%Y-%m-%d') != date: continue
        o, h, l, c, v = (q[k][i] for k in ('open', 'high', 'low', 'close', 'volume'))
        if None in (o, h, l, c): continue
        out.append({'t': d.strftime('%H:%M'), 'o': o, 'h': h, 'l': l, 'c': c, 'v': v or 0})
    return out

if __name__ == '__main__':
    rows = json.load(open(f'{OUT}/candidates.json'))
    syms = sorted({r['ticker'] for r in rows})
    bad = []
    for s in syms:
        j = daily(s)
        if 'error' in j or not (j.get('chart') or {}).get('result'):
            bad.append((s, str(j)[:150]))
    print('daily fetched', len(syms), 'bad', bad)
    miss = []
    cnt = {'1m': 0, '2m': 0, '5m': 0}
    for r in rows:
        s, d = r['ticker'], r['date']
        got = None
        for iv in ('1m', '2m', '5m'):
            j = intraday(s, d, iv)
            b = bars_of(j, d)
            if b:
                got = iv; break
        if got: cnt[got] += 1
        else: miss.append((d, s))
    print('intraday', cnt, 'missing', miss)
