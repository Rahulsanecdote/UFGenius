#!/usr/bin/env python3
"""Build candidate runner universe (date, ticker, first alert time) from scanner files."""
import json, glob, re, os, collections, datetime as dt
SCAN = '/workspace/scan'
OUT = '/workspace/research/first_pullback_bt_2026-12-29'
START, END = '2026-12-01', '2026-12-29'
cand = collections.defaultdict(lambda: collections.defaultdict(lambda: {'sources': set(), 'times': []}))

def add(d, t, src, tm=None):
    if not t or d < START or d > END: return
    c = cand[d][t]; c['sources'].add(src)
    if tm: c['times'].append((tm, src))

def hhmm(s):
    if not s: return None
    m = re.search(r'(\d\d:\d\d)', str(s))
    return m.group(1) if m else None

for f in sorted(glob.glob(f'{SCAN}/reported_2026-*.json')):
    d = os.path.basename(f)[9:19]
    j = json.load(open(f))
    if not isinstance(j, dict): print('skip nondict', f); continue
    for k in j.get('outlier_delivered_to_rahul') or []:
        add(d, k.split('|')[0], 'outlier_delivered')
    for k in j.get('penny_delivered_to_rahul') or []:
        add(d, k.split('|')[0], 'penny_delivered')
    for k, v in (j.get('penny_runner') or {}).items():
        t = v.get('symbol') or k.split('|')[0]
        tm = hhmm(v.get('first_alert')) or hhmm(v.get('signal_time')) or hhmm(v.get('flag_time'))
        add(d, t, 'penny_runner', tm)

for f in sorted(glob.glob(f'{SCAN}/alert_out/outlier_*.txt')):
    b = os.path.basename(f)  # outlier_YYYY-MM-DD_HHMMSS.txt
    _, d, hms = b[:-4].split('_')
    if d == '2026-12-25':  # Christmas holiday: files carry Dec 24 stale quotes
        continue
    ftime = hms[:2] + ':' + hms[2:4]
    for line in open(f):
        m = re.match(r'- \[(OUTLIER|STRONG_RUNNER)\] ([A-Z0-9.\-]+):', line)
        if not m: continue
        q = re.search(r'Quote as of (\d{4}-\d\d-\d\d)', line)
        if q and q.group(1) != d:
            continue  # stale quote from a prior session
        add(d, m.group(2), 'alert_out_outlier', ftime)

for f in sorted(glob.glob(f'{SCAN}/gapper/flagged_*.json')):
    d = os.path.basename(f)[8:18]
    for k, v in json.load(open(f)).items():
        add(d, k, 'gapper_flagged', hhmm(v.get('first_flag')))

rows = []
for d in sorted(cand):
    for t in sorted(cand[d]):
        c = cand[d][t]
        times = sorted(c['times'])
        rows.append({'date': d, 'ticker': t, 'first_alert_time': times[0][0] if times else '',
                     'first_alert_src': times[0][1] if times else '', 'sources': ';'.join(sorted(c['sources']))})
json.dump(rows, open(f'{OUT}/candidates.json', 'w'), indent=1)
import csv
with open(f'{OUT}/candidates.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
by = collections.Counter(r['date'] for r in rows)
print(dict(by)); print('total', len(rows), 'unique tickers', len({r['ticker'] for r in rows}))
print('missing time', sum(1 for r in rows if not r['first_alert_time']))
