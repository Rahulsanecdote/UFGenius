
import pandas as pd, json, urllib.request, csv
from datetime import datetime, timezone, timedelta
ET=timezone(timedelta(hours=-5))
def yf(t,interval,rng):
    u=f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?interval={interval}&range={rng}'
    d=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=20))
    r=d['chart']['result'][0]; q=r['indicators']['quote'][0]; out=[]
    for i,ts in enumerate(r.get('timestamp',[])):
        v=[q[k][i] for k in('open','high','low','close')]
        if None in v: continue
        out.append([datetime.fromtimestamp(ts,tz=ET).strftime('%Y-%m-%d %H:%M')]+v)
    return out
W0='2026-11-23'
ideas=[i for i in csv.DictReader(open('/workspace/trading/ideas_log.csv')) if i['date']>=W0]
rows=[]
for I in ideas:
    t,d,dr=I['ticker'],I['date'],I['direction']; E,S,T=float(I['entry']),float(I['stop']),float(I['target'])
    try: bars=[b for b in yf(t,'5m','5d') if b[0]>=d+' 09:30' and b[0][11:]<'16:00']
    except Exception as e: rows.append([d,t,dr,E,S,T,'unverified','',f'no data {e}']);continue
    risk=abs(E-S); fill=None
    for i,b in enumerate(bars):
        if b[0][:10]!=d: break
        if b[3]<=E<=b[2]: fill=i;break
    if fill is None:
        db=[b for b in bars if b[0][:10]==d]
        rows.append([d,t,dr,E,S,T,'not filled','',f'open {db[0][1]}, day range {min(b[3] for b in db)}-{max(b[2] for b in db)}']);continue
    res=None
    for b in bars[fill:]:
        hs=b[3]<=S if dr=='long' else b[2]>=S
        ht=b[2]>=T if dr=='long' else b[3]<=T
        if hs or ht: res=('ambiguous' if hs and ht else 'stop' if hs else 'target',b);break
    last=bars[-1][4]
    if res:
        o,b=res; R=-1.0 if o=='stop' else abs(T-E)/risk if o=='target' else ''
        rows.append([d,t,dr,E,S,T,o,round(R,2) if R!='' else '',f'filled {bars[fill][0]}; {o} {b[0]}'])
    else:
        ur=(last-E)/risk if dr=='long' else (E-last)/risk
        rows.append([d,t,dr,E,S,T,'open',round(ur,2),f'filled {bars[fill][0]}; last {last} {bars[-1][0]} (mark-to-market)'])
for r in rows: print(r)
json.dump(rows,open('/workspace/trading/scorecard_week_2026-11-27.json','w'))
