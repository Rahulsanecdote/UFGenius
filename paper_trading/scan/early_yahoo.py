
import json, requests, pandas as pd, datetime as dt, subprocess, sys
subprocess.run(['/workspace/scan/py','/workspace/scan/fallback_movers.py'],capture_output=True,timeout=240)
d=json.load(open('/workspace/scan/fallback_movers_latest.json'))
rep=json.load(open('/workspace/scan/reported_2026-11-23.json'))
cands=[m for m in d['movers'] if 1.5<=(m.get('change_pct') or 0)<=7 and (m.get('market_cap') or 0)>=3e8 and (m.get('price') or 0)>=1 and m['symbol'] not in rep.get('tickers',[])]
print('gen',d['generated_at'],'cands',len(cands))
UA={'User-Agent':'Mozilla/5.0'}; today=dt.date.today().isoformat()
for m in cands:
  s=m['symbol']
  try:
    j=requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}',params={'interval':'5m','range':'10d','includePrePost':'true'},headers=UA,timeout=15).json()['chart']['result'][0]
    q=j['indicators']['quote'][0]
    df=pd.DataFrame(dict(t=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert('America/New_York'),h=q['high'],l=q['low'],c=q['close'],v=q['volume'])).dropna()
    df['d']=df.t.dt.date.astype(str); df['hm']=df.t.dt.strftime('%H:%M')
    rth=df[(df.hm>='09:30')&(df.hm<'16:00')]; days=sorted(rth.d.unique())
    if today not in days: continue
    i=days.index(today); pv=rth[rth.d==days[i-1]]; pdh=pv.h.max(); pc=m.get('prev_close') or pv.c.iloc[-1]
    pm=df[(df.d==today)&(df.hm<'09:30')]; pmh=pm.h.max() if len(pm) else float('nan')
    td=rth[(rth.d==today)&(rth.v>0)]; o=td[td.hm<'09:45']; orh=o.h.max(); orl=o.l.min()
    last=j['meta'].get('regularMarketPrice'); hod=td.h.max()
    vw=(td.v*(td.h+td.l+td.c)/3).sum()/td.v.sum()
    hist=rth[(rth.d!=today)&(rth.hm.isin(list(td.hm)))].groupby('d').v.sum().mean()
    l3=list(td.tail(3).hm); h3=rth[(rth.d!=today)&(rth.hm.isin(l3))].groupby('d').v.sum().mean()
    pdh5=rth[rth.d.isin(days[max(0,i-5):i])].h.max()
    chg=(last/pc-1)*100; rv=td.v.sum()/hist; rv3=td.tail(3).v.sum()/h3
    lv=[l for l in [orh,pmh,pdh,pdh5] if l==l]
    press=[n for n,l in zip(['orh','pmh','pdh','pdh5'],[orh,pmh,pdh,pdh5]) if l==l and last>=l*0.99]
    ok= 2<=chg<=6 and rv3>=2 and last>vw and press
    if rv3>=1.5 or ok:
      print(('**' if ok else '  '),s,dict(last=last,chg=round(chg,2),mcap_b=round(m['market_cap']/1e9,2),orh=round(orh,3),orl=round(orl,3),pmh=round(pmh,3),pdh=round(pdh,3),pdh5=round(pdh5,3),hod=round(hod,3),lod=round(td.l.min(),3),vwap=round(vw,3),rvol=round(rv,2),rv_last15=round(rv3,2),press=press,dvol_m=round((td.v*td.c).sum()/1e6,1),last6vol=list(td.v.tail(6).astype(int))))
  except Exception as e: print(s,'ERR',e)
