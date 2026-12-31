import json, glob, csv, sys, warnings, re
warnings.filterwarnings("ignore")
sys.path.insert(0,'/workspace/scan')
import pandas as pd, yfinance as yf
from lib import outlier as ol
day='2026-12-07'
rep=json.load(open(f'/workspace/scan/reported_{day}.json'))
alerted=set(rep.get('delivered_to_rahul',[]))|{k.split('|')[0] for k in rep.get('penny_delivered_to_rahul',[])}|set(rep.get('outlier_delivered_to_rahul',[]))
syms={}
def add(s,src): syms.setdefault(s,set()).add(src)
for r in ol.rows_from_csv('latest.csv'): add(r,'latest.csv')
for r in csv.DictReader(open('fallback_movers_latest.csv')): add(r['symbol'],'fallback_movers')
for s in json.load(open(f'gapper/flagged_{day}.json')): add(s,'gapper_flagged')
for s in rep.get('tickers',[]): add(s,'early_tickers')
for k in rep.get('penny_runner',{}): add(k.split('|')[0],'penny_runner')
live,errs=ol.rows_from_live()
for s,r in live.items(): add(s,'live:'+r['src'])
print('universe',len(syms),errs)
L=list(syms)
intr=yf.download(L,period='5d',interval='5m',prepost=True,group_by='ticker',progress=False,threads=True,timeout=60)
daily=yf.download(L,period='15d',interval='1d',group_by='ticker',progress=False,threads=True,timeout=60)
res=[]
for s in L:
    try:
        d=intr[s].dropna(subset=['Close']); dd=daily[s].dropna(subset=['Close'])
        idx=d.index.tz_convert('America/New_York')
        d=d[idx.strftime('%Y-%m-%d')==day]
        prev=dd[dd.index.strftime('%Y-%m-%d')<day]
        if d.empty or prev.empty: continue
        pc=float(prev['Close'].iloc[-1])
        hi=float(d['High'].max()); last=float(d['Close'].iloc[-1])
        dv_last=float((d['Close']*d['Volume']).sum())
        # dollar volume to peak bar
        pk=d['High'].idxmax(); dv_pk=float((d.loc[:pk,'Close']*d.loc[:pk,'Volume']).sum())
        t_cross=None
        for t,row in d.iterrows():
            if row['High']/pc-1>=1.0: t_cross=t.tz_convert('America/New_York').strftime('%H:%M'); break
        res.append(dict(sym=s,pc=round(pc,4),last=round(last,4),last_chg=round((last/pc-1)*100,1),hod=round(hi,4),peak_chg=round((hi/pc-1)*100,1),
          dv_m=round(dv_last/1e6,2),dv_at_peak_m=round(dv_pk/1e6,2),first_100pct_bar=t_cross,alerted=s in alerted,
          bands=('in 0.5-10' if 0.5<=last<=10 else 'outside'),pc_band=('pc 1-10' if 1<=pc<=10 else 'pc outside 1-10'),src=','.join(sorted(syms[s]))[:60]))
    except Exception as e: pass
df=pd.DataFrame(res)
df.to_csv('/workspace/scan/outlier_backfill_2026-12-07.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
A=df[(df.peak_chg>=100)&(df.dv_m>=1)].sort_values('peak_chg',ascending=False)
print('=== >=100% (peak or last) with >=$1M, by peak'); print(A.drop(columns=['src']).to_string(index=False))
B=df[(df.peak_chg>=50)&(df.peak_chg<100)&(df.dv_m>=1)].sort_values('peak_chg',ascending=False)
print('=== 50-100% peak, >=$1M'); print(B.drop(columns=['src']).to_string(index=False))
