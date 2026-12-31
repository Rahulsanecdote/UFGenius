import yfinance as yf, pandas as pd, json, warnings, csv, os, sys, re
warnings.filterwarnings('ignore')
sys.path.insert(0,'/workspace/scan')
from lib.data import alpaca_headers, alpaca_bars
from concurrent.futures import ThreadPoolExecutor
D='2026-12-30'
wl=json.load(open(f'/workspace/trading/premarket_watchlist_{D}.json'))['watchlist']
ideas=[r for r in csv.DictReader(open('/workspace/trading/ideas_log.csv')) if r['date']==D]
rep=json.load(open(f'/workspace/scan/reported_{D}.json'))
log=[]
seen={}
for r in csv.DictReader(open('/workspace/trading/lab_daily/paper_log_only_signals.csv')):
    if r['time'].startswith(D):
        k=(r['book'],r['symbol'])
        if k not in seen:
            r=dict(r); r['count']=1; seen[k]=r; log.append(r)
        else: seen[k]['count']+=1
journal=[r for r in csv.DictReader(open('/workspace/trading/trade_journal.csv')) if r['date']==D]
syms=list(dict.fromkeys([w['symbol'] for w in wl]+[i['ticker'] for i in ideas]+[a['symbol'] for a in rep['penny_runner'].values()]+[r['symbol'] for r in log]+[j['symbol'] for j in journal]))
CACHE='/workspace/research/grade_1230_bars.pkl'
use_alpaca=alpaca_headers() is not None
def fetch(s):
    try:
        if use_alpaca:
            df=alpaca_bars(s,interval='1m',prepost=False,start=D,end='2026-12-31')
        else:
            df=yf.Ticker(s).history(start=D,end='2026-12-31',interval='1m',prepost=False)
        if df is None or not len(df): return s,None,'NO DATA'
        df.columns=[str(c).title() for c in df.columns]
        df.index=df.index.tz_convert('America/New_York')
        df=df[df.index.strftime('%Y-%m-%d')==D].between_time('09:30','15:59').dropna(subset=['Open','High','Low','Close'])
        interval='1m'
        if not len(df):
            df=yf.Ticker(s).history(start=D,end='2026-12-31',interval='5m',prepost=False)
            df.index=df.index.tz_convert('America/New_York')
            df=df.between_time('09:30','15:59').dropna(subset=['Open','High','Low','Close'])
            interval='5m'
        return s,df,interval
    except Exception as e: return s,None,'ERR '+str(e)
bars={}
if '--cached' in sys.argv and os.path.exists(CACHE):
    bars=pd.read_pickle(CACHE)
else:
    with ThreadPoolExecutor(8) as ex:
        for s,df,st in ex.map(fetch,syms):
            if df is not None and len(df): bars[s]=df
            else: print('#',s,st)
    pd.to_pickle(bars,CACHE)
print('source','Alpaca' if use_alpaca else 'Yahoo Finance 1m')
for s in syms:
    df=bars.get(s)
    if df is None or not len(df): print('#',s,'NO DATA'); continue
    print('#',s,len(df),df.index[0].strftime('%H:%M'),df.index[-1].strftime('%H:%M'),'close',round(float(df.Close.iloc[-1]),4))
def at(df,t):
    x=df[df.index.strftime('%H:%M')<=t]; return float(x.Close.iloc[-1]) if len(x) else None
def sim(s,side,entry,stop,target,start,label):
    df=bars.get(s)
    if df is None or not len(df): print(label,'NO DATA'); return None
    risk=abs(entry-stop)
    d=df[(df.index.strftime('%H:%M')>start)&(df.index.strftime('%H:%M')<='15:50')]
    mfe=0;res=None
    for ts,r in d.iterrows():
        hi,lo=r.High,r.Low
        if side=='long':
            hs=lo<=stop; ht=target is not None and hi>=target
            mfe=max(mfe,(hi-entry)/risk)
        else:
            hs=hi>=stop; ht=target is not None and lo<=target
            mfe=max(mfe,(entry-lo)/risk)
        if hs and ht: res=('BOTH-bar->stop',-1.0,ts); break
        if hs: res=('stop',-1.0,ts); break
        if ht: res=('target',abs(target-entry)/risk,ts); break
    c=at(df,'15:50')
    if res is None:
        R=((c-entry) if side=='long' else (entry-c))/risk; res=('flat1550',R,None)
    print(label, s, side, 'E',entry,'S',stop,'stop%',round(risk/entry*100,2),'T',target,'->',res[0], round(res[1],2),'R', res[2].strftime('%H:%M') if res[2] is not None else '', 'MFE',round(mfe,2),'1550',None if c is None else round(c,4))
    return res[1]
def trig5(s,side,level,touch=False):
    df=bars.get(s)
    if df is None or not len(df): return None
    d=df[df.index.strftime('%H:%M')>='09:40']
    if touch:
        hit=d[d.High>level] if side=='long' else d[d.Low<level]
        return (hit.index[0].strftime('%H:%M'), float(hit.Close.iloc[0])) if len(hit) else None
    f=df.resample('5min').agg({'Open':'first','High':'max','Low':'min','Close':'last'}).dropna()
    f=f[f.index.strftime('%H:%M')>='09:40']
    hit=f[f.Close>level] if side=='long' else f[f.Close<level]
    if not len(hit): return None
    t=hit.index[0]+pd.Timedelta(minutes=5)
    return (t.strftime('%H:%M'), float(hit.Close.iloc[0]))
def info(s):
    df=bars.get(s)
    if df is None or not len(df): print('  ',s,'NO DATA'); return
    d=df[df.index.strftime('%H:%M')>='09:40']
    print('  ',s,'open',round(float(df.Open.iloc[0]),4),'@0940',round(at(df,'09:40'),4),'postHigh',round(float(d.High.max()),4),d.High.idxmax().strftime('%H:%M'),'postLow',round(float(d.Low.min()),4),d.Low.idxmin().strftime('%H:%M'),'1550',round(at(df,'15:50'),4))

def grade_plans(title,plans):
    print('==',title)
    for s,side,lvl,e,st,tg in plans:
        info(s)
        if s not in bars: continue
        df=bars[s]; t=trig5(s,side,lvl); print('  trigger',lvl,t)
        if not t: continue
        before=df[df.index.strftime('%H:%M')<t[0]]
        inv=before[before.Low<=st] if side=='long' else before[before.High>=st]
        if len(inv): print('  INVALIDATED before/at trigger:',inv.index[0].strftime('%H:%M'),round(float(inv.Low.iloc[0] if side=='long' else inv.High.iloc[0]),4))
        print('  chaseR',round(((t[1]-e) if side=='long' else (e-t[1]))/abs(e-st),2))
        # Trigger time is the end of the confirming 5m bar. No bars completed before that time
        # can be traded, so include the bar that starts exactly at trigger time.
        prev=(pd.Timestamp(D+' '+t[0])-pd.Timedelta(minutes=1)).strftime('%H:%M')
        if t[0]> '15:50': print('  after flatten'); continue
        sim(s,side,e,st,tg,prev,'  planned-entry')
        if e!=t[1] and ((side=='long' and t[1]>st) or (side=='short' and t[1]<st)):
            sim(s,side,t[1],st,tg,prev,'  actual-trigger-px')
        nxt=df[df.index.strftime('%H:%M')>=t[0]]
        if len(nxt): print('  next-bar open',nxt.index[0].strftime('%H:%M'),round(float(nxt.Open.iloc[0]),4))

wlplans=[]
for w in wl:
    lv=w['levels']
    m=re.findall(r'\d+\.\d+',w['trigger'])
    lvl=float(m[0]) if m else float(lv['pm_high'])
    wlplans.append((w['symbol'],w['side'],lvl,w['entry'],w['stop'],None))
grade_plans('WATCHLIST',wlplans)
idplans=[]
for i in ideas:
    ns=i['notes']
    m=re.search(r'(?:5m close|5-min close)\s*([<>])\s*\$?(\d+(?:\.\d+)?)',ns,re.I)
    e=float(i['entry']); lvl=float(m.group(2)) if m else e
    idplans.append((i['ticker'],i['direction'],lvl,e,float(i['stop']),float(i['target'])))
grade_plans('IDEAS',idplans)

print('== EXECUTED')
for j in journal:
    s=j['symbol']
    if s not in bars: print(s,'NO DATA'); continue
    df=bars[s]; en=j['entry_time'][11:16]; xt=j['exit_time'][11:16]
    d=df[(df.index.strftime('%H:%M')>=en)&(df.index.strftime('%H:%M')<=xt)]
    sim(s,'long',float(j['fill_price']),float(j['stop']),None,(pd.Timestamp(D+' '+en)-pd.Timedelta(minutes=1)).strftime('%H:%M'),'  '+j['book'])
    oldst=re.search(r'stop (\d+\.\d+) below',j['thesis'])
print('== NRG DETAIL')
if 'NRG' in bars:
 df=bars['NRG']
 f=df.resample('5min').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()
 tp=(df.High+df.Low+df.Close)/3
 vw=(tp*df.Volume).cumsum()/df.Volume.cumsum()
 f['VWAP']=vw.resample('5min').last()
 print(f.between_time('09:30','10:25').round(3).to_string())
 print('1m 10:18-10:24'); print(df.between_time('10:18','10:24')[['Open','High','Low','Close']].round(3).to_string())
 print('times', {t:round(at(df,t),3) for t in ['09:45','10:00','10:30','12:00','13:59','14:05','14:30','15:50','15:59']})

print('== PENNY')
for k,a in rep['penny_runner'].items():
 s=a['symbol']; t=a['first_alert'][11:16]; p=float(a['price'])
 if a.get('setup')=='PMH_BREAK':
   sim(s,'long',p,float(a['stop']),a.get('t1_+50%'),t,'  PMH_BREAK '+t)
 df=bars.get(s)
 if df is None or not len(df): print(s,'NO DATA'); continue
 d=df[df.index.strftime('%H:%M')>t]
 if not len(d): print(s,t,'no bars after'); continue
 c=at(df,'15:50'); cl=float(df.Close.iloc[-1])
 d50=d[d.index.strftime('%H:%M')<='15:50']
 print(' ',a.get('setup'),s,t,p,'hi %+.1f%% %s'%((d.High.max()/p-1)*100,d.High.idxmax().strftime('%H:%M')),'lo %+.1f%% %s'%((d.Low.min()/p-1)*100,d.Low.idxmin().strftime('%H:%M')),
   ('pre1550 hi %+.1f%% lo %+.1f%%'%((d50.High.max()/p-1)*100,(d50.Low.min()/p-1)*100)) if len(d50) else '',
   '1550 %+.1f%% (%.4f)'%((c/p-1)*100,c),'close %+.1f%%'%((cl/p-1)*100))

print('== LOGONLY')
out=[]
for r in log:
 t=r['time'][11:16]; s=r['symbol']; e=float(r['entry']); st=float(r['stop']); tg=float(r['target'])
 v=sim(s,'long',e,st,tg,t,'  '+r['book']+' '+t+' x'+str(r['count']))
 if v is not None: out.append((r['book'],s,t,(e-st)/e*100,round(v,2)))
print('logonly net',round(sum(x[4] for x in out),2),'n',len(out))
groups={}
for b,s,t,pct,v in out:
 for g in [b,'stop<2%' if pct<2 else 'stop>=2%','time<10:30' if t<'10:30' else ('time 10:30-12:00' if t<'12:00' else 'time>=12:00')]:
  groups.setdefault(g,[]).append(v)
for g,v in groups.items():
 print(' ',g,'n',len(v),'wins',sum(x>0 for x in v),'sum',round(sum(v),2),'avg',round(sum(v)/len(v),3))
