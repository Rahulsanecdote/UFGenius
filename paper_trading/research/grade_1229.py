
import yfinance as yf, pandas as pd, json, warnings
warnings.filterwarnings('ignore')
D='2026-12-29'
syms=['XRX','CRML','AGLT','MSTR','SNTI','NCPL','AUC','YDDL','WTF','CSAI','LNKS','RGTI','QBTS','NLST','DNA','IAM','SKIL']
bars={}
for s in syms:
    try:
        df=yf.Ticker(s).history(start=D,end='2026-12-30',interval='1m',prepost=False)
        df.index=df.index.tz_convert('America/New_York')
        df=df.between_time('09:30','15:59')
        bars[s]=df
        print('#',s,len(df), df.index[0].strftime('%H:%M') if len(df) else None, round(df.Close.iloc[-1],4) if len(df) else None)
    except Exception as e: print('#',s,'ERR',e)
def at(df,t):
    x=df[df.index.strftime('%H:%M')<=t]; return float(x.Close.iloc[-1]) if len(x) else None
def sim(s,side,entry,stop,target,start,label):
    df=bars.get(s)
    if df is None or not len(df): print(label,'NO DATA'); return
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
    print(label, s, side, 'E',entry,'S',stop,'stop%%',round(risk/entry*100,2),'T',target,'->',res[0], round(res[1],2),'R', res[2].strftime('%H:%M') if res[2] is not None else '', 'MFE',round(mfe,2),'1550',c)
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
    df=bars[s]; d=df[df.index.strftime('%H:%M')>='09:40']
    print('  ',s,'open',round(df.Open.iloc[0],4),'@0940',at(df,'09:40'),'postHigh',round(d.High.max(),4),d.High.idxmax().strftime('%H:%M'),'postLow',round(d.Low.min(),4),d.Low.idxmin().strftime('%H:%M'),'1550',at(df,'15:50'))
print('== WATCHLIST')
for s,side,lvl,e,st,tg,touch in [('XRX','long',2.09,2.10,1.95,2.82,False),('CRML','long',3.85,3.86,3.55,6.05,True),('AGLT','long',16.90,16.91,16.45,18.27,False)]:
    info(s); t=trig5(s,side,lvl,touch); print('  trigger',t)
    if t:
        sim(s,side,e,st,tg,t[0] if touch else t[0],'  WL planned-entry')
        sim(s,side,t[1],st,tg,t[0],'  WL actual-trigger-px') if not touch else None
        print('  chaseR', round(((t[1]-e) if side=='long' else (e-t[1]))/abs(e-st),2))
print('== IDEAS')
for s,side,lvl,e,st,tg,touch in [('CRML','long',3.85,3.86,3.49,4.60,False),('MSTR','short',62.24,62.20,64.25,58.10,True),('XRX','long',2.15,2.16,1.94,2.60,False)]:
    info(s); t=trig5(s,side,lvl,touch); print('  trigger',t)
    if t:
        sim(s,side,e,st,tg,t[0],'  ID planned-entry')
        print('  chaseR', round(((t[1]-e) if side=='long' else (e-t[1]))/abs(e-st),2))
print('== PENNY PMH')
sim('SNTI','long',1.91,1.65,2.865,'09:35','  SNTI'); info('SNTI')
sim('NCPL','long',0.6101,0.5067,0.9151,'10:26','  NCPL'); info('NCPL')
print('== GAP_FLAG')
for s,t,p in [('AUC','10:45',2.3541),('YDDL','10:48',1.38),('SNTI','11:56',1.775),('WTF','12:55',1.16),('CSAI','14:25',3.8421),('LNKS','15:58',0.9955)]:
    df=bars.get(s)
    if df is None or not len(df): print(s,'NO DATA'); continue
    d=df[df.index.strftime('%H:%M')>t]
    if not len(d): print(s,t,'no bars after'); continue
    c=at(df,'15:50'); cl=float(df.Close.iloc[-1])
    print(' ',s,t,p,'hi %+.1f%% %s'%((d.High.max()/p-1)*100,d.High.idxmax().strftime('%H:%M')),'lo %+.1f%% %s'%((d.Low.min()/p-1)*100,d.Low.idxmin().strftime('%H:%M')),'1550 %+.1f%%'%((c/p-1)*100),'close %+.1f%%'%((cl/p-1)*100))
print('== LOGONLY')
for t,b,s,e,st,tg in [('09:56','ODP','RGTI',11.1708,10.9558,11.4933),('09:56','ODP','QBTS',9.357,9.1525,9.6637),('10:45','HTF','NLST',6.545,6.4506,6.6866),('11:02','ODP','DNA',7.0953,6.9092,7.3744),('11:40','HOD_COIL','IAM',22.8971,22.62,23.3127),('15:01','POWER_HOUR_HOD','SKIL',4.645,4.5363,4.8407)]:
    sim(s,'long',e,st,tg,t,'  '+b+' '+t)
