
import pandas as pd, numpy as np, json, csv
exec(open('/workspace/trading/weekly_scorecard.py').read().split("W0=")[0])
# append scorecard rows
new=[
['2026-11-23','DELL','long',304.25,295.00,322.75,'gapped past entry (skipped)','','Opened 376.50, 7.8R past trigger; 0.15R gate skip; not counted'],
['2026-11-24','ANF','long',158.10,152.90,168.50,'gapped past entry (skipped)','','Opened 161.41 (0.63R past trigger); skip by 0.15R gate; not counted'],
['2026-11-24','DLTR','long',156.35,150.90,167.25,'open at close',-0.31,'Filled 10:55; same-day close 154.66; stop 150.90 not hit Tue; hold-through: stopped Fri 11-27 09:40 (-1.00R)'],
['2026-11-24','BENF','long',0.775,0.68,0.965,'target',2.00,'Filled 10:30 (5m bars); target 0.965 hit 13:20; day high 1.10. Paper ORP book exited -0.11R at 12:16'],
['2026-11-25','LI','long',11.55,11.30,12.05,'open at close',1.36,'Filled 12:15; same-day close 11.89 (+1.36R mark); hold-through: target hit Fri 11-27 open (+2.00R)'],
['2026-11-25','WDAY','short',160.95,164.25,154.35,'not filled','','Opened 175.02; never reached 160.95'],
['2026-11-27','XP','long',17.70,16.75,19.60,'not filled','','Opened 17.29, day high 17.34; never reached 17.70'],
['2026-11-27','BABA','long',90.75,88.90,94.80,'not filled','','Day high 90.58; never reached 90.75'],
]
import os
ex=open('/workspace/trading/scorecard.csv').read()
have={(r[0],r[1]) for r in new if (r[0]+','+r[1]+',') in ex}
with open('/workspace/trading/scorecard.csv','a') as f:
    if not ex.endswith('\n'): f.write('\n')
    w=csv.writer(f)
    for r in new:
        if (r[0],r[1]) not in have: w.writerow(r)
sc=pd.read_csv('/workspace/trading/scorecard.csv')
sc['Rn']=pd.to_numeric(sc.R,errors='coerce'); f=sc[sc.Rn.notna()]
print('ALLTIME ideas',len(sc),'graded',len(f),'wins',(f.Rn>0).sum(),'sumR',round(f.Rn.sum(),2),'hit',round((f.Rn>0).mean(),2))
print(sc.outcome.value_counts().to_dict())
# daily closes
cache={}
def lastclose(t):
    if t in cache: return cache[t]
    try:
        b=yf(t,'1d','3mo'); v=[x for x in b if x[0][:10]<='2026-11-27'][-1]; cache[t]=(v[0][:10],v[4])
    except Exception as e: cache[t]=None
    return cache[t]
def mdd(s):
    c=np.cumsum(s); 
    if len(c)==0: return 0
    p=np.maximum.accumulate(np.concatenate([[0],c]))[1:]; return round(float((c-p).min()),2)
def bh(trs):  # trs: list of (symbol, qty, entry)
    seen={}; tot=0; un=[]
    for s,q,e in trs:
        if s in seen: continue
        seen[s]=1
        lc=lastclose(s)
        if lc is None: un.append(s); continue
        tot+=q*(lc[1]-e)
    return round(tot,2),un
T=pd.read_csv('/workspace/trading/tier_trades.csv')
def trades_from(df):
    out=[];op={}
    for _,r in df.iterrows():
        k=(r.tier,r.strategy,r.symbol)
        if r.event=='OPEN': op[k]={'open':r.time,'sym':r.symbol,'qty':r.qty,'entry':r.price,'pnl':0.0,'strat':r.strategy,'tier':r.tier}
        elif r.event in('PARTIAL','CLOSE') and k in op:
            op[k]['pnl']+=r.realized_pnl
            if r.event=='CLOSE': op[k]['R']=r.r_multiple; op[k]['close']=r.time; out.append(op.pop(k))
    return pd.DataFrame(out)
TT=trades_from(T)
def summ(g,name):
    if len(g)==0: print(name,'0 trades');return
    g=g.sort_values('close'); print(name,'trades',len(g),'win%',round((g.pnl>0).mean()*100),'avgR',round(g.R.mean(),3),'pnl',round(g.pnl.sum(),2),'mddPnl',mdd(g.pnl.values),'mddR',mdd(g.R.values))
wk=TT[TT.close>='2026-11-23']
print('--- TIER all-time'); 
for t in ['TIER_100','TIER_200','TIER_500']: summ(TT[TT.tier==t],t)
print('--- TIER week')
for t in ['TIER_100','TIER_200','TIER_500']: summ(wk[wk.tier==t],t)
print('--- tier x strategy base all-time')
TT['base']=TT.strat.str.replace(r'_(100|200|500)$','',regex=True)
for b,g in TT.groupby('base'): summ(g,b)
print('--- B&H tier all-time (first entry per symbol, same qty) and week')
for t in ['TIER_100','TIER_200','TIER_500']:
    g=TT[TT.tier==t].sort_values('open'); print(t,'all',bh(list(zip(g.sym,g.qty,g.entry))), 'week', bh(list(zip(wk[wk.tier==t].sym,wk[wk.tier==t].qty,wk[wk.tier==t].entry))))
# legacy paper_trades $30 baseline
P=pd.read_csv('/workspace/trading/paper_trades.csv')
L=P[P.strategy.isin(['BRK','ORB','FPB','HOD_COIL','ODP','ORB_TRL','HTF','EMA9_SURF','VWAP_SPRING','MOM','AFT_2ND_LEG','BGF'])].copy()
print(P[~P.strategy.str.contains('_(100|200|500)$')].strategy.value_counts().to_dict())
L=P[~P.strategy.str.contains('_(100|200|500)$')].copy(); L['prev']=L.groupby('strategy').book_pnl.shift(1).fillna(0); L['dp']=L.book_pnl-L.prev
S=L[L.side.isin(['sell','sell_partial'])].copy(); print('legacy sell rows',len(S),S.time.min(),S.time.max())
S['Rn']=pd.to_numeric(S.R,errors='coerce')
def lsum(g,name):
    if len(g)==0: print(name,'0');return
    g=g.sort_values('time'); print(name,'exits',len(g),'win%',round((g.dp>0).mean()*100),'avgR',round(g.Rn.mean(),3),'pnl',round(g.dp.sum(),2),'mddPnl',mdd(g.dp.values),'mddR',mdd(g.Rn.fillna(0).values))
lsum(S,'$30 baseline ALL'); lsum(S[S.time>='2026-11-23'],'$30 baseline WEEK')
for b,g in S.groupby('strategy'): lsum(g,'book '+b)
B=L[L.side=='buy']; print('B&H $30', bh(list(zip(B.symbol,B.qty,B.price))))
print('book B&H'); 
for b,g in B.groupby('strategy'): print(b,bh(list(zip(g.symbol,g.qty,g.price))))
