"""Big-gainer anatomy + backtest of runner entries on yfinance 5m bars (Jul 30 - Oct 22 2026).
Everything an entry uses is known at the bar close that triggers it; fills are at the NEXT bar open."""
import pandas as pd, numpy as np, pickle, sys, math
from datetime import time as T
COST_MULT=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
TAG=sys.argv[2] if len(sys.argv)>2 else 'base'
daily=pd.read_csv('data/daily_movers_10pct.csv',parse_dates=['Date'])
bars=pickle.load(open('data/bars5m.pkl','rb'))
daily=daily[(daily.Date>='2026-07-30')&(daily.rvol_d>=1)&daily.sym.isin(bars)]

def spread(p):  # full quoted spread assumption
    return (0.03 if p<1 else 0.02 if p<5 else 0.01)*COST_MULT
SLIP=0.005*COST_MULT        # extra slippage per side (fraction)
STOP_SLIP=0.01*COST_MULT    # extra slippage on stop-market exits
RISK=0.60; ACCT=30.0

def buy_px(p): return p*(1+spread(p)/2+SLIP)
def sell_px(p,stop=False): return p*(1-spread(p)/2-SLIP-(STOP_SLIP if stop else 0))

def sim_long(rth,i_entry,stop,target_R=None,trail_ema=False,exit_time=T(15,55)):
    """enter at open of bar i_entry; returns dict or None"""
    if i_entry>=len(rth): return None
    o=rth.Open.iloc[i_entry]; ent=buy_px(o)
    if stop>=o: return None
    risk_ps=ent-stop*(1-spread(stop)/2-SLIP-STOP_SLIP)   # realistic per-share loss if stopped
    tgt=None if target_R is None else ent+target_R*risk_ps
    ema=rth.Close.ewm(span=9,adjust=False).mean()
    for j in range(i_entry,len(rth)):
        b=rth.iloc[j]; t=rth.index[j].time()
        if b.Low<=stop:
            px=min(b.Open,stop) if j>i_entry else stop
            ex=sell_px(px,True); why='stop'; break
        if tgt is not None and b.High>=tgt/(1-spread(tgt)/2-SLIP):
            ex=tgt; why='target'; break
        if t>=exit_time:
            ex=sell_px(b.Close); why='eod'; break
        if trail_ema and j>i_entry and b.Close<ema.iloc[j]:
            if j+1<len(rth): ex=sell_px(rth.Open.iloc[j+1]); why='ema_exit'; j+=1
            else: ex=sell_px(b.Close); why='ema_exit'
            break
    else:
        ex=sell_px(rth.Close.iloc[-1]); why='eod'
    R=(ex-ent)/risk_ps
    sh=math.floor(min(RISK/risk_ps, ACCT/ent)) if risk_ps>0 else 0
    return dict(entry_time=rth.index[i_entry],entry_open=o,entry_fill=ent,stop=stop,exit_fill=ex,exit_why=why,
                risk_ps=risk_ps,R=R,shares=sh,pnl_usd=sh*(ex-ent),tradable=sh>=1)

def sim_short(rth,i_entry,stop):
    if i_entry>=len(rth): return None
    o=rth.Open.iloc[i_entry]; ent=sell_px(o)
    if stop<=o: return None
    risk_ps=stop*(1+spread(stop)/2+SLIP+STOP_SLIP)-ent
    for j in range(i_entry,len(rth)):
        b=rth.iloc[j]
        if b.High>=stop:
            px=max(b.Open,stop) if j>i_entry else stop; ex=px*(1+spread(px)/2+SLIP+STOP_SLIP); why='stop'; break
        if rth.index[j].time()>=T(15,55): ex=buy_px(b.Close); why='eod'; break
    else: ex=buy_px(rth.Close.iloc[-1]); why='eod'
    R=(ent-ex)/risk_ps; sh=math.floor(min(RISK/risk_ps,ACCT/ent))
    return dict(entry_time=rth.index[i_entry],entry_open=o,entry_fill=ent,stop=stop,exit_fill=ex,exit_why=why,
                risk_ps=risk_ps,R=R,shares=sh,pnl_usd=sh*(ent-ex),tradable=sh>=1)

anat=[]; trades=[]
for _,r in daily.iterrows():
    x=bars[r.sym]; day=r.Date.strftime('%Y-%m-%d')
    try: dd=x.loc[day]
    except KeyError: continue
    pm=dd.between_time('04:00','09:25'); rth=dd.between_time('09:30','15:55')
    if len(rth)<20: continue
    pc=r.pc; adv=r.adv20
    if not (adv>0): continue
    pmv=pm.Volume.sum(); pmh=pm.High.max() if len(pm) else np.nan
    cumv=pmv+rth.Volume.cumsum()
    chg=rth.Close/pc-1
    tp=(rth.High+rth.Low+rth.Close)/3; vwap=(tp*rth.Volume).cumsum()/rth.Volume.cumsum().replace(0,np.nan)
    ema9=rth.Close.ewm(span=9,adjust=False).mean()
    # halt proxy: gap >= 10 min between consecutive RTH 5m bars
    dt=rth.index.to_series().diff().dt.total_seconds().div(60)
    halts=int((dt>=10).sum())
    # REAL-TIME candidate trigger: bar closing <=10:00 (start<=09:55), close >= +10% vs prev close,
    # cumulative (premarket+RTH) volume >= 1.0 x 20d avg DAILY volume (~>=4-5x time-of-day RVOL by 10:00)
    early=rth.index.time<=T(9,55)
    trig=np.where(early&(chg.values>=0.10)&(cumv.values>=1.0*adv))[0]
    hi=rth.High.max(); i_hi=int(np.argmax(rth.High.values)); cl=rth.Close.iloc[-1]
    a=dict(sym=r.sym,date=day,pc=pc,adv20=adv,gap=rth.Open.iloc[0]/pc-1,pm_vol_x_adv=pmv/adv,
           pm_high_chg=(pmh/pc-1) if pmh==pmh else np.nan,hi_chg=hi/pc-1,cl_chg=cl/pc-1,
           day_rvol=rth.Volume.sum()/adv+pmv/adv,time_of_high=rth.index[i_hi].strftime('%H:%M'),
           fade_from_high=(hi-cl)/(hi-pc) if hi>pc else np.nan, halt_gaps=halts,triggered=len(trig)>0,
           big=(cl/pc-1>=0.30)|(hi/pc-1>=0.30))
    if len(trig):
        it=trig[0]; px=rth.Close.iloc[it]
        a.update(trig_time=rth.index[it].strftime('%H:%M'),trig_chg=px/pc-1,
                 post_trig_upside=(rth.High.iloc[it+1:].max()/px-1) if it+1<len(rth) else np.nan,
                 trig_to_close=cl/px-1, share_of_move_after_trig=(max(rth.High.iloc[it+1:].max(),px)-px)/(hi-pc) if hi>pc and it+1<len(rth) else np.nan)
    anat.append(a)
    # S3 opening-range / premarket-high break (candidate known at 09:35: gap>=10%, (yfinance PM volume is 0 -> no PM-volume filter)):
    if rth.Open.iloc[0]/pc-1>=0.10:
        lvl=max(rth.High.iloc[0], pmh if pmh==pmh else 0); orl=rth.Low.iloc[0]
        for m in range(1,len(rth)):
            if rth.index[m].time()>T(10,55): break
            if rth.High.iloc[m]>lvl:
                sub=rth.copy(); sub.iloc[m,sub.columns.get_loc('Open')]=max(rth.Open.iloc[m],lvl)
                b3=dict(sym=r.sym,date=day,trig_time=rth.index[m],trig_chg=lvl/pc-1)
                for tg,name in [(2,'S3_orb_pmh_2R'),(None,'S3_orb_pmh_EOD')]:
                    res=sim_long(sub,m,orl,target_R=tg)
                    if res: trades.append({**b3,**res,'strategy':name})
                break
    if not len(trig): continue
    it=trig[0]; base=dict(sym=r.sym,date=day,trig_time=rth.index[it],trig_chg=chg.iloc[it])
    # S1 early surge: buy next bar open; stop = trigger bar low
    for tg,name in [(2,'S1_surge_2R'),(None,'S1_surge_EOD'),('ema','S1_surge_ema9trail')]:
        res=sim_long(rth,it+1,rth.Low.iloc[it],target_R=tg if tg!='ema' else None,trail_ema=(tg=='ema'))
        if res: trades.append({**base,**res,'strategy':name})
    # S1w: same entry, WIDER stop (lower of trigger-bar low and 12% below next open) so costs are a smaller share of R
    if it+1<len(rth):
        wst=min(rth.Low.iloc[it],rth.Open.iloc[it+1]*0.88)
        for tg,name in [(None,'S1w_surge_wide_EOD'),('ema','S1w_surge_wide_ema9trail'),(3,'S1w_surge_wide_3R')]:
            res=sim_long(rth,it+1,wst,target_R=tg if tg!='ema' else None,trail_ema=(tg=='ema'))
            if res: trades.append({**base,**res,'strategy':name})
    # S2 first pullback to 9EMA/VWAP after trigger, before 12:00: pullback bar low<=ema9 (or vwap) and close>vwap;
    # entry = buy-stop above pullback bar high on following bars (within 3 bars); stop = pullback bar low
    for k in range(it+1,len(rth)):
        if rth.index[k].time()>T(11,55): break
        if (rth.Low.iloc[k]<=max(ema9.iloc[k],vwap.iloc[k])) and rth.Close.iloc[k]>vwap.iloc[k]:
            trigpx=rth.High.iloc[k]
            for m in range(k+1,min(k+4,len(rth))):
                if rth.High.iloc[m]>trigpx:
                    # stop-entry fill: max(open,trigger) on bar m -> approximate by using a synthetic 'open'
                    sub=rth.copy(); fillpx=max(rth.Open.iloc[m],trigpx); sub.iloc[m,sub.columns.get_loc('Open')]=fillpx
                    for tg,name in [(2,'S2_pullback_2R'),(None,'S2_pullback_EOD'),('ema','S2_pullback_ema9trail')]:
                        res=sim_long(sub,m,rth.Low.iloc[k],target_R=tg if tg!='ema' else None,trail_ema=(tg=='ema'))
                        if res: trades.append({**base,**res,'strategy':name})
                    break
            break
    # S4 halt-resume proxy: first >=10min RTH bar gap after trigger, before 14:00, price up >=20%,
    # resume bar closes above pre-halt close -> buy next open, stop = resume bar low
    for k in range(it+1,len(rth)):
        if rth.index[k].time()>T(14,0): break
        if dt.iloc[k]>=10 and chg.iloc[k-1]>=0.20:
            if rth.Close.iloc[k]>rth.Close.iloc[k-1]:
                res=sim_long(rth,k+1,rth.Low.iloc[k],target_R=2)
                if res: trades.append({**base,**res,'strategy':'S4_haltresume_2R'})
            break
    # S5 late-day short (REFERENCE ONLY; no borrow/locate cost): up>=30% at 14:00 bar close and below VWAP -> short, stop=HOD
    k14=np.where(rth.index.time==T(14,0))[0]
    if len(k14):
        k=k14[0]
        if chg.iloc[k]>=0.30 and rth.Close.iloc[k]<vwap.iloc[k]:
            res=sim_short(rth,k+1,rth.High.iloc[:k+1].max()*1.01)
            if res: trades.append({**base,**res,'strategy':'S5_lateshort_ref'})

A=pd.DataFrame(anat); Tr=pd.DataFrame(trades)
A.to_csv(f'anatomy_{TAG}.csv',index=False); Tr.to_csv(f'trades_{TAG}.csv',index=False)
print('days',len(A),'big',A.big.sum(),'triggered',A.triggered.sum(),'trades',len(Tr))
