import yfinance as yf, pandas as pd, json, sys, warnings, os
HERE=os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore")
syms=set()
for q in ["day_gainers","most_actives","small_cap_gainers","aggressive_small_caps","growth_technology_stocks"]:
    try:
        r=yf.screen(q,count=100)
        for x in r.get("quotes",[]):
            syms.add(x["symbol"])
    except Exception as e: print("screen err",q,e,file=sys.stderr)
watch="RNG CCI MXL RHI OMC EQNR KOS OVV WFRD MUR APA DVN COP OXY XOM CVX HAL SLB".split()
syms|=set(watch)
syms=[s for s in syms if "." not in s and "^" not in s]
print("n syms",len(syms),file=sys.stderr)
intr=yf.download(syms,period="5d",interval="5m",prepost=False,group_by="ticker",progress=False,threads=True,timeout=30)
daily=yf.download(syms,period="15d",interval="1d",group_by="ticker",progress=False,threads=True)
out=[]
for s in syms:
    try:
        d=intr[s].dropna(); dd=daily[s].dropna()
        if len(d): d=d[d.index.tz_convert("America/New_York").date==d.index.tz_convert("America/New_York")[-1].date()]
        if len(d)<4 or len(dd)<3: continue
        today=d.index[-1].date()
        prev=dd[dd.index.date<today]
        pc=prev["Close"].iloc[-1]; ph=prev["High"].iloc[-1]; h5=prev["High"].iloc[-5:].max(); h10=prev["High"].iloc[-10:].max()
        avgvol=prev["Volume"].iloc[-10:].mean()
        last=d["Close"].iloc[-1]; o=d["Open"].iloc[0]
        orh=d["High"].iloc[:6].max(); orl=d["Low"].iloc[:6].min()  # 30-min OR
        hod=d["High"].max(); lod=d["Low"].min()
        cum=d["Volume"].sum()
        v30=d["Volume"].iloc[-6:].mean(); vprior=d["Volume"].iloc[:-6].mean() if len(d)>6 else float('nan')
        nbars=len(d); frac=nbars/78
        out.append(dict(sym=s,last=round(last,2),chg=round((last/pc-1)*100,2),open=round(o,2),pc=round(pc,2),pdh=round(ph,2),h5=round(h5,2),h10=round(h10,2),
          orh=round(orh,2),orl=round(orl,2),hod=round(hod,2),lod=round(lod,2),rvol=round(cum/(avgvol*frac),2) if avgvol>0 else None,
          v30_vs_prior=round(v30/vprior,2) if vprior and vprior>0 else None, dollarvol_m=round(cum*last/1e6,1), lastbar=str(d.index[-1]), watch=s in watch))
    except Exception as e: pass
df=pd.DataFrame(out).sort_values("chg",ascending=False)
df.to_csv(os.path.join(HERE,"latest.csv"),index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
print(df.to_string(index=False))
