import json,csv
B=json.load(open('bars_wk2.json'))
ideas=list(csv.DictReader(open('ideas_log.csv')))
for I in ideas:
    d,t,dirn=I['date'],I['ticker'],I['direction']; E,S,T=float(I['entry']),float(I['stop']),float(I['target'])
    start=d+(' 09:45' if t=='RNG' else ' 09:30')
    bars=[b for b in B[t] if b[0]>=start]
    days={}
    for b in bars:
        k=b[0][:10]; o=days.setdefault(k,[b[1],b[2],b[3],b[4]])
        o[1]=max(o[1],b[2]); o[2]=min(o[2],b[3]); o[3]=b[4]
    print(f"\n{d} {t} {dirn} E={E} S={S} T={T}")
    for k,v in days.items(): print("  ",k,"O %.2f H %.2f L %.2f C %.2f"%tuple(v))
    fill=None
    for i,b in enumerate(bars):
        if b[3]<=E<=b[2]: fill=i;break
    if fill is None: print("  NOT FILLED"); continue
    print("  fill bar",bars[fill])
    risk=abs(E-S); res=None
    for b in bars[fill:]:
        hs = b[3]<=S if dirn=="long" else b[2]>=S
        ht = b[2]>=T if dirn=="long" else b[3]<=T
        if hs or ht: res=("BOTH" if hs and ht else "STOP" if hs else "TARGET",b);break
    last=bars[-1][4]
    ur=(last-E)/risk if dirn=="long" else (E-last)/risk
    print("  result",res,"tgtR %.2f lastR %.2f last %.2f"%(abs(T-E)/risk, ur,last))
