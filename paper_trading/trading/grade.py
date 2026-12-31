import json
B=json.load(open('bars_wk.json'))
ideas=[
("2026-10-12","BMY","long",(60.00,60.40),58.55,63.20),
("2026-10-12","CRM","long",(234.0,236.0),228.50,248.0),
("2026-10-12","IREN","long",(36.20,36.50),34.50,40.20),
("2026-10-14","ALB","long",99.50,96.80,105.0),
("2026-10-14","HPE","short",65.40,67.60,61.0),
("2026-10-15","WMT","long",118.0,116.0,122.0),
("2026-10-15","ERIC","long",10.50,10.08,11.35),
("2026-10-15","RKLB","short",55.0,57.20,None),
("2026-10-16","AA","long",41.40,40.20,43.80),
("2026-10-16","TRV","short",372.0,378.0,360.0),
("2026-10-16","CRWV","short",66.50,70.0,59.50),
]
for d,t,dirn,E,S,T in ideas:
    bars=[b for b in B[t] if b[0]>=d]
    lo,hi=(E if isinstance(E,tuple) else (E,E))
    e=(lo+hi)/2
    print(f"\n{d} {t} {dirn} E={E} S={S} T={T}")
    # daily summary
    days={}
    for b in bars:
        k=b[0][:10]; o=days.setdefault(k,[b[1],b[2],b[3],b[4]])
        o[1]=max(o[1],b[2]); o[2]=min(o[2],b[3]); o[3]=b[4]
    for k,v in days.items(): print("  ",k,"O %.2f H %.2f L %.2f C %.2f"%tuple(v))
    fill=None
    for i,b in enumerate(bars):
        if b[3]<=hi and b[2]>=lo: fill=i;break
    if fill is None: print("  NOT FILLED"); continue
    print("  fill bar",bars[fill])
    risk=abs(e-S)
    res=None
    for b in bars[fill:]:
        hs = b[3]<=S if dirn=="long" else b[2]>=S
        ht = (T is not None) and (b[2]>=T if dirn=="long" else b[3]<=T)
        if hs and ht: res=("BOTH",b);break
        if hs: res=("STOP",b);break
        if ht: res=("TARGET",b);break
    last=bars[-1][4]
    ur=(last-e)/risk if dirn=="long" else (e-last)/risk
    print("  result",res,"risk %.3f tgtR %s lastR %.2f last %.2f"%(risk, None if T is None else round(abs(T-e)/risk,2), ur,last))
    # MFE/MAE after fill
    post=bars[fill:]
    print("  post-fill high %.2f low %.2f"%(max(b[2] for b in post),min(b[3] for b in post)))
