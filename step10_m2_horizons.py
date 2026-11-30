"""Milestone 2 - forecast tests: longer horizons (4h, 8h, 24h), lead-lag features and slow spread gaps.
Same walk-forward as Milestone 1 (weekly refit, trailing 365 days, IC-weighted fit). Development period only."""
from m2_lib import *
base={"dir":DIR4,"cond":COND,"interact":["z1h","last_bar"]}
SPECS=[("M1 final model",base),
       ("+ lead-lag (last_5m, lead_btc, lead_btc5)",{"dir":DIR4+["last_5m","lead_btc","lead_btc5"],"cond":COND,"interact":["z1h","last_bar"]}),
       ("+ slow gaps (z72h, z168h)",{"dir":DIR4+["z72h","z168h"],"cond":COND,"interact":["z1h","last_bar","z24h_4h"]})]
rows=[]
for tgt in ["y1h","y4h","y8h","y24h"]:
    hh=int(tgt[1:-1]); n=hh*4
    for j,(name,spec) in enumerate(SPECS):
        pred,r=wf(spec,tgt)
        D=F.loc[pred.index,["pair","sig","beta",tgt]].copy(); D["pred"]=pred
        D["scale"]=D.groupby("pair").pred.transform(lambda s:s.abs().rolling(30*96,min_periods=96).median().shift(1))
        D["s"]=D.pred/D.scale; D=D.dropna(subset=["s",tgt])
        D["edge_bps"]=D[tgt]*D.sig*np.sqrt(n)*1e4*np.sign(D.s)          # realised move in the forecast direction, bps
        top=D[D.s.abs()>8].edge_bps
        rows.append({"horizon":f"{hh}h","model":name,**r,"edge_bps_all":D.edge_bps.mean(),"edge_bps_strong":top.mean(),"edge_se_strong":top.sem()*np.sqrt(n),"n_strong":len(top)})
        print({a:(round(b,4) if isinstance(b,float) else b) for a,b in rows[-1].items()},flush=True)
        if j==0:
            bins=[0,1,2,3,4,6,8,12,np.inf]; lab=["0-1","1-2","2-3","3-4","4-6","6-8","8-12",">12"]
            g=D.groupby(pd.cut(D.s.abs(),bins,labels=lab),observed=True).edge_bps.agg(["mean","sem","count"]); g["sem"]*=np.sqrt(n)   # widen for overlapping windows
            g.to_csv(f"{WORK}/m2_edge_by_strength_{hh}h.csv")
pd.DataFrame(rows).to_csv(f"{WORK}/m2_horizon.csv",index=False)
