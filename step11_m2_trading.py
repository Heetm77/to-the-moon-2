"""Milestone 2 - cost-aware trading of the Milestone 1 forecast.
Trade only when the forecast is unusually strong AND the pair is currently volatile enough for the move to matter,
hold for the 1-hour forecast horizon, and measure the BREAK-EVEN FEE (the all-in fee per side per leg at which net PnL = 0).
Development period only (walk-forward out-of-sample, Jun 2023 - Jul 2025). Holdout Aug-Nov 2025 is NOT touched."""
import step7_model as M
from common import *
F=M.F
HS=M.HALF_SPREAD_BPS
HOLD=4                                               # bars = the 1-hour forecast horizon

def load_final_forecast():
    P=pd.read_pickle(f"{WORK}/p4.pkl")
    return P["preds"]["6. + trading layer (smoothing, no-trade band)"]      # same forecasts as iteration 5/6 of Milestone 1

def prepare(pred):
    D=F.loc[pred.index,["time","pair","sig","beta","volratio","r_exec","y1h"]].copy(); D["pred"]=pred
    # signal strength: forecast relative to its own trailing 30-day median size (shifted one bar: past-only)
    D["scale"]=D.groupby("pair").pred.transform(lambda s:s.abs().rolling(30*96,min_periods=96).median().shift(1))
    D["s"]=D.pred/D.scale
    D["vol1h_bps"]=D.sig*np.exp(D.volratio)*2*1e4   # the pair's current (last-day) 1-hour spread volatility, in bps
    return D

def event_backtest(D,k,v,hold=HOLD):
    """Per pair: enter sign(s) when |s|>k and vol1h_bps>=v; hold `hold` bars; extend if the condition still holds; flip on an opposite signal."""
    out=[]
    for pid,d in D.groupby("pair"):
        s=d.s.values; vol=d.vol1h_bps.values; n=len(d); pos=np.zeros(n); cur=0; left=0
        for i in range(n):
            fire=(not np.isnan(s[i])) and abs(s[i])>k and vol[i]>=v
            if fire:
                cur=int(np.sign(s[i])); left=hold
            elif left>0:
                left-=1
                if left==0: cur=0
            pos[i]=cur
        a,b=pid.split("-"); dpos=np.abs(np.diff(pos,prepend=0))
        legs=dpos*(1+d.beta.values)                                  # notional traded across both legs, per $1 of coin A
        spread=dpos*(HS[a]+d.beta.values*HS[b])/1e4                  # half-spread paid
        out.append(pd.DataFrame({"time":d.time.values,"pair":pid,"gross":pos*np.nan_to_num(d.r_exec.values),"legs":legs,"spread":spread,"dpos":dpos,"inpos":np.abs(pos)}))
    return pd.concat(out)

def summarise(B,npairs=10):
    day=pd.to_datetime(B.time).dt.floor("D")
    daily=B.groupby(day)[["gross","legs","spread","dpos","inpos"]].sum()/npairs
    yrs=len(daily)/365
    gross=daily.gross.sum(); legs=daily.legs.sum(); spr=daily.spread.sum()
    res={"round_trips_per_pair_per_day":daily.dpos.mean()/2,"time_in_market_%":B.inpos.mean()*100,
         "gross_%/yr":gross/yrs*100,"gross_bps_per_round_trip":gross/(daily.dpos.sum()/2)*1e4 if daily.dpos.sum()>0 else np.nan,
         "breakeven_fee_bps":(gross-spr)/legs*1e4 if legs>0 else np.nan}
    for fee in (0,1,2,5):
        net=daily.gross-daily.spread-daily.legs*fee/1e4
        res[f"net_%/yr@{fee}bps"]=net.mean()*365*100
        res[f"sharpe@{fee}bps"]=net.mean()/net.std()*np.sqrt(365) if net.std()>0 else np.nan
    return res,daily

if __name__=="__main__":
    pred=load_final_forecast(); D=prepare(pred)
    # ---- 1. how big is the move when the forecast is strong? (the economics of the signal)
    E=D.dropna(subset=["s","y1h","vol1h_bps"]).copy()
    E["edge_bps"]=E.y1h*E.sig*2*1e4*np.sign(E.s)     # realised next-1h pair return in the forecast's direction, bps (after the 1-bar delay)
    E["rt_taker"]=2*(5+5*E.beta); E["rt_maker"]=2*(2+2*E.beta)
    bins=[0,1,2,3,4,6,8,12,np.inf]; lab=["0-1","1-2","2-3","3-4","4-6","6-8","8-12",">12"]
    g=E.groupby(pd.cut(E.s.abs(),bins,labels=lab),observed=True).edge_bps.agg(["mean","sem","count"]); g["sem"]*=2; g["share_%"]=g["count"]/len(E)*100   # sem doubled: hourly windows overlap 4x
    g.to_csv(f"{WORK}/m2_edge_by_strength.csv"); print(g.round(2).to_string())
    vb=pd.cut(E.vol1h_bps,[0,40,80,120,np.inf],labels=["<40","40-80","80-120",">120"]); sb=pd.cut(E.s.abs(),[0,2,4,8,np.inf],labels=["<2","2-4","4-8",">8"])
    H=E.groupby([sb,vb],observed=True).edge_bps.mean().unstack(); H.to_csv(f"{WORK}/m2_edge_heat.csv")
    Hn=E.groupby([sb,vb],observed=True).edge_bps.count().unstack(); Hn.to_csv(f"{WORK}/m2_edge_heat_n.csv")
    print(H.round(1).to_string()); print("median round-trip cost bps: taker",round(E.rt_taker.median(),1),"maker",round(E.rt_maker.median(),1))
    bp=E[E.s.abs()>8].groupby("pair").edge_bps.agg(["mean","count"]); bp.to_csv(f"{WORK}/m2_edge_by_pair.csv"); print(bp.round(2).to_string())
    # ---- 2. event strategy grid: signal threshold k x volatility threshold v
    rows=[];store={}
    for k in (2,4,8,12):
        for v in (0,60,100,140):
            B=event_backtest(D,k,v); r,daily=summarise(B); rows.append({"k":k,"v":v,**r}); store[(k,v)]=daily
            print({a:round(b,2) for a,b in rows[-1].items()},flush=True)
    G=pd.DataFrame(rows); G.to_csv(f"{WORK}/m2_event_grid.csv",index=False)
    pd.to_pickle({"daily":store,"E":E[["time","pair","s","vol1h_bps","edge_bps"]]},f"{WORK}/m2.pkl")
