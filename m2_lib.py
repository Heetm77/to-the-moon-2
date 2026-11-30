"""Milestone 2 helpers: walk-forward at any horizon, and a cost-aware trading layer."""
import step7_model as M
from common import *
F=M.F
DIR4=["z1h","z4h_1h","z24h_4h","last_bar"]
COND=M.COND
def wf(spec,target="y1h",method="icw",train_days=365):
    hh=int(target[1:-1]); M.F["y"]=M.F[target]; M.GAP=pd.Timedelta(minutes=60*hh+15)
    pred,coefs=M.walk_forward(spec,method=method,train_days=train_days)
    D=F.loc[pred.index]; y=D[target].clip(-5,5).values
    ic=np.corrcoef(pred.values,y)[0,1]
    m=((D.time.dt.hour%hh==0)&(D.time.dt.minute==0)).values if hh<24 else ((D.time.dt.hour==0)&(D.time.dt.minute==0)).values
    icn=np.corrcoef(pred.values[m],y[m])[0,1]; n=m.sum()
    return pred,{"IC":ic,"IC_nonoverlap":icn,"t":icn*np.sqrt(n-2)/np.sqrt(1-icn**2),"n":int(n)}
