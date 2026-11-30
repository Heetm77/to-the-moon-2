"""Milestone 2 plots (11-14)."""
from common import *
G=pd.read_csv(f"{WORK}/m2_event_grid.csv"); P=pd.read_pickle(f"{WORK}/m2.pkl"); P4=pd.read_pickle(f"{WORK}/p4.pkl")
SEL=(4,140)                                         # selected configuration (rule: best net Sharpe at 2 bps among configs with >=0.2 round trips per pair per day)
RT_MAKER,RT_TAKER=6.0,15.0                          # median round-trip cost per unit of pair exposure, bps (2 and 5 bps fee per side per leg)
# ---- 11: edge by signal strength at each horizon
fig,axes=plt.subplots(1,4,figsize=(14,3.6))
for ax,hh in zip(axes,(1,4,8,24)):
    g=pd.read_csv(f"{WORK}/m2_edge_by_strength_{hh}h.csv",index_col=0)
    x=np.arange(len(g)); ax.bar(x,g["mean"],color="#1F4E9A" if hh==1 else "#9AA5B1")
    ax.errorbar(x,g["mean"],yerr=2*g["sem"],fmt="none",ecolor="k",lw=0.8,capsize=2)
    ax.axhline(0,color="k",lw=0.8); ax.set_xticks(x,g.index,rotation=45,fontsize=7.5)
    ax.set_title(f"Next {hh}h"); ax.set_xlabel("Signal strength |s|")
axes[0].set_ylabel("Realised move in forecast direction (bps)")
fig.suptitle("Only the 1-hour forecast has a move that grows with signal strength; at 4h, 8h and 24h it is noise (bars = mean, lines = ±2 s.e.)",fontweight="bold",fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/11_m2_horizons.png",bbox_inches="tight"); plt.close()
# ---- 12: economics of the 1h signal
g=pd.read_csv(f"{WORK}/m2_edge_by_strength.csv",index_col=0); H=pd.read_csv(f"{WORK}/m2_edge_heat.csv",index_col=0)
fig,(a1,a2)=plt.subplots(1,2,figsize=(13,4.4),gridspec_kw={"width_ratios":[1.5,1]})
x=np.arange(len(g)); a1.bar(x,g["mean"],color="#1F4E9A"); a1.errorbar(x,g["mean"],yerr=2*g["sem"],fmt="none",ecolor="k",lw=0.8,capsize=2)
for xx,sh in zip(x,g["share_%"]): a1.text(xx,-1.6,f"{sh:.0f}%" if sh>=1.5 else f"{sh:.1f}%",ha="center",fontsize=7.5,color="#555555")
a1.text(-0.9,-1.6,"share\nof time",ha="right",va="center",fontsize=7,color="#555555")
a1.axhline(RT_TAKER,color="#C0392B",ls="--",lw=1.2); a1.text(len(g)-0.5,RT_TAKER+0.3,"Round-trip cost, taker fees (15 bps)",color="#C0392B",ha="right",fontsize=8)
a1.axhline(RT_MAKER,color="#E8901A",ls="--",lw=1.2); a1.text(len(g)-0.5,RT_MAKER+0.3,"Round-trip cost, maker fees (6 bps)",color="#E8901A",ha="right",fontsize=8)
a1.axhline(0,color="k",lw=0.8); a1.set_ylim(-2.4,17); a1.set_xticks(x,g.index); a1.set_xlabel("Signal strength |s| (forecast ÷ its typical size)")
a1.set_ylabel("Average move in the forecast direction, next 1h (bps)"); a1.set_title("A stronger signal means a bigger move, but never as big as the cost")
v=H.values; im=a2.imshow(v,cmap="Blues",vmin=0,vmax=8,aspect="auto")
for i in range(v.shape[0]):
    for j in range(v.shape[1]): a2.text(j,i,f"{v[i,j]:.1f}",ha="center",va="center",fontsize=9,color="white" if v[i,j]>5 else "black")
a2.set_xticks(range(H.shape[1]),H.columns); a2.set_yticks(range(H.shape[0]),H.index)
a2.set_xlabel("Pair's current 1-hour volatility (bps)"); a2.set_ylabel("Signal strength |s|"); a2.set_title("Average move (bps): biggest when volatility is high")
fig.savefig(f"{FIG}/12_m2_edge_economics.png",bbox_inches="tight"); plt.close()
# ---- M1 trading layer: break-even fee
d5=P4["daily"]["6. + trading layer (smoothing, no-trade band)"]; d2=P4["daily"]["6. + trading layer (smoothing, no-trade band) [maker]"]
legs=(d5.cost.sum()-d2.cost.sum())/3e-4; spread=d2.cost.sum()-legs*2e-4
be_m1=(d5.gross.sum()-spread)/legs*1e4; rt_m1=d5.turn.mean()/2
sel=G[(G.k==SEL[0])&(G.v==SEL[1])].iloc[0]; be_m2=sel.breakeven_fee_bps
print("break-even fee M1 layer",round(be_m1,2),"round trips/day",round(rt_m1,2),"| M2 selected",round(be_m2,2),"rt/day",round(sel.round_trips_per_pair_per_day,2))
# ---- 13: frontier
fig,ax=plt.subplots(figsize=(8.5,5))
cols={0:"#B8C4D6",60:"#7F9BC8",100:"#3D63A8",140:"#16306B"}
for vv,gg in G.groupby("v"):
    ax.scatter(gg.round_trips_per_pair_per_day,gg.breakeven_fee_bps,s=60,color=cols[vv],label=f"volatility ≥ {vv} bps" if vv else "no volatility filter",zorder=3)
    for _,r in gg.iterrows(): ax.annotate(f"s>{int(r.k)}",(r.round_trips_per_pair_per_day,r.breakeven_fee_bps),textcoords="offset points",xytext=(5,4),fontsize=7)
ax.scatter([rt_m1],[be_m1],marker="D",s=70,color="#C0392B",zorder=4,label="Milestone 1 trading layer")
ax.scatter([sel.round_trips_per_pair_per_day],[be_m2],s=220,facecolors="none",edgecolors="#16A085",lw=2,zorder=5,label="Selected (s>4, volatility ≥ 140 bps)")
ax.axhline(5,color="#C0392B",ls="--",lw=1); ax.text(7.5,5.08,"Taker fee (5 bps)",color="#C0392B",fontsize=8,ha="right")
ax.axhline(2,color="#E8901A",ls="--",lw=1); ax.text(7.5,2.08,"Maker fee (2 bps)",color="#E8901A",fontsize=8,ha="right")
ax.set_xscale("log"); ax.set_xlabel("Round trips per pair per day (log scale)"); ax.set_ylabel("Break-even fee (bps per side per leg)"); ax.set_ylim(0,5.6)
ax.legend(frameon=False,fontsize=8,loc="upper right",bbox_to_anchor=(1,0.86))
ax.set_title("Trading less often, only in volatile periods, raises the break-even fee (all days included)")
fig.savefig(f"{FIG}/13_m2_frontier.png",bbox_inches="tight"); plt.close()
# ---- robustness: how much depends on a handful of days?
d=P["daily"][SEL]
def be_excl(dd,n,legs_col="legs",spread_col="spread"):
    x=dd.drop(dd.gross.sort_values(ascending=False).index[:n]) if n else dd
    return (x.gross.sum()-x[spread_col].sum())/x[legs_col].sum()*1e4
m1=pd.DataFrame({"gross":d5.gross,"legs":(d5.cost-d2.cost)/3e-4}); m1["spread"]=d2.cost-m1.legs*2e-4
rob=pd.DataFrame({"Milestone 1 trading layer":[be_excl(m1,n) for n in (0,1,3,5)],"Milestone 2 event strategy":[be_excl(d,n) for n in (0,1,3,5)]},index=["all days","excl. best day","excl. best 3 days","excl. best 5 days"])
top=d.gross.sort_values(ascending=False)
rob.to_csv(f"{WORK}/m2_robustness.csv"); print(rob.round(2).to_string())
print("M2 top days (% gross):",(top.head(3)*100).round(2).to_dict(),"share of total from best 3:",round(top.head(3).sum()/d.gross.sum(),2),"days traded",int((d.dpos>0).sum()),"of",len(d))
be_m2x=rob.iloc[2,1]; be_m1x=rob.iloc[2,0]
# ---- 14: final-slide plot v2
fig,(a1,a2)=plt.subplots(1,2,figsize=(13.5,4.8),gridspec_kw={"width_ratios":[1.5,1]})
m1t=d5.net.cumsum()*100; a1.plot(m1t.index,m1t.values,color="#9AA5B1",lw=1.6,label=f"Milestone 1, taker fees: {m1t.values[-1]:+.0f}% (runs off the chart)")
for fee,c,l in [(0,"#16A085","Milestone 2, before fees"),(2,"#E8901A","Milestone 2, maker fees (2 bps)"),(5,"#C0392B","Milestone 2, taker fees (5 bps)")]:
    net=(d.gross-d.spread-d.legs*fee/1e4).cumsum()*100 if fee else d.gross.cumsum()*100
    a1.plot(net.index,net.values,color=c,lw=2,label=f"{l}: {net.values[-1]:+.1f}%")
a1.annotate("18–19 Jan 2025:\n40% of all profit",xy=(pd.Timestamp("2025-01-19"),12),xytext=(pd.Timestamp("2024-06-10"),17),fontsize=8,arrowprops=dict(arrowstyle="->",lw=0.8))
a1.axhline(0,color="k",lw=0.8); a1.set_ylim(-40,25); a1.set_ylabel("Cumulative return per unit of pair exposure (%)")
a1.legend(frameon=False,fontsize=8,loc="lower right"); a1.set_title("Out-of-sample, Jun 2023 – Jul 2025")
names=["Milestone 1\ntrading layer","Milestone 2\nevent strategy","Milestone 2\nwithout its\nbest 3 days"]; vals=[be_m1,be_m2,be_m2x]
bars=a2.bar(names,vals,color=["#9AA5B1","#1F4E9A","#8FA8D6"],width=0.6)
for b,vv in zip(bars,vals): a2.text(b.get_x()+b.get_width()/2,vv+0.08,f"{vv:.1f} bps",ha="center",fontweight="bold")
a2.axhline(5,color="#C0392B",ls="--",lw=1.2); a2.text(2.45,5.08,"Taker fee (5 bps)",color="#C0392B",fontsize=8,ha="right")
a2.axhline(2,color="#E8901A",ls="--",lw=1.2); a2.text(2.45,2.08,"Maker fee (2 bps)",color="#E8901A",fontsize=8,ha="right")
a2.set_ylim(0,5.8); a2.set_ylabel("Break-even fee (bps per side per leg)"); a2.set_title("Final metric: the fee the strategy can afford")
fig.suptitle("Final-slide plot (v2): the signal can reliably afford about 1 bp of fees; exchange fees are 2–5 bps",fontweight="bold")
fig.savefig(f"{FIG}/14_final_plot_v2.png",bbox_inches="tight"); plt.close()
for fee in (0,2,5):
    net=(d.gross-d.spread-d.legs*fee/1e4) if fee else d.gross; print("M2 selected cum % @",fee,round(net.sum()*100,2),"sharpe",round(net.mean()/net.std()*np.sqrt(365),2))
print("M1 taker cum %",round(m1t.values[-1],1),"n round trips M2:",round(d.dpos.sum()/2*10))
y=d.groupby(d.index.year).apply(lambda x: pd.Series({"gross_%":x.gross.sum()*100,"round_trips":x.dpos.sum()/2*10,"breakeven_fee":(x.gross.sum()-x.spread.sum())/x.legs.sum()*1e4,"net_2bps_%":(x.gross-x.spread-x.legs*2e-4).sum()*100}))
y.to_csv(f"{WORK}/m2_selected_by_year.csv"); print(y.round(2).to_string())
