"""Family vs Carpool lone-common gap, paired scenario bootstrap. Exploratory."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R=Path.home()/"code/shared-space-negotiation"
sys.path.insert(0,str(R/"analysis/discussion_effects"))
from s2_holdout import build
u=build()[0]; print(u.columns.tolist(),u.condition.unique())
hs=sorted(u.scenario_hash.unique()); IDX=np.random.default_rng(20261104).integers(0,len(hs),(2000,len(hs)))
rows=[]
for m in ["sonnet","luna","deepseek","pooled"]:
  x=u if m=="pooled" else u[u.model==m]
  for o in ["mentioned","reflected"]:
    a={}
    for c in ["S2-family","S2-carpool"]:
      for k in [1,0]:
        s=x[(x.condition==c)&(x["unique"]==k)].groupby("scenario_hash")[o]
        a[c,k]=(s.sum().reindex(hs,fill_value=0).to_numpy(float),s.size().reindex(hs,fill_value=0).to_numpy(float))
    r=lambda c,k,i=None:(a[c,k][0].sum()/a[c,k][1].sum() if i is None else a[c,k][0][i].sum(1)/a[c,k][1][i].sum(1))
    g=lambda c,i=None:r(c,1,i)-r(c,0,i)
    b=g("S2-family",IDX)-g("S2-carpool",IDX); bl=r("S2-family",1,IDX)-r("S2-carpool",1,IDX)
    rows.append(dict(model=m,outcome=o,lone_F=r("S2-family",1),lone_C=r("S2-carpool",1),common_F=r("S2-family",0),common_C=r("S2-carpool",0),lone_diff=r("S2-family",1)-r("S2-carpool",1),ld_lo=np.percentile(bl,2.5),ld_hi=np.percentile(bl,97.5),gap_diff=g("S2-family")-g("S2-carpool"),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
T=pd.DataFrame(rows);T.to_csv(R/"analysis/outputs/discussion_effects/s2_lone_gap.csv",index=False)
pd.set_option("display.width",200);print((T.set_index(["model","outcome"])*100).round(1).to_string())
