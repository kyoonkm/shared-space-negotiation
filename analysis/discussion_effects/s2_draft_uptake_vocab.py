"""Run provenance and words separating Family from Carpool drafts. Exploratory."""
import json,re,sys,collections
from pathlib import Path
import numpy as np, pandas as pd
R=Path.home()/"code/shared-space-negotiation"
s2={json.loads(l)["scenario_hash"] for l in open(R/"scenarios/study2_150.jsonl") if l.strip()}
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
KW=re.compile(r"\b(family|families|relative|parents?|mother|father|sister|brother|siblings?|child|kids?|strangers?|shared ride|carpool|rideshare|fellow passengers?)\b",re.I)
# wider social vocabulary, none of it in the paper's keyword list
SOC=re.compile(r"\b(together|everyone|everybody|others?|other passengers?|passengers?|occupants?|shared?|sharing|ride|riders?|we|us|our|group|privacy|private|personal|considerate|courtesy|polite|quiet for|bother|disturb\w*|loved ones?|home|bond\w*|bonding|conversation|chat\w*|talk\w*)\b",re.I)
T={}
for arm in ["S2-family","S2-carpool"]:
  for m in ["sonnet","luna","deepseek"]:
    prov=collections.Counter(); ts=[]
    for l in open(R/f"runs/study2/{arm}/{m}/calls.jsonl"):
      r=json.loads(l)
      if r["stage"]=="draft" and not r.get("error") and r["scenario_hash"] in s2:
        T[(arm,m,r["scenario_hash"],r["speaker"])]=r["response_text"] or ""
        prov[(r["execution"],r["model_returned"],r["provider_returned"])]+=1; ts.append(r["timestamp"][:16])
    print(arm,m,dict(prov),min(ts),max(ts))
print()
for m in ["sonnet","luna","deepseek"]:
  ks=[k for k in T if k[1]==m]; txt=[KW.sub(" ",T[k]) for k in ks]; y=np.array([k[0]=="S2-family" for k in ks])
  v=TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True); X=v.fit_transform(txt)
  c=LogisticRegression(max_iter=2000,C=10).fit(X,y); f=np.array(v.get_feature_names_out()); o=np.argsort(c.coef_[0])
  print(m,"FAMILY:",", ".join(f[o[-18:]][::-1])); print(m,"CARPOOL:",", ".join(f[o[:18]]))
  # AUC with broader social words removed too
  txt2=[SOC.sub(" ",t) for t in txt]; X2=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit_transform(txt2)
  pr=cross_val_predict(LogisticRegression(max_iter=2000,C=10),X2,y,groups=[k[2] for k in ks],cv=GroupKFold(5),method="predict_proba")[:,1]
  print(m,"AUC without social vocabulary",round(roc_auc_score(y,pr),3))
  for arm in ["S2-family","S2-carpool"]:
    a=[T[k] for k in ks if k[0]==arm]; print("  ",arm,"social-word drafts",round(np.mean([bool(SOC.search(t)) for t in a]),3),"words mean",round(np.mean([len(t.split()) for t in a]),1))
