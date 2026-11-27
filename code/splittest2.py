import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, math, warnings, csv
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import pilot, zeroshot as Z

# evolutionary features that are defined for ANY position, so they can cross regions
wt=Z.load_wt(); seqs,colmap,scer=Z.load_msa(); cpl=Z.load_couplings()
AA20="ACDEFGHIKLMNPQRSTVWY"; PC=0.5
counts={p:collections.Counter(s[c] for s in seqs if s[c] in AA20) for p,c in colmap.items()}
def pssm(p,a):
    col=counts.get(p)
    if not col: return 0.0
    tot=sum(col.values())+PC*20
    return math.log((col.get(a,0)+PC)/tot)-math.log((col.get(wt.get(p,'A'),0)+PC)/tot)
def entropy(p):
    col=counts.get(p)
    if not col: return 0.0
    n=sum(col.values()); 
    return -sum((v/n)*math.log(v/n) for v in col.values() if v)
def cplsum(p):
    return sum(s for (i,j),s in cpl.items() if i==p or j==p)

geno, segmap = pilot.load_table("data/his3/his3_all.csv","mutant","DMS_score")
singles={next(iter(k)):v for k,v in geno.items() if len(k)==1}
ms=float(np.mean(list(singles.values())))
bgs=pilot.build_backgrounds(geno,"general",0.9,15)
Xb,Xe,y,gb,gs,add=[],[],[],[],[],[]
for bi,(bg,fbg,pairs) in enumerate(bgs):
    bgp=[pilot.parse_mut(m)[1] for m in bg]
    for m,fc in pairs:
        w_,p_,a_=pilot.parse_mut(m)
        Xb.append(pilot.featurize(m,bg,fbg,singles,ms))
        Xe.append([pssm(p_,a_), entropy(p_), cplsum(p_),
                   max((cpl.get((min(p_,q),max(p_,q)),0.0) for q in bgp), default=0.0),
                   sum(pssm(q, mm[-1]) for q,mm in zip(bgp,bg))])
        y.append(fc-fbg); gb.append(bi); gs.append(segmap.get(bg,"?")); add.append(singles.get(m,ms))
Xb=np.array(Xb); Xe=np.array(Xe); y=np.array(y); gb=np.array(gb); gs=np.array(gs); add=np.array(add)
print("rows",len(y),"| biophys feats",Xb.shape[1],"| evolutionary feats",Xe.shape[1])

def per_bg(pred):
    o=[]
    for b in np.unique(gb):
        m=gb==b
        if m.sum()<5 or np.std(y[m])<1e-9: continue
        r=spearmanr(y[m],pred[m]).correlation
        if r is not None and not math.isnan(r): o.append(r)
    v=np.array(o); return v.mean(), v.std(ddof=1)/math.sqrt(len(v))

def cv(X,groups,ns):
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=ns).split(X,y,groups=groups):
        pred[te]=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.08,
                   min_samples_leaf=20,random_state=0).fit(X[tr],y[tr]).predict(X[te])
    return per_bg(pred)

sets={"biophysical only":Xb,"evolutionary only":Xe,"both":np.hstack([Xb,Xe])}
print(f"\n{'feature set':<22}{'by BACKGROUND':>20}{'by SEGMENT':>20}")
m,s=per_bg(add); print(f"{'additive null':<22}{m:>13.3f} +/-{s:.3f}{m:>13.3f} +/-{s:.3f}")
m,s=per_bg(Xe[:,0]); print(f"{'zero-shot PSSM alone':<22}{m:>13.3f} +/-{s:.3f}{m:>13.3f} +/-{s:.3f}")
for nm,X in sets.items():
    a1,b1=cv(X,gb,5); a2,b2=cv(X,gs,len(set(gs)))
    print(f"{nm:<22}{a1:>13.3f} +/-{b1:.3f}{a2:>13.3f} +/-{b2:.3f}")
