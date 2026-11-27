import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math, warnings, collections
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import pilot

geno, segmap = pilot.load_table("data/his3/his3_all.csv","mutant","DMS_score")
singles={next(iter(k)):v for k,v in geno.items() if len(k)==1}
ms=float(np.mean(list(singles.values())))
bgs=pilot.build_backgrounds(geno,"general",0.9,15)
X,y,gb,gs,mut=[],[],[],[],[]
for bi,(bg,fbg,pairs) in enumerate(bgs):
    for m,fc in pairs:
        X.append(pilot.featurize(m,bg,fbg,singles,ms)); y.append(fc-fbg)
        gb.append(bi); gs.append(segmap.get(bg,"?")); mut.append(m)
X=np.array(X); y=np.array(y); gb=np.array(gb); gs=np.array(gs); mut=np.array(mut)
# featurize column order: 0 s_m, 1 missing, 2-7 residue deltas, 8 isP, 9 isG,
#                         10 position, 11 log dist-to-bg, 12 f_bg, 13 n_mut
IDX={"s_m":0,"position":10}
SETS={
 "full (14 features)":            list(range(14)),
 "minus position":                [i for i in range(14) if i!=10],
 "minus s_m (additive feature)":  [i for i in range(14) if i!=0],
 "generic chemistry only":        [i for i in range(14) if i not in (0,10)],
}
def per_bg(pred):
    o=[]
    for b in np.unique(gb):
        m=gb==b
        if m.sum()<5 or np.std(y[m])<1e-9: continue
        r=spearmanr(y[m],pred[m]).correlation
        if r is not None and not math.isnan(r): o.append(r)
    v=np.array(o); return v.mean(), v.std(ddof=1)/math.sqrt(len(v))
def cv(cols, groups, ns, add_identity=False):
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=ns).split(X,y,groups=groups):
        Xtr, Xte = X[tr][:,cols], X[te][:,cols]
        if add_identity:   # target-encode mutation identity using TRAIN folds only
            tbl=collections.defaultdict(list)
            for m,v in zip(mut[tr],y[tr]): tbl[m].append(v)
            g=float(np.mean(y[tr]))
            enc=lambda arr: np.array([[np.mean(tbl[m]) if m in tbl else g] for m in arr])
            Xtr=np.hstack([Xtr,enc(mut[tr])]); Xte=np.hstack([Xte,enc(mut[te])])
        pred[te]=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.08,
                  min_samples_leaf=20,random_state=0).fit(Xtr,y[tr]).predict(Xte)
    return per_bg(pred)
print(f"rows {len(y)}  backgrounds {len(bgs)}  segments {len(set(gs))}")
print(f"\n{'feature set':<34}{'by BACKGROUND':>19}{'by SEGMENT':>19}{'gap':>8}")
for nm,cols in SETS.items():
    a,sa=cv(cols,gb,5); b,sb=cv(cols,gs,len(set(gs)))
    print(f"{nm:<34}{a:>12.3f} +/-{sa:.3f}{b:>12.3f} +/-{sb:.3f}{a-b:>8.3f}")
a,sa=cv(SETS["generic chemistry only"],gb,5,True)
b,sb=cv(SETS["generic chemistry only"],gs,len(set(gs)),True)
print(f"{'generic + mutation identity':<34}{a:>12.3f} +/-{sa:.3f}{b:>12.3f} +/-{sb:.3f}{a-b:>8.3f}")
