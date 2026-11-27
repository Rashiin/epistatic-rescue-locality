import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, math, warnings, random
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
import pilot

geno, segmap = pilot.load_table("data/his3/his3_all.csv","mutant","DMS_score")
singles={next(iter(k)):v for k,v in geno.items() if len(k)==1}
ms=float(np.mean(list(singles.values())))
bgs=pilot.build_backgrounds(geno,"general",0.9,15)
print("backgrounds:",len(bgs))

X,y,gb,gs,add = [],[],[],[],[]
for bi,(bg,fbg,pairs) in enumerate(bgs):
    seg=segmap.get(bg,"?")
    for m,fc in pairs:
        X.append(pilot.featurize(m,bg,fbg,singles,ms)); y.append(fc-fbg)
        gb.append(bi); gs.append(seg); add.append(singles.get(m,ms))
X=np.array(X); y=np.array(y); gb=np.array(gb); gs=np.array(gs); add=np.array(add)
print("training rows:",len(y)," segments:",len(set(gs)))

def per_bg_rho(pred):
    out=[]
    for b in np.unique(gb):
        m=gb==b
        if m.sum()<5 or np.std(y[m])<1e-9: continue
        r=spearmanr(y[m],pred[m]).correlation
        if r is not None and not math.isnan(r): out.append(r)
    v=np.array(out); return v.mean(), v.std(ddof=1)/math.sqrt(len(v)), len(v)

MODELS={
 "ridge":        lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
 "hist_gbm":     lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                                       min_samples_leaf=20, random_state=0),
 "random_forest":lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               n_jobs=-1, random_state=0),
 "mlp":          lambda: make_pipeline(StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=(64,32), max_iter=600,
                                       early_stopping=True, random_state=0)),
}

def cv(groups, nsplit):
    out={}
    for name,mk in MODELS.items():
        pred=np.zeros(len(y))
        for tr,te in GroupKFold(n_splits=nsplit).split(X,y,groups=groups):
            mdl=mk().fit(X[tr],y[tr]); pred[te]=mdl.predict(X[te])
        out[name]=per_bg_rho(pred)
    return out

a,b,n = per_bg_rho(add)
print(f"\n{'model':<16}{'grouped by BACKGROUND':>26}{'grouped by SEGMENT':>24}{'drop':>9}")
print(f"{'additive null':<16}{a:>18.3f} +/-{b:.3f}{a:>16.3f} +/-{b:.3f}{'-':>9}")
r_bg = cv(gb, 5)
r_sg = cv(gs, len(set(gs)))
for name in MODELS:
    m1,s1,_=r_bg[name]; m2,s2,_=r_sg[name]
    print(f"{name:<16}{m1:>18.3f} +/-{s1:.3f}{m2:>16.3f} +/-{s2:.3f}{m1-m2:>9.3f}")
