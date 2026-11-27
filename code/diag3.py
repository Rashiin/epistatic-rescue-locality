import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random, math, collections, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pilot

geno, segmap = pilot.load_table("data/his3/his3_all.csv", "mutant", "DMS_score")
singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
mean_single = float(np.mean(list(singles.values())))
allbg = pilot.build_backgrounds(geno, "general", 0.9, 15)
bysum = collections.defaultdict(list)
for t in allbg: bysum[segmap.get(t[0], "?")].append(t)
rng0 = random.Random(0); bgs = []
for s, lst in sorted(bysum.items()):
    rng0.shuffle(lst); bgs.extend(lst[:40])
segs = [segmap.get(b, "?") for b, _, _ in bgs]
KEY = [b for b, _, _ in bgs]
MUTS = [list(m for m, _ in p) for _, _, p in bgs]
X = [np.array([pilot.featurize(m, bg, fbg, singles, mean_single) for m, _ in p]) for bg, fbg, p in bgs]
Y = [np.array([fc - fbg for _, fc in p]) for bg, fbg, p in bgs]
ADD = [np.array([singles.get(m, mean_single) for m, _ in p]) for bg, fbg, p in bgs]

def fp(Xtr, ytr, w, Xte):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr, sample_weight=w).predict(sc.transform(Xte))
def train_on(pool, Xr, yr, Xte):
    Xo = np.vstack([X[j] for j in pool]); yo = np.concatenate([Y[j] for j in pool])
    Xt = np.vstack([Xo, Xr]); yt = np.concatenate([yo, yr])
    w = np.concatenate([np.ones(len(yo)), np.full(len(yr), max(1.0, len(yo)/max(1,len(yr))*0.25))])
    return fp(Xt, yt, w, Xte)

K = 10
per = collections.defaultdict(lambda: collections.defaultdict(list))
n_disjoint = []
for seed in range(5):
    rng = random.Random(3000 + seed)
    for i in range(len(bgs)):
        idx = list(range(len(Y[i]))); rng.shuffle(idx)
        rev, held = idx[:K], idx[K:]
        if len(held) < 5: continue
        yh = Y[i][held]
        if np.std(yh) < 1e-9 or np.std(Y[i][rev]) < 1e-9: continue
        Xr, yr, Xte = X[i][rev], Y[i][rev], X[i][held]
        heldmuts = [MUTS[i][t] for t in held]

        same = [j for j in range(len(bgs)) if j != i and segs[j] == segs[i]]
        disj = [j for j in same if not (set(KEY[j]) & set(KEY[i]))]
        if seed == 0: n_disjoint.append(len(disj))

        preds = {"additive": ADD[i][held], "local": fp(Xr, yr, None, Xte)}
        if same:
            preds["ridge_sameseg"] = train_on(same, Xr, yr, Xte)
            # mutation-identity lookup: mean delta_f of this mutation across other same-segment backgrounds
            tbl = collections.defaultdict(list)
            for j in same:
                for m, dv in zip(MUTS[j], Y[j]): tbl[m].append(dv)
            for m, dv in zip([MUTS[i][t] for t in rev], yr): tbl[m].append(dv)
            glob = np.mean([v for vs in tbl.values() for v in vs])
            preds["lookup_sameseg"] = [np.mean(tbl[m]) if m in tbl else glob for m in heldmuts]
        if len(disj) >= 3:
            preds["ridge_sameseg_disjointBG"] = train_on(disj, Xr, yr, Xte)
            tbl2 = collections.defaultdict(list)
            for j in disj:
                for m, dv in zip(MUTS[j], Y[j]): tbl2[m].append(dv)
            g2 = np.mean([v for vs in tbl2.values() for v in vs])
            preds["lookup_disjointBG"] = [np.mean(tbl2[m]) if m in tbl2 else g2 for m in heldmuts]
        for nm, p in preds.items():
            r = spearmanr(yh, p).correlation
            if r is not None and not math.isnan(r): per[nm][i].append(r)

print("median same-segment backgrounds with DISJOINT mutation set:", int(np.median(n_disjoint)))
print(f"\n{'predictor':<32}{'mean rho':>10}{'SE':>9}{'n bg':>7}")
for nm in ["additive","local","ridge_sameseg","lookup_sameseg","ridge_sameseg_disjointBG","lookup_disjointBG"]:
    v = np.array([np.mean(x) for x in per[nm].values() if x])
    if len(v)==0: print(f"{nm:<32}{'n/a':>10}"); continue
    print(f"{nm:<32}{v.mean():>10.3f}{v.std(ddof=1)/math.sqrt(len(v)):>9.3f}{len(v):>7}")
def paired(a,b):
    c = set(per[a]) & set(per[b])
    if len(c)<5: return
    d = np.array([np.mean(per[a][i])-np.mean(per[b][i]) for i in c])
    se = d.std(ddof=1)/math.sqrt(len(d))
    print(f"  {a} - {b}: {d.mean():+.3f} +/- {se:.3f} (t={d.mean()/se:+.1f}, n={len(d)})")
print("\npaired:")
for a,b in [("lookup_sameseg","additive"),("ridge_sameseg","lookup_sameseg"),
            ("ridge_sameseg_disjointBG","additive"),("lookup_disjointBG","additive"),
            ("ridge_sameseg_disjointBG","ridge_sameseg")]:
    paired(a,b)
