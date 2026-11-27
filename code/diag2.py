import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random, math, collections
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pilot

geno, segmap = pilot.load_table("data/his3/his3_all.csv", "mutant", "DMS_score")
singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
mean_single = float(np.mean(list(singles.values())))
allbg = pilot.build_backgrounds(geno, "general", 0.9, 15)

# balanced sample: at most 40 backgrounds per segment
bysum = collections.defaultdict(list)
for t in allbg: bysum[segmap.get(t[0], "?")].append(t)
rng0 = random.Random(0)
bgs = []
for s, lst in sorted(bysum.items()):
    rng0.shuffle(lst); bgs.extend(lst[:40])
segs = [segmap.get(b, "?") for b, _, _ in bgs]
print("balanced sample:", len(bgs), "backgrounds")
print("per segment:", dict(collections.Counter(segs)))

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
for seed in range(5):
    rng = random.Random(2000 + seed)
    for i in range(len(bgs)):
        idx = list(range(len(Y[i]))); rng.shuffle(idx)
        rev, held = idx[:K], idx[K:]
        if len(held) < 5: continue
        yh = Y[i][held]
        if np.std(yh) < 1e-9 or np.std(Y[i][rev]) < 1e-9: continue
        Xr, yr, Xte = X[i][rev], Y[i][rev], X[i][held]

        loso_pool = [j for j in range(len(bgs)) if segs[j] != segs[i]]
        lobo_pool = [j for j in range(len(bgs)) if j != i]
        same_seg  = [j for j in lobo_pool if segs[j] == segs[i]]
        # matched-size LOBO: same number of training backgrounds as LOSO
        matched = rng.sample(lobo_pool, min(len(loso_pool), len(lobo_pool)))
        # same-segment-only training (the leakage-rich pool), size-matched to LOSO where possible
        preds = {
            "additive":      ADD[i][held],
            "local":         fp(Xr, yr, None, Xte),
            "transfer_LOBO": train_on(lobo_pool, Xr, yr, Xte),
            "transfer_LOBO_sizematched": train_on(matched, Xr, yr, Xte),
            "transfer_LOSO": train_on(loso_pool, Xr, yr, Xte),
        }
        if same_seg:
            preds["transfer_SAMESEG_only"] = train_on(same_seg, Xr, yr, Xte)
        for nm, p in preds.items():
            r = spearmanr(yh, p).correlation
            if r is not None and not math.isnan(r): per[nm][i].append(r)

print(f"\n{'ranker':<30}{'mean rho':>10}{'SE':>9}{'n bg':>7}")
for nm in ["additive","local","transfer_LOBO","transfer_LOBO_sizematched","transfer_LOSO","transfer_SAMESEG_only"]:
    v = np.array([np.mean(x) for x in per[nm].values() if x])
    if len(v)==0: continue
    print(f"{nm:<30}{v.mean():>10.3f}{v.std(ddof=1)/math.sqrt(len(v)):>9.3f}{len(v):>7}")

def paired(a,b):
    c = set(per[a]) & set(per[b])
    if not c: return
    d = np.array([np.mean(per[a][i])-np.mean(per[b][i]) for i in c])
    se = d.std(ddof=1)/math.sqrt(len(d))
    print(f"  {a} - {b}: {d.mean():+.3f} +/- {se:.3f}  (t={d.mean()/se:+.1f}, n={len(d)})")
print("\npaired contrasts (background = unit):")
for a,b in [("local","additive"),("transfer_LOBO","additive"),("transfer_LOSO","additive"),
            ("transfer_LOBO_sizematched","transfer_LOSO"),("transfer_LOBO","local"),
            ("transfer_LOSO","local"),("transfer_SAMESEG_only","transfer_LOSO")]:
    paired(a,b)
