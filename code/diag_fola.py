import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random, math, collections, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pilot

geno, _ = pilot.load_table("data/fola/fola.csv", "mutant", "DMS_score")
singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
mean_single = float(np.mean(list(singles.values())))
print("singles:", len(singles), " WT scale: 1.0 = wild type, 0 = stop")

def posof(m): return pilot.parse_mut(m)[1]

for THR in (0.9, 0.7, 0.5):
    bgs = pilot.build_backgrounds(geno, "single", THR, 25)
    print(f"\n{'='*70}\ndamage threshold f < {THR}:  {len(bgs)} usable backgrounds (>=25 candidates)")
    if len(bgs) < 5: continue
    KEY  = [b for b, _, _ in bgs]
    BPOS = [posof(next(iter(b))) for b in KEY]
    MUTS = [[m for m, _ in p] for _, _, p in bgs]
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

    for K in (10, 15, 20):
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for seed in range(10):
            rng = random.Random(7000 + seed)
            for i in range(len(bgs)):
                idx = list(range(len(Y[i]))); rng.shuffle(idx)
                rev, held = idx[:K], idx[K:]
                if len(held) < 5: continue
                yh = Y[i][held]
                if np.std(yh) < 1e-9 or np.std(Y[i][rev]) < 1e-9: continue
                Xr, yr, Xte = X[i][rev], Y[i][rev], X[i][held]
                heldm = [MUTS[i][t] for t in held]
                others = [j for j in range(len(bgs)) if j != i]
                # backgrounds damaged at a DIFFERENT position than the target
                disj = [j for j in others if BPOS[j] != BPOS[i]]
                preds = {"additive": ADD[i][held],
                         "local": fp(Xr, yr, None, Xte),
                         "transfer": train_on(others, Xr, yr, Xte)}
                tbl = collections.defaultdict(list)
                for j in others:
                    for m, dv in zip(MUTS[j], Y[j]): tbl[m].append(dv)
                g = np.mean([v for vs in tbl.values() for v in vs])
                preds["lookup"] = [np.mean(tbl[m]) if m in tbl else g for m in heldm]
                if disj:
                    t2 = collections.defaultdict(list)
                    for j in disj:
                        for m, dv in zip(MUTS[j], Y[j]): t2[m].append(dv)
                    g2 = np.mean([v for vs in t2.values() for v in vs])
                    preds["lookup_otherpos"] = [np.mean(t2[m]) if m in t2 else g2 for m in heldm]
                preds["local+lookup"] = (np.asarray(preds["local"], float)
                                         + np.asarray(preds["lookup"], float))
                for nm, p in preds.items():
                    r = spearmanr(yh, p).correlation
                    if r is not None and not math.isnan(r): per[nm][i].append(r)
        print(f"\n  --- K = {K} ---")
        print(f"  {'predictor':<22}{'mean rho':>10}{'SE':>8}{'n bg':>6}")
        for nm in ["additive","local","transfer","lookup","lookup_otherpos","local+lookup"]:
            v = np.array([np.mean(x) for x in per[nm].values() if x])
            if len(v)==0: continue
            print(f"  {nm:<22}{v.mean():>10.3f}{v.std(ddof=1)/math.sqrt(len(v)):>8.3f}{len(v):>6}")
        def paired(a,b):
            c = set(per[a]) & set(per[b])
            if len(c)<5: return
            d = np.array([np.mean(per[a][i])-np.mean(per[b][i]) for i in c])
            se = d.std(ddof=1)/math.sqrt(len(d))
            print(f"    {a} - {b}: {d.mean():+.3f} +/- {se:.3f} (t={d.mean()/se:+.1f}, n={len(d)})")
        for a,b in [("local","additive"),("lookup","additive"),("lookup_otherpos","additive"),
                    ("transfer","local"),("local+lookup","local")]:
            paired(a,b)
