import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv, random, math, collections
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pilot

geno, segmap = pilot.load_table("data/his3/his3_all.csv", "mutant", "DMS_score")
singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
mean_single = float(np.mean(list(singles.values())))
bgs = pilot.build_backgrounds(geno, "general", 0.9, 15)[:300]
print("backgrounds:", len(bgs))

# ---- diagnostic 1: does the additive null even have inputs? ----
tot = cov = 0
for bg, fbg, pairs in bgs:
    for m, _ in pairs:
        tot += 1
        cov += (m in singles)
print(f"\n[1] candidates with a MEASURED single-mutant score: {cov}/{tot} = {cov/tot:.1%}")
print("    (the rest fall back to a constant, which handicaps the additive null)")

segs = [segmap.get(bg, "?") for bg, _, _ in bgs]
print("    backgrounds per segment:", dict(collections.Counter(segs)))

# precompute features
X = [np.array([pilot.featurize(m, bg, fbg, singles, mean_single) for m, _ in pairs])
     for bg, fbg, pairs in bgs]
Y = [np.array([fc - fbg for _, fc in pairs]) for bg, fbg, pairs in bgs]
COV = [np.array([m in singles for m, _ in pairs]) for bg, fbg, pairs in bgs]
ADD = [np.array([singles.get(m, mean_single) for m, _ in pairs]) for bg, fbg, pairs in bgs]

def fit_predict(Xtr, ytr, w, Xte):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr, sample_weight=w).predict(sc.transform(Xte))

K = 10
per_bg = collections.defaultdict(lambda: collections.defaultdict(list))
for seed in range(5):
    rng = random.Random(1000 + seed)
    for i, (bg, fbg, pairs) in enumerate(bgs):
        idx = list(range(len(pairs))); rng.shuffle(idx)
        rev, held = idx[:K], idx[K:]
        if len(held) < 5: continue
        yh = Y[i][held]
        if np.std(yh) < 1e-9: continue
        Xr, yr = X[i][rev], Y[i][rev]
        if np.std(yr) < 1e-9: continue

        preds = {"additive": ADD[i][held]}
        preds["local"] = fit_predict(Xr, yr, None, X[i][held])

        for name, pool in (("transfer_LOBO", [j for j in range(len(bgs)) if j != i]),
                           ("transfer_LOSO", [j for j in range(len(bgs)) if segs[j] != segs[i]])):
            if not pool:
                continue
            Xo = np.vstack([X[j] for j in pool]); yo = np.concatenate([Y[j] for j in pool])
            Xt = np.vstack([Xo, Xr]); yt = np.concatenate([yo, yr])
            w = np.concatenate([np.ones(len(yo)),
                                np.full(len(yr), max(1.0, len(yo)/max(1,len(yr))*0.25))])
            preds[name] = fit_predict(Xt, yt, w, X[i][held])

        for nm, p in preds.items():
            r = spearmanr(yh, p).correlation
            if r is not None and not math.isnan(r):
                per_bg[nm][i].append(r)
        # covered-only subset: fair comparison for the additive null
        mask = COV[i][held]
        if mask.sum() >= 5 and np.std(yh[mask]) > 1e-9:
            for nm, p in preds.items():
                r = spearmanr(yh[mask], np.asarray(p)[mask]).correlation
                if r is not None and not math.isnan(r):
                    per_bg[nm + "_covered"][i].append(r)

def report(title, keys):
    print(f"\n{title}")
    print(f"  {'ranker':<22}{'mean rho':>10}{'SE (per background)':>22}{'n bg':>7}")
    base = None
    for k in keys:
        vals = np.array([np.mean(v) for v in per_bg[k].values() if v])
        if len(vals) == 0: continue
        se = vals.std(ddof=1)/math.sqrt(len(vals))
        print(f"  {k:<22}{vals.mean():>10.3f}{se:>22.3f}{len(vals):>7}")

report("[2] leave-one-BACKGROUND-out vs leave-one-SEGMENT-out (all candidates)",
       ["additive", "local", "transfer_LOBO", "transfer_LOSO"])
report("[3] same, restricted to candidates whose single IS measured",
       ["additive_covered", "local_covered", "transfer_LOBO_covered", "transfer_LOSO_covered"])

# paired test, background as the unit
for a, b in (("transfer_LOBO", "additive"), ("transfer_LOSO", "additive"),
             ("transfer_LOSO", "transfer_LOBO"),
             ("transfer_LOBO_covered", "additive_covered")):
    common = set(per_bg[a]) & set(per_bg[b])
    if not common: continue
    d = np.array([np.mean(per_bg[a][i]) - np.mean(per_bg[b][i]) for i in common])
    se = d.std(ddof=1)/math.sqrt(len(d))
    print(f"\n[paired] {a} - {b}: {d.mean():+.3f} +/- {se:.3f}  (t={d.mean()/se:.1f}, n={len(d)} backgrounds)")
