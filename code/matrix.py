import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random, math, collections, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pilot

def run(tag, path, mode, thr, K, cap=250, seeds=10, balance_by_seg=False):
    geno, segmap = pilot.load_table(path, "mutant", "DMS_score")
    singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
    ms = float(np.mean(list(singles.values())))
    bgs = pilot.build_backgrounds(geno, mode, thr, K + 5)
    if balance_by_seg:
        by = collections.defaultdict(list)
        for t in bgs: by[segmap.get(t[0], "?")].append(t)
        r0 = random.Random(0); bgs = []
        for s, l in sorted(by.items()): r0.shuffle(l); bgs.extend(l[:40])
    bgs = bgs[:cap]
    if len(bgs) < 5:
        print(f"{tag:<34} only {len(bgs)} backgrounds - skipped"); return
    SEG = [segmap.get(b, "") for b, _, _ in bgs]
    MUT = [[m for m, _ in p] for _, _, p in bgs]
    X = [np.array([pilot.featurize(m, b, f, singles, ms) for m, _ in p]) for b, f, p in bgs]
    Y = [np.array([fc - f for _, fc in p]) for b, f, p in bgs]
    ADD = [np.array([singles.get(m, ms) for m, _ in p]) for b, f, p in bgs]
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for seed in range(seeds):
        rng = random.Random(9000 + seed)
        for i in range(len(bgs)):
            idx = list(range(len(Y[i]))); rng.shuffle(idx)
            rev, held = idx[:K], idx[K:]
            if len(held) < 5: continue
            yh = Y[i][held]
            if np.std(yh) < 1e-9 or np.std(Y[i][rev]) < 1e-9: continue
            Xr, yr = X[i][rev], Y[i][rev]
            sc = StandardScaler().fit(Xr)
            loc = Ridge(alpha=10.0).fit(sc.transform(Xr), yr).predict(sc.transform(X[i][held]))
            pool = [j for j in range(len(bgs)) if j != i and (not SEG[i] or SEG[j] == SEG[i])]
            tbl = collections.defaultdict(list)
            for j in pool:
                for m, dv in zip(MUT[j], Y[j]): tbl[m].append(dv)
            for m, dv in zip([MUT[i][t] for t in rev], yr): tbl[m].append(dv)
            g = np.mean([v for vs in tbl.values() for v in vs]) if tbl else 0.0
            lk = [np.mean(tbl[m]) if m in tbl else g for m in [MUT[i][t] for t in held]]
            for nm, p in (("additive", ADD[i][held]), ("local", loc), ("lookup", lk)):
                r = spearmanr(yh, p).correlation
                if r is not None and not math.isnan(r): per[nm][i].append(r)
    out = {}
    for nm in ("additive", "local", "lookup"):
        v = np.array([np.mean(x) for x in per[nm].values() if x])
        out[nm] = (v.mean(), v.std(ddof=1)/math.sqrt(len(v)), len(v)) if len(v) else (float("nan"),)*2+(0,)
    def pr(a, b):
        c = set(per[a]) & set(per[b])
        if len(c) < 5: return "   n/a"
        d = np.array([np.mean(per[a][i]) - np.mean(per[b][i]) for i in c])
        se = d.std(ddof=1)/math.sqrt(len(d))
        return f"{d.mean():+.3f}+/-{se:.3f}(t={d.mean()/se:+.1f})"
    n = out['additive'][2]
    print(f"{tag:<34}{n:>5}  add {out['additive'][0]:>6.3f}  loc {out['local'][0]:>6.3f}  "
          f"lkp {out['lookup'][0]:>6.3f}   loc-add {pr('local','additive'):<26} lkp-add {pr('lookup','additive')}")

print(f"{'dataset / design':<34}{'nbg':>5}  {'mean Spearman':^40}  paired contrasts")
print("-"*150)
run("His3  A: damaged single bg   K=10", "data/his3/his3.csv",     "single",  0.9, 10)
run("His3  B: any damaged bg      K=10", "data/his3/his3_all.csv", "general", 0.9, 10, balance_by_seg=True)
run("folA  A: damaged single bg   K=10", "data/fola/fola.csv",     "single",  0.9, 10)
run("folA  A: damaged single bg   K=20", "data/fola/fola.csv",     "single",  0.9, 20)
run("folA  B: any damaged bg      K=10", "data/fola/fola.csv",     "general", 0.9, 10)
