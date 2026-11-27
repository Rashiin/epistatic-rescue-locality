#!/usr/bin/env python3
"""
zeroshot.py -- evolutionary zero-shot predictors for His3, built from material that
ships with the Pokusaeva release, since no protein language model can be downloaded
in this environment.

Three predictors, all requiring no fitness measurement on the target background:
  pssm        log f_p(a) - log f_p(wt), from the 569-species HIS3 alignment.
              Background-independent: the evolutionary analogue of the additive null.
  pssm_cond   the same, but conditioned on the alignment rows that already carry the
              background's mutant residue. Background-aware and still zero-shot.
  coupling    EVfold/plmc pairwise coupling strength between the background position
              and the candidate position (His3_Scer_PLM.txt).

Also tests, independently of any few-shot setup, whether coupling strength predicts
the magnitude of pairwise epistasis among all measured double mutants.
"""
import csv
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections
import math
import re
import sys

import numpy as np
from scipy.stats import spearmanr

AA20 = "ACDEFGHIKLMNPQRSTVWY"
REPO = "/tmp/his3repo"


def load_wt():
    wt = {}
    with open(f"{REPO}/Data_Small_Tables/AA_variants.csv", newline="") as fh:
        r = csv.reader(fh, delimiter="\t")
        next(r, None)
        for row in r:
            if len(row) >= 2:
                m = re.fullmatch(r"([A-Z])(\d+)", row[1].strip())
                if m:
                    wt[int(m.group(2))] = m.group(1)
    return wt


def load_couplings():
    cpl = {}
    path = (f"{REPO}/Analysis/Karen/files_dump/evolutionary_coupling_analysis_with_evfold"
            f"/ev_couplings/His3_Scer_PLM.txt")
    for line in open(path):
        p = line.split()
        if len(p) < 6:
            continue
        i, j, s = int(p[0]), int(p[2]), float(p[5])
        cpl[(min(i, j), max(i, j))] = s
    return cpl


def load_msa():
    """-> (list of aligned sequences, map from Scer position -> alignment column)"""
    hdrs, seqs, cur = [], [], None
    for line in open(f"{REPO}/Data_Small_Tables/HIS3_569species_uniprot_alignment.fas"):
        line = line.rstrip("\n")
        if line.startswith(">"):
            hdrs.append(line)
            seqs.append([])
        elif seqs:
            seqs[-1].append(line)
    seqs = ["".join(s) for s in seqs]
    idx = next(i for i, h in enumerate(hdrs) if "HIS7_YEAST" in h)
    scer = seqs[idx]
    colmap, pos = {}, 0
    for c, ch in enumerate(scer):
        if ch != "-":
            pos += 1
            colmap[pos] = c
    return seqs, colmap, scer


def main():
    wt = load_wt()
    cpl = load_couplings()
    seqs, colmap, scer = load_msa()

    # verify the alignment's Scer row agrees with the wild-type residues we mutate against
    ok = bad = 0
    for p, a in wt.items():
        c = colmap.get(p)
        if c is None:
            continue
        (ok, bad) = (ok + 1, bad) if scer[c] == a else (ok, bad + 1)
    print(f"alignment Scer row vs AA_variants wild type: match={ok} mismatch={bad}")
    if bad > ok * 0.05:
        sys.exit("alignment numbering does not line up; aborting rather than guessing")

    # per-position amino-acid counts
    counts = {}
    for p, c in colmap.items():
        col = collections.Counter(s[c] for s in seqs if s[c] in AA20)
        counts[p] = col
    PC = 0.5

    def pssm(p, a):
        col = counts.get(p)
        if not col:
            return 0.0
        tot = sum(col.values()) + PC * 20
        return math.log((col.get(a, 0) + PC) / tot)

    def pssm_cond(pbg, abg, p, a):
        """frequency of a at p among alignment rows carrying abg at pbg."""
        cb, cc = colmap.get(pbg), colmap.get(p)
        if cb is None or cc is None:
            return None
        sub = [s for s in seqs if s[cb] == abg]
        if len(sub) < 10:
            return None
        col = collections.Counter(s[cc] for s in sub if s[cc] in AA20)
        tot = sum(col.values()) + PC * 20
        return math.log((col.get(a, 0) + PC) / tot)

    # ---------- analysis 1: does coupling strength predict epistasis magnitude? ----------
    rows = list(csv.DictReader(open("data/his3/his3_all.csv")))
    score = {}
    for r in rows:
        key = frozenset(r["mutant"].split(":")) if r["mutant"] else frozenset()
        score[key] = float(r["DMS_score"])
    s_wt = score.get(frozenset(), 1.0)
    singles = {next(iter(k)): v for k, v in score.items() if len(k) == 1}

    eps, ecs, dists, pssm_sum = [], [], [], []
    for k, v in score.items():
        if len(k) != 2:
            continue
        a, b = sorted(k, key=lambda m: int(m[1:-1]))
        if a not in singles or b not in singles:
            continue
        e = v - singles[a] - singles[b] + s_wt
        pa, pb = int(a[1:-1]), int(b[1:-1])
        c = cpl.get((min(pa, pb), max(pa, pb)))
        if c is None:
            continue
        eps.append(e)
        ecs.append(c)
        dists.append(abs(pa - pb))
    eps, ecs, dists = np.array(eps), np.array(ecs), np.array(dists)
    print(f"\n[1] pairwise epistasis vs evolutionary coupling, n = {len(eps)} double mutants")
    print(f"  |epsilon| vs coupling strength : rho = {spearmanr(np.abs(eps), ecs).correlation:+.3f}"
          f"  (p = {spearmanr(np.abs(eps), ecs).pvalue:.1e})")
    print(f"  epsilon   vs coupling strength : rho = {spearmanr(eps, ecs).correlation:+.3f}")
    print(f"  |epsilon| vs sequence distance : rho = {spearmanr(np.abs(eps), dists).correlation:+.3f}")
    hi = ecs >= np.quantile(ecs, 0.9)
    print(f"  mean |epsilon|, top-decile coupled pairs : {np.abs(eps)[hi].mean():.3f}")
    print(f"  mean |epsilon|, the rest                 : {np.abs(eps)[~hi].mean():.3f}")

    # ---------- analysis 2: zero-shot rankers on damaged single-mutant backgrounds ----------
    import pilot
    geno, _ = pilot.load_table("data/his3/his3_all.csv", "mutant", "DMS_score")
    for thr, minc in ((0.9, 15),):
        bgs = pilot.build_backgrounds(geno, "single", thr, minc)
        print(f"\n[2] zero-shot ranking, {len(bgs)} damaged single-mutant backgrounds "
              f"(f < {thr}, >= {minc} candidates)")
        res = collections.defaultdict(list)
        for bg, fbg, pairs in bgs:
            bgm = next(iter(bg))
            pbg, abg = int(bgm[1:-1]), bgm[-1]
            y = [fc - fbg for _, fc in pairs]
            if np.std(y) < 1e-9:
                continue
            cand = [(int(m[1:-1]), m[-1], m) for m, _ in pairs]
            preds = {
                "additive (measured f on WT)": [singles.get(m, 1.0) for _, _, m in cand],
                "pssm": [pssm(p, a) for p, a, _ in cand],
                "coupling": [cpl.get((min(pbg, p), max(pbg, p)), 0.0) for p, _, _ in cand],
            }
            pc = [pssm_cond(pbg, abg, p, a) for p, a, _ in cand]
            if all(v is not None for v in pc):
                preds["pssm_conditional"] = pc
            for nm, pr in preds.items():
                r = spearmanr(y, pr).correlation
                if r is not None and not math.isnan(r):
                    res[nm].append(r)
        print(f"  {'predictor':<30}{'mean rho':>10}{'SE':>8}{'n bg':>7}")
        for nm, v in res.items():
            v = np.array(v)
            print(f"  {nm:<30}{v.mean():>10.3f}{v.std(ddof=1)/math.sqrt(len(v)):>8.3f}{len(v):>7}")


if __name__ == "__main__":
    main()
