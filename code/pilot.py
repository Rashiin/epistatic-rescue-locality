#!/usr/bin/env python3
"""
pilot.py -- few-shot prediction of compensatory (second-site) mutations in
unseen damaged protein backgrounds.

Task
----
A *background* g is a measured genotype whose fitness is below a damage
threshold.  Its *candidates* are the second-site mutations m for which the
genotype g+m was also measured.  The rescue of m on g is

    delta_f(m | g) = f(g+m) - f(g)

For a held-out background, K candidates are revealed at random and the model
must rank the remaining ones by delta_f.

Rankers
-------
additive        f(m) on the wild-type background (the non-additive signal to beat)
few_shot_local  ridge regression fit on the K revealed pairs of this background only
few_shot_transfer  the same regressor, fit on all pairs of the other backgrounds
                plus the K revealed ones (background-centred targets)
zero_shot_plm   protein-language-model score; only run when --plm-scores is given

Evaluation
----------
Leave-one-background-out.  Metrics per (background, seed): Spearman rho against
measured delta_f, top-k recovery of the true top-k rescues, and the regret of
the selected best candidate against the true best (random selection as control).
"""
import argparse
import csv
import math
import random
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")

# Kyte-Doolittle hydropathy, residue volume (A^3), charge at pH 7
HYDRO = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
             H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
             T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4,
           G=60.1, H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9,
           P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHARGE = defaultdict(float, D=-1.0, E=-1.0, K=1.0, R=1.0, H=0.1)
POLAR = set("STYNQCDEKRH")


def parse_mut(token):
    m = MUT_RE.fullmatch(token)
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def load_table(path, mutant_col, score_col):
    """-> {frozenset(mutation tokens): fitness}, plus the segment of each genotype."""
    if path.endswith(".parquet"):
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            rows = df.to_dict("records")
        except Exception as exc:
            sys.exit(f"could not read parquet ({exc}); supply a CSV instead")
    else:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    geno, seg = {}, {}
    for r in rows:
        raw = str(r[mutant_col]).strip()
        if not raw or raw.lower() in ("nan", "wt"):
            key = frozenset()
        else:
            toks = raw.split(":")
            if any(parse_mut(t) is None for t in toks):
                continue
            key = frozenset(toks)
            if len(key) != len(toks):
                continue
        try:
            geno[key] = float(r[score_col])
        except (TypeError, ValueError):
            continue
        seg[key] = r.get("segment", "")
    return geno, seg


def build_backgrounds(geno, mode, damage_thr, min_pairs):
    """-> list of (background_key, fitness, [(mutation, fitness_of_child), ...])"""
    children = defaultdict(list)
    for child, fc in geno.items():
        if not child:
            continue
        for m in child:
            parent = child - {m}
            if parent in geno:
                children[parent].append((m, fc))
    out = []
    for bg, pairs in children.items():
        if mode == "single" and len(bg) != 1:
            continue
        if mode == "general" and len(bg) < 1:
            continue
        fbg = geno[bg]
        if fbg >= damage_thr:
            continue
        if len(pairs) < min_pairs:
            continue
        out.append((bg, fbg, pairs))
    out.sort(key=lambda t: -len(t[2]))
    return out


def featurize(mut, bg, fbg, singles, mean_single):
    wt, pos, aa = parse_mut(mut)
    s_m = singles.get(mut, np.nan)
    missing = 1.0 if math.isnan(s_m) else 0.0
    if math.isnan(s_m):
        s_m = mean_single
    bg_pos = [parse_mut(b)[1] for b in bg]
    dmin = min(abs(pos - p) for p in bg_pos) if bg_pos else 0.0
    return [
        s_m,                              # additive expectation
        missing,
        HYDRO[aa] - HYDRO[wt],
        abs(HYDRO[aa] - HYDRO[wt]),
        (VOL[aa] - VOL[wt]) / 100.0,
        abs(VOL[aa] - VOL[wt]) / 100.0,
        CHARGE[aa] - CHARGE[wt],
        1.0 if (aa in POLAR) != (wt in POLAR) else 0.0,
        1.0 if aa == "P" else 0.0,
        1.0 if aa == "G" else 0.0,
        pos / 250.0,
        math.log1p(dmin),
        fbg,                              # background severity
        float(len(bg)),
    ]


def topk_recovery(y_true, y_pred, k):
    k = min(k, len(y_true))
    true_top = set(np.argsort(-np.asarray(y_true))[:k])
    pred_top = set(np.argsort(-np.asarray(y_pred))[:k])
    return len(true_top & pred_top) / k


def regret(y_true, y_pred, k):
    """shortfall of the best candidate among the model's top-k picks."""
    k = min(k, len(y_true))
    y_true = np.asarray(y_true)
    picks = np.argsort(-np.asarray(y_pred))[:k]
    return float(y_true.max() - y_true[picks].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mutant-col", default="mutant")
    ap.add_argument("--score-col", default="DMS_score")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--K", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--damage-thr", type=float, default=0.9,
                    help="a background counts as damaged below this fitness "
                         "(1.0 = wild type in the His3 scaling)")
    ap.add_argument("--holdout-min", type=int, default=5,
                    help="candidates that must remain after revealing K")
    ap.add_argument("--background-mode", choices=["single", "general"], default="single")
    ap.add_argument("--max-backgrounds", type=int, default=0,
                    help="cap the number of backgrounds evaluated (0 = all)")
    ap.add_argument("--plm-scores", default=None,
                    help="CSV with columns mutant,plm_score for the zero-shot ranker")
    args = ap.parse_args()

    geno, _ = load_table(args.data, args.mutant_col, args.score_col)
    singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
    doubles = sum(1 for k in geno if len(k) == 2)
    mean_single = float(np.mean(list(singles.values()))) if singles else 1.0

    plm = {}
    if args.plm_scores:
        with open(args.plm_scores, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    plm[r["mutant"]] = float(r["plm_score"])
                except (KeyError, TypeError, ValueError):
                    pass

    print("=" * 68)
    print("DATA")
    print(f"  genotypes loaded      : {len(geno)}")
    print(f"  single mutants        : {len(singles)}")
    print(f"  double mutants        : {doubles}")

    print("\nGO / NO-GO: usable backgrounds")
    print(f"  mode={args.background_mode}  damage threshold f < {args.damage_thr}")
    print(f"  {'K':>4}  {'min candidates':>14}  {'usable backgrounds':>19}")
    usable = {}
    for K in args.K:
        need = K + args.holdout_min
        bgs = build_backgrounds(geno, args.background_mode, args.damage_thr, need)
        usable[K] = bgs
        print(f"  {K:>4}  {need:>14}  {len(bgs):>19}")
    print("  (the study needs >= 10 usable backgrounds)")

    rankers = ["additive", "few_shot_local", "few_shot_transfer"]
    if plm:
        rankers.append("zero_shot_plm")

    for K in args.K:
        bgs = usable[K]
        if args.max_backgrounds:
            bgs = bgs[:args.max_backgrounds]
        print("\n" + "=" * 68)
        print(f"LEAVE-ONE-BACKGROUND-OUT, K = {K}, {len(bgs)} backgrounds, "
              f"{args.seeds} seeds")
        if len(bgs) < 2:
            print("  too few backgrounds to evaluate; skipping")
            continue

        scores = {r: defaultdict(list) for r in rankers + ["random"]}
        for seed in range(args.seeds):
            rng = random.Random(1000 + seed)
            for i, (bg, fbg, pairs) in enumerate(bgs):
                pairs = list(pairs)
                rng.shuffle(pairs)
                revealed, held = pairs[:K], pairs[K:]
                if len(held) < args.holdout_min:
                    continue
                y_held = [fc - fbg for _, fc in held]
                if np.std(y_held) < 1e-9:
                    continue

                preds = {}
                preds["additive"] = [singles.get(m, mean_single) for m, _ in held]
                preds["random"] = [rng.random() for _ in held]
                if plm:
                    preds["zero_shot_plm"] = [plm.get(m, 0.0) for m, _ in held]

                Xh = np.array([featurize(m, bg, fbg, singles, mean_single)
                               for m, _ in held])
                Xr = np.array([featurize(m, bg, fbg, singles, mean_single)
                               for m, _ in revealed])
                yr = np.array([fc - fbg for _, fc in revealed])

                # few-shot local
                if np.std(yr) > 1e-9:
                    sc = StandardScaler().fit(Xr)
                    mdl = Ridge(alpha=10.0).fit(sc.transform(Xr), yr)
                    preds["few_shot_local"] = mdl.predict(sc.transform(Xh))
                else:
                    preds["few_shot_local"] = preds["additive"]

                # few-shot transfer: other backgrounds + the revealed pairs
                Xo, yo = [], []
                for j, (bg2, fbg2, pairs2) in enumerate(bgs):
                    if j == i:
                        continue
                    for m2, fc2 in pairs2:
                        Xo.append(featurize(m2, bg2, fbg2, singles, mean_single))
                        yo.append(fc2 - fbg2)
                if Xo:
                    Xt = np.vstack([np.array(Xo), Xr])
                    yt = np.concatenate([np.array(yo), yr])
                    w = np.concatenate([np.ones(len(yo)),
                                        np.full(len(yr), max(1.0, len(yo) / max(1, len(yr)) * 0.25))])
                    sc = StandardScaler().fit(Xt)
                    mdl = Ridge(alpha=10.0).fit(sc.transform(Xt), yt, sample_weight=w)
                    preds["few_shot_transfer"] = mdl.predict(sc.transform(Xh))
                else:
                    preds["few_shot_transfer"] = preds["few_shot_local"]

                for name, p in preds.items():
                    rho = spearmanr(y_held, p).correlation
                    if rho is not None and not math.isnan(rho):
                        scores[name]["spearman"].append(rho)
                    scores[name]["top5"].append(topk_recovery(y_held, p, 5))
                    scores[name]["regret5"].append(regret(y_held, p, 5))

        n_eval = len(scores["additive"]["top5"])
        print(f"  evaluated background x seed cases: {n_eval}")
        if n_eval == 0:
            print("  nothing evaluated")
            continue
        print(f"  {'ranker':<20}{'Spearman':>18}{'top-5 recovery':>18}{'regret@5':>16}")
        for name in rankers + ["random"]:
            s = scores[name]
            def fmt(key):
                v = s[key]
                return f"{np.mean(v):.3f} +/- {np.std(v):.3f}" if v else "n/a"
            print(f"  {name:<20}{fmt('spearman'):>18}{fmt('top5'):>18}{fmt('regret5'):>16}")
        if not plm:
            print("  zero_shot_plm       : not run (no --plm-scores supplied)")


if __name__ == "__main__":
    main()
