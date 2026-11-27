#!/usr/bin/env python3
"""
figures.py -- every figure in the manuscript, recomputed from the data rather than
transcribed, so the numbers in the figures and the numbers in the text cannot drift.

Each panel's underlying values are also written to figdata/*.csv.

  fig1_split_collapse   model classes x split  (the headline)
  fig2_features         feature sets and ablations x split
  fig3_fola_budget      folA assay budget: Spearman, top-5 recovery, regret
  fig4_coupling_null    epistasis magnitude vs evolutionary coupling strength

Usage:  python3 -I figures.py [--cached]
"""
import argparse
import collections
import csv
import math
import os
import random
import re
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot

# --- palette: categorical slots 1 and 2 of the validated default, plus neutral ink
C_BG   = "#2a78d6"   # grouped by genetic background
C_SEG  = "#eb6834"   # grouped by protein segment
INK    = "#0b0b0b"
INK2   = "#52514e"
MUTED  = "#8a8a84"
GRID   = "#dedddа".replace("а", "a")

FIGDIR, DATADIR = "figures", "figdata"


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.labelcolor": INK,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "lines.linewidth": 2.0,
    })


def dump(name, header, rows):
    os.makedirs(DATADIR, exist_ok=True)
    with open(f"{DATADIR}/{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def load(name):
    with open(f"{DATADIR}/{name}.csv", newline="") as fh:
        r = csv.reader(fh); next(r); return list(r)


# ---------------------------------------------------------------- His3 assembly
def his3_matrix():
    geno, segmap = pilot.load_table("data/his3/his3_all.csv", "mutant", "DMS_score")
    singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
    ms = float(np.mean(list(singles.values())))
    bgs = pilot.build_backgrounds(geno, "general", 0.9, 15)

    import zeroshot as Z
    wt = Z.load_wt(); seqs, colmap, _ = Z.load_msa(); cpl = Z.load_couplings()
    AA20 = "ACDEFGHIKLMNPQRSTVWY"; PC = 0.5
    counts = {p: collections.Counter(s[c] for s in seqs if s[c] in AA20)
              for p, c in colmap.items()}

    def pssm(p, a):
        col = counts.get(p)
        if not col: return 0.0
        tot = sum(col.values()) + PC * 20
        return (math.log((col.get(a, 0) + PC) / tot)
                - math.log((col.get(wt.get(p, "A"), 0) + PC) / tot))

    def entropy(p):
        col = counts.get(p)
        if not col: return 0.0
        n = sum(col.values())
        return -sum((v / n) * math.log(v / n) for v in col.values() if v)

    cplsum = {p: sum(s for (i, j), s in cpl.items() if i == p or j == p)
              for p in colmap}

    Xb, Xe, y, gb, gs, mut = [], [], [], [], [], []
    for bi, (bg, fbg, pairs) in enumerate(bgs):
        bgp = [pilot.parse_mut(m)[1] for m in bg]
        for m, fc in pairs:
            _, p, a = pilot.parse_mut(m)
            Xb.append(pilot.featurize(m, bg, fbg, singles, ms))
            Xe.append([pssm(p, a), entropy(p), cplsum.get(p, 0.0),
                       max((cpl.get((min(p, q), max(p, q)), 0.0) for q in bgp), default=0.0),
                       sum(pssm(q, mm[-1]) for q, mm in zip(bgp, bg))])
            y.append(fc - fbg); gb.append(bi); gs.append(segmap.get(bg, "?")); mut.append(m)
    return (np.array(Xb), np.array(Xe), np.array(y), np.array(gb),
            np.array(gs), np.array(mut), singles, ms)


def per_bg(y, gb, pred):
    out = []
    for b in np.unique(gb):
        k = gb == b
        if k.sum() < 5 or np.std(y[k]) < 1e-9: continue
        r = spearmanr(y[k], pred[k]).correlation
        if r is not None and not math.isnan(r): out.append(r)
    v = np.array(out)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v))


def cv_pred(X, y, groups, nsplit, make):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=nsplit).split(X, y, groups=groups):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


# ------------------------------------------------------------------ figure 1
def compute_fig1(bundle):
    Xb, Xe, y, gb, gs, mut, singles, ms = bundle
    models = [
        ("Ridge",             lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        ("Gradient boosting", lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, min_samples_leaf=20, random_state=0)),
        ("Random forest",     lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0)),
        ("Neural network",    lambda: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=True, random_state=0))),
    ]
    add = np.array([singles.get(m, ms) for m in mut])
    rows = []
    a, sa = per_bg(y, gb, add)
    rows.append(["Additive null", f"{a:.4f}", f"{sa:.4f}", f"{a:.4f}", f"{sa:.4f}"])
    z, sz = per_bg(y, gb, Xe[:, 0])
    rows.append(["Zero-shot PSSM", f"{z:.4f}", f"{sz:.4f}", f"{z:.4f}", f"{sz:.4f}"])
    for name, mk in models:
        m1, s1 = per_bg(y, gb, cv_pred(Xb, y, gb, 5, mk))
        m2, s2 = per_bg(y, gb, cv_pred(Xb, y, gs, len(set(gs)), mk))
        rows.append([name, f"{m1:.4f}", f"{s1:.4f}", f"{m2:.4f}", f"{s2:.4f}"])
        print(f"  fig1 {name:<20} bg {m1:+.3f}  seg {m2:+.3f}", flush=True)
    dump("fig1_split_collapse",
         ["predictor", "by_background", "by_background_se", "by_segment", "by_segment_se"], rows)


def plot_fig1():
    rows = load("fig1_split_collapse")
    ref = {r[0]: float(r[1]) for r in rows if r[0] in ("Additive null", "Zero-shot PSSM")}
    models = [r for r in rows if r[0] not in ref]
    names = [r[0] for r in models]
    bgv = [float(r[1]) for r in models]; bge = [float(r[2]) for r in models]
    sgv = [float(r[3]) for r in models]; sge = [float(r[4]) for r in models]

    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    yy = np.arange(len(names))[::-1].astype(float); h = 0.34
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    import matplotlib.transforms as mtransforms
    blend = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for v, lab, ls in ((ref["Additive null"], f"additive null {ref['Additive null']:.3f}", (0, (4, 2))),
                       (ref["Zero-shot PSSM"], f"zero-shot PSSM, untrained  {ref['Zero-shot PSSM']:.3f}", "-")):
        ax.axvline(v, color=MUTED, lw=1.1, ls=ls, zorder=1)
        ax.text(v, 1.03, lab, transform=blend, color=INK2, fontsize=7.2,
                va="bottom", ha="left", rotation=0)
    ax.barh(yy + h/2 + 0.015, bgv, height=h, xerr=bge, color=C_BG,
            error_kw=dict(ecolor=INK2, lw=0.8, capsize=0), label="grouped by genetic background")
    ax.barh(yy - h/2 - 0.015, sgv, height=h, xerr=sge, color=C_SEG,
            error_kw=dict(ecolor=INK2, lw=0.8, capsize=0), label="grouped by protein segment")
    for yi, v in zip(yy + h/2 + 0.015, bgv):
        ax.annotate(f"{v:.3f}", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.4, color=INK)
    for yi, v in zip(yy - h/2 - 0.015, sgv):
        off = 4 if v >= 0 else -4
        ax.annotate(f"{v:+.3f}", (v, yi), xytext=(off, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right",
                    fontsize=7.4, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels(names)
    ax.set_xlabel("mean per-background Spearman ρ against measured rescue")
    ax.set_xlim(-0.33, 0.73)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    fig.savefig(f"{FIGDIR}/fig1_split_collapse.pdf")
    fig.savefig(f"{FIGDIR}/fig1_split_collapse.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def compute_fig2(bundle):
    Xb, Xe, y, gb, gs, mut, singles, ms = bundle
    gbm = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                                min_samples_leaf=20, random_state=0)
    nseg = len(set(gs))
    sets = [("biophysical", Xb), ("evolutionary", Xe), ("both", np.hstack([Xb, Xe]))]
    rows = []
    for nm, X in sets:
        m1, s1 = per_bg(y, gb, cv_pred(X, y, gb, 5, gbm))
        m2, s2 = per_bg(y, gb, cv_pred(X, y, gs, nseg, gbm))
        rows.append([nm, f"{m1:.4f}", f"{s1:.4f}", f"{m2:.4f}", f"{s2:.4f}"])
        print(f"  fig2a {nm:<14} bg {m1:+.3f}  seg {m2:+.3f}", flush=True)
    dump("fig2a_features",
         ["feature_set", "by_background", "by_background_se", "by_segment", "by_segment_se"], rows)

    # ablations on the biophysical block: col 0 = additive feature, col 10 = position
    abl = [("full (14)", list(range(14))),
           ("− position", [i for i in range(14) if i != 10]),
           ("− additive feature", [i for i in range(14) if i != 0]),
           ("generic chemistry", [i for i in range(14) if i not in (0, 10)])]
    rows = []
    for nm, cols in abl:
        m1, s1 = per_bg(y, gb, cv_pred(Xb[:, cols], y, gb, 5, gbm))
        m2, s2 = per_bg(y, gb, cv_pred(Xb[:, cols], y, gs, nseg, gbm))
        rows.append([nm, f"{m1:.4f}", f"{s1:.4f}", f"{m2:.4f}", f"{s2:.4f}"])
        print(f"  fig2b {nm:<20} bg {m1:+.3f}  seg {m2:+.3f}  gap {m1-m2:.3f}", flush=True)
    # + explicit target-encoded mutation identity, fitted within training folds only
    cols = [i for i in range(14) if i not in (0, 10)]
    def with_id(groups, nsplit):
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=nsplit).split(Xb, y, groups=groups):
            tbl = collections.defaultdict(list)
            for m, v in zip(mut[tr], y[tr]): tbl[m].append(v)
            g = float(np.mean(y[tr]))
            enc = lambda arr: np.array([[np.mean(tbl[m]) if m in tbl else g] for m in arr])
            Xtr = np.hstack([Xb[tr][:, cols], enc(mut[tr])])
            Xte = np.hstack([Xb[te][:, cols], enc(mut[te])])
            pred[te] = gbm().fit(Xtr, y[tr]).predict(Xte)
        return pred
    m1, s1 = per_bg(y, gb, with_id(gb, 5))
    m2, s2 = per_bg(y, gb, with_id(gs, nseg))
    rows.append(["+ mutation identity", f"{m1:.4f}", f"{s1:.4f}", f"{m2:.4f}", f"{s2:.4f}"])
    print(f"  fig2b {'+ mutation identity':<20} bg {m1:+.3f}  seg {m2:+.3f}  gap {m1-m2:.3f}", flush=True)
    dump("fig2b_ablations",
         ["feature_set", "by_background", "by_background_se", "by_segment", "by_segment_se"], rows)


def _paired_panel(ax, rows, title, xlabel, zero_ref=None):
    names = [r[0] for r in rows]
    bgv = [float(r[1]) for r in rows]; bge = [float(r[2]) for r in rows]
    sgv = [float(r[3]) for r in rows]; sge = [float(r[4]) for r in rows]
    yy = np.arange(len(names))[::-1].astype(float); h = 0.34
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    if zero_ref is not None:
        ax.axvline(zero_ref, color=MUTED, lw=1.1, zorder=1)
    ax.barh(yy + h/2 + 0.015, bgv, height=h, xerr=bge, color=C_BG,
            error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
    ax.barh(yy - h/2 - 0.015, sgv, height=h, xerr=sge, color=C_SEG,
            error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
    for yi, v in zip(yy + h/2 + 0.015, bgv):
        ax.annotate(f"{v:.3f}", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.2, color=INK)
    for yi, v in zip(yy - h/2 - 0.015, sgv):
        off = 4 if v >= 0 else -4
        ax.annotate(f"{v:+.3f}", (v, yi), xytext=(off, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.2, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels(names)
    ax.set_title(title, loc="left", color=INK, pad=14)
    ax.set_xlabel(xlabel)
    ax.set_xlim(-0.29, 0.82); ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)


def plot_fig2():
    a, b = load("fig2a_features"), load("fig2b_ablations")
    b = [[r[0].replace("generic chemistry", "generic chem.")
               .replace("+ mutation identity", "+ mut. identity")] + r[1:] for r in b]
    zs = float([r for r in load("fig1_split_collapse") if r[0] == "Zero-shot PSSM"][0][1])
    import matplotlib.transforms as mtransforms
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    _paired_panel(axes[0], a, "a  feature set (gradient boosting)",
                  "mean per-background \u03c1", zero_ref=zs)
    blend = mtransforms.blended_transform_factory(axes[0].transData, axes[0].transAxes)
    axes[0].text(zs, 1.03, f"untrained PSSM {zs:.3f}", transform=blend,
                 color=INK2, fontsize=7, va="bottom", ha="right")
    _paired_panel(axes[1], b, "b  ablation (biophysical block)",
                  "mean per-background \u03c1")
    fig.subplots_adjust(left=0.13, right=0.99, top=0.84, bottom=0.30, wspace=0.62)
    h = [plt.Rectangle((0, 0), 1, 1, color=C_BG), plt.Rectangle((0, 0), 1, 1, color=C_SEG)]
    fig.legend(h, ["grouped by genetic background", "grouped by protein segment"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f"{FIGDIR}/fig2_features.pdf")
    fig.savefig(f"{FIGDIR}/fig2_features.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def compute_fig3():
    geno, _ = pilot.load_table("data/fola/fola.csv", "mutant", "DMS_score")
    singles = {next(iter(k)): v for k, v in geno.items() if len(k) == 1}
    ms = float(np.mean(list(singles.values())))
    bgs = pilot.build_backgrounds(geno, "single", 0.9, 25)
    print(f"  fig3 folA backgrounds: {len(bgs)}", flush=True)
    X = [np.array([pilot.featurize(m, b, f, singles, ms) for m, _ in p]) for b, f, p in bgs]
    Y = [np.array([fc - f for _, fc in p]) for b, f, p in bgs]
    A = [np.array([singles.get(m, ms) for m, _ in p]) for b, f, p in bgs]
    rows, paired = [], []
    for K in (10, 15, 20):
        acc = collections.defaultdict(
            lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
        for seed in range(10):
            rng = random.Random(7000 + seed)
            for i in range(len(bgs)):
                idx = list(range(len(Y[i]))); rng.shuffle(idx)
                rev, held = idx[:K], idx[K:]
                if len(held) < 5: continue
                yh = Y[i][held]
                if np.std(yh) < 1e-9 or np.std(Y[i][rev]) < 1e-9: continue
                sc = StandardScaler().fit(X[i][rev])
                loc = Ridge(alpha=10.0).fit(sc.transform(X[i][rev]), Y[i][rev]) \
                        .predict(sc.transform(X[i][held]))
                for nm, pr in (("additive", A[i][held]), ("few-shot local", loc),
                               ("random", [rng.random() for _ in held])):
                    r = spearmanr(yh, pr).correlation
                    if r is not None and not math.isnan(r): acc[nm]["rho"][i].append(r)
                    acc[nm]["top5"][i].append(pilot.topk_recovery(yh, pr, 5))
                    acc[nm]["reg5"][i].append(pilot.regret(yh, pr, 5))
        common = set(acc["few-shot local"]["rho"]) & set(acc["additive"]["rho"])
        d = np.array([np.mean(acc["few-shot local"]["rho"][i])
                      - np.mean(acc["additive"]["rho"][i]) for i in common])
        se = d.std(ddof=1) / math.sqrt(len(d))
        paired.append([K, f"{d.mean():.4f}", f"{se:.4f}", f"{d.mean()/se:.2f}", len(d)])
        print(f"  fig3 K={K} paired local-additive {d.mean():+.3f} +/- {se:.3f} "
              f"(t={d.mean()/se:+.1f}, n={len(d)})", flush=True)
        for nm in ("additive", "few-shot local", "random"):
            out = [nm, K]
            for met in ("rho", "top5", "reg5"):
                v = np.array([np.mean(x) for x in acc[nm][met].values() if x])
                out += [f"{v.mean():.4f}", f"{v.std(ddof=1)/math.sqrt(len(v)):.4f}"]
            rows.append(out)
            print(f"  fig3 K={K} {nm:<15} rho {out[2]}  top5 {out[4]}  regret {out[6]}", flush=True)
    dump("fig3_fola_budget",
         ["predictor", "K", "rho", "rho_se", "top5", "top5_se", "regret5", "regret5_se"], rows)
    dump("fig3_fola_paired", ["K", "local_minus_additive", "se", "t", "n"], paired)


def plot_fig3():
    rows = load("fig3_fola_budget")
    Ks = sorted({int(r[1]) for r in rows})
    series = ["additive", "few-shot local", "random"]
    colors = {"few-shot local": C_BG, "additive": C_SEG, "random": MUTED}
    panels = [("rho", 2, 3, "mean per-background ρ", "a  ranking quality"),
              ("top5", 4, 5, "top-5 recovery", "b  true rescues in the top 5"),
              ("reg5", 6, 7, "regret@5 (fitness units)", "c  shortfall of the best pick")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, (_, vi, si, ylab, title) in zip(axes, panels):
        for nm in series:
            rs = [r for r in rows if r[0] == nm]
            rs.sort(key=lambda r: int(r[1]))
            v = np.array([float(r[vi]) for r in rs]); e = np.array([float(r[si]) for r in rs])
            ax.plot(Ks, v, "-o", color=colors[nm], markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=nm,
                    ls="--" if nm == "random" else "-", lw=1.4 if nm == "random" else 2.0)
            ax.fill_between(Ks, v - e, v + e, color=colors[nm], alpha=0.16, lw=0)
        ax.set_xticks(Ks)
        ax.set_ylabel(ylab); ax.set_title(title, loc="left", color=INK)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    axes[0].set_ylim(-0.08, 0.52)
    fig.supxlabel("assays revealed per background (K)", fontsize=8.5, y=0.14)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.86, bottom=0.30, wspace=0.42)
    hs, ls = axes[0].get_legend_handles_labels()
    order = [ls.index("few-shot local"), ls.index("additive"), ls.index("random")]
    fig.legend([hs[i] for i in order], [ls[i] for i in order],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(f"{FIGDIR}/fig3_fola_budget.pdf")
    fig.savefig(f"{FIGDIR}/fig3_fola_budget.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4
def compute_fig4():
    import zeroshot as Z
    cpl = Z.load_couplings()
    rows_in = list(csv.DictReader(open("data/his3/his3_all.csv")))
    score = {}
    for r in rows_in:
        key = frozenset(r["mutant"].split(":")) if r["mutant"] else frozenset()
        score[key] = float(r["DMS_score"])
    s_wt = score.get(frozenset(), 1.0)
    singles = {next(iter(k)): v for k, v in score.items() if len(k) == 1}
    eps, ecs = [], []
    for k, v in score.items():
        if len(k) != 2: continue
        a, b = sorted(k, key=lambda m: int(m[1:-1]))
        if a not in singles or b not in singles: continue
        pa, pb = int(a[1:-1]), int(b[1:-1])
        c = cpl.get((min(pa, pb), max(pa, pb)))
        if c is None: continue
        eps.append(v - singles[a] - singles[b] + s_wt); ecs.append(c)
    eps, ecs = np.abs(np.array(eps)), np.array(ecs)
    rho = spearmanr(eps, ecs)
    q = np.quantile(ecs, np.linspace(0, 1, 11))
    rows = []
    for i in range(10):
        lo, hi = q[i], q[i + 1]
        k = (ecs >= lo) & (ecs <= hi if i == 9 else ecs < hi)
        if k.sum() < 3: continue
        v = eps[k]
        rows.append([i + 1, f"{lo:.4f}", f"{hi:.4f}", int(k.sum()),
                     f"{v.mean():.4f}", f"{v.std(ddof=1)/math.sqrt(len(v)):.4f}"])
    dump("fig4_coupling_null",
         ["decile", "coupling_lo", "coupling_hi", "n", "mean_abs_epsilon", "se"], rows)
    dump("fig4_coupling_stats", ["n_pairs", "spearman_rho", "p_value"],
         [[len(eps), f"{rho.correlation:.4f}", f"{rho.pvalue:.3g}"]])
    print(f"  fig4 n={len(eps)}  rho={rho.correlation:+.3f}  p={rho.pvalue:.3g}", flush=True)


def plot_fig4():
    rows = load("fig4_coupling_null")
    st = load("fig4_coupling_stats")[0]
    x = [int(r[0]) for r in rows]
    v = np.array([float(r[4]) for r in rows]); e = np.array([float(r[5]) for r in rows])
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    grand = float(np.average(v, weights=[int(r[3]) for r in rows]))
    ax.axhline(grand, color=MUTED, lw=1.1, ls=(0, (4, 2)), zorder=1)
    ax.annotate(f"overall mean {grand:.3f}", xy=(x[-1], grand), xytext=(0, -12),
                textcoords="offset points", fontsize=7, color=INK2, ha="right")
    ax.errorbar(x, v, yerr=e, fmt="o", color=C_BG, markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8,
                ecolor=INK2, elinewidth=0.8, capsize=0)
    ax.set_xticks(x)
    ax.set_xlabel("evolutionary coupling strength (decile)")
    ax.set_ylabel("mean |epistasis|")
    ax.set_title(f"ρ = {float(st[1]):+.3f}  (p = {float(st[2]):.2f}, n = {st[0]})",
                 loc="left", color=INK)
    ax.set_ylim(0, max(v + e) * 1.45)
    ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    fig.savefig(f"{FIGDIR}/fig4_coupling_null.pdf")
    fig.savefig(f"{FIGDIR}/fig4_coupling_null.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true",
                    help="replot from figdata/ without recomputing")
    args = ap.parse_args()
    os.makedirs(FIGDIR, exist_ok=True)
    style()
    if not args.cached:
        print("assembling His3 design matrix ...", flush=True)
        bundle = his3_matrix()
        print(f"  rows {len(bundle[2])}  backgrounds {len(set(bundle[3]))}"
              f"  segments {len(set(bundle[4]))}", flush=True)
        compute_fig1(bundle)
        compute_fig2(bundle)
        compute_fig3()
        compute_fig4()
    for f in (plot_fig1, plot_fig2, plot_fig3, plot_fig4):
        f(); print(f"plotted {f.__name__[5:]}", flush=True)
    print(f"\nfigures -> {FIGDIR}/   values -> {DATADIR}/")


if __name__ == "__main__":
    main()
