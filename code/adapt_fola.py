#!/usr/bin/env python3
"""
adapt_fola.py -- convert the Papkou et al. 2023 (Science) folA/DHFR landscape into
the same WT-relative mutant table that pilot.py expects.

Source : fitness_data_science_papkou2023.tsv, redistributed in
         https://github.com/andreas-wagner-uzh/fitness_landscape_sampling
         (the primary deposit is Zenodo 10.5281/zenodo.8228920, which this
         session's network allowlist blocks).
Design : 9 nucleotides spanning E. coli DHFR amino-acid sites 26-28, assayed under
         trimethoprim; 261,332 nucleotide genotypes -> 21^3 amino-acid genotypes.
Reference: wild-type E. coli DHFR, A26 / D27 (the catalytic aspartate) / L28 -> "ADL".

Synonymous codons are collapsed with an inverse-variance weighted mean. Fitness is
rescaled to the His3 convention so the two datasets share a damage threshold:
0 = median stop-codon genotype, 1 = wild type.
"""
import argparse
import collections
import csv
import sys

import numpy as np

WT = "ADL"
POSITIONS = (26, 27, 28)
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-scale", action="store_true",
                    help="keep the published fitness instead of rescaling to 0/1")
    args = ap.parse_args()

    obs = collections.defaultdict(list)
    with open(args.tsv) as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 5:
                continue
            aa = row[2]
            try:
                fit, se = float(row[3]), float(row[4])
            except ValueError:
                continue
            if len(aa) != 3:
                continue
            obs[aa].append((fit, se))

    def collapse(vals):
        f = np.array([v[0] for v in vals])
        se = np.array([v[1] for v in vals])
        w = 1.0 / np.clip(se, 1e-6, None) ** 2
        mean = float(np.sum(w * f) / np.sum(w))
        comb = float(np.sqrt(1.0 / np.sum(w)))
        return mean, comb

    agg = {aa: collapse(v) for aa, v in obs.items()}
    if WT not in agg:
        sys.exit(f"wild-type {WT} not found in the table")

    stop_vals = [m for aa, (m, _) in agg.items() if "*" in aa]
    f_stop = float(np.median(stop_vals))
    f_wt = agg[WT][0]
    print(f"amino-acid genotypes      : {len(agg)}")
    print(f"wild type {WT} raw fitness : {f_wt:.4f}  ({len(obs[WT])} synonymous codons)")
    print(f"median stop-codon fitness : {f_stop:.4f}  (n={len(stop_vals)})")

    def scale(x):
        return x if args.raw_scale else (x - f_stop) / (f_wt - f_stop)

    n_by_mut = collections.Counter()
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mutant", "DMS_score", "DMS_score_std", "segment", "n_mut"])
        for aa, (mean, se) in sorted(agg.items()):
            if any(c not in AA20 for c in aa):
                continue
            muts = [f"{WT[i]}{POSITIONS[i]}{aa[i]}" for i in range(3) if aa[i] != WT[i]]
            denom = 1.0 if args.raw_scale else abs(f_wt - f_stop)
            w.writerow([":".join(muts), f"{scale(mean):.6f}",
                        f"{se / denom:.6f}", "folA", len(muts)])
            n_by_mut[len(muts)] += 1

    print(f"written                   : {args.out}")
    for k in sorted(n_by_mut):
        label = {0: "wild type", 1: "singles", 2: "doubles", 3: "triples"}.get(k, k)
        print(f"  {label:<10}: {n_by_mut[k]}")


if __name__ == "__main__":
    main()
