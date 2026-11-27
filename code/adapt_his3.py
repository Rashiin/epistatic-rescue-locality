#!/usr/bin/env python3
"""
adapt_his3.py -- convert the Pokusaeva et al. 2019 His3 combinatorial DMS
release into the WT-relative mutant table that pilot.py expects.

Source   : https://github.com/Lcarey/HIS3InterspeciesEpistasis  (Data/S*_scaled_info_v2.csv)
Reference: S. cerevisiae His3 (the dist_Scer == 0 genotype of each segment).

Input  columns used : mut_list_Scer, dist_Scer, s, s_std, nonsense, nogap, middle, size
Output columns      : mutant, DMS_score, DMS_score_std, segment, n_mut

`mutant` is "<wt><pos><aa>" for a single and "<wt><pos><aa>:<wt><pos><aa>" for a
double, with positions in the numbering of AA_variants.csv (= mut_list_Scer).
`DMS_score` is the published scaled fitness s (0 = nonsense median, 1 = wild type).

Only singles and doubles that are gap-free, free of mutations in the designed
constant middle, and free of stop/frameshift are kept.
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUT_RE = re.compile(r"^(\d+)([A-Z*\-])$")
WT_RE = re.compile(r"^([A-Z])(\d+)$")


def load_wt_map(path):
    """position -> wild-type amino acid, from AA_variants.csv (tab separated)."""
    wt = {}
    with open(path, newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            m = WT_RE.fullmatch(row[1].strip())
            if m:
                wt[int(m.group(2))] = m.group(1)
    if not wt:
        sys.exit(f"no wild-type residues parsed from {path}")
    return wt


def parse_mutlist(raw, wt_map):
    """'137D:139A' -> ['A137D', 'G139A'], or None if unusable."""
    out = []
    for token in raw.split(":"):
        token = token.strip()
        if not token:
            return None
        m = MUT_RE.fullmatch(token)
        if not m:
            return None
        pos, new_aa = int(m.group(1)), m.group(2)
        if new_aa not in AA20:            # gap or stop
            return None
        wt_aa = wt_map.get(pos)
        if wt_aa is None or wt_aa == new_aa:
            return None
        out.append(f"{wt_aa}{pos}{new_aa}")
    # a double must touch two distinct positions
    positions = [int(MUT_RE.fullmatch(t).group(1)) for t in raw.split(":")]
    if len(set(positions)) != len(positions):
        return None
    return sorted(out, key=lambda s: int(s[1:-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True,
                    help="root of the HIS3InterspeciesEpistasis checkout")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--max-mut", type=int, default=2,
                    help="keep genotypes with at most this many mutations "
                         "(2 = singles+doubles, 0 = no limit)")
    args = ap.parse_args()

    wt_map = load_wt_map(os.path.join(args.repo, "Data_Small_Tables", "AA_variants.csv"))
    files = sorted(glob.glob(os.path.join(args.repo, "Data", "S*_scaled_info_v2.csv")))
    if not files:
        sys.exit("no S*_scaled_info_v2.csv found under Data/")

    records = defaultdict(list)   # mutant -> [(score, std, segment, n_mut)]
    stats = defaultdict(int)

    for path in files:
        segment = os.path.basename(path).split("_")[0]
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                stats["rows_total"] += 1
                dist = row.get("dist_Scer", "")
                if not dist.isdigit():
                    continue
                ndist = int(dist)
                if ndist < 1 or (args.max_mut and ndist > args.max_mut):
                    continue
                stats["rows_dist12"] += 1
                if row.get("nonsense") != "0":
                    stats["drop_nonsense"] += 1
                    continue
                if row.get("nogap") != "1" or row.get("middle") != "1":
                    stats["drop_gap_or_middle"] += 1
                    continue
                raw = (row.get("mut_list_Scer") or "").strip()
                if not raw:
                    stats["drop_no_mutlist"] += 1
                    continue
                muts = parse_mutlist(raw, wt_map)
                if muts is None or len(muts) != ndist:
                    stats["drop_unparsable"] += 1
                    continue
                try:
                    score = float(row["s"])
                    std = float(row.get("s_std") or "nan")
                except (TypeError, ValueError):
                    stats["drop_no_score"] += 1
                    continue
                records[":".join(muts)].append((score, std, segment, len(muts)))

    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["mutant", "DMS_score", "DMS_score_std", "segment", "n_mut"])
        n_single = n_double = 0
        for mutant, obs in sorted(records.items()):
            score = sum(o[0] for o in obs) / len(obs)
            stds = [o[1] for o in obs if o[1] == o[1]]
            std = sum(stds) / len(stds) if stds else ""
            writer.writerow([mutant, f"{score:.6f}", f"{std:.6f}" if std != "" else "",
                             obs[0][2], obs[0][3]])
            if obs[0][3] == 1:
                n_single += 1
            elif obs[0][3] == 2:
                n_double += 1

    print(f"segments parsed      : {len(files)}")
    print(f"rows scanned         : {stats['rows_total']}")
    print(f"rows in mut range    : {stats['rows_dist12']}")
    print(f"  dropped nonsense   : {stats['drop_nonsense']}")
    print(f"  dropped gap/middle : {stats['drop_gap_or_middle']}")
    print(f"  dropped no mut_list: {stats['drop_no_mutlist']}")
    print(f"  dropped unparsable : {stats['drop_unparsable']}")
    print(f"unique singles       : {n_single}")
    print(f"unique doubles       : {n_double}")
    print(f"written              : {args.out}")


if __name__ == "__main__":
    main()
