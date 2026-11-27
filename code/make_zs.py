import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv, math, collections
import zeroshot as Z
wt=Z.load_wt(); seqs,colmap,scer=Z.load_msa()
AA20="ACDEFGHIKLMNPQRSTVWY"; PC=0.5
counts={p:collections.Counter(s[c] for s in seqs if s[c] in AA20) for p,c in colmap.items()}
def pssm(p,a):
    col=counts.get(p)
    if not col: return 0.0
    tot=sum(col.values())+PC*20
    return math.log((col.get(a,0)+PC)/tot)-math.log((col.get(wt.get(p,'A'),0)+PC)/tot)
muts=set()
for r in csv.DictReader(open("data/his3/his3_all.csv")):
    if r["mutant"]:
        for t in r["mutant"].split(":"): muts.add(t)
with open("data/his3/zs_pssm.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["mutant","plm_score"])
    for m in sorted(muts):
        p=int(m[1:-1]); w.writerow([m, f"{pssm(p,m[-1]):.6f}"])
print("wrote", len(muts), "mutation scores -> data/his3/zs_pssm.csv")
