# Epistatic rescue does not generalise between regions of the same protein

Code, derived data and run logs for the preprint of the same name
(Gholijani Farahani & Bastanfard).

The paper asks whether second-site rescue of a damaged protein can be predicted,
and reports three things:

1. Rescue information is local to a protein region. Within a His3 segment, a
   candidate substitution's mean measured effect on *other* damaged backgrounds
   predicts its effect on a held-out background far better than its effect on the
   wild type does (+0.230 ± 0.029, t = +8.0, with training backgrounds sharing no
   mutation with the target). Across segments the same pooling is worth less than
   nothing.
2. Evolutionary coupling strength does not predict where epistasis is found
   (rho = -0.039, p = 0.12, n = 1564 double mutants).
3. Both are invisible under background-grouped cross-validation. Grouping
   held-out folds by genetic background leaves gradient boosting well above zero;
   grouping by protein segment collapses the same model, features and metric to
   approximately zero. The collapse holds for four model classes and survives
   every feature ablation tried.

## Layout

```
code/      analysis scripts (stdlib + numpy/pandas/scikit-learn/matplotlib)
data/      derived tables produced by the adapters, see Provenance
figdata/   the exact numbers behind every figure, one CSV per panel
figures/   figures as PDF and PNG
runs/      console logs of the runs reported in the paper
paper/     manuscript source (LaTeX, elsarticle) and bibliography
```

Every number quoted in the paper is in `figdata/`. The CSVs are the source of
truth; the figures are drawn from them by `code/figures.py`.

## Provenance

Neither landscape is ours and neither is redistributed here in its original form.

**His3 / IGPD.** Pokusaeva et al. 2019, PLOS Genetics 15(4):e1008079
(doi:10.1371/journal.pgen.1008079). Raw and processed fitness data are deposited
under GEO accession GSE99990; the processed release used here comes from
<https://github.com/Lcarey/HIS3InterspeciesEpistasis>
(`Data/S*_scaled_info_v2.csv`, 12 segments, 956,648 genotype rows), together with
the 569-species alignment and the EVfold/plmc coupling file shipped with it.

**folA / DHFR.** Papkou et al. 2023, Science 382(6673):eadh3860
(doi:10.1126/science.adh3860), deposited at Zenodo 10.5281/zenodo.8228920; the
copy used here is the one redistributed with a later analysis from the same
group, <https://github.com/andreas-wagner-uzh/fitness_landscape_sampling>.

`data/` holds only the *derived* tables our adapters emit from those sources:

| file | what it is |
|---|---|
| `data/his3/his3.csv` | His3 singles and doubles, `mutant` + `DMS_score` |
| `data/his3/his3_all.csv.gz` | all 721,779 clean His3 genotypes, any distance |
| `data/his3/zs_pssm.csv` | zero-shot alignment PSSM scores |
| `data/fola/fola.csv` | folA collapsed to 9,261 amino-acid genotypes |

To rebuild them from scratch, clone the two upstream repositories and run the
adapters against your checkouts:

```
python3 code/adapt_his3.py --repo <HIS3InterspeciesEpistasis checkout> \
    --out data/his3/his3.csv --max-mut 2
python3 code/adapt_his3.py --repo <HIS3InterspeciesEpistasis checkout> \
    --out data/his3/his3_all.csv --max-mut 0
python3 code/adapt_fola.py --repo <fitness_landscape_sampling checkout> \
    --out data/fola/fola.csv
```

Fitness is on the published His3 scale throughout: 0 = median stop-codon
genotype, 1 = wild type. folA was rescaled to the same convention so that one
damage threshold (0.9) serves both landscapes.

## Reproducing the results

Requires numpy, pandas, scikit-learn and matplotlib.

```
gunzip -k data/his3/his3_all.csv.gz
python3 code/splittest.py          # the split collapse, Figure 1
python3 code/splittest2.py         # feature blocks and ablations, Figure 2
python3 code/pilot.py              # assay-budget curves, Figure 3
python3 code/mechanism.py          # coupling vs epistasis, Figure 4
python3 code/figures.py            # redraw all figures from figdata/
```

The scripts take `--data`, `--seeds`, `--K`, `--damage-thr` and related flags.
Run any of them with `--help` for the exact invocation. Nothing needs a GPU and
the whole set runs on a laptop in minutes.

The adapters treat the downloaded releases as data rather than code. Nothing
from them is executed, and the data directory is passed as a path argument
rather than being the working directory, so no module is ever imported from it.

## What is not here

- No protein language model. The zero-shot baseline is an alignment PSSM built
  from the 569-species HIS3 alignment that ships with the Pokusaeva release. A
  PLM baseline is the obvious next step and is named as a limitation in the paper.
- No zero-shot baseline for folA: no DHFR alignment ships with the data used here.

## Citing

Please cite the two source landscapes alongside this work. If you use the
derived tables, cite Pokusaeva et al. 2019 and Papkou et al. 2023 directly.

## Licence

Code in `code/` is released under the MIT licence (see `LICENSE`). The derived
data tables inherit whatever terms the upstream deposits carry; consult the
sources above before redistributing them.
