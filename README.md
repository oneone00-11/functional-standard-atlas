# functional-standard-atlas

This repository holds the data, the code and the outputs of the study *Rank-scale reliability ceilings for benchmarking variant effect predictors against saturation genome editing*. This is release 3.0.0 (tag `v3.0.0-submission`). Its archive, which also holds the data and the outputs that git does not, is at Zenodo: doi:10.5281/zenodo.24811671 (all versions: doi:10.5281/zenodo.21828448).

The study brings together saturation genome editing (SGE) measurements of 12 genes from MaveDB and divides their variants into regions by distance from the nearest splice site. For the 9 genes whose score sets deposit error information, it estimates the rank correlation that the measurement itself can support in each region, the rank-scale ceiling, and reads the correlations of up to 23 variant effect predictors against it. The same estimate is applied to the score sets deposited in MaveDB.

A companion study calibrates splice predictors on these genes; it analyses variants at 3–50 bp and leaves canonical splice sites out. The two studies share their source data, so they do not provide independent evidence on the genes they have in common. The files under `data/raw/companion_v3.1.0/` are taken from the companion study's release (doi:10.5281/zenodo.24243120), each registered with its path, tag, commit and SHA-256 in that directory's `MANIFEST.json`.

## What the repository holds

- **The measurements.** The score sets of the 7 atlas genes (BAP1, BARD1, BRCA1, BRCA2, PALB2, RAD51C, VHL), mapped to GRCh38 and frozen in `data/frozen/frozen-matrix-v1.parquet` (64,178 variants, 46,392 of them SNVs); the 5 additional genes' measurements (CTCF, RAD51D, SBDS, SFPQ, XRCC2) in `results/additional_genes_measurements_v1.tsv`. Neither holds a predictor score; together they are the matrix of functional measurements the manuscript describes. The third-party files they were built from are in `data/raw/`.
- **The scorers.** One directory per predictor under `models/`, each with its own environment, its scoring script and a `NOTES.md` that records how and when its scores were obtained.
- **The analysis.** `src/atlas/`: the regions, the rank correlations, the rank-scale ceiling under the neutral-variant model and the deposited-error model, its self-test and its validation against replicates, the control classes, the paired comparisons, and the ceilings of the MaveDB score sets. `atlas.ceiling` estimates the ceiling for any table of scores and standard errors (see 'Estimating the ceiling of your own score table').
- **The manuscript's layer.** The derived quantities every number of the text is taken from (`results/manuscript_summaries_v1.tsv` and `.json`), Tables 1 and 2, the six figures (`results/figures_v6/`), the 13 supplementary tables (`results/supplement_v6/`), and the text of the manuscript and of S1 Text (`manuscript/`). `make check-manuscript` checks every number of the two texts against its source and every sentence of the abstract, author summary, results and discussion against what it rests on.

## Scores this release does not redistribute

**What this release leaves out.** Scores of AlphaGenome and AlphaGenome Atlas are restricted to non-commercial research use and are not redistributed. Neither the archive of this release nor the repository at its tag holds any of them. The release holds instead (1) the score tables with every other predictor column, (2) every statistic derived from the withheld columns that the manuscript reports, (3) a record of each withheld column (number of rows, number of scored variants and SHA-256), and (4) the scripts that recompute the columns for users who register for the API. No conclusion of the study rests on these columns alone.

The score tables are `results/score_matrix_atlas_v3_public.parquet` (the atlas genes) and `results/external_scores_v2_public.parquet` (the additional genes' intronic SNVs); their records are the files of the same names ending `.record.json`. The rule that keeps the scores out is `CONVENTIONS.md` rule 7.

## Estimating the ceiling of your own score table

The manuscript recommends reporting each correlation beside the rank-scale ceiling of the same variants. `atlas.ceiling` estimates that ceiling, with its 95% interval and its no-signal floor, for any table that gives each variant a score and a standard error, under the manuscript's deposited-error model: Gaussian errors on one scale for all the variants, the square root of their mean squared standard error. It needs a clone of the repository after `make setup` (level 1 below) and no other file. The table is a CSV or TSV file with a header line and one row per variant, its columns named on the command line: `--score` (by default `score`), `--se` (by default `se`), `--id` for the variants' identifiers (by default the row number) and `--predictor` for any number of predictor columns.

`examples/ceiling_example.tsv` is a synthetic table of 400 variants, 292 of them without effect, with a synthetic predictor; `examples/make_ceiling_example.py` writes it. Three of its rows have no usable standard error and are dropped.

```bash
PYTHONPATH=src .venv/bin/python -m atlas.ceiling examples/ceiling_example.tsv --id variant --predictor predictor
```

```
ceiling_example.tsv: 397 variants counted, 3 dropped (a variant counts where its score
and standard error are finite and the standard error is above 0). Deposited-error model:
Gaussian errors with one pooled standard error, 0.34. Rank-scale ceiling 0.64 (95%
interval 0.58 to 0.72, 1,000 bootstrap resamples); no-signal floor 0.32 (500 data sets
without effect). The ceiling is estimable: the lower bound of its interval is above the
floor. Variance-scale ceiling of the same variants: 0.85. predictor: rho 0.30, rho /
ceiling 0.47 (95% interval 0.32 to 0.61). Seeds 10809105079487721428 and
12307664455811480333.

{
 "n": 397,
 "n_dropped": 3,
 "pooled_se": 0.33998800227016457,
 "ceiling": 0.6424822357551012,
 "ceiling_lo": 0.5833784673035081,
 "ceiling_hi": 0.7157178558029639,
 "floor": 0.3237240835753843,
 "estimable": true,
 "variance_scale_ceiling": 0.8516804957820023,
 "rank_reliability": 0.4127834232608734,
 "predictors": {
  "predictor": {
   "rho": 0.3044347730903746,
   "rho_over_ceiling": 0.47384154167714265,
   "rho_over_ceiling_lo": 0.3199413894326383,
   "rho_over_ceiling_hi": 0.6106999713978637,
   "note": null
  }
 },
 "bootstrap": 1000,
 "nulls": 500,
 "seed": 10809105079487721428,
 "null_seed": 12307664455811480333,
 "name": "ceiling_example.tsv",
 "seconds": 14.2
}
```

The paragraph rounds; the JSON that follows it holds every number in full, and `--out FILE` also writes it to a file. Its fields:

- `n`, `n_dropped`: the variants counted, those with a finite score and a standard error above 0, and the rows dropped. A table with fewer than 30 variants counted is refused, as the manuscript estimates no ceiling on fewer.
- `pooled_se`: the error scale, the square root of the mean squared standard error of the variants counted.
- `ceiling`: the rank-scale ceiling, the square root of the expected Spearman correlation between two independent measurements of the same variants. `ceiling_lo` and `ceiling_hi`: its 95% interval, from `bootstrap` resamples of the variants (1,000 by default, as in the manuscript).
- `floor`: the no-signal floor, the 95th percentile of the estimates from `nulls` simulated data sets without effect (500 by default, as in the manuscript). `estimable`: whether the lower bound of the interval exceeds the floor.
- `variance_scale_ceiling`: √(max(0, 1 − mean(SE²) / var(score))), the ceiling of the same variants on the variance scale, for comparison.
- `rank_reliability`: the expected Spearman correlation between two independent measurements itself; the ceiling is its square root, or 0 where it is negative.
- `predictors`: for each `--predictor` column, Spearman's ρ with the score (average ranks for ties) and, where the ceiling is estimable, ρ / ceiling with a 95% interval from the same resamples, each of which gives both a correlation and a ceiling. Where the ceiling is not estimable, ρ / ceiling is not given. A predictor column must have a value for every variant counted, so restrict the table to the variants a predictor scores first. The command does not orient a predictor: one whose high values go with low scores gives a negative ρ.
- `seed`, `null_seed` and `name`: the seeds come from `--name` (by default the table's file name) and the identifiers of the variants counted, so the same table always gives the same numbers. `seconds`: the time taken.

This is the deposited-error model. The neutral-variant model, which the manuscript reports first, takes the error from the scatter of variants without effect and needs a neutral class (synonymous SNVs with a SpliceAI delta score below 0.1), which a table of scores and standard errors does not provide; it is in `atlas.error_models`. Three cautions, all from the manuscript:

1. Compute the ceiling on the same variants as the correlation it is reported beside.
2. A deposited standard deviation may describe the spread of replicates and not the error of their mean. A ceiling computed from it is then a lower bound.
3. The estimate is biased upward where the signal is weak. Compare each ceiling with its no-signal floor, and report no ρ / ceiling where the ceiling is not estimable.

With the default settings, on a MacBook Pro with an Apple M5 and one process, the example takes about 15 seconds and a MaveDB score set of 1,149 variants about 33 seconds. On another platform the last digits of the JSON's numbers can differ (see 'What "byte-identical" means here' below), and `seconds` differs from run to run.

## Reproducing the study

Each level adds to the one before it. `make test` runs the tests that the files present allow; the others skip and say why.

**1. A clone of the repository.** The code, the text of the manuscript and of S1 Text, the derived quantities and Tables 1 and 2 with their keys.

```bash
make setup             # the pinned environment (Python >= 3.12)
make test              # the tests that need the pipeline's outputs skip
make check-manuscript  # every number of the two texts against its source; every claim against what it rests on
```

**2. The release archive, without an AlphaGenome key.** Everything above, and `data/raw/`, `data/frozen/` and `results/`, the withheld columns aside.

```bash
make test              # some tests skip, each saying why (below)
make check-manuscript
make verify            # the tests, the record of the delivered figures and tables, the gate and the claims
make verify-public     # every analysis run again on the public score tables (below)
```

Here `make test` skips the tests that need the withheld columns; those that compare with the previous generation's outputs (`results/_previous/`, which no release ships); those that need the GRCh38 sequence of `data/refs/`, a git checkout (the packaging list) or the network (the Ensembl REST API); and the release checks that need files kept outside the repository (the manuscript's source files, the denylist, an extracted archive to compare with). Outside the recorded environment (below), the two tests that rebuild the figures and the supplementary tables compare what does not depend on the platform: the data files byte for byte and the workbooks cell by cell.

`make verify-public` runs every analysis again and compares each output with the delivered one:
- **the manuscript's layer:** the derived quantities, Tables 1 and 2, the six figures and the 13 supplementary tables;
- **the analyses that use no predictor score:** the ceilings, the error models and the self-test, the validation, the control classes, the MaveDB score sets;
- **the analyses by predictor:** ρ, ρ / ceiling, AUROC, the paired comparisons, the RNA readout. They are run without the withheld predictors; their rows of the other predictors must equal the delivered rows, and the rows of the withheld ones are counted as not recomputed.

It reports, for every output, the rows compared, the rows identical and the rows not recomputed. The analyses that rest on the withheld columns alone are not run (the comparison of the two AlphaGenome definitions, the shares of tied AlphaGenome scores). The comparison of the MaveDB score sets' two estimators fetches its score tables from the MaveDB API: it runs with `ATLAS_NETWORK_TESTS=1` (level 4) and is otherwise reported as not run.

Every analysis is computed again, so a full run takes about seven hours on a MacBook Pro with an Apple M5 (10 cores, 32 GB), the heavy analyses on eight worker processes. Most of that is `matched_ceilings` (about four hours), then `reliability` and `mavedb_rank_ceilings` (about one hour each). `--only` runs a part: a layer (`manuscript`, `ceilings` or `predictors`) or analyses by name. The manuscript's layer alone, for instance, takes under a minute:

```bash
PYTHONPATH=src python -m atlas.verify_public --only manuscript
```

Each run writes its report (every output's comparison and every analysis's time) to `verify_public_report.json` in its scratch directory, or to `--report FILE`.

The archive itself is the list of files that `python -m atlas.package_release --list` prints; `--build dist/<name>.zip` writes it, and `--verify <the extracted archive>` checks an extracted archive against the list.

The manuscript's layer, in its order:

```bash
PYTHONPATH=src python -m atlas.manuscript_summaries   # the derived quantities
PYTHONPATH=src python -m atlas.main_tables            # Tables 1 and 2
PYTHONPATH=src python figures/v6/build_all.py         # the six figures and their data
PYTHONPATH=src python -m atlas.supplement_tables      # the 13 supplementary tables
```

**3. With an AlphaGenome API key.** The withheld columns can be computed again (next section); with them, every analysis runs as delivered.

**4. With network access.** The data layer can be built again from its sources: the MaveDB score sets (`make fetch`), the mapping to GRCh38 (`make freeze`, which queries Mutalyzer and Ensembl), the GRCh38 sequence and annotation of Ensembl release 112 that the scorers read (`data/refs/`; `models/spliceai/NOTES.md` and `models/pangolin/NOTES.md` give the downloads), and the scorers that read precomputed scores over the network (CADD, GPN-MSA, phyloP, phastCons, gnomAD, the dbNSFP meta-predictors through MyVariant.info). One step of the data layer cannot be run again from the archive: `atlas.clinvar_status`, which gives the frozen matrix's variants their ClinVar records. Neither of its inputs is there: the ClinVar VCF (`data/refs/clinvar/`) and the companion study's analysis set, which holds withheld columns. Its outputs are in the archive: `results/clinvar_status_v1.parquet`, its record and its counts. `ATLAS_NETWORK_TESTS=1 make test` also runs the test that checks the mapped reference bases against the Ensembl REST API.

**5. With a GPU.** Evo 2 and the Nucleotide Transformer were scored on an NVIDIA A6000 (`models/evo2/`, `models/nt/`). SpliceAI and Pangolin run on a CPU.

**What "byte-identical" means here.** In the recorded environment (`requirements.lock.txt`: Python 3.12 on macOS, Apple silicon) every output is rebuilt byte for byte, and `python -m atlas.verify_public --bytes` requires it. On another platform three things can change: the last digits of floating-point values, the compressed bytes of the workbooks (`.xlsx`), and the bytes of the image files. Where the bytes of an output differ, `make verify-public` compares its content: tables and JSON records cell by cell, with numbers equal to a relative difference of 10⁻⁹; workbooks sheet by sheet and cell by cell. Image files whose bytes differ are reported as not compared. On Linux (x86-64, Python 3.12, the same pinned packages), the manuscript's layer gave every table byte for byte, and ten of the faster analyses gave the delivered numbers to within 10⁻¹³; the analyses that take hours were not rerun there.

## Recomputing the withheld columns

This needs an AlphaGenome API key, read only through `read_key()`: the environment variable `ALPHAGENOME_API_KEY`, or `~/.config/alphagenome/key` with permissions 0600. The scores are for non-commercial research use and must not be used to train any other model.

1. **Score.** AlphaGenome by the official definition runs in the environment of `models/alphagenome/requirements_official.txt`. The AlphaGenome Atlas runs in that of `models/alphagenome_atlas/requirements.txt`. `models/alphagenome/NOTES.md` and `models/alphagenome_atlas/NOTES.md` give the details.

   ```bash
   python3.12 -m venv models/alphagenome/.venv
   models/alphagenome/.venv/bin/pip install --require-hashes --no-deps -r models/alphagenome/requirements_official.txt
   python3.12 -m venv models/alphagenome_atlas/.venv
   models/alphagenome_atlas/.venv/bin/pip install --require-hashes --no-deps -r models/alphagenome_atlas/requirements.txt
   P=models/alphagenome/.venv/bin/python; S=models/alphagenome/score_official.py
   A=models/alphagenome_atlas/.venv/bin/python
   PYTHONPATH=src python -m atlas.alphagenome_official inputs        # the atlas genes' 64,178 variants
   $P $S --check-start --out models/alphagenome/cache/official_atlas_v1
   $P $S --external --input data/raw/alphagenome_official_atlas_v1/score_input.parquet --out models/alphagenome/cache/official_atlas_v1
   $P $S --check-end --out models/alphagenome/cache/official_atlas_v1
   $P $S --check-start && $P $S --external && $P $S --check-end     # the additional genes' 5,095 SNVs (models/alphagenome/cache/official_v1)
   PYTHONPATH=src python -m atlas.alphagenome_atlas inputs           # the 51,487 SNVs
   $A models/alphagenome_atlas/score.py --list
   $A models/alphagenome_atlas/score.py --anchors
   $A models/alphagenome_atlas/score.py --run
   ```

2. **Assemble.** Without the companion study's AlphaGenome and Atlas files, the comparisons with them are skipped, and the records say so.

   ```bash
   PYTHONPATH=src python -m atlas.alphagenome_official assemble   # results/alphagenome_official_scores_v1.parquet
   PYTHONPATH=src python -m atlas.alphagenome_atlas assemble      # results/alphagenome_atlas_scores_v1.parquet
   ```

3. **Restore the full tables.** This puts the columns back into the public tables as the pipeline built them. Each column's SHA-256 and each full table's SHA-256 are checked against the records.

   ```bash
   PYTHONPATH=src python -m atlas.public_tables --restore   # results/score_matrix_atlas_v3.parquet, results/external_scores_v2.parquet
   ```

With the full tables in place, every analysis reads them (`atlas.paths` reads a full table where it is present and its public version where it is not), and `PYTHONPATH=src python -m atlas.tie_shares` computes the shares of tied scores again.

## Layout

```
config/            the assay registry, the number gate's contexts, the manuscript's claims
data/raw/          source files as published; the scorers' inputs (not in git; in the archive)
data/raw/_previous/ inputs only earlier generations used        (never in the archive)
data/external/     the previous manuscript's list of variants with a ClinVar record, which atlas.clinvar_status compares with
data/frozen/       the frozen matrix and its SHA-256 manifest    (not in git; in the archive)
data/refs/         GRCh38 sequence and annotation, Ensembl 112; the ClinVar VCF   (neither in git nor in the archive; see level 4)
examples/          a synthetic score table for atlas.ceiling and the script that writes it
manifests/         the record of the delivered figures and tables; the number gate's registration
manuscript/        the text of the manuscript and of S1 Text, as the number gate reads it
models/<name>/     a scorer, its environment and its NOTES.md
src/atlas/         the pipeline
figures/v6/        the scripts of the six figures
tests/             the tests
results/           the outputs                                   (not in git, apart from the seven the gate reads; in the archive, the withheld tables aside)
results/_previous/ outputs of earlier generations, which this manuscript does not use (never in the archive)
```

Comments in the code and a few records refer to "the instruction". This is the author's written specification of an analysis step. Its counts and checkpoints were computed independently of this code. The specifications themselves are not in the repository.

## Author

**Ningyi Zhang** — Department of Biological Sciences, National University of
Singapore · cliffzhang@u.nus.edu ·
[ORCID 0009-0004-3020-4044](https://orcid.org/0009-0004-3020-4044)

Development was AI-assisted (Claude, Anthropic) under the author's direction;
the author designed the study, verified all reported numbers, and takes full
responsibility for the content.

## Licence

- **The code:** MIT (`LICENSE`).
- **CC BY 4.0:** the two tables of functional measurements (`data/frozen/frozen-matrix-v1.parquet` and `results/additional_genes_measurements_v1.tsv`) and the text under `manuscript/`.
- **The predictors' columns:** the terms of their sources, column by column, in S1 Table (`results/supplement_v6/S1_Table.xlsx`) and in `LICENSE-DATA`.
- **The third-party files in `data/raw/`:** their own licences, which `LICENSE-DATA` lists, among them seven MaveDB score sets under CC BY-NC-SA 4.0.
