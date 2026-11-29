"""results/figures_v6/legend_facts.md: what each panel of Figs 1-6 shows, its n, how its
intervals are computed, what its colours and lines mean, and the files it reads. The
captions are written from this file. Counts are read from the figures' data files
(figN_data.tsv) and from results/manuscript_summaries_v1.tsv; the estimator's settings
from the outputs' records. Run after the six figure scripts.

    PYTHONPATH=src python figures/v6/legend_facts.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import style as S
from atlas import paths
from atlas.control_classes import NEIGHBOURS
from atlas.deposit_classes import MIN_CLASS
from atlas.error_models import SPLICEAI_NEUTRAL
from atlas.evaluate_ext import MIN_N
from fig5_canonical import GAP
from fig6_mavedb import THRESHOLD


def fmt(n) -> str:
    return f"{int(n):,}"


def build(root: Path) -> str:
    data = {n: pd.read_csv(S.figure_file("data", n, root), sep="\t", low_memory=False)
            for n in range(1, 7)}
    st = lambda k: S.summary_text(k)
    rc = json.loads(paths.path("reliability_summary").read_text())["definition"]["rank_ceiling"]
    B, NULLS = fmt(rc["bootstrap_B"]), fmt(rc["nulls"])
    FQ = f"{round(100 * rc['floor_quantile'])}th"
    L = []
    w = L.append
    w("# Figs 1–6: facts for the legends")
    w("")
    w("Written by `figures/v6/legend_facts.py`. Counts are read from the figures' data files "
      "(`results/figures_v6/figN_data.tsv`) and `results/manuscript_summaries_v1.tsv`, settings "
      "from the outputs' records and the code's constants; only axis ranges and reference lines "
      "are the figures' own. All figures: SNVs; regions by distance from the "
      "nearest splice site (coding and UTR, ±1–2 bp, 3–10 bp, 11–50 bp, >50 bp); genes in two "
      "groups, the 7 atlas genes and then the 5 additional genes, each in alphabetical order. "
      "Predictor colours (Okabe–Ito) are the same in every figure: SpliceAI blue, Pangolin "
      "orange, AlphaGenome bluish green, AlphaGenome Atlas reddish purple (the merged score the "
      "darkest shade), BayesDel vermillion, CADD sky blue, AlphaMissense black.")
    w("")

    # ---------------------------------------------------------------- Fig 1
    d = data[1]
    a = d[d["panel"] == "A"]
    b = d[(d["panel"] == "B") & (d["element"] == "summary")].set_index("region")
    w("## Fig 1. The composition of the atlas")
    w("")
    w(f"- **A** SNVs of each gene in each region: {st('atlas.genes')} genes "
      f"({st('atlas.genes_core')} atlas genes, {st('atlas.genes_external')} additional genes) × 5 "
      f"regions, {len(a)} cells; the number in each cell is printed. Colour: the number on a log "
      "scale (white for 0). Hatched cells: the additional genes' coding and UTR SNVs, which serve "
      "to estimate ceilings and to define the control classes only (no predictor was scored "
      "there). Atlas genes: all SNVs of the score sets "
      f"({st('atlas.snvs_core')}); additional genes: intronic SNVs ({st('atlas.snvs_external')}) "
      "and, for the coding region, the SNVs with a score and a standard error. Source: "
      "`manuscript_summaries_v1.tsv` (snv_count.*), from `score_matrix_atlas_v3.parquet`, "
      "`external_scores_v2.parquet` and `external_reliability_v4.tsv`.")
    for r in S.REGIONS:      # the numbers printed above the violins are the SNVs drawn
        drawn = int(b.at[r, "label"].split(";")[0].split()[1])
        if drawn != int(st(f"atlas.snvs_by_region.{r}").replace(",", "")):
            raise ValueError(f"Fig 1B, {r}: {drawn} drawn against the summary")
    lines = "; ".join(f"{S.REGION_LABEL[r]} {st(f'atlas.snvs_by_region.{r}')}" for r in S.REGIONS)
    outs = "; ".join(f"{S.REGION_LABEL[r]} {b.at[r, 'label'].split('outside the axis ')[1]}"
                     for r in S.REGIONS)
    w(f"- **B** Functional scores by region on one scale, (y − t_N) / (t_L − t_N), where t_N and "
      "t_L are the gene's median scores of the neutral class (synonymous SNVs with a SpliceAI "
      f"delta score below {SPLICEAI_NEUTRAL:g}) and of the nonsense class: 0 is the neutral median, 1 the nonsense "
      "median; the dashed line at 0.5 is the loss-of-function level; dotted lines at 0 and 1. "
      f"The SNVs of the atlas, {st('atlas.snvs_all')} in all, pooled: the {st('atlas.genes_core')} "
      f"atlas genes' SNVs in every region ({st('atlas.snvs_core')}) and the "
      f"{st('atlas.genes_external')} additional genes' intronic SNVs ({st('atlas.snvs_external')}); "
      "the hatched cells of A, the additional genes' coding and UTR SNVs, are not drawn. SNVs "
      f"per region (printed above each violin): {lines}. Violin: kernel density (Scott's "
      "bandwidth), cut at the axis (−1 to 2.5); black bar: the interquartile range; white dot: "
      f"the median. Values outside the axis, per region: {outs}. Sources: "
      "`score_matrix_atlas_v3.parquet`, `external_scores_v2.parquet`, `control_classes_v1.tsv`; "
      "the numbers: `manuscript_summaries_v1.tsv` (atlas.snvs_by_region.*).")
    w("")

    # ---------------------------------------------------------------- Fig 2
    d = data[2]
    w("## Fig 2. Rank correlation by region, its share of the ceiling, and classification")
    w("")
    ks = "; ".join(f"{S.REGION_LABEL[r]} {st(f'rho.pooled.splice3.{r}.k_genes')}" for r in S.REGIONS)
    w("- **A** Pooled Spearman ρ of SpliceAI, Pangolin and AlphaGenome by region, with 95% "
      f"intervals: per-gene ρ (genes with at least {MIN_N} SNVs scored) Fisher-transformed and pooled "
      "by DerSimonian–Laird random-effects meta-analysis across the atlas genes; the interval is "
      f"the pooled estimate's. Genes pooled per region (printed above): {ks}. Dotted line at 0. "
      "Source: `eval_ext_v3.tsv` (population snv).")
    bb = d[(d["panel"] == "B") & (d["element"] == "point")]
    cnt = bb.groupby(["region", "predictor"]).size()
    cross = bb[bb["marker"] == "x"]
    w("- **B** ρ / ceiling, the ratio of a predictor's ρ to the neutral-variant model's ceiling of "
      "the same variants, per gene (points) with the median across genes (black bars); estimable "
      "cells within the model's range only; the dashed line at 1. In the order of the regions: "
      f"coding and UTR, BayesDel, CADD, AlphaMissense ({cnt[('coding_or_utr', 'cadd')]} atlas "
      "genes); 3–10 bp, SpliceAI, Pangolin, "
      f"AlphaGenome ({cnt[('splice_3_10', 'spliceai_ds')]} genes each) and the merged score of "
      f"AlphaGenome Atlas, its variant impact score ({cnt[('splice_3_10', 'avi')]} points, of which "
      f"{len(cross)} is {', '.join(cross['gene'])} drawn as a cross: that score was selected on a "
      "validation set that includes BRCA1 and RAD51C, so it enters no median); 11–50 bp, "
      f"the three splice predictors ({cnt[('splice_11_50', 'spliceai_ds')]} genes). Gene counts "
      "printed above each group. Points of one predictor are spread horizontally by gene order "
      "only. Source: `matched_ceilings_v4.tsv` (population snv; realisation_neutral; "
      "estimable_neutral and neutral_in_range).")
    cc = d[(d["panel"] == "C") & (d["element"] == "point") & (d["group"] == "auroc")]
    gc = cc.groupby("region")["gene"].nunique()
    w("- **C** Classification against the score sets' own functional calls (abnormal as the "
      "positive class): left, the AUROC; right, ρ on the same rows. The three splice predictors at "
      f"3–10 bp ({gc['splice_3_10']} genes) and 11–50 bp ({gc['splice_11_50']} genes): one point "
      "per gene, black bars at the medians; CTCF drawn as hollow diamonds; the dashed line at "
      "AUROC 0.5, the dotted line at ρ = 0. An AUROC is computed where each class holds at least "
      f"{MIN_CLASS} variants. Source: `deposit_call_auroc_v1.tsv` (selection_overlap rows left out; none "
      "here).")
    w("")

    # ---------------------------------------------------------------- Fig 3
    d = data[3]
    bands = d[(d["panel"] == "A") & (d["element"] == "band")].set_index("region")
    nb = d[(d["panel"] == "B") & (d["element"] == "data_set")]
    nm = d[(d["panel"] == "B") & (d["element"] == "mean")]
    cpts = d[(d["panel"] == "C") & (d["element"] == "point")]
    w("## Fig 3. The rank-scale ceiling: concept, self-test and validation")
    w("")
    w("- **A** The ceiling of a measurement without error when a fraction q of the variants "
      "share one true value: on the rank scale √(1 − q³) (solid line), on the variance scale 1 "
      f"(dashed line); the point marks q = 0.85, where the rank-scale value is "
      f"{st('concept.sqrt_1_minus_q3.q_0_85')}. Shaded: q = 1 − the share of SNVs the score sets "
      f"call abnormal, its range over the {st('calls.share_abnormal.coding_or_utr.genes')} genes "
      f"with calls: coding and UTR q {bands.at['coding_or_utr', 'x']:.3f}–"
      f"{bands.at['coding_or_utr', 'y']:.3f} (light), 11–50 bp q "
      f"{bands.at['splice_11_50', 'x']:.3f}–{bands.at['splice_11_50', 'y']:.3f} (darker). "
      "Sources: the formula; `deposit_classes_v1.tsv` (share_abnormal).")
    heavy = json.loads(paths.path("rank_ceiling_selftest_summary").read_text())[
        "selftest"]["known_truth"]["errors"]["heavy_tailed"]
    w(f"- **B** Self-test with known truth: {len(nm)} settings (two error distributions × five "
      f"cases), {len(nb)} simulated data sets; small markers: each data set's true ceiling "
      "against its estimate; large markers: each setting's mean; the diagonal. Circles: Gaussian "
      f"errors; triangles: heavy-tailed errors ({heavy}). "
      f"Filled: settings with signal ({st('selftest.signal.cases')}); hollow: "
      "settings without effect, whose true ceiling is near 0. Sources: "
      "`rank_ceiling_selftest_v3.json` (data_sets, part known_truth) and "
      "`rank_ceiling_selftest_v3.tsv`.")
    w(f"- **C** Validation against replicates: the {st('validation.rows')} rows the acceptance "
      f"applies to ({st('validation.score_sets')} MaveDB score sets with replicates and an error "
      "column, and the BRCA1 SGE set by region); observed: the mean pairwise Spearman ρ between single replicates; "
      "predicted from the combined scores and errors alone. Filled: the acceptance prediction "
      f"(error shape between replicates, pooled scale; {len(cpts[cpts['filled'] == True])} rows); "
      "hollow: each variant's standard error taken as deposited "
      f"({len(cpts[cpts['filled'] == False])} rows; none for the BRCA1 regions, which deposit no "
      "standard errors). The diagonal and a band of ±0.10, the acceptance range. Source: "
      "`rank_ceiling_validation_v1.tsv` (acceptance_applies).")
    w("")

    # ---------------------------------------------------------------- Fig 4
    d = data[4]
    ce = d[d["element"] == "ceiling"]
    rows = ce.groupby("region").size()
    est = ce[ce["filled"] == True].groupby("region").size().reindex(S.REGIONS, fill_value=0)
    genes9 = [g for g in S.GENES if g in set(ce["gene"])]
    empty = [f"{g} {S.REGION_LABEL[r]}" for r in S.REGIONS for g in genes9
             if not ((ce["gene"] == g) & (ce["region"] == r)).any()]
    w("## Fig 4. The ceiling by gene and region")
    w("")
    w(f"- The {len(genes9)} genes with error information × 5 regions; rows per region: "
      + "; ".join(f"{S.REGION_LABEL[r]} {rows.get(r, 0)}" for r in S.REGIONS)
      + "; estimable: " + "; ".join(f"{S.REGION_LABEL[r]} {est[r]}" for r in S.REGIONS) + ". "
      "Each row: the neutral-variant model's point estimate (circle) and its 95% interval (the "
      f"2.5% and 97.5% quantiles of {B} bootstrap resamples of the variants; horizontal line); "
      f"the no-signal floor (the {FQ} percentile of the estimates from {NULLS} simulated data "
      "sets without effect; short vertical bar); the variance-scale ceiling (hollow diamond). "
      "Filled circles: estimable (the interval's lower bound above the floor); hollow: not "
      "estimable. Grey column (±1–2 bp): every set there has more than half of its SNVs at the "
      "loss-of-function level, outside the neutral-variant model's range; drawn in grey. Empty: "
      f"no row (fewer than {MIN_N} SNVs or none): {', '.join(empty)}. The deposited-error model's "
      "ceilings are in S3 Table. Sources: `reliability_v4.tsv`, `external_reliability_v4.tsv` "
      "(population snv, main rows; TP53 aside).")
    w("")

    # ---------------------------------------------------------------- Fig 5
    d = data[5]
    sm = d[(d["panel"] == "A") & (d["element"] == "summary")]
    tab = sm.assign(n=sm["label"].str.extract(r"n (\d+)")[0].astype(int)).pivot_table(
        index="gene", columns="group", values="n").reindex(S.GENES)
    outside = int(sm["label"].str.extract(r"outside the axis (\d+)")[0].astype(int).sum())
    bl = d[(d["panel"] == "B") & (d["element"] == "label")].set_index("gene")["label"]
    w("## Fig 5. Canonical splice sites and the control classes")
    w("")
    w("- **A** For each of the "
      f"{st('controls.genes')} genes, three groups of SNVs on Fig 1B's scale: the neutral class "
      "(white), the nonsense class (dark grey) and the SNVs at ±1–2 bp (yellow). Violins: kernel "
      "density (Scott's bandwidth) cut at the axis (−1 to 2.5); dots: medians. Dashed line at "
      "0.5, the loss-of-function level; dotted lines at 0 and 1. SNVs per group (neutral / "
      "nonsense / ±1–2): "
      + "; ".join(f"{g} {fmt(tab.at[g, 'neutral'])} / {fmt(tab.at[g, 'nonsense'])} / "
                  f"{fmt(tab.at[g, 'splice_1_2'])}" for g in S.GENES)
      + f". Values outside the axis, all groups: {outside}. Sources: `score_matrix_atlas_v3.parquet`, "
      "`external_coding_consequence_v1.parquet`, `external_scores_v2.parquet`, "
      "`control_classes_v1.tsv`.")
    w("- **B** The nonsense SNVs of " + " and ".join(f"{g} ({bl[g]})" for g in bl.index)
      + " along the coding sequence (c. position), on the same scale; the black line is the local "
      f"median, for each variant the median of the {NEIGHBOURS} nonsense SNVs before it and the "
      f"{NEIGHBOURS} after it in coding order, itself left out; the line is not drawn across gaps "
      f"of more than {GAP} positions (BRCA1's SGE data cover two segments). Sources: as A; "
      "`atlas.control_classes.local_median`.")
    w("")

    # ---------------------------------------------------------------- Fig 6
    d = data[6]
    seg = d[(d["panel"] == "A") & (d["element"] == "segment")]
    w("## Fig 6. Reliability information across MaveDB")
    w("")
    parts = []
    stage_keys = [("mavedb.published", "mavedb.published.{}"),
                  ("mavedb.permit", "mavedb.ceilings.candidates.{}"),
                  ("mavedb.ceilings.ok", "mavedb.ceilings.ok.{}")]
    for (stage, x), (total, each) in zip(seg.groupby("region", sort=False), stage_keys):
        c = x.set_index("group")["y"]
        if (int(st(total).replace(",", "")) != int(c.sum()) or any(
                int(st(each.format(g)).replace(",", "")) != int(c[g]) for g in c.index)):
            raise ValueError(f"Fig 6A, {stage}: the segments differ from the summary")
        parts.append(f"{stage}: {st(total)} (human score sets {st(each.format('human'))}, other "
                     f"natural targets {st(each.format('other_natural'))}, stability platform "
                     f"{st(each.format('designed_stability'))})")
    consts = {(c["file"], c["meaning"].split(":")[0]): c["value"] for c in json.loads(
        paths.path("manuscript_summaries_summary").read_text())["constants"]["code"]}
    least = consts[("src/atlas/mavedb_ceilings.py", "the least scored variants for a MaveDB ceiling")]
    low = consts[("src/atlas/mavedb_ceilings.py", "a variance-scale reliability at or below 0")]
    high = consts[("src/atlas/mavedb_ceilings.py", "a variance-scale reliability at or above 0.99")]
    w("- **A** The accounting of MaveDB score sets, by group: " + "; ".join(parts) + ". Groups: "
      "the protease-resistance stability platform, whatever the target; otherwise human score "
      "sets (a human target); otherwise score sets of other natural targets. "
      "Candidates are the score sets with a per-variant error column or replicates that "
      f"reproduce the score; a usable ceiling has at least {least} scored variants and a "
      f"variance-scale reliability above {low} and below {high}. Colours: human score sets blue, "
      "other natural targets orange, stability platform grey (groups, not predictors). Sources: "
      "`mavedb_survey_v2.tsv`, `mavedb_ceilings_v2.tsv`; the numbers: "
      "`manuscript_summaries_v1.tsv` (mavedb.published.*, mavedb.ceilings.candidates.*, "
      "mavedb.ceilings.ok.*).")
    w(f"- **B** The {st('mavedb.ceilings.ok')} score sets with a usable ceiling: the "
      "variance-scale ceiling against the rank-scale one (the point estimate under the "
      "deposited-error model, a pooled standard error; no bootstrap); the diagonal. Rings: the "
      f"{st('mavedb.rank.sge.n')} score sets whose title names saturation genome editing; "
      f"crosses: the {st('mavedb.rank.replicates')} estimated from replicates. Colours as A. "
      "Source: `mavedb_rank_ceilings_v1.tsv` (status ok, reproduces_v2).")
    w(f"- **C** The {st('mavedb.rank.human.n')} human score sets estimated from an error column: "
      "the cumulative share of score sets at or below each ceiling, rank scale (solid black) and "
      f"variance scale (dashed grey); the dotted line at {THRESHOLD:.2f}; the shares below it are "
      f"{st('mavedb.rank.human.variance_below_0_90')} (variance scale) and "
      f"{st('mavedb.rank.human.rank_below_0_90')} (rank scale). Source: "
      "`mavedb_rank_ceilings_v1.tsv`.")
    w("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=S.RESULTS)
    a = ap.parse_args(argv)
    text = build(a.out)
    target = S.figure_file("legend_facts", None, a.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    print(f"[legend facts] {len(text.splitlines())} lines -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
