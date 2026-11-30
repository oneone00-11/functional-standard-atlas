"""The supplementary tables S1-S13 (A5.5, revised), in results/supplement_v6/.

Each table is one workbook, Sn_Table.xlsx: the first sheet, Description, gives the
title, the sources, the rows kept and every column's definition; the data follow, one
sheet each. The same data are written as tab-separated text: Sn_Table.tsv for a table of
one data sheet, Sn_Table_<sheet>.tsv for each sheet of a table of several. The numbering
is the working one; it is set by first citation at assembly.

Every table is a selection of rows and columns of existing outputs, values unchanged
(no estimate is made again); S1 adds the input window of the five scorers that have one,
read from the scorers' code, and S12's accounting sheet counts the survey's and the
ceilings' rows by group. A workbook carries fixed dates (its properties and its archive
members), so the same data give the same bytes.

The tables are written for the reader: columns and values carry the manuscript's words
(atlas.manuscript_names: COLUMN, VALUES), and the Description sheet gives each renamed
column's name in the source file, so that every row can be found again in the outputs,
which keep the pipeline's names. Free text is reworded where it carries a pipeline word
(atlas.manuscript_names.TEXT; S12's evidence, a quotation, never).

    python -m atlas.supplement_tables [--out DIR]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import paths
from atlas.manuscript_names import (COLUMN, RESOURCE_ID, TEXT, VALUES, VALUES_PARTIAL,
                                    call_rule)

REGIONS = ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"]
UNIONS = ["all", "splice_region"]
SPLICE7 = ["spliceai_ds", "pangolin_score", "alphagenome", "avi_splice_sites",
           "avi_splice_site_usage", "avi_splice_junctions", "avi"]
FIXED_DATE = (2026, 11, 29, 0, 0, 0)
FIXED_ISO = "2026-11-29T00:00:00Z"
MAX_BYTES = 20 * 1024 * 1024
HEADER = ["Sheet", "Column", "Definition", "Name in the outputs"]


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


# --------------------------------------------------------------------------------------
# column definitions, shared, by the reader's names; a table may override
# --------------------------------------------------------------------------------------
REGION_WORDS = ("Coding and UTR (coding sequence and UTR), ±1–2 bp (canonical splice sites), "
                "3–10 bp, 11–50 bp, >50 bp; All intronic (every intronic SNV) and All SNVs are "
                "unions (in the outputs coding_or_utr, splice_1_2, splice_3_10, splice_11_50, "
                "splice_deep, splice_region, all)")
DEF = {
    "gene": "Gene symbol",
    "gene_group": "atlas: one of the 7 atlas genes; additional: one of the 5 additional genes "
                  "(core and external in the outputs)",
    "population": "Variant population; snv throughout these tables",
    "region": "Region by distance from the nearest splice site: " + REGION_WORDS,
    "predictor": "Predictor, named as in S1 Table, whose pipeline_id column gives its name in "
                 "the outputs; AlphaGenome Atlas, variant impact score is the Atlas's merged "
                 "score, its other three scores are its splicing scores",
    "n": "SNVs in the set",
    "rho": "Spearman's rho between the predictor score and the functional score (higher = "
           "more damaging for both), average ranks for ties",
    "selection_overlap": "True where the score's selection set includes the gene's experiment "
                         "(AlphaGenome Atlas's variant impact score in BRCA1 and RAD51C): "
                         "reported, in no quantity across genes",
    "urn": "MaveDB score set accession",
    "title": "Title of the MaveDB score set",
    "method": "Error information used: se (a standard error column), replicates, sd_as_se "
              "(a standard deviation taken as the standard error), ci (a 95% interval's "
              "half-width over 1.96)",
    "lof_share": "Share of the set's SNVs at the loss-of-function level (a score above the "
                 "midpoint of the neutral and nonsense medians)",
    "neutral_in_range": "True when lof_share is at most 0.5: the set lies within the range of "
                        "the neutral-variant model",
    "ceiling_neutral": "Rank-scale ceiling, neutral-variant error model: the point estimate "
                       "(square root of the expected Spearman rho between two simulated "
                       "measurements, 0 when negative)",
    "ceiling_neutral_lo": "Lower bound of its 95% interval: the 2.5% quantile over 1,000 "
                          "bootstrap resamples of the variants",
    "ceiling_neutral_hi": "Upper bound of its 95% interval (97.5% quantile)",
    "floor_neutral": "No-signal floor: the 95th percentile of the estimates from 500 "
                     "simulated data sets without effect",
    "estimable_neutral": "True when ceiling_neutral_lo exceeds floor_neutral",
    "ceiling_deposited": "Rank-scale ceiling, deposited-error model (Gaussian, the standard "
                         "error pooled within the set; BRCA1: half the difference of its two "
                         "replicates)",
    "ceiling_deposited_lo": "Lower bound of its 95% interval (2.5% quantile, 1,000 resamples)",
    "ceiling_deposited_hi": "Upper bound of its 95% interval (97.5% quantile)",
    "floor_deposited": "No-signal floor of the deposited-error model (95th percentile, 500 "
                       "null data sets)",
    "estimable_deposited": "True when ceiling_deposited_lo exceeds floor_deposited",
    "ceiling_variance": "Variance-scale ceiling: sqrt(1 - mean SE^2 / var(score)), 0 when "
                        "negative; BRCA1: the square root of the Spearman-Brown reliability of "
                        "its replicate mean",
    "ceiling_variance_lo": "Lower bound of the variance-scale ceiling's bootstrap interval",
    "ceiling_variance_hi": "Upper bound of the variance-scale ceiling's bootstrap interval",
    "rho_over_ceiling_neutral": "rho / ceiling, the ceiling of the same variants "
                                "(neutral-variant model)",
    "rho_over_ceiling_neutral_lo": "Lower bound of its 95% interval: 2.5% quantile over the "
                                   "resamples, each giving a rho and a ceiling; resamples with "
                                   "a ceiling of 0 left out",
    "rho_over_ceiling_neutral_hi": "Upper bound of that interval (97.5% quantile)",
    "rho_over_ceiling_deposited": "rho / ceiling under the deposited-error model",
    "rho_over_ceiling_deposited_lo": "Lower bound of its 95% interval",
    "rho_over_ceiling_deposited_hi": "Upper bound of its 95% interval",
    "rho_over_ceiling_variance": "rho / variance-scale ceiling",
    "rho_lo": "Lower bound of rho's 95% bootstrap interval (the same resamples)",
    "rho_hi": "Upper bound of rho's 95% bootstrap interval",
}


def for_readers(frame: pd.DataFrame, rename: dict, keep: tuple) -> tuple[pd.DataFrame, dict]:
    """The columns renamed (atlas.manuscript_names.COLUMN, then the sheet's own) and the
    values in words (VALUES: every value must have its words; VALUES_PARTIAL; the call
    rules). Returns the frame and {reader's name: the outputs' name} of the renamed."""
    names = {c: (c if c in keep else rename.get(c, COLUMN.get(c, c))) for c in frame.columns}
    if len(set(names.values())) != len(names):
        raise ValueError(f"two columns, one name: {names}")
    out = frame.rename(columns=names).copy()
    for c in out.columns:
        if c in keep:
            continue
        if c in VALUES:
            words = VALUES[c]
            bad = sorted(set(out[c].dropna().astype(str)) - set(words))
            if bad:
                raise ValueError(f"{c}: values without words: {bad}")
            out[c] = out[c].map(lambda v: words[v] if isinstance(v, str) else v)
        elif c in VALUES_PARTIAL:
            out[c] = out[c].map(lambda v: VALUES_PARTIAL[c].get(v, v) if isinstance(v, str) else v)
        elif c == "rule":
            out[c] = out[c].map(call_rule)
        for old, new in TEXT.get(c, ()):
            TEXT_USED[(c, old)] = TEXT_USED.get((c, old), 0) + int(
                out[c].map(lambda v: v.count(old) if isinstance(v, str) else 0).sum())
            out[c] = out[c].map(lambda v: v.replace(old, new) if isinstance(v, str) else v)
    return out, {new: old for old, new in names.items() if new != old}


TEXT_USED: dict[tuple[str, str], int] = {}     # (column, phrase) -> times replaced, this run


@dataclass
class Sheet:
    name: str
    frame: pd.DataFrame
    defs: dict = field(default_factory=dict)       # overrides of DEF, by the reader's names
    rename: dict = field(default_factory=dict)     # overrides of COLUMN for this sheet
    keep: tuple = ()                               # the outputs' names and values kept
    origin: dict = field(init=False, default_factory=dict)   # reader's name -> the outputs'
    reworded: bool = field(init=False, default=False)        # free text in TEXT's words

    def __post_init__(self) -> None:
        before = sum(TEXT_USED.values())
        self.frame, self.origin = for_readers(self.frame, self.rename, self.keep)
        self.reworded = sum(TEXT_USED.values()) > before


@dataclass
class Table:
    number: int
    title: str
    sources: list
    rows: str
    sheets: list
    extra: list = field(default_factory=list)      # further (label, text) rows of the description


class Inputs:
    def __init__(self, results: Path) -> None:
        self.results = Path(results)

    def tsv(self, key: str) -> pd.DataFrame:
        return pd.read_csv(paths.path(key, self.results), sep="\t", low_memory=False,
                           float_precision="round_trip")

    def json(self, key: str) -> dict:
        return json.loads(paths.path(key, self.results).read_text())


# --------------------------------------------------------------------------------------
# the tables
# --------------------------------------------------------------------------------------
def input_windows() -> dict[str, str]:
    """The input window of each scorer that has one, read from its code (by
    predictor_resources_v3's names)."""
    def grab(rel: str, pattern: str) -> str:
        m = re.search(pattern, (paths.REPO / rel).read_text(encoding="utf-8"), flags=re.M)
        if not m:
            raise ValueError(f"{rel}: no match for {pattern}")
        return m.group(1)
    spl = grab("models/spliceai/score_fullprec.py", r"^DISTANCE = (\d+)$")
    pan = grab("models/pangolin/score_fullprec.py", r"^DISTANCE = (\d+)$")
    ag = grab("models/alphagenome/score_official.py", r"SEQUENCE_LENGTH_(1MB)")
    evo = grab("models/evo2/score.py", r"^WINDOW_BP = (\d+)$")
    nt = grab("models/nt/score.py", r"^WINDOW_BP = (\d+)$")
    return {"SpliceAI": f"Distance {spl} bp (models/spliceai/score_fullprec.py, DISTANCE)",
            "Pangolin": f"Distance {pan} bp (models/pangolin/score_fullprec.py, DISTANCE)",
            "AlphaGenome": f"{ag[:-2]} Mb centred on the variant "
                           f"(models/alphagenome/score_official.py, SEQUENCE_LENGTH_{ag})",
            "Evo2-7B": f"{int(evo):,} bp centred on the variant (models/evo2/score.py, WINDOW_BP)",
            "NT-v2-500M": f"{int(nt):,} bp centred on the variant (models/nt/score.py, WINDOW_BP)"}


def s1(I: Inputs) -> Table:
    p = I.tsv("predictor_resources")
    win = input_windows()
    p.insert(4, "input_window", p["predictor"].map(win).fillna("Not applicable"))
    missing = sorted(set(p["predictor"]) - set(RESOURCE_ID))
    if missing:
        raise ValueError(f"S1: predictors without a pipeline name: {missing}")
    ids = p["predictor"].map(RESOURCE_ID)
    p["predictor"] = ids                 # named in words below (VALUES)
    p.insert(1, "pipeline_id", ids)
    defs = {"predictor": "Predictor, as the manuscript names it (the 23 scored in the atlas "
                         "genes; the 13 of the additional genes are among them)",
            "pipeline_id": "The predictor's name in the outputs (their model column); "
                           "predictor_resources_v3.tsv, the source, names the predictors by "
                           "their resource (Evo2-7B, NT-v2-500M, AlphaGenome Atlas AVI, ...)",
            "version_or_resource": "Version, release or resource used",
            "source": "Where the scores came from",
            "accessed": ("Date the scores were obtained: for scores this study computed, "
                         "the day of scoring; for precomputed scores, the day of download or "
                         "query"),
            "input_window": "Sequence context the scorer reads, from its code; not applicable "
                            "to precomputed scores and conservation or frequency tracks",
            "licence": "Licence or terms of the scores",
            "licence_source": "Where the licence is stated",
            "training_data": "What the predictor was trained or calibrated on",
            "contains_clinical_labels": "Whether the training used variants labelled in clinical "
                                        "or disease databases",
            "possible_mave_sge_overlap": "Possible overlap of the training or selection data with "
                                         "MAVE or SGE measurements of these genes",
            "training_source": "Reference for the training data"}
    return Table(1, "The predictors scored: version, source, date, input window, licence, "
                    "training data and possible overlap with the functional data",
                 [paths.name("predictor_resources"), "models/*/ (input windows)"],
                 "All 23 predictors", [Sheet("predictors", p, defs)])


def s2(I: Inputs) -> Table:
    pg = I.tsv("eval_ext_per_gene")
    pg = pg[(pg["population"] == "snv") & pg["stratum"].isin(REGIONS)].reset_index(drop=True)
    po = I.tsv("eval_ext")
    po = po[(po["population"] == "snv") & po["stratum"].isin(REGIONS)].reset_index(drop=True)
    defs_po = {"k_genes": "Genes pooled (at least 2, each with at least 30 SNVs scored; "
                          "selection_overlap genes left out)",
               "n": "SNVs over the genes pooled",
               "pooled_rho": "Pooled rho: DerSimonian-Laird random-effects meta-analysis of the "
                             "genes' Fisher-transformed rho, back-transformed",
               "ci_lo": "Lower bound of the pooled rho's 95% interval",
               "ci_hi": "Upper bound of the pooled rho's 95% interval",
               "i2_pct": "Heterogeneity between genes, I^2 (%)",
               "excluded_genes": "Genes left out of the pooled value (selection_overlap)",
               "constant_scores": "Genes left out because the predictor gave every variant one score"}
    return Table(2, "Spearman's rho by gene and pooled, by region and predictor (SNVs)",
                 [paths.name("eval_ext_per_gene"), paths.name("eval_ext")],
                 "SNVs; the five regions (the consequence classes and ClinVar strata of the "
                 "outputs are not listed); every predictor; per-gene rows where at least 30 "
                 "SNVs were scored",
                 [Sheet("per_gene", pg), Sheet("pooled", po, defs_po)])


def _layer(I: Inputs) -> pd.DataFrame:
    lay = pd.concat([I.tsv("reliability").assign(group="core"),
                     I.tsv("external_reliability").assign(group="external")], ignore_index=True)
    return lay[(lay["population"] == "snv") & (lay["gene"] != "TP53")
               & (lay["role"].fillna("main") == "main")]


S3_COLUMNS = ["group", "gene", "urn", "stratum", "method", "n", "lof_share", "neutral_in_range",
              "ceiling_neutral", "rank_reliability_neutral", "ceiling_neutral_lo",
              "ceiling_neutral_hi", "floor_neutral", "estimable_neutral", "ceiling_own",
              "rank_reliability_own", "ceiling_own_lo", "ceiling_own_hi", "floor_own",
              "estimable_own", "ceiling_v2", "ceiling_lo_v2", "ceiling_hi_v2"]


def s3(I: Inputs) -> Table:
    lay = _layer(I)
    reg = lay[lay["stratum"].isin(REGIONS)][S3_COLUMNS].reset_index(drop=True)
    uni = lay[lay["stratum"].isin(UNIONS)][S3_COLUMNS].reset_index(drop=True)
    defs = {"method": "Error information: replicates (BRCA1) or se (standard errors)",
            "rank_reliability_neutral": "The expected Spearman correlation between two "
                                        "independent measurements of the set (the square of "
                                        "the ceiling, which is 0 where this is negative), "
                                        "neutral-variant model",
            "rank_reliability_deposited": "The same under the deposited-error model"}
    # the deposited-error model's expected correlation; COLUMN's rank_reliability is S12's
    rename = {"rank_reliability_own": "rank_reliability_deposited"}
    return Table(3, "Ceilings by gene and region: the neutral-variant model, the deposited-error "
                    "model and the variance scale",
                 [paths.name("reliability"), paths.name("external_reliability")],
                 "SNVs; the 9 genes with error information; a set needs at least 30 SNVs. Sheet "
                 "regions: the five regions; sheet unions: all SNVs and all intronic SNVs. A "
                 "ceiling enters a summary when estimable_neutral and neutral_in_range are both "
                 "true",
                 [Sheet("regions", reg, defs, rename), Sheet("unions", uni, defs, rename)])


S4_COLUMNS = ["group", "gene", "stratum", "model", "n", "rho", "rho_lo", "rho_hi",
              "selection_overlap", "neutral_in_range", "ceiling_neutral", "ceiling_neutral_lo",
              "ceiling_neutral_hi", "floor_neutral", "estimable_neutral", "realisation_neutral",
              "realisation_neutral_lo", "realisation_neutral_hi", "ceiling_own",
              "ceiling_own_lo", "ceiling_own_hi", "floor_own", "estimable_own",
              "realisation_own", "realisation_own_lo", "realisation_own_hi", "ceiling_v2",
              "realisation_v2"]


def s4(I: Inputs) -> Table:
    m = I.tsv("matched_ceilings")
    m = m[m["population"] == "snv"]
    reg = m[m["stratum"].isin(REGIONS)][S4_COLUMNS].reset_index(drop=True)
    uni = m[m["stratum"].isin(UNIONS)][S4_COLUMNS].reset_index(drop=True)
    defs = {"n": "SNVs the predictor scored in the set (the ceiling is of these variants)"}
    return Table(4, "Ceilings of the variants each predictor scored, and rho / ceiling, by gene, "
                    "region and predictor, under both error models",
                 [paths.name("matched_ceilings")],
                 "SNVs; every gene, region and predictor with at least 30 SNVs scored (genes "
                 "without error information carry rho only). Sheet regions: the five regions; "
                 "sheet unions: all SNVs and all intronic SNVs. rho / ceiling is reported where "
                 "the ceiling is estimable within the model's range; selection_overlap rows "
                 "enter no quantity across genes",
                 [Sheet("regions", reg, defs), Sheet("unions", uni, defs)])


def s5(I: Inputs) -> Table:
    em = I.tsv("error_models")
    es = I.tsv("error_scale")
    d_em = {"error_model": "neutral-variant: the neutral-variant model; deposited-error: the "
                           "deposited-error model (neutral and own in the outputs)",
            "kind": "How the error is drawn: empirical (residuals) or gaussian",
            "region": "whole gene: the gene-wide model; otherwise the region of a BRCA1 set, "
                      "as S3 Table names it (gene and the regions' names in the outputs)",
            "n": "Residuals (or, for a Gaussian row, variants with a standard error)",
            "centre": "Median of the residuals",
            "sd": "Standard deviation of the standardised residuals z",
            "robust_sd": "1.4826 x the median absolute deviation of z",
            "kurtosis": "Kurtosis of z",
            "share_abs_gt_2": "Share of residuals with |z| above 2",
            "share_abs_gt_3": "Share of residuals with |z| above 3",
            "bandwidth": "Bandwidth of the kernel the error is drawn with (Silverman's rule)",
            "score_median": "Median functional score of the neutral class",
            "score_sd": "Standard deviation of the neutral class's functional scores",
            "n_synonymous_with_error": "Synonymous SNVs with error information, before the "
                                       "SpliceAI filter",
            "population": "Variants the model was fitted on: snv (SNVs) or all (every variant "
                          "of the score set)"}
    d_es = {"bin": "Bin of the neutral variants sorted by standard error (1 smallest)",
            "n": "Neutral variants in the bin",
            "se_min": "Smallest standard error in the bin",
            "se_median": "Median standard error in the bin",
            "se_max": "Largest standard error in the bin",
            "x_b": "The bin's median log standard error",
            "sigma_b_raw": "1.4826 x the median absolute deviation of the bin's residuals",
            "sigma_b": "The same after the non-decreasing fit (pool-adjacent-violators)",
            "block": "Block the fit placed the bin in",
            "rms_se": "Square root of the bin's mean squared standard error",
            "sigma_b_over_rms_se": "sigma_b / rms_se: how widely the neutral variants scatter "
                                   "against what their standard errors imply"}
    return Table(5, "The error models: the neutral classes, the error scale by standard-error "
                    "bin and the shape of the standardised residuals",
                 [paths.name("error_models"), paths.name("error_scale")],
                 "The 9 genes with error information; error_scale: the 8 genes with standard "
                 "errors x 5 bins",
                 [Sheet("error_models", em, d_em, rename={"model": "error_model"}),
                  Sheet("error_scale", es, d_es)])


def s6(I: Inputs) -> Table:
    v = I.tsv("rank_ceiling_validation")
    v = v[_true(v["acceptance_applies"])].reset_index(drop=True)
    d = {"experiment": "Score set or BRCA1 SGE set, named",
         "population": "Variant population: snv, or all for a whole score set",
         "region": "whole score set: the score set as deposited; otherwise the region of the "
                   "BRCA1 SGE set, as S3 Table names it (deposit and the regions' names in the "
                   "outputs)",
         "n": "Variants", "k": "Replicates",
         "score_vs_mean_max_abs_diff": "Largest difference between the score and the replicates' mean",
         "error_column": "The deposited error column",
         "R": "mean(replicate variance / k) / mean(error^2): near 1 the column is the standard "
              "error of the mean, near 1/k the standard deviation of one replicate",
         "error_scale": "The reading of the error column: se_of_mean or sd_of_single",
         "scale_unclear": "True when R is off both readings by more than a factor 2",
         "pooled_s": "Pooled error scale sqrt(mean s_i^2)",
         "r_obs": "Observed mean pairwise Spearman rho between single replicates",
         "pearson_obs": "The same with Pearson's r",
         "pred_replicate": "Predicted r_obs: the replicates' deviations from their mean as the "
                           "error shape, at the pooled scale (the acceptance prediction)",
         "pred_per_variant": "Predicted r_obs with each variant's standard error as deposited",
         "pred_deposited": "Predicted r_obs, Gaussian at the pooled scale (deposited-error model)",
         "pred_neutral": "Predicted r_obs, the neutral-variant model (synonymous variants as "
                         "the neutral class)",
         "pred_minus_obs_replicate": "pred_replicate - r_obs",
         "pred_minus_obs_per_variant": "pred_per_variant - r_obs",
         "pred_minus_obs_deposited": "pred_deposited - r_obs",
         "pred_minus_obs_neutral": "pred_neutral - r_obs",
         "n_neutral": "Neutral variants of the neutral-variant prediction",
         "neutral_source": "Where those variants came from",
         "neutral_largest_block": "Largest block of the error-scale fit",
         "ceiling_replicate_model": "The combined score's rank-scale ceiling under the replicate model",
         "ceiling_per_variant_model": "The same with each variant's standard error",
         "ceiling_deposited_model": "The same under the deposited-error model",
         "ceiling_neutral_model": "The same under the neutral-variant model",
         "bound_sqrt_r": "sqrt(r_obs): the single replicate's bound",
         "bound_sqrt_sb_k": "sqrt of the Spearman-Brown step-up of r_obs to k replicates",
         "variance_formula": "sqrt(1 - mean s_i^2 / var(score))",
         "acceptance_applies": "True for score sets with at least 300 variants and a clear "
                               "error scale, and BRCA1 regions with at least 100",
         "passes": "True when |pred_replicate - r_obs| <= 0.10",
         "note": "Note"}
    return Table(6, "Validation against replicate measurements: observed and predicted agreement "
                    "between single replicates under four predictions",
                 [paths.name("rank_ceiling_validation")],
                 "The 15 rows the acceptance applies to: 9 MaveDB score sets with replicates and "
                 "an error column, and the BRCA1 SGE set by region",
                 [Sheet("validation", v, d)])


def s7(I: Inputs) -> Table:
    cc = I.tsv("control_classes")
    lo = I.tsv("lof_level_by_stratum")
    cs = I.tsv("canonical_site_saturation")
    d_cc = {"source": "File the gene's coding SNVs came from",
            "n_neutral": "Neutral class: synonymous SNVs with a SpliceAI delta score below 0.1",
            "n_nonsense": "Nonsense class: SNVs that create a stop codon",
            "t_N": "Median score of the neutral class", "t_L": "Median score of the nonsense class",
            "gap": "t_L - t_N", "lof_threshold": "(t_N + t_L) / 2, the loss-of-function level",
            "sd_neutral": "Robust standard deviation (1.4826 MAD) of the neutral class",
            "sd_nonsense": "Robust standard deviation of the nonsense class",
            "sd_neutral_over_gap": "sd_neutral / gap", "sd_nonsense_over_gap": "sd_nonsense / gap",
            "spread_ratio": "sd_nonsense / sd_neutral",
            "local_sd_ratio_neutral": "Robust SD of (score - local median) over the class's robust SD, "
                                      "neutral class; the local median: the 5 class members before "
                                      "and the 5 after in coding order, itself left out",
            "local_corr_neutral": "Pearson correlation of score and local median, neutral class",
            "local_sd_ratio_nonsense": "As local_sd_ratio_neutral, nonsense class",
            "local_corr_nonsense": "As local_corr_neutral, nonsense class",
            "kappa": "Ratio of the nonsense class's robust SD to the neutral class's, in units of "
                     "the calibrated error scale (raw units for BRCA1); genes with an error model",
            "kappa_basis": "How kappa was computed"}
    d_lo = {"n": "SNVs of the gene in the region with a functional score",
            "n_lof_level": "Of these, SNVs above lof_threshold",
            "lof_share": "n_lof_level / n",
            "sd_lof_level": "Robust SD of the SNVs at the loss-of-function level (30 or more)",
            "sd_lof_level_over_gap": "sd_lof_level / gap",
            "sd_nonsense_over_gap": "The gene's nonsense-class spread over the gap, for comparison"}
    d_cs = {"n": "SNVs at ±1–2 bp with a functional score",
            "spliceai_ds_n": "Of these, with a SpliceAI delta score",
            "spliceai_ds_median": "Median SpliceAI delta score",
            "spliceai_ds_n_ge_0.2": "SNVs with a SpliceAI delta score of at least 0.2",
            "spliceai_ds_n_ge_0.5": "SNVs with a SpliceAI delta score of at least 0.5",
            "pangolin_score_n": "SNVs with a Pangolin score",
            "pangolin_score_median": "Median Pangolin score",
            "pangolin_score_n_ge_0.2": "SNVs with a Pangolin score of at least 0.2",
            "pangolin_score_n_ge_0.5": "SNVs with a Pangolin score of at least 0.5",
            "functional_q25": "First quartile of the functional score",
            "functional_q50": "Median functional score",
            "functional_q75": "Third quartile of the functional score",
            "classes_source": "Where the score set's own classes came from",
            "n_classified": "SNVs the score set classifies",
            "n_abnormal": "Of these, classed abnormal"}
    return Table(7, "The control classes, the share of each region at the loss-of-function level, "
                    "and the predictor scores at canonical splice sites",
                 [paths.name("control_classes"), paths.name("lof_level_by_stratum"),
                  paths.name("canonical_site_saturation")],
                 "The 12 genes; lof_level: every gene x region (and the two unions) with SNVs",
                 [Sheet("control_classes", cc, d_cc), Sheet("lof_level", lo, d_lo),
                  Sheet("canonical_sites", cs, d_cs)])


def s8(I: Inputs) -> Table:
    se = I.tsv("rank_ceiling_sensitivity")
    reg = se[se["stratum"].isin(REGIONS)].reset_index(drop=True)
    uni = se[se["stratum"].isin(UNIONS)].reset_index(drop=True)
    d = {"set_sha": "SHA-256 of the set's sorted variant identifiers (the seed's key)",
         "kappa": "As S7 Table", "kappa_star": "max(1, kappa)",
         "base": "The neutral-variant model's point estimate (S3 Table's ceiling_neutral)",
         "bins_3": "Standard errors cut into 3 bins", "bins_8": "Standard errors cut into 8 bins",
         "syn_all": "Every synonymous SNV as the neutral class (no SpliceAI filter)",
         "ds_lt_0_2": "Neutral class with a SpliceAI delta score below 0.2",
         "ds_lt_0_05": "Neutral class with a SpliceAI delta score below 0.05",
         "ds_lt_0_02": "Neutral class with a SpliceAI delta score below 0.02",
         "lof_end": "The error grown toward the loss-of-function level, by kappa* at the nonsense median",
         "d_bins_3": "bins_3 - base", "d_bins_8": "bins_8 - base", "d_syn_all": "syn_all - base",
         "d_ds_lt_0_2": "ds_lt_0_2 - base", "d_ds_lt_0_05": "ds_lt_0_05 - base",
         "d_ds_lt_0_02": "ds_lt_0_02 - base", "d_lof_end": "lof_end - base",
         "seed": "Random seed of every estimate of the row"}
    return Table(8, "Sensitivity of the neutral-variant ceiling to its choices (point estimates)",
                 [paths.name("rank_ceiling_sensitivity")],
                 "The 9 genes with error information; SNVs; sets with at least 30 SNVs. Sheet "
                 "regions: the five regions (39 sets). Sheet unions: all SNVs and all intronic "
                 "SNVs. BRCA1 has no standard errors: bins_3 and bins_8 are empty",
                 [Sheet("regions", reg, d), Sheet("unions", uni, d)])


def s9(I: Inputs) -> Table:
    au = I.tsv("deposit_call_auroc")
    dc = I.tsv("deposit_classes")
    calls = I.json("deposit_call_auroc_summary")["definition"]["calls"]
    reg = au[au["stratum"].isin(REGIONS)].reset_index(drop=True)
    uni = au[au["stratum"].isin(UNIONS)].reset_index(drop=True)
    if len(reg) + len(uni) != len(au):
        raise ValueError("S9: AUROC rows outside the regions and the unions")
    d_au = {"n_abnormal": "SNVs the score set calls abnormal (the positive class)",
            "n_normal": "SNVs it calls normal",
            "auroc": "Area under the ROC curve (Mann-Whitney, ties as half), empty unless each "
                     "class holds at least 10 SNVs",
            "auroc_lo": "Lower bound of its 95% interval: logit(AUROC) -+ 1.96 x the Hanley-McNeil "
                        "standard error on the logit scale, back-transformed",
            "auroc_hi": "Upper bound of that interval",
            "rho": "Spearman's rho on the same SNVs"}
    d_dc = {"n": "SNVs of the gene in the region",
            "n_abnormal": "SNVs the score set calls abnormal",
            "share_abnormal": "n_abnormal / n",
            "class_bound": "Spearman rho a predictor could reach that knew the call and nothing within it",
            "rule": "The score set's rule for calling a variant abnormal, in words (as Table 1)"}
    return Table(9, "Classification against the score sets' own functional calls: AUROC by gene, "
                    "region and predictor, and the variants called abnormal",
                 [paths.name("deposit_call_auroc"), paths.name("deposit_classes")],
                 "The 9 genes whose score sets call variants; SNVs; sets with at least 30 SNVs "
                 "scored (the additional genes without the union of all SNVs). Sheet auroc: the "
                 "five regions; sheet unions: the AUROC rows of all SNVs and all intronic SNVs; "
                 "sheet abnormal_by_region: every region and the two unions",
                 [Sheet("auroc", reg, d_au), Sheet("unions", uni, d_au),
                  Sheet("abnormal_by_region", dc, d_dc)],
                 extra=[("Call rules", f"{g}: {call_rule(r)}") for g, r in calls.items()])


def s10(I: Inputs) -> Table:
    h = I.tsv("head_to_head")
    p = I.tsv("head_to_head_pvalues")
    key = ["model_a", "model_b", "stratum"]
    fam = h[h["model_a"].isin(SPLICE7) & h["model_b"].isin(SPLICE7)
            & h["stratum"].isin(["splice_3_10", "splice_11_50", "splice_region"])]
    t = fam.merge(p[key + ["sig_steiger_0.05", "sig_bootstrap_0.05", "agree_at_0.05"]], on=key,
                  how="left").reset_index(drop=True)
    d = {"predictor_a": "First score", "predictor_b": "Second score",
         "region": "3–10 bp, 11–50 bp, or All intronic (every intronic SNV); in the outputs "
                   "splice_3_10, splice_11_50, splice_region",
         "k_genes": "Genes with at least 30 SNVs both scores scored",
         "n_paired": "SNVs over those genes", "rho_a": "Pooled rho of predictor_a on these SNVs",
         "rho_b": "Pooled rho of predictor_b on these SNVs", "delta_rho": "rho_a - rho_b",
         "boot_ci_lo": "Lower bound of delta_rho's 95% interval, 4,000 resamples of genes",
         "boot_ci_hi": "Upper bound of that interval",
         "median_r_ab": "Median across genes of the correlation between the two scores",
         "steiger_pooled_dz": "Steiger's statistic per gene, pooled by DerSimonian-Laird",
         "steiger_p": "Its two-sided P value", "boot_p": "Two-sided P value of the gene bootstrap",
         "i2_pct": "Heterogeneity between genes, I^2 (%)",
         "sig_steiger_0.05": "steiger_p below 0.05", "sig_bootstrap_0.05": "boot_p below 0.05",
         "agree_at_0.05": "The two tests agree at 0.05"}
    return Table(10, "Paired comparisons among the seven splice scores",
                 [paths.name("head_to_head"), paths.name("head_to_head_pvalues")],
                 "All 63 pairs among SpliceAI, Pangolin, AlphaGenome and the four scores of "
                 "AlphaGenome Atlas, at 3–10 bp, 11–50 bp and over every intronic SNV; the "
                 "atlas genes (BRCA1 and RAD51C without the Atlas's variant impact score)",
                 [Sheet("pairs", t, d)])


def s11(I: Inputs) -> Table:
    r = I.tsv("rna_readout")
    js = I.json("rna_readout_summary")
    rows = []
    for x in js["pooled_by_model"]:
        row = {"model": x["model"]}
        for part in ("vs_fitness", "vs_rna"):
            for k in ("k", "rho", "ci_lo", "ci_hi", "i2_pct"):
                row[f"{part}_{k}"] = x[part][k]
        row["drop"] = x["drop"]
        rows.append(row)
    pooled = pd.DataFrame(rows)
    d_r = {"comparison": "rna_vs_fitness: the RNA score against the fitness score; "
                         "predictor_vs_fitness and predictor_vs_rna: a predictor against either "
                         "(model_vs_fitness and model_vs_rna in the outputs)",
           "predictor": "Predictor ((assay itself) for rna_vs_fitness)",
           "n": "Coding and UTR SNVs with both values",
           "rho": "Spearman's rho", "z": "Its Fisher transform", "var": "The variance of z, 1/(n - 3)"}
    d_p = {"predictor": "Predictor",
           "vs_fitness_k": "Genes pooled, against the fitness score",
           "vs_fitness_rho": "Pooled rho against the fitness score (DerSimonian-Laird)",
           "vs_fitness_ci_lo": "Lower bound of its 95% interval",
           "vs_fitness_ci_hi": "Upper bound of its 95% interval",
           "vs_fitness_i2_pct": "Heterogeneity, I^2 (%)",
           "vs_rna_k": "Genes pooled, against the RNA score",
           "vs_rna_rho": "Pooled rho against the RNA score",
           "vs_rna_ci_lo": "Lower bound of its 95% interval",
           "vs_rna_ci_hi": "Upper bound of its 95% interval",
           "vs_rna_i2_pct": "Heterogeneity, I^2 (%)",
           "drop": "vs_fitness_rho - vs_rna_rho"}
    return Table(11, "A second readout: predictor correlations with the RNA score of four atlas genes",
                 [paths.name("rna_readout"), paths.name("rna_readout_summary")],
                 "BARD1, BRCA1, PALB2 and VHL, whose score sets deposit an RNA score correlated "
                 "positively with the fitness score; coding and UTR SNVs",
                 [Sheet("by_gene", r, d_r), Sheet("pooled", pooled, d_p)])


MAVEDB_GROUPS = ["human", "other_natural", "designed_stability"]
ACCOUNTING = ["stage", "human", "other_natural_targets", "stability_platform", "total", "definition"]


def mavedb_accounting(I: Inputs) -> pd.DataFrame:
    """The score sets at each stage in each group, from the survey and the ceilings; checked
    against mavedb_accounting_v2.tsv where it holds the same counts."""
    sv = I.tsv("mavedb_survey")
    cv = I.tsv("mavedb_ceilings")
    hu = _true(sv["human"])
    ok = sv["permits"].isin(["errors", "replicates"])
    grp = pd.Series(np.where(sv["platform"].astype(str) == "designed_stability", "designed_stability",
                             np.where(hu, "human", "other_natural")), index=sv.index)
    if (len(cv) != int(ok.sum())
            or dict(zip(sv.loc[ok, "urn"], grp[ok])) != dict(zip(cv["urn"], cv["stratum"]))):
        raise ValueError("S12: the survey's groups differ from mavedb_ceilings_v2's strata")
    stages = [("Published", grp.value_counts(),
               "Every published MaveDB score set, enumerated through the API (the survey)"),
              ("With error information", cv["stratum"].value_counts(),
               "Score sets with a per-variant error column or replicates whose mean reproduces "
               "the score: the candidates for a ceiling"),
              ("With a usable ceiling", cv[cv["status"] == "ok"]["stratum"].value_counts(),
               "Candidates with a usable ceiling: at least 50 scored variants and a "
               "variance-scale reliability above 0 and below 0.99")]
    rows = []
    for stage, c, d in stages:
        rows.append({"stage": stage, "human": int(c.get("human", 0)),
                     "other_natural_targets": int(c.get("other_natural", 0)),
                     "stability_platform": int(c.get("designed_stability", 0)),
                     "total": int(c.sum()), "definition": d})
    rows.append({"stage": "Published, a human target in any group", "total": int(hu.sum()),
                 "definition": "Score sets with a human target, the stability platform's "
                               "included (the survey's human column)"})
    rows.append({"stage": "Of these, with error information", "total": int((hu & ok).sum()),
                 "definition": "The same score sets with a per-variant error column or "
                               "replicates whose mean reproduces the score"})
    t = pd.DataFrame(rows, columns=ACCOUNTING)
    for c in ("human", "other_natural_targets", "stability_platform", "total"):
        t[c] = t[c].astype("Int64")
    ac = I.tsv("mavedb_accounting").set_index("metric")["count"]
    want = {("With error information", "human"): "paper counting class: human ceiling candidates",
            ("With a usable ceiling", "human"): "ceilings computed (paper class)",
            ("With error information", "total"): "ceiling candidates, all deposits",
            ("With a usable ceiling", "total"): "ceilings computed, all deposits",
            ("Published", "total"): "published score sets",
            ("Published, a human target in any group", "total"): "human score sets",
            ("Of these, with error information", "total"): "human permitting an estimate"}
    v = t.set_index("stage")
    bad = {k: (int(v.at[k[0], k[1]]), int(ac[m])) for k, m in want.items()
           if int(v.at[k[0], k[1]]) != int(ac[m])}
    if bad:
        raise ValueError(f"S12 accounting differs from mavedb_accounting_v2.tsv: {bad}")
    return t


def s12(I: Inputs) -> Table:
    sv = I.tsv("mavedb_survey")
    ra = I.tsv("mavedb_survey_reaudit")
    cv = I.tsv("mavedb_ceilings")
    rk = I.tsv("mavedb_rank_ceilings")
    ac = mavedb_accounting(I)
    platform = ("stability platform: the protease-resistance stability platform, whatever the "
                "target; other (designed_stability and other in the outputs)")
    group = ("The score set's group: stability platform (the platform, whatever the target); "
             "human (a human target, outside the platform); other natural targets (the rest). "
             "In the outputs designed_stability, human, other_natural")
    d_sv = {"n_variants": "Variants in the score table", "n_columns": "Columns of the score table",
            "all_columns": "The score table's columns",
            "replicate_columns": "Columns matching the replicate pattern",
            "error_columns": "Columns matching the error pattern (standard error, standard "
                             "deviation, variance, interval)",
            "reconciling_replicates": "Replicate columns whose mean reproduces the score",
            "replicates_reproduce_score": "True when some subset of 2 or more replicate columns "
                                          "reproduces the score",
            "permits": "replicates, errors, replicates_unverified or none",
            "note": "Note of the survey", "human": "Target judged human (taxonomy, assembly or accession)",
            "human_basis": "What the human flag rests on",
            "platform": platform,
            "platform_basis": "What the platform flag rests on"}
    d_ra = {"stratum": "Audit stratum: conventional, interval_prefix, sigma, err (the form of "
                       "the error column's name) or none",
            "human": "Target judged human", "platform": "As in the survey",
            "matched_columns": "The error columns the survey matched",
            "survey_error_columns": "Error columns as the survey recorded them",
            "columns_changed": "True when the current table's columns differ from the survey's record",
            "table_available": "True when the score table could be fetched",
            "current_columns": "The current table's columns",
            "replicate_columns_now": "Replicate columns of the current table",
            "survey_note": "The survey's note",
            "family": "Shared reading of the columns (same names and publication), if any",
            "verdict": "Right (one column is the score's uncertainty) or the verdict for a "
                       "score set of none: missed_uncertainty, missed_replicates, none",
            "basis": "What the verdict rests on: text, relation or header",
            "replicates_reproduce_score": "As in the survey, recomputed",
            "column_verdicts": "Each matched column's verdict: uncertainty_of_score, "
                               "uncertainty_of_other, not_uncertainty, undetermined",
            "missed_columns": "Error or replicate columns the survey missed",
            "evidence": "Sources and quotations (at most 25 words each)",
            "numeric_check": "The numeric checks of the columns",
            "note": "Note", "publications": "The score set's publications",
            "fetched_utc": "When the record and table were fetched"}
    d_cv = {"permits": "As in the survey", "method": "replicates, se, ci, sd_as_se or var",
            "error_column": "The error column used", "n_variants": "Variants used",
            "var_score": "Variance of the score", "mean_se2": "Mean squared standard error",
            "reliability_raw": "1 - mean_se2 / var_score (replicates: Spearman-Brown of the "
                               "mean pairwise rho)",
            "ceiling": "Variance-scale ceiling, sqrt(max(reliability_raw, 0))",
            "status": "ok (0 < reliability < 0.99), degenerate (<= 0), suspicious (>= 0.99), "
                      "insufficient (fewer than 50 usable rows), no_score_scale_error",
            "note": "Note", "human": "Target judged human",
            "target_genes": "Target names of the record",
            "platform": "As in the survey",
            "group": group,
            "error_column_choice": "How the error column was chosen among several",
            "revised": "What the row changed against the first version"}
    d_rk = {"platform": "As in the survey",
            "error_column": "The error column used (replicates: the replicate columns)",
            "n": "Variants the rank-scale ceiling used",
            "n_variance": "Variants of the variance-scale ceiling (the ceilings sheet)",
            "n_variance_here": "Variants of the variance-scale ceiling computed again",
            "table_source": "Where the score table was read from",
            "table_sha256": "SHA-256 of the score table (the first 16 characters)",
            "fetched_utc": "When the table was fetched",
            "ceiling_variance": "Variance-scale ceiling (the ceilings sheet's ceiling)",
            "ceiling_variance_here": "The same computed again",
            "reproduces_variance": "True when n and the ceiling computed again agree with the "
                                   "ceilings sheet (within 1e-9)",
            "pooled_se": "sqrt(mean SE^2), the pooled standard error",
            "rank_reliability": "Expected Spearman rho between two simulated measurements",
            "ceiling_rank": "Rank-scale ceiling, deposited-error model (point estimate)",
            "floor_rank": "No-signal floor: 95th percentile of 100 null data sets",
            "above_floor": "True when ceiling_rank exceeds floor_rank",
            "difference": "ceiling_rank - ceiling_variance_here",
            "replicate_mean_max_abs_diff": "replicates: largest difference between score and replicate mean",
            "seed": "Seed of the point estimate", "null_seed": "Seed of the null data sets",
            "status": "ok", "note": "How the standard error was taken",
            "group": group}
    d_ac = {"stage": "Published; with error information (the candidates for a ceiling); with a "
                     "usable ceiling. The last two rows count the score sets with a human "
                     "target in every group",
            "human": "Human score sets: a human target, outside the stability platform",
            "other_natural_targets": "Score sets of other natural targets, outside the platform",
            "stability_platform": "Score sets of the protease-resistance stability platform, "
                                  "whatever the target",
            "total": "All three groups; in the last two rows, the score sets with a human target, "
                     "whatever their group",
            "definition": "What the row counts"}
    return Table(12, "MaveDB: the survey of every published score set, the audit, and the ceilings "
                     "on both scales",
                 [paths.name(k) for k in ("mavedb_survey", "mavedb_survey_reaudit",
                                          "mavedb_ceilings", "mavedb_rank_ceilings",
                                          "mavedb_accounting")],
                 "survey: every published score set; audit: the stratified sample (verdicts as "
                 "written in config/mavedb_reaudit.yaml, each with its evidence); ceilings: every "
                 "candidate; rank_ceilings: the 820 score sets with a usable ceiling; "
                 "accounting: the score sets at each stage in each group, counted from the "
                 "survey and the ceilings and checked against mavedb_accounting_v2.tsv",
                 [Sheet("survey", sv, d_sv), Sheet("audit", ra, d_ra, keep=("stratum",)),
                  Sheet("ceilings", cv, d_cv, rename={"stratum": "group"}),
                  Sheet("rank_ceilings", rk, d_rk, rename={"stratum": "group", "floor_own": "floor_rank"}),
                  Sheet("accounting", ac, d_ac)])


def s13(I: Inputs) -> Table:
    t = I.tsv("alphagenome_definition_change")
    d = {"n_older": "SNVs scored under the older definition",
         "rho_older": "rho under the older definition (merged quantile score, 16-kb window)",
         "n_official": "SNVs scored under the official definition",
         "rho_official": "rho under the official definition (the developers' merged splicing "
                         "score, 1-Mb interval)",
         "rho_difference": "rho_official - rho_older",
         "k_genes": "Pooled rows: genes pooled",
         "ci_lo_older": "Pooled rows: lower 95% bound, older", "ci_hi_older": "Pooled rows: upper bound, older",
         "ci_lo_official": "Pooled rows: lower 95% bound, official",
         "ci_hi_official": "Pooled rows: upper bound, official",
         "gene": "Gene, or pooled"}
    return Table(13, "AlphaGenome: correlations under the official and an older score definition",
                 [paths.name("alphagenome_definition_change")], "SNVs; the atlas genes, by region",
                 [Sheet("definition_change", t, d)])


TABLES = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13]


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------
def tsv_names(t: Table) -> list[str]:
    if len(t.sheets) == 1:
        return [f"S{t.number}_Table.tsv"]
    return [f"S{t.number}_Table_{re.sub(r'[^A-Za-z0-9]+', '_', s.name).strip('_')}.tsv"
            for s in t.sheets]


FREE_TEXT = (". Free text is worded the same way: where a note or a description used a term of "
             "the pipeline, it carries the manuscript's words, by the same table of words "
             "(atlas.manuscript_names); quotations are as found")


def description(t: Table) -> list[list]:
    rows = [[f"S{t.number} Table", t.title],
            ["Data sheets", "; ".join(s.name for s in t.sheets)],
            ["Sources", "; ".join(t.sources)],
            ["Rows", t.rows],
            ["As text", "; ".join(tsv_names(t)) + " (full precision; the workbook's numbers "
                        "carry 16 significant digits)"],
            ["Names", "Columns and values carry the manuscript's words; where a column is "
                      "renamed, its name in the source file is given below (Name in the outputs)"
                      + (FREE_TEXT if any(s.reworded for s in t.sheets) else "")]]
    rows += [[k, v] for k, v in t.extra]
    rows += [[], list(HEADER)]
    for s in t.sheets:
        for c in s.frame.columns:
            d = s.defs.get(c, DEF.get(c))
            if d is None:
                raise KeyError(f"S{t.number} Table, sheet {s.name}: no definition for {c}")
            rows.append([s.name, c, d, s.origin.get(c, "")])
    return rows


def _cell(v):
    """A value as the workbook stores it: an integer beyond 2^53 (a 64-bit seed) as text,
    which a spreadsheet's numbers cannot hold exactly; a missing value as an empty cell."""
    if v is None or v is pd.NA:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, int) and not isinstance(v, bool) and abs(v) > 2 ** 53:
        return str(v)
    return v


def write_xlsx(path: Path, t: Table) -> None:
    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Description"
    rows = description(t)
    for r in rows:
        ws.append(r)
    head = rows.index(list(HEADER)) + 1
    for i in range(1, head - 1):
        ws.cell(row=i, column=1).font = Font(bold=True)
    for c in ws[head]:
        c.font = Font(bold=True)
    for col, width in zip("ABCD", (24, 36, 110, 30)):
        ws.column_dimensions[col].width = width
    for s in t.sheets:
        sh = wb.create_sheet(title=s.name[:31])
        sh.append([str(c) for c in s.frame.columns])
        for c in sh[1]:
            c.font = Font(bold=True)
        for row in s.frame.itertuples(index=False, name=None):
            sh.append([_cell(v) for v in row])
        sh.freeze_panes = "A2"
    wb.properties.creator = "atlas.supplement_tables"
    wb.properties.lastModifiedBy = "atlas.supplement_tables"
    buf = io.BytesIO()
    wb.save(buf)
    # the same data, the same bytes: fixed dates in the properties and the archive
    zin = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:(created|modified)[^>]*>)[^<]*(</dcterms:\2>)",
                              rb"\g<1>" + FIXED_ISO.encode() + rb"\g<3>", data)
            zi = zipfile.ZipInfo(info.filename, date_time=FIXED_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = info.external_attr
            zout.writestr(zi, data)
    path.write_bytes(out.getvalue())


def write(t: Table, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    xlsx = out / f"S{t.number}_Table.xlsx"
    write_xlsx(xlsx, t)
    names = tsv_names(t)
    for s, n in zip(t.sheets, names):
        s.frame.to_csv(out / n, sep="\t", index=False)
    files = [xlsx] + [out / n for n in names]
    big = [f.name for f in files if f.stat().st_size > MAX_BYTES]
    if big:
        raise ValueError(f"over 20 MB: {big}")
    return {"table": f"S{t.number}", "sheets": len(t.sheets) + 1,
            "rows": {s.name: len(s.frame) for s in t.sheets},
            "bytes": {f.name: f.stat().st_size for f in files}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--out", type=Path, default=None,
                    help="the directory to write (default results/supplement_v6)")
    a = ap.parse_args(argv)
    out = a.out or paths.path("supplement", a.results)
    I = Inputs(a.results)
    TEXT_USED.clear()
    tables = [fn(I) for fn in TABLES]
    unused = [(c, old) for c, pairs in TEXT.items() for old, _ in pairs if not TEXT_USED.get((c, old))]
    if unused:
        raise ValueError(f"phrases of atlas.manuscript_names.TEXT found nowhere: {unused}")
    for t in tables:
        info = write(t, out)
        print(f"[supplement] {info['table']}: {info['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
