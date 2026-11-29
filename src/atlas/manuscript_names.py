"""The manuscript's words for the pipeline's names, written once.

The outputs under results/ keep the pipeline's names. Every layer that shows them to a
reader takes the manuscript's words from here and from nowhere else: the derived
quantities' texts (atlas.manuscript_summaries), the main figures (figures/v6), the main
tables (atlas.main_tables) and the supplementary tables (atlas.supplement_tables).

PREDICTOR        a predictor column -> its name in the manuscript
PREDICTOR_SHORT  the same, the four scores of AlphaGenome Atlas shortened for the figures'
                 axis and legend labels (the legends name the merged score in full)
REGION           a region (the outputs' stratum) -> its label
UNION            the two unions of regions -> their labels
ERROR_MODEL      the error models (neutral, own) -> neutral-variant, deposited-error
GENE_GROUP       the gene groups (core, external) -> atlas, additional
MAVEDB_GROUP     the MaveDB groups (mavedb_ceilings_v2's stratum) -> their words;
                 MAVEDB_GROUP_LABEL the same as a figure legend writes them
call_rule        a score set's call rule (deposit_call_auroc_v1.json) -> its words

For the supplementary tables (atlas.supplement_tables): COLUMN, the columns renamed for the
reader (a sheet may override one); VALUES, the words of the values of a column, by the
reader's column name (VALUES_PARTIAL: a free-text column's few values that read otherwise);
TEXT, the phrases of free text that carry a pipeline word, in the manuscript's words;
RESOURCE_ID, predictor_resources_v2's names -> the predictor column (S1 Table's pipeline_id).
"""
from __future__ import annotations

import re

from atlas.predictors import PREDICTORS

PREDICTOR = {
    "spliceai_ds": "SpliceAI",
    "pangolin_score": "Pangolin",
    "alphagenome": "AlphaGenome",
    "avi": "AlphaGenome Atlas, variant impact score",
    "avi_splice_sites": "AlphaGenome Atlas, splice sites",
    "avi_splice_site_usage": "AlphaGenome Atlas, splice-site usage",
    "avi_splice_junctions": "AlphaGenome Atlas, splice junctions",
    "cadd": "CADD",
    "gpn_msa": "GPN-MSA",
    "phylop100way": "phyloP",
    "phastcons100way": "phastCons",
    "gnomad_af_global": "gnomAD allele frequency, global",
    "gnomad_af_popmax": "gnomAD allele frequency, population maximum",
    "evo2": "Evo 2",
    "nucleotide_transformer": "Nucleotide Transformer",
    "bayesdel_addaf": "BayesDel",
    "revel": "REVEL",
    "clinpred": "ClinPred",
    "metarnn": "MetaRNN",
    "alphamissense": "AlphaMissense",
    "primateai": "PrimateAI",
    "vest4": "VEST4",
    "esm1b": "ESM-1b",
}
PREDICTOR_SHORT = {**PREDICTOR,
                   "avi": "AlphaGenome Atlas",
                   "avi_splice_sites": "Atlas splice sites",
                   "avi_splice_site_usage": "Atlas splice-site usage",
                   "avi_splice_junctions": "Atlas splice junctions"}

REGION = {"coding_or_utr": "Coding and UTR", "splice_1_2": "±1–2 bp",
          "splice_3_10": "3–10 bp", "splice_11_50": "11–50 bp", "splice_deep": ">50 bp"}
UNION = {"splice_region": "All intronic", "all": "All SNVs"}
ERROR_MODEL = {"neutral": "neutral-variant", "own": "deposited-error"}
GENE_GROUP = {"core": "atlas", "external": "additional"}
MAVEDB_GROUP = {"human": "human", "other_natural": "other natural targets",
                "designed_stability": "stability platform"}
MAVEDB_GROUP_LABEL = {"human": "Human score sets", "other_natural": "Other natural targets",
                      "designed_stability": "Stability platform"}


def call_rule(rule: str) -> str:
    """deposit_call_auroc_v1.json's rule in words; the thresholds read from the rule."""
    m = re.fullmatch(r"(?:assay_aux label_abnormal|deposit gmm_density_abnormal) > ([\d.]+)", rule)
    if m:
        return f"Probability of abnormal function above {m.group(1)}"
    m = re.fullmatch(r"deposit processed_BH_FDR_continuous < ([\d.]+) and "
                     r"processed_LFC_continuous < ([\d.-]+)", rule)
    if m:
        return (f"False discovery rate below {m.group(1)} and log fold change below "
                f"{m.group(2)}")
    m = re.fullmatch(r"assay_aux label_class (.+)", rule)
    if m:
        return f"Deposited class {m.group(1)}"
    raise ValueError(f"a call rule with no words here: {rule}")


# --------------------------------------------------------------------------------------
# the supplementary tables
# --------------------------------------------------------------------------------------
# a pipeline column -> its name for the reader: no version suffix; "own" (the deposited
# errors) -> deposited, v2 (the variance scale) -> variance, realisation -> rho_over_ceiling
COLUMN = {
    "stratum": "region",
    "model": "predictor", "model_a": "predictor_a", "model_b": "predictor_b",
    "group": "gene_group",
    "realisation_neutral": "rho_over_ceiling_neutral",
    "realisation_neutral_lo": "rho_over_ceiling_neutral_lo",
    "realisation_neutral_hi": "rho_over_ceiling_neutral_hi",
    "ceiling_own": "ceiling_deposited", "ceiling_own_lo": "ceiling_deposited_lo",
    "ceiling_own_hi": "ceiling_deposited_hi", "floor_own": "floor_deposited",
    "estimable_own": "estimable_deposited",
    "realisation_own": "rho_over_ceiling_deposited",
    "realisation_own_lo": "rho_over_ceiling_deposited_lo",
    "realisation_own_hi": "rho_over_ceiling_deposited_hi",
    "ceiling_v2": "ceiling_variance", "ceiling_lo_v2": "ceiling_variance_lo",
    "ceiling_hi_v2": "ceiling_variance_hi",
    "realisation_v2": "rho_over_ceiling_variance",
    "pred_own": "pred_deposited", "pred_minus_obs_own": "pred_minus_obs_deposited",
    "ceiling_own_model": "ceiling_deposited_model",
    "n_v2": "n_variance", "reproduces_v2": "reproduces_variance",
    "ceiling_rank_own": "ceiling_rank", "rank_reliability_own": "rank_reliability",
}
# a model or set over the whole gene or score set, beside the regions (S5, S6 Tables)
WHOLE = {"gene": "whole gene", "deposit": "whole score set"}
PLATFORM = {"designed_stability": "stability platform", "other": "other"}
COMPARISON = {"rna_vs_fitness": "rna_vs_fitness", "model_vs_fitness": "predictor_vs_fitness",
              "model_vs_rna": "predictor_vs_rna"}
# by the reader's column name; every value must have its words
VALUES = {
    "region": {**REGION, **UNION, **WHOLE},
    "predictor": {**PREDICTOR, "(assay itself)": "(assay itself)"},
    "predictor_a": PREDICTOR, "predictor_b": PREDICTOR,
    "gene_group": GENE_GROUP,
    "error_model": ERROR_MODEL,
    "group": MAVEDB_GROUP,
    "platform": PLATFORM,
    "comparison": COMPARISON,
}
# free text with "deposit" as a noun, where a value is one of a few
VALUES_PARTIAL = {"classes_source": {"the deposit carries no functional classification":
                                     "the score set carries no functional classification"}}
# free text (A6.2): the outputs' phrases that carry a pipeline word (external, core, cell,
# own, a prediction's or a module's name, deposit as a noun, seed) and the manuscript's
# words for them, by the reader's column name; replaced in this order wherever they occur.
# S12's evidence, which quotes its sources, is never reworded; every phrase must be found.
TEXT = {
    "accessed": [("external genes", "additional genes")],
    "possible_mave_sge_overlap": [
        ("are core genes of this atlas, so those two cells are flagged",
         "are atlas genes, so its values in those two genes are flagged")],
    "kind": [("within the cell", "within the set")],
    "error_column": [("(d within the cell)", "(d within the set)")],
    "neutral_source": [("atlas.error_models (neutral SNVs)", "the atlas's neutral class (neutral SNVs)")],
    "note": [
        # S6: the predictions that could not be made, by S6's column names
        ("per_variant: not computable", "each variant's standard error: not computable"),
        ("own: not computable", "deposited-error model: not computable"),
        ("neutral: not computable", "neutral-variant model: not computable"),
        ("d within the cell", "d within the set"),
        # S6 and S12: deposit as a noun
        ("the deposit has no error column", "the score set has no error column"),
        ("the deposit carries no error", "the score set carries no error"),
        ("one constant per deposit", "one constant per score set"),
        ("One replicate per deposit", "One replicate per score set"),
        ("The deposit rounds", "The score set rounds"),
        ("the deposits' titles", "the score sets' titles"),
        ("the deposit's title", "the score set's title"),
        ("the deposit's own record", "the score set's own record"),
        ("not the deposit's", "not the score set's"),
        ("The deposit's paper", "The score set's paper"),
    ],
    "platform_basis": [("seed: score_95CI_low and title", "the column score_95CI_low and the title"),
                       ("seed: score_95CI_low", "the column score_95CI_low")],
}
RESOURCE_ID = {
    "AlphaGenome": "alphagenome", "SpliceAI": "spliceai_ds", "Pangolin": "pangolin_score",
    "CADD": "cadd", "AlphaMissense": "alphamissense", "Evo2-7B": "evo2", "GPN-MSA": "gpn_msa",
    "NT-v2-500M": "nucleotide_transformer", "phyloP-100way": "phylop100way",
    "phastCons-100way": "phastcons100way", "gnomAD AF (global)": "gnomad_af_global",
    "gnomAD AF (popmax)": "gnomad_af_popmax", "REVEL": "revel", "BayesDel (addAF)": "bayesdel_addaf",
    "ClinPred": "clinpred", "MetaRNN": "metarnn", "PrimateAI": "primateai", "VEST4": "vest4",
    "ESM-1b": "esm1b", "AlphaGenome Atlas AVI": "avi",
    "AlphaGenome Atlas SPLICE_SITES": "avi_splice_sites",
    "AlphaGenome Atlas SPLICE_SITE_USAGE": "avi_splice_site_usage",
    "AlphaGenome Atlas SPLICE_JUNCTIONS": "avi_splice_junctions",
}

if sorted(PREDICTOR) != sorted(PREDICTORS) or sorted(RESOURCE_ID.values()) != sorted(PREDICTORS):
    raise ValueError("atlas.manuscript_names: the predictors differ from atlas.predictors")
