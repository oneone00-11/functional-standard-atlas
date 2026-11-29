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


if sorted(PREDICTOR) != sorted(PREDICTORS):
    raise ValueError("atlas.manuscript_names: the predictors differ from atlas.predictors")
