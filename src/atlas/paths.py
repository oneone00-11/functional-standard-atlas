"""The current file name of every product, written once.

A module that reads or writes a product of the current generation takes its name from
here instead of writing it out. When a product's content changes, its version number
goes up (CONVENTIONS.md rule 1): the new name is written here, the old file stays where it
is, byte for byte, and every module follows.

    from atlas import paths
    paths.path("score_matrix")      # REPO/results/score_matrix_atlas_v3.parquet
    paths.name("score_matrix")      # score_matrix_atlas_v3.parquet, for an --out directory
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FROZEN = REPO / "data" / "frozen" / "frozen-matrix-v1.parquet"

# product -> its current file name under results/
NAMES: dict[str, str] = {
    # inputs whose current version is their first
    "alphagenome_official_scores": "alphagenome_official_scores_v1.parquet",
    "alphagenome_official_provenance": "alphagenome_official_scores_v1.provenance.json",
    "alphagenome_atlas_scores": "alphagenome_atlas_scores_v1.parquet",
    "alphagenome_atlas_provenance": "alphagenome_atlas_scores_v1.provenance.json",
    "clinvar_status": "clinvar_status_v1.parquet",
    "clinvar_status_provenance": "clinvar_status_v1.provenance.json",
    "consequence": "consequence_v1.parquet",
    # the data layer
    "score_matrix": "score_matrix_atlas_v3.parquet",
    "score_matrix_provenance": "score_matrix_atlas_v3.provenance.json",
    "assay_aux": "assay_aux_v2.parquet",
    "assay_aux_provenance": "assay_aux_v2.provenance.json",
    "external_scores": "external_scores_v2.parquet",
    "external_scores_provenance": "external_scores_v2.provenance.json",
    "predictor_resources": "predictor_resources_v2.tsv",
    # the main grid
    "eval_ext": "eval_ext_v3.tsv",
    "eval_ext_per_gene": "eval_ext_per_gene_v2.tsv",
    "reliability": "reliability_v4.tsv",
    "reliability_summary": "reliability_v4.json",
    "reliability_corroboration": "reliability_corroboration_v2.tsv",
    "reliability_neutral_check": "reliability_neutral_check_v1.tsv",
    "external_reliability": "external_reliability_v4.tsv",
    "external_reliability_summary": "external_reliability_v4.json",
    "matched_ceilings": "matched_ceilings_v4.tsv",
    "matched_ceilings_summary": "matched_ceilings_v4.json",
    "alphagenome_definition_change": "alphagenome_definition_change_v1.tsv",
    "canonical_site_saturation": "canonical_site_saturation_v1.tsv",
    # the rank-scale ceiling (A4b)
    "rank_ceiling_selftest": "rank_ceiling_selftest_v3.tsv",
    "rank_ceiling_selftest_summary": "rank_ceiling_selftest_v3.json",
    "external_coding_consequence": "external_coding_consequence_v1.parquet",
    "external_coding_consequence_provenance": "external_coding_consequence_v1.provenance.json",
    "error_models": "error_models_v2.tsv",
    "error_models_summary": "error_models_v2.json",
    "error_scale": "error_scale_v1.tsv",
    "control_classes": "control_classes_v1.tsv",
    "rank_ceiling_validation": "rank_ceiling_validation_v1.tsv",
    "rank_ceiling_validation_summary": "rank_ceiling_validation_v1.json",
    "deposit_classes": "deposit_classes_v1.tsv",
    "within_class_rho": "within_class_rho_v1.tsv",
    "lof_level_by_stratum": "lof_level_by_stratum_v1.tsv",
    "rank_ceiling_lof_sensitivity": "rank_ceiling_lof_sensitivity_v1.tsv",
    "mavedb_rank_ceiling_trial": "mavedb_rank_ceiling_trial_v1.tsv",
    # the neutral model's sensitivity, the MaveDB rank-scale ceilings, the deposits' calls (A4c)
    "rank_ceiling_sensitivity": "rank_ceiling_sensitivity_v1.tsv",
    "rank_ceiling_sensitivity_summary": "rank_ceiling_sensitivity_v1.json",
    "mavedb_rank_ceilings": "mavedb_rank_ceilings_v1.tsv",
    "mavedb_rank_ceilings_summary": "mavedb_rank_ceilings_v1.json",
    "deposit_call_auroc": "deposit_call_auroc_v1.tsv",
    "deposit_call_auroc_summary": "deposit_call_auroc_v1.json",
    # the manuscript's derived quantities, figures, tables and supplementary tables (A5)
    "manuscript_summaries": "manuscript_summaries_v1.tsv",
    "manuscript_summaries_summary": "manuscript_summaries_v1.json",
    "proteingym_rank": "proteingym_rank_v1.tsv",
    "proteingym_rank_summary": "proteingym_rank_v1.json",
    # the two main tables, the rows behind Table 2's cells, and a Markdown preview (atlas.main_tables)
    "table1": "table1_v6.tsv",
    "table1_keys": "table1_v6_keys.tsv",
    "table2": "table2_v6.tsv",
    "table2_keys": "table2_v6_keys.tsv",
    "tables_preview": "tables_v6_preview.md",
    # the six main figures (figures/v6/): a directory holding FigN.tif, FigN.pdf, FigN.png,
    # figN_data.tsv and legend_facts.md (the names inside: figures/v6/style.py)
    "figures": "figures_v6",
    # the supplementary tables S1-S13 (atlas.supplement_tables): Sn_Table.xlsx and .tsv
    "supplement": "supplement_v6",
    # the other analyses that read the matrix
    "tie_audit": "tie_audit_v2.tsv",
    "power": "power_v2.tsv",
    "head_to_head": "head_to_head_v2.tsv",
    "head_to_head_pvalues": "head_to_head_pvalues_v2.tsv",
    "logo": "logo_v2.tsv",
    "robustness_summary": "robustness_v2.json",
    "attenuation_simulation": "attenuation_simulation_v3.tsv",
    "attenuation_simulation_summary": "attenuation_simulation_v3.json",
    "attenuation_simulation_curves": "attenuation_simulation_v3_curves.tsv",
    "rna_readout": "rna_readout_v2.tsv",
    "rna_readout_summary": "rna_readout_v2.json",
    "clinical_evidence": "clinical_evidence_v2.tsv",
    "clinical_evidence_summary": "clinical_evidence_v2.json",
    "ensemble_logo": "ensemble_logo_v2.tsv",
    "ensemble_pooled": "ensemble_pooled_v2.tsv",
    "ensemble_summary": "ensemble_v2.json",
    "model_correlation": "model_correlation_{stratum}_v2.tsv",
    # MaveDB
    "mavedb_survey": "mavedb_survey_v2.tsv",
    "mavedb_metadata": "mavedb_metadata_v2.tsv",
    "mavedb_ceilings": "mavedb_ceilings_v2.tsv",
    "mavedb_accounting": "mavedb_accounting_v2.tsv",
    "mavedb_ceiling_k_sensitivity": "mavedb_ceiling_k_sensitivity_v2.tsv",
    "mavedb_estimator_comparison": "mavedb_estimator_comparison_v2.tsv",
    "mavedb_survey_reaudit": "mavedb_survey_reaudit_v2.tsv",
    "mavedb_survey_reaudit_summary": "mavedb_survey_reaudit_v2.json",
}


def name(key: str, **fields: str) -> str:
    """The file name alone (for a module writing into an --out directory)."""
    return NAMES[key].format(**fields)


# product -> the module (or script) that writes it; the claims of the manuscript reach their
# modules through this table (atlas.manuscript_claims), so that none is written by hand
PRODUCER: dict[str, str] = {
    "alphagenome_official_scores": "atlas.alphagenome_official",
    "alphagenome_official_provenance": "atlas.alphagenome_official",
    "alphagenome_atlas_scores": "atlas.alphagenome_atlas",
    "alphagenome_atlas_provenance": "atlas.alphagenome_atlas",
    "clinvar_status": "atlas.clinvar_status",
    "clinvar_status_provenance": "atlas.clinvar_status",
    "consequence": "atlas.consequence",
    "score_matrix": "atlas.matrix_v3",
    "score_matrix_provenance": "atlas.matrix_v3",
    "assay_aux": "atlas.assay_aux",
    "assay_aux_provenance": "atlas.assay_aux",
    "external_scores": "atlas.external_scores",
    "external_scores_provenance": "atlas.external_scores",
    "predictor_resources": "atlas.predictor_resources",
    "eval_ext": "atlas.evaluate_ext",
    "eval_ext_per_gene": "atlas.evaluate_ext",
    "reliability": "atlas.reliability",
    "reliability_summary": "atlas.reliability",
    "reliability_corroboration": "atlas.reliability",
    "reliability_neutral_check": "atlas.reliability",
    "external_reliability": "atlas.external_reliability",
    "external_reliability_summary": "atlas.external_reliability",
    "matched_ceilings": "atlas.matched_ceilings",
    "matched_ceilings_summary": "atlas.matched_ceilings",
    "alphagenome_definition_change": "atlas.alphagenome_definition_change",
    "canonical_site_saturation": "atlas.canonical_saturation",
    "rank_ceiling_selftest": "atlas.error_models",
    "rank_ceiling_selftest_summary": "atlas.error_models",
    "external_coding_consequence": "atlas.external_coding",
    "external_coding_consequence_provenance": "atlas.external_coding",
    "error_models": "atlas.error_models",
    "error_models_summary": "atlas.error_models",
    "error_scale": "atlas.error_models",
    "control_classes": "atlas.control_classes",
    "rank_ceiling_validation": "atlas.rank_ceiling_validation",
    "rank_ceiling_validation_summary": "atlas.rank_ceiling_validation",
    "deposit_classes": "atlas.deposit_classes",
    "within_class_rho": "atlas.deposit_classes",
    "lof_level_by_stratum": "atlas.lof_end",
    "rank_ceiling_lof_sensitivity": "atlas.lof_end",
    "mavedb_rank_ceiling_trial": "atlas.mavedb_rank_trial",
    "rank_ceiling_sensitivity": "atlas.neutral_sensitivity",
    "rank_ceiling_sensitivity_summary": "atlas.neutral_sensitivity",
    "mavedb_rank_ceilings": "atlas.mavedb_rank_ceilings",
    "mavedb_rank_ceilings_summary": "atlas.mavedb_rank_ceilings",
    "deposit_call_auroc": "atlas.deposit_classes",
    "deposit_call_auroc_summary": "atlas.deposit_classes",
    "manuscript_summaries": "atlas.manuscript_summaries",
    "manuscript_summaries_summary": "atlas.manuscript_summaries",
    "proteingym_rank": "atlas.proteingym_rank",
    "proteingym_rank_summary": "atlas.proteingym_rank",
    "table1": "atlas.main_tables",
    "table1_keys": "atlas.main_tables",
    "table2": "atlas.main_tables",
    "table2_keys": "atlas.main_tables",
    "tables_preview": "atlas.main_tables",
    "figures": "figures/v6/build_all.py",
    "supplement": "atlas.supplement_tables",
    "tie_audit": "atlas.robustness",
    "power": "atlas.robustness",
    "head_to_head": "atlas.robustness",
    "head_to_head_pvalues": "atlas.robustness",
    "logo": "atlas.robustness",
    "robustness_summary": "atlas.robustness",
    "attenuation_simulation": "atlas.simulate_attenuation",
    "attenuation_simulation_summary": "atlas.simulate_attenuation",
    "attenuation_simulation_curves": "atlas.simulate_attenuation",
    "rna_readout": "atlas.rna_readout",
    "rna_readout_summary": "atlas.rna_readout",
    "clinical_evidence": "atlas.clinical_evidence",
    "clinical_evidence_summary": "atlas.clinical_evidence",
    "ensemble_logo": "atlas.ensemble",
    "ensemble_pooled": "atlas.ensemble",
    "ensemble_summary": "atlas.ensemble",
    "model_correlation": "atlas.ensemble",
    "mavedb_survey": "atlas.mavedb_records",
    "mavedb_metadata": "atlas.mavedb_records",
    "mavedb_ceilings": "atlas.mavedb_ceilings",
    "mavedb_accounting": "atlas.mavedb_accounting",
    "mavedb_ceiling_k_sensitivity": "atlas.mavedb_accounting",
    "mavedb_estimator_comparison": "atlas.mavedb_estimator_comparison",
    "mavedb_survey_reaudit": "atlas.mavedb_survey_reaudit",
    "mavedb_survey_reaudit_summary": "atlas.mavedb_survey_reaudit",
}

# the outputs tracked in git (.gitignore's exceptions): those the number gate reads, so that
# a clone can run make check-manuscript; each stays where it is under results/
TRACKED_RESULTS = ("manuscript_summaries", "manuscript_summaries_summary", "table1", "table2",
                   "table1_keys", "table2_keys", "rank_ceiling_selftest")


def built(results: Path = RESULTS) -> bool:
    """True where results/ holds the pipeline's outputs, not only the tracked files (a clone
    has only those; the tests that need the outputs skip where this is false)."""
    tracked = {NAMES[k] for k in TRACKED_RESULTS}
    return results.is_dir() and any(p.name not in tracked for p in results.iterdir())

def path(key: str, results: Path = RESULTS, **fields: str) -> Path:
    """The product's path under results/ (or under another results directory)."""
    return Path(results) / name(key, **fields)
