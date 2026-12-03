"""The current file name of every product, written once.

A module that reads or writes a product of the current generation takes its name from
here instead of writing it out. When a product's content changes, its version number
goes up (CONVENTIONS.md rule 1): the new name is written here, the old file stays where it
is, byte for byte, and every module follows.

    from atlas import paths
    paths.path("score_matrix")      # REPO/results/score_matrix_atlas_v3.parquet
    paths.name("score_matrix")      # score_matrix_atlas_v3.parquet, for an --out directory

The two score tables that carry AlphaGenome and AlphaGenome Atlas columns (the score matrix
and the external genes' table) have public versions without them (atlas.public_tables;
CONVENTIONS.md rule 7). One rule, here: path() gives the full file where it is present and
the public version where only that is; read_parquet() reads either, and on the public
version a request for a withheld column fails with an error that names the column and how
to recompute it.
"""

from __future__ import annotations

import functools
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
    "predictor_resources": "predictor_resources_v3.tsv",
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
    # B4: the public versions of the two score tables (no AlphaGenome or Atlas column) and
    # their records
    "score_matrix_public": "score_matrix_atlas_v3_public.parquet",
    "score_matrix_public_record": "score_matrix_atlas_v3_public.record.json",
    "external_scores_public": "external_scores_v2_public.parquet",
    "external_scores_public_record": "external_scores_v2_public.record.json",
    # B4: the splice predictors' shares of tied scores at 3-10 bp (the derived quantities' ties)
    "tie_shares": "tie_shares_v1.tsv",
    # B3: the additional genes' functional measurements (no predictor column)
    "additional_measurements": "additional_genes_measurements_v1.tsv",
    "additional_measurements_provenance": "additional_genes_measurements_v1.provenance.json",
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
    "tie_audit": "tie_audit_v3.tsv",
    "power": "power_v2.tsv",
    "head_to_head": "head_to_head_v2.tsv",
    "head_to_head_pvalues": "head_to_head_pvalues_v2.tsv",
    "logo": "logo_v2.tsv",
    "robustness_summary": "robustness_v2.json",
    "rna_readout": "rna_readout_v2.tsv",
    "rna_readout_summary": "rna_readout_v2.json",
    "clinical_evidence": "clinical_evidence_v2.tsv",
    "clinical_evidence_summary": "clinical_evidence_v2.json",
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
    "score_matrix_public": "atlas.public_tables",
    "score_matrix_public_record": "atlas.public_tables",
    "external_scores_public": "atlas.public_tables",
    "external_scores_public_record": "atlas.public_tables",
    "tie_shares": "atlas.tie_shares",
    "additional_measurements": "atlas.additional_measurements",
    "additional_measurements_provenance": "atlas.additional_measurements",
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
    "rna_readout": "atlas.rna_readout",
    "rna_readout_summary": "atlas.rna_readout",
    "clinical_evidence": "atlas.clinical_evidence",
    "clinical_evidence_summary": "atlas.clinical_evidence",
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

# a score table with withheld columns -> its public version
PUBLIC = {"score_matrix": "score_matrix_public", "external_scores": "external_scores_public"}
WITHHELD_HOW = (
    "AlphaGenome and AlphaGenome Atlas scores are not redistributed with this release. To "
    "recompute the column, register for the AlphaGenome API and run the steps of README.md, "
    "'Recomputing the withheld columns'; to rerun the analyses of the other predictors on the "
    "public tables, run `make verify-public`.")


class WithheldColumnError(KeyError):
    """A withheld (restricted) column asked of a public table."""

    def __init__(self, columns, source) -> None:
        self.columns, self.source = list(columns), str(source)
        super().__init__(f"{', '.join(self.columns)}: withheld from {Path(self.source).name}. "
                         + WITHHELD_HOW)

    def __str__(self) -> str:                      # KeyError would print the repr
        return self.args[0]


def full_path(key: str, results: Path = RESULTS, **fields: str) -> Path:
    """The product's own file, never its public version (for a module that writes it or
    must read the withheld columns)."""
    return Path(results) / name(key, **fields)


def path(key: str, results: Path = RESULTS, **fields: str) -> Path:
    """The product's path under results/ (or under another results directory): for a score
    table with withheld columns, its public version where only that is present."""
    p = full_path(key, results, **fields)
    if key in PUBLIC and not p.exists():
        q = full_path(PUBLIC[key], results)
        if q.exists():
            return q
    return p


def is_public(p: Path | str) -> bool:
    return Path(p).name in {NAMES[v] for v in PUBLIC.values()}


WITHHELD_HERE = ("the score tables' AlphaGenome and Atlas columns are withheld here (README.md, "
                 "'Recomputing the withheld columns'); make verify-public checks the other "
                 "predictors")


def withheld_here(results: Path = RESULTS) -> bool:
    """Whether a score table is read in its public version here (an extracted release
    archive): its full file absent, the public one present. An output built from the full
    tables cannot then be computed again byte for byte; atlas.verify_public compares the
    other predictors' rows."""
    return any(not full_path(k, results).exists() and full_path(v, results).exists()
               for k, v in PUBLIC.items())


# The platform the delivered outputs were built on, with requirements.lock.txt and Python 3.12
# (README.md, 'What "byte-identical" means here'): there every output is rebuilt byte for
# byte. Elsewhere the last digits of floating-point values, the workbooks' compressed bytes
# and the image files' bytes can differ; the tests that rebuild the figures and the
# supplementary tables then compare the data files' bytes and the workbooks' cells, and
# atlas.verify_public compares the content of an output whose bytes differ.
RECORDED_PLATFORM = ("Darwin", "arm64")


def this_platform() -> tuple[str, str]:
    """The operating system and the machine, as platform.system() and platform.machine()."""
    import platform
    return platform.system(), platform.machine()


def on_recorded_platform() -> bool:
    return this_platform() == RECORDED_PLATFORM


def read_parquet(src: Path | str, columns: list[str] | None = None):
    """A score table, as pd.read_parquet; src is a path or a key of NAMES. On a public
    version a withheld column asked for fails (WithheldColumnError), and the frame returned
    names any withheld column a later step asks of it."""
    import pandas as pd
    from atlas import predictors
    p = path(src) if isinstance(src, str) and src in NAMES else Path(src)
    if not is_public(p):
        return pd.read_parquet(p, columns=columns)
    asked = predictors.restricted_in(columns or [])
    if asked:
        raise WithheldColumnError(asked, p)
    return PublicFrame(pd.read_parquet(p, columns=columns))


@functools.lru_cache(maxsize=None)
def _public_frame():
    import pandas as pd
    from atlas import predictors

    class _PublicFrame(pd.DataFrame):
        """A public score table: asking it for a withheld column names the column."""

        @property
        def _constructor(self):
            return _PublicFrame

        def __getitem__(self, key):
            keys = [key] if isinstance(key, str) else (
                list(key) if isinstance(key, (list, tuple, pd.Index)) else [])
            gone = [k for k in keys if isinstance(k, str) and k in predictors.RESTRICTED_COLUMNS
                    and k not in self.columns]
            if gone:
                raise WithheldColumnError(gone, "the public table")
            return super().__getitem__(key)

    return _PublicFrame


def PublicFrame(df):                                # noqa: N802 (a constructor)
    return _public_frame()(df)
