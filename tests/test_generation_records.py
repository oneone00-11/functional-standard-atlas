"""The records the current generation writes name no home directory (G15).

A provenance or summary JSON of this generation may name a file, an interpreter or an
environment, but under the home directory only as ``~``: the records ship with the
results, and an absolute home path carries the machine's account name. Files written
before this generation, and caches, are not checked here."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402

# the JSON records written by this generation (atlas.paths), and the MaveDB build record
CURRENT_JSON = ["score_matrix_provenance", "assay_aux_provenance",
                "external_scores_provenance", "reliability_summary",
                "external_reliability_summary", "matched_ceilings_summary",
                "robustness_summary",
                "rna_readout_summary", "clinical_evidence_summary",
                "mavedb_survey_reaudit_summary",
                # A4b
                "rank_ceiling_selftest_summary", "external_coding_consequence_provenance",
                "error_models_summary", "rank_ceiling_validation_summary",
                # A4c
                "rank_ceiling_sensitivity_summary", "mavedb_rank_ceilings_summary",
                "deposit_call_auroc_summary",
                # A5
                "manuscript_summaries_summary",
                # A6 part two (B)
                "additional_measurements_provenance", "score_matrix_public_record",
                "external_scores_public_record"]
HOME_PATH = re.compile(r"(/Users/|/home/|[A-Za-z]:\\\\Users\\\\)[^/\\\\\"\s]+")


def test_the_list_covers_every_json_name_of_this_generation():
    json_keys = {k for k, n in paths.NAMES.items() if n.endswith(".json")}
    earlier = {"alphagenome_official_provenance", "alphagenome_atlas_provenance",
               "clinvar_status_provenance"}
    assert json_keys - earlier == set(CURRENT_JSON)


# kept in results/_previous/ (no release ships it); the test reads it there
PREVIOUS = {"clinical_evidence_summary"}


@pytest.mark.parametrize("key", CURRENT_JSON)
def test_no_home_directory_in_the_records(key):
    p = paths.RESULTS / "_previous" / paths.name(key) if key in PREVIOUS else paths.path(key)
    if not p.exists():
        where = "results/_previous/, which no release ships" if key in PREVIOUS else "this checkout"
        pytest.skip(f"{p.name} not in {where}")
    text = p.read_text(encoding="utf-8")
    assert str(Path.home()) not in text, f"{p.name} names the home directory"
    hit = HOME_PATH.search(text)
    assert hit is None, f"{p.name} holds an absolute home path ({hit.group(1)}...)"
