"""The manuscript's words for the pipeline's names (atlas.manuscript_names): one mapping,
complete, in the manuscript's words, and the one every layer that shows names reads."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import manuscript_names as mn  # noqa: E402
from atlas import paths  # noqa: E402
from atlas.predictors import PREDICTORS  # noqa: E402


def test_every_predictor_has_the_manuscripts_name():
    assert sorted(mn.PREDICTOR) == sorted(PREDICTORS)
    assert mn.PREDICTOR["avi"] == "AlphaGenome Atlas, variant impact score"
    assert mn.PREDICTOR["avi_splice_site_usage"] == "AlphaGenome Atlas, splice-site usage"
    assert mn.PREDICTOR["gnomad_af_popmax"] == "gnomAD allele frequency, population maximum"
    assert mn.PREDICTOR["evo2"] == "Evo 2" and mn.PREDICTOR["phylop100way"] == "phyloP"
    assert mn.PREDICTOR["bayesdel_addaf"] == "BayesDel" and mn.PREDICTOR["esm1b"] == "ESM-1b"
    # the figures' short labels differ only for the four scores of AlphaGenome Atlas
    assert mn.PREDICTOR_SHORT["avi"] == "AlphaGenome Atlas"
    assert {k for k in mn.PREDICTOR if mn.PREDICTOR[k] != mn.PREDICTOR_SHORT[k]} == {
        "avi", "avi_splice_sites", "avi_splice_site_usage", "avi_splice_junctions"}


def test_regions_unions_models_and_groups():
    assert list(mn.REGION) == ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50",
                               "splice_deep"]
    assert list(mn.REGION.values()) == ["Coding and UTR", "±1–2 bp", "3–10 bp", "11–50 bp", ">50 bp"]
    assert mn.UNION == {"splice_region": "All intronic", "all": "All SNVs"}
    assert mn.ERROR_MODEL == {"neutral": "neutral-variant", "own": "deposited-error"}
    assert mn.GENE_GROUP == {"core": "atlas", "external": "additional"}
    assert mn.MAVEDB_GROUP == {"human": "human", "other_natural": "other natural targets",
                               "designed_stability": "stability platform"}
    assert mn.MAVEDB_GROUP_LABEL["human"] == "Human score sets"


def test_a_renamed_column_carries_no_version_and_no_pipeline_noun():
    assert mn.COLUMN["stratum"] == "region" and mn.COLUMN["model"] == "predictor"
    assert mn.COLUMN["realisation_own"] == "rho_over_ceiling_deposited"
    assert mn.COLUMN["ceiling_v2"] == "ceiling_variance"
    for old, new in mn.COLUMN.items():
        assert not re.search(r"_v\d|own|realisation|core|external|\bdeposit\b", new), (old, new)
    # every value of a renamed column has its words
    assert set(mn.VALUES["region"]) == set(mn.REGION) | set(mn.UNION) | {"gene", "deposit"}
    assert set(mn.VALUES["predictor"]) == set(PREDICTORS) | {"(assay itself)"}


def test_every_resource_name_has_its_predictor_column():
    p = paths.path("predictor_resources")
    if not p.exists():
        pytest.skip(f"{p.name} not built in this checkout")
    names = pd.read_csv(p, sep="\t")["predictor"]
    assert sorted(names.map(mn.RESOURCE_ID)) == sorted(PREDICTORS)


def test_the_call_rules_in_words():
    assert (mn.call_rule("deposit processed_BH_FDR_continuous < 0.01 and processed_LFC_continuous < 0")
            == "False discovery rate below 0.01 and log fold change below 0")
    assert mn.call_rule("assay_aux label_abnormal > 0.5") == "Probability of abnormal function above 0.5"
    assert (mn.call_rule("assay_aux label_class fast depleted or slow depleted")
            == "Deposited class fast depleted or slow depleted")
    with pytest.raises(ValueError):
        mn.call_rule("a rule without words")


def test_every_layer_reads_its_names_from_here():
    for rel in ("figures/v6/style.py", "figures/v6/fig6_mavedb.py", "src/atlas/main_tables.py",
                "src/atlas/manuscript_summaries.py", "src/atlas/supplement_tables.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "atlas.manuscript_names" in src, rel
        assert '"pangolin_score": "Pangolin"' not in src, rel       # no copy of its own


def test_the_free_texts_words():
    """TEXT rewords phrases of free text: never S12's evidence (a quotation), each phrase
    changed, and no new phrase carrying a pipeline word."""
    assert "evidence" not in mn.TEXT
    for col, pairs in mn.TEXT.items():
        for old, new in pairs:
            assert old != new, (col, old)
            assert not re.search(r"\bdeposits?\b|\bdeposit's|\bcore\b|\bexternal\b|\bcells?\b"
                                 r"|\bown:|\bseed\b|atlas\.[a-z]", new), (col, new)
    assert ("external genes", "additional genes") in mn.TEXT["accessed"]
