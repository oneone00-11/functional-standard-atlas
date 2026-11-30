"""The two main tables (A5.4): their shape, cells the manuscript also prints, and the
tables computed again give the delivered bytes."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import main_tables as mt  # noqa: E402
from atlas import paths  # noqa: E402

T1, T2, KEYS, MD = (paths.path(k) for k in ("table1", "table2", "table2_keys", "tables_preview"))
KEYS1 = paths.path("table1_keys")


def _tables():
    if not (T1.exists() and T2.exists()):
        pytest.skip("the main tables are not built in this checkout")
    return (pd.read_csv(T1, sep="\t", dtype=str, keep_default_na=False).set_index("Gene"),
            pd.read_csv(T2, sep="\t", dtype=str, keep_default_na=False).set_index("Region"))


def test_table1():
    t1, _ = _tables()
    assert list(t1.index) == mt.GENES and len(t1.columns) == 13
    assert t1.at["BAP1", "Error information"] == "Standard errors, checked against the deposited test statistic"
    assert t1.at["RAD51C", "Error information"] == "Standard errors not on the scale of the score"
    assert t1.at["BRCA2", "Error information"] == "None"
    assert t1.at["CTCF", "Coding and UTR"] == "4,692" and t1.at["XRCC2", "±1–2 bp"] == "24"
    assert t1.at["SBDS", "Transcript"] == "ENST00000246868.7"
    assert t1.at["RAD51C", "Functional calls"] == "Deposited class fast depleted or slow depleted"
    assert t1.at["BAP1", "Functional calls"] == "False discovery rate below 0.01 and log fold change below 0"
    assert (t1.loc[mt.ATLAS_GENES, "Predictors"] == "23").all()
    assert (t1.loc[mt.ADDITIONAL_GENES, "Predictors"] == "13").all()
    assert (t1.loc[mt.ADDITIONAL_GENES, "Note"] == mt.CODING_NOTE).all()
    # the references by identifier: PALB2, CTCF and SFPQ in one preprint, RAD51D and XRCC2 in
    # another, SBDS's score set cited itself
    assert list(t1.loc[["PALB2", "CTCF", "SFPQ", "SBDS", "BRCA1", "RAD51D", "XRCC2"], "Reference"]) == [
        "doi:10.64898/2026.02.14.705848"] * 3 + ["urn:mavedb:00001284-a-1",
        "doi:10.1038/s41586-018-0461-z"] + ["doi:10.64898/2026.06.12.731983"] * 2
    assert t1["Reference"].str.match(r"^(doi:10\.\d{4,9}/\S+|urn:mavedb:\S+)$").all()


def test_table2():
    _, t2 = _tables()
    assert list(t2.index) == [mt.REGION_LABEL[r] for r in mt.REGIONS]
    assert t2.at["3–10 bp", "Ceiling, median (range)"] == "0.67 (0.47–0.76)"
    assert t2.at["3–10 bp", "Variance-scale ceiling, median (range)"] == "0.93 (0.88–0.99)"
    assert t2.at["Coding and UTR", "Variance-scale ceiling, median (range)"] == "0.95 (0.89–0.99)"
    assert t2.at["±1–2 bp", "Ceiling, median (range)"] == "Outside the model's range"
    assert t2.at["±1–2 bp", "Genes with an estimable ceiling"] == "—"
    assert t2.at[">50 bp", "Genes with an estimable ceiling"] == "0"
    assert t2.at[">50 bp", "Ceiling, median (range)"] == "—"
    assert t2.at["11–50 bp", "AUROC, median (genes): Pangolin"] == "0.78 (7)"
    assert t2.at["Coding and UTR", "AUROC, median (genes): SpliceAI"] == "—"
    assert t2.at["Coding and UTR", "ρ / ceiling, median (genes): 1"] == "BayesDel 0.58 (4)"


# Table 2 as the review set it (the second A5 supplement, section 5)
REVIEWED = [
    ["Coding and UTR", "9", "9", "0.63 (0.51–0.76)", "0.95 (0.89–0.99)", "BayesDel 0.58 (4)",
     "CADD 0.57 (4)", "AlphaMissense 0.54 (4)", "—", "—", "—"],
    ["±1–2 bp", "8", "—", "Outside the model's range", "0.84 (0.45–0.99)", "—", "—", "—",
     "0.55 (3)", "0.51 (3)", "0.56 (3)"],
    ["3–10 bp", "9", "8", "0.67 (0.47–0.76)", "0.93 (0.88–0.99)", "SpliceAI 0.46 (8)",
     "Pangolin 0.58 (8)", "AlphaGenome 0.57 (8)", "0.87 (8)", "0.88 (8)", "0.89 (8)"],
    ["11–50 bp", "9", "3", "0.47 (0.45–0.52)", "0.81 (0.25–0.97)", "SpliceAI 0.13 (3)",
     "Pangolin 0.49 (3)", "AlphaGenome 0.27 (3)", "0.76 (7)", "0.78 (7)", "0.78 (7)"],
    [">50 bp", "4", "0", "—", "0.00 (0.00–0.22)", "—", "—", "—", "—", "—", "—"],
]


def test_table2_is_the_reviewed_table():
    _, t2 = _tables()
    assert [[r] + list(t2.loc[r]) for r in t2.index] == REVIEWED


def test_every_cell_of_table2_is_the_text_of_named_rows():
    """table2_v6_keys.tsv names the rows of manuscript_summaries_v1 behind every cell: each
    number of a cell is one of their texts, each text is in the cell, and every row named
    carries the section table_2."""
    import re
    _, t2 = _tables()
    if not KEYS.exists():
        pytest.skip(f"{KEYS.name} not built in this checkout")
    keys = pd.read_csv(KEYS, sep="\t", dtype=str, keep_default_na=False)
    s = pd.read_csv(paths.path("manuscript_summaries"), sep="\t", dtype=str,
                    keep_default_na=False).set_index("key")
    assert len(keys) == t2.size == 50
    for k in keys.itertuples():
        cell = t2.at[k.Region, k.Column]
        assert cell == k.Cell, (k.Region, k.Column)
        named = k.Keys.split("; ") if k.Keys else []
        texts = [s.at[x, "text"] for x in named]
        assert all("table_2" in s.at[x, "section"].split("; ") for x in named), named
        assert all(t in cell for t in texts), (cell, texts)
        assert all(n in texts for n in re.findall(r"\d[\d,]*(?:\.\d+)?", cell)), (cell, texts)
        assert (cell == mt.DASH) == (not named), cell


def test_computed_again_the_same_bytes(tmp_path):
    _tables()
    if not paths.built():
        pytest.skip("the pipeline's outputs are not in this checkout (results/ holds the tracked files only)")
    assert mt.main(["--out", str(tmp_path)]) == 0
    for p in (T1, T2, KEYS, KEYS1, MD):
        assert (tmp_path / p.name).read_bytes() == p.read_bytes(), p.name


def test_every_count_of_table1_is_the_text_of_its_row():
    """table1_v6_keys.tsv names the row behind each of Table 1's counts (the SNVs of each
    region, the predictors); its cell is the row's text and the table's cell."""
    if not (KEYS1.exists() and T1.exists()):
        pytest.skip(f"{KEYS1.name} not built in this checkout")
    k = pd.read_csv(KEYS1, sep="\t", dtype=str, keep_default_na=False)
    s = pd.read_csv(paths.path("manuscript_summaries"), sep="\t", dtype=str,
                    keep_default_na=False).set_index("key")
    t1, _ = _tables()
    assert len(k) == t1.shape[0] * (t1.shape[1] + 1)
    keyed = k[k["Keys"] != ""]
    assert len(keyed) == 12 * 6
    for r in keyed.itertuples(index=False):
        assert r.Cell == s.at[r.Keys, "text"] == t1.at[r.Gene, r.Column], (r.Gene, r.Column)
