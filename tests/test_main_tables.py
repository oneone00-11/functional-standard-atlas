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


def test_computed_again_the_same_bytes(tmp_path):
    _tables()
    assert mt.main(["--out", str(tmp_path)]) == 0
    for p in (T1, T2, KEYS, MD):
        assert (tmp_path / p.name).read_bytes() == p.read_bytes(), p.name
