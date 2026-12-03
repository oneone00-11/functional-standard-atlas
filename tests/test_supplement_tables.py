"""The supplementary tables (A5.5, A6.2): the rows of every sheet, a definition for every
column, the workbook beside its text files, the free text in the manuscript's words, S3's
expected correlations; computed again, the tables give the delivered text files byte for
byte and the delivered workbooks cell by cell everywhere, and the workbooks' bytes on the
recorded platform (atlas.paths.RECORDED_PLATFORM; elsewhere their compressed bytes may
differ)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402
from atlas import supplement_tables as st  # noqa: E402
from atlas import verify_public as vp  # noqa: E402

D = paths.path("supplement")
ELSEWHERE = (f"the workbooks are rebuilt byte for byte on the recorded platform "
             f"({' '.join(paths.RECORDED_PLATFORM)}) only, not here "
             f"({' '.join(paths.this_platform())}); their cells are compared everywhere")
ROWS = {1: {"predictors": 23}, 2: {"per_gene": 469, "pooled": 115},
        3: {"regions": 39, "unions": 18}, 4: {"regions": 676, "unions": 340},
        5: {"error_models": 24, "error_scale": 40}, 6: {"validation": 15},
        7: {"control_classes": 12, "lof_level": 77, "canonical_sites": 12},
        8: {"regions": 39, "unions": 18},
        9: {"auroc": 494, "unions": 225, "abnormal_by_region": 59}, 10: {"pairs": 63},
        11: {"by_gene": 188, "pooled": 23},
        12: {"survey": 2803, "audit": 142, "ceilings": 2452, "rank_ceilings": 820, "accounting": 5},
        13: {"definition_change": 49}}


def _delivered() -> Path:
    if not D.is_dir() or not any(D.iterdir()):
        pytest.skip("results/supplement_v6 not built in this checkout")
    return D


@pytest.mark.parametrize("n", sorted(ROWS))
def test_the_rows_of_every_sheet(n):
    import openpyxl
    wb = openpyxl.load_workbook(_delivered() / f"S{n}_Table.xlsx", read_only=True)
    assert wb.sheetnames == ["Description"] + list(ROWS[n])
    for sheet, rows in ROWS[n].items():
        assert wb[sheet].max_row - 1 == rows, (n, sheet)


def test_every_column_has_a_definition_and_every_file_is_small():
    _delivered()
    I = st.Inputs(paths.RESULTS)
    for fn in st.TABLES:
        st.description(fn(I))            # raises on a column without a definition
    assert all(p.stat().st_size <= st.MAX_BYTES for p in D.iterdir())


def test_a_seed_beyond_two_to_the_53_is_kept_as_text():
    import openpyxl
    wb = openpyxl.load_workbook(_delivered() / "S8_Table.xlsx", read_only=True)
    rows = list(wb["regions"].iter_rows(values_only=True))
    i = rows[0].index("seed")
    assert all(isinstance(r[i], str) and r[i].isdigit() for r in rows[1:])


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory) -> Path:
    _delivered()
    out = tmp_path_factory.mktemp("supplement")
    assert st.main(["--out", str(out)]) == 0
    names = sorted(p.name for p in D.iterdir())
    assert len(names) == 40 and names == sorted(p.name for p in out.iterdir())
    return out


def test_computed_again_the_same_text_files(rebuilt):
    names = sorted(p.name for p in D.glob("*.tsv"))
    assert len(names) == 27
    for name in names:
        assert (rebuilt / name).read_bytes() == (D / name).read_bytes(), name


def test_computed_again_the_same_workbook_cells(rebuilt):
    """Everywhere: each workbook's sheets (their names and order), each sheet's rows and
    columns, and every cell, as make verify-public compares a workbook whose bytes differ."""
    names = sorted(p.name for p in D.glob("*.xlsx"))
    assert len(names) == 13
    for name in names:
        r = vp.compare_workbook(D / name, rebuilt / name)
        assert r["status"] in (vp.CELLS_IDENTICAL, vp.CELLS_EQUAL), (name, r)


@pytest.mark.skipif(not paths.on_recorded_platform(), reason=ELSEWHERE)
def test_computed_again_the_same_workbook_bytes_on_the_recorded_platform(rebuilt):
    names = sorted(p.name for p in D.glob("*.xlsx"))
    assert len(names) == 13
    for name in names:
        assert (rebuilt / name).read_bytes() == (D / name).read_bytes(), name


def _tsvs():
    import pandas as pd
    for f in sorted(_delivered().glob("S*_Table*.tsv")):
        yield f, pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)


def _description(n):
    import openpyxl
    wb = openpyxl.load_workbook(_delivered() / f"S{n}_Table.xlsx", read_only=True)
    rows = [r for r in wb["Description"].iter_rows(values_only=True) if r and r[0]]
    i = [k for k, r in enumerate(rows) if list(r[:4]) == st.HEADER][0]
    return {r[0]: r[1] for r in rows[:i]}, [(r[0], r[1], r[3]) for r in rows[i + 1:]]


def test_columns_and_values_carry_the_manuscripts_words():
    from atlas import manuscript_names as mn
    words = {"region": set(mn.VALUES["region"].values()),
             "predictor": set(mn.VALUES["predictor"].values()),
             "predictor_a": set(mn.PREDICTOR.values()), "predictor_b": set(mn.PREDICTOR.values()),
             "gene_group": {"atlas", "additional"}, "error_model": {"neutral-variant", "deposited-error"},
             "platform": {"stability platform", "other"}}
    for f, t in _tsvs():
        for c in t.columns:
            assert not re.search(r"_v\d|_own|realisation", c), (f.name, c)
            assert c not in ("model", "model_a", "model_b"), (f.name, c)
            assert c != "stratum" or f.name == "S12_Table_audit.tsv", (f.name, c)
            if c in words:
                assert set(t[c]) - {""} <= words[c], (f.name, c, sorted(set(t[c]) - words[c])[:3])
        if "group" in t.columns:
            assert set(t["group"]) == {"human", "other natural targets", "stability platform"}, f.name


def test_the_description_names_each_renamed_columns_source():
    _, cols = _description(3)
    origin = {c: o for _, c, o in cols}
    assert origin["region"] == "stratum" and origin["gene_group"] == "group"
    assert origin["ceiling_deposited"] == "ceiling_own" and origin["ceiling_variance"] == "ceiling_v2"
    assert not origin["gene"]
    _, cols = _description(12)
    origin = {(sh, c): o for sh, c, o in cols}
    assert origin[("rank_ceilings", "floor_rank")] == "floor_own"
    assert origin[("ceilings", "group")] == "stratum" and not origin[("audit", "stratum")]


def test_s1_names_the_predictors_as_the_manuscript_and_keeps_their_pipeline_ids():
    from atlas.manuscript_names import PREDICTOR
    from atlas.predictors import PREDICTORS
    t = dict(_tsvs())[_delivered() / "S1_Table.tsv"]
    assert list(t.columns[:2]) == ["predictor", "pipeline_id"]
    assert sorted(t["pipeline_id"]) == sorted(PREDICTORS)
    assert list(t["predictor"]) == [PREDICTOR[i] for i in t["pipeline_id"]]


def test_s12_accounting_is_the_three_stages_by_group():
    t = dict(_tsvs())[_delivered() / "S12_Table_accounting.tsv"].set_index("stage")
    cols = ["human", "other_natural_targets", "stability_platform", "total"]
    assert [list(t.loc[s, cols]) for s in ("Published", "With error information", "With a usable ceiling")] == [
        ["1020", "160", "1623", "2803"], ["767", "77", "1608", "2452"], ["690", "50", "80", "820"]]
    assert t.at["Published, a human target in any group", "total"] == "1281"
    assert t.at["Of these, with error information", "total"] == "1027"


def test_s14_is_gone_and_the_unions_sit_apart():
    assert [fn.__name__ for fn in st.TABLES] == [f"s{n}" for n in range(1, 14)]
    assert not list(_delivered().glob("S14_*"))
    top3, _ = _description(3)
    assert "TP53" not in top3["Rows"] and "the 9 genes with error information" in top3["Rows"]
    top9, _ = _description(9)
    assert "the additional genes" in top9["Rows"] and "external" not in top9["Rows"]



def test_free_text_carries_the_manuscripts_words():
    """The pipeline's words are reworded in free text (atlas.manuscript_names.TEXT): no
    deposit as a noun, no core or external genes, no cell for a set, no prediction or module
    name; S12's evidence, which quotes its sources, is the output's own."""
    import pandas as pd
    t = dict(_tsvs())
    d = _delivered()
    noun = r"\bthe deposit\b|\bdeposit's|\bdeposits'|per deposit\b|\bThe deposit\b"
    for f, c in (("S6_Table.tsv", "note"), ("S12_Table_audit.tsv", "note"), ("S12_Table_ceilings.tsv", "note")):
        assert not t[d / f][c].str.contains(noun).any(), (f, c)
    s1 = t[d / "S1_Table.tsv"]
    # the nine predictors that scored the additional genes on another day than the atlas genes
    assert s1["accessed"].str.contains("additional genes").sum() == 9
    assert not s1["accessed"].str.contains("external").any()
    assert s1["possible_mave_sge_overlap"].str.contains("BRCA1 and RAD51C are atlas genes").sum() == 1
    assert not t[d / "S5_Table_error_models.tsv"]["kind"].str.contains("cell").any()
    s6 = t[d / "S6_Table.tsv"]
    assert not s6["note"].str.contains(r"\b(?:own|per_variant|neutral): ").any()
    assert not s6["neutral_source"].str.contains(r"atlas\.").any()
    assert not t[d / "S12_Table_survey.tsv"]["platform_basis"].str.contains("seed").any()
    audit = t[d / "S12_Table_audit.tsv"]
    src = pd.read_csv(paths.path("mavedb_survey_reaudit"), sep="\t", dtype=str, keep_default_na=False)
    assert list(audit["evidence"]) == list(src.set_index("urn").loc[audit["urn"], "evidence"])


def test_s3_gives_the_expected_correlation_of_two_measurements():
    """S3's rank_reliability columns follow their ceilings and are the layer tables'
    expected Spearman correlations between two measurements; the ceiling is their square
    root, 0 where they are negative."""
    import math
    t = dict(_tsvs())
    for sheet in ("regions", "unions"):
        s3 = t[_delivered() / f"S3_Table_{sheet}.tsv"]
        cols = list(s3.columns)
        assert cols[cols.index("ceiling_neutral") + 1] == "rank_reliability_neutral"
        assert cols[cols.index("ceiling_deposited") + 1] == "rank_reliability_deposited"
        for r in s3.itertuples(index=False):
            for m, c in (("rank_reliability_neutral", "ceiling_neutral"),
                         ("rank_reliability_deposited", "ceiling_deposited")):
                assert math.sqrt(max(float(getattr(r, m)), 0.0)) == float(getattr(r, c)), (r.gene, r.region)
    _, cols = _description(3)
    origin = {c: o for _, c, o in cols}
    assert origin["rank_reliability_deposited"] == "rank_reliability_own"
    assert not origin["rank_reliability_neutral"]


def test_the_names_row_says_free_text_was_worded_where_it_was():
    """S1, S5, S6 and S12, whose free text carried terms of the pipeline, say so in the
    Description's Names row; the other tables do not."""
    for n in range(1, 14):
        top, _ = _description(n)
        assert top["Names"].startswith("Columns and values carry the manuscript's words"), n
        assert (st.FREE_TEXT in top["Names"]) == (n in (1, 5, 6, 12)), n
