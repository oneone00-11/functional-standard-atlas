"""The supplementary tables (A5.5): the rows of every sheet, a definition for every column,
the workbook beside its text files, and the tables computed again give the delivered
bytes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402
from atlas import supplement_tables as st  # noqa: E402

D = paths.path("supplement")
ROWS = {1: {"predictors": 23}, 2: {"per_gene": 469, "pooled": 115},
        3: {"regions": 39, "unions": 18}, 4: {"regions": 676, "unions": 340},
        5: {"error_models": 24, "error_scale": 40}, 6: {"validation": 15},
        7: {"control_classes": 12, "lof_level": 77, "canonical_sites": 12},
        8: {"regions": 39, "unions all, all intronic": 18},
        9: {"auroc": 719, "abnormal_by_region": 59}, 10: {"pairs": 63},
        11: {"by_gene": 188, "pooled": 23},
        12: {"survey": 2803, "audit": 142, "ceilings": 2452, "rank_ceilings": 820, "accounting": 9},
        13: {"definition_change": 49}, 14: {"experiments": 19, "summary": 29}}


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


def test_computed_again_the_same_bytes(tmp_path):
    _delivered()
    assert st.main(["--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in D.iterdir())
    assert len(names) == 42 and names == sorted(p.name for p in tmp_path.iterdir())
    for name in names:
        assert (tmp_path / name).read_bytes() == (D / name).read_bytes(), name
