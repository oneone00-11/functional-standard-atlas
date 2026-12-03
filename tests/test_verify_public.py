"""make verify-public (atlas.verify_public): the comparison of a table's rows by predictor,
the predictor lists without the withheld predictors, and the comparison by content of an
output whose bytes differ (tables, JSON records, workbooks; image files not compared; --bytes
strict). The analyses themselves run where only the public score tables are (an extracted
release archive); here, synthetic files."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import verify_public as vp  # noqa: E402


def _tsv(p: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def test_the_rows_of_the_other_predictors_are_compared_and_the_withheld_counted(tmp_path):
    rows = [{"model": m, "gene": "G", "rho": r} for m, r in
            (("cadd", 0.1), ("alphagenome", 0.2), ("avi", 0.3), ("spliceai_ds", 0.4))]
    d = _tsv(tmp_path / "d.tsv", rows)
    g = _tsv(tmp_path / "g.tsv", [rows[0], rows[3]])
    r = vp.compare_rows(d, g)
    assert (r["compared"], r["identical"], r["not_recomputed"]) == (2, 2, 2)
    bad = dict(rows[3], rho=0.5)
    r = vp.compare_rows(d, _tsv(tmp_path / "b.tsv", [rows[0], bad]))
    assert r["identical"] == 1 and r["differing"] == [{"model": "spliceai_ds", "gene": "G"}]


def test_a_pair_with_a_withheld_predictor_is_not_recomputed(tmp_path):
    rows = [{"model_a": a, "model_b": b, "stratum": "s", "delta": x} for a, b, x in
            (("spliceai_ds", "pangolin_score", 0.1), ("alphagenome", "spliceai_ds", 0.2))]
    d = _tsv(tmp_path / "d.tsv", rows)
    r = vp.compare_rows(d, _tsv(tmp_path / "g.tsv", rows[:1]))
    assert (r["compared"], r["identical"], r["not_recomputed"]) == (1, 1, 1)


def test_the_lists_lose_the_withheld_predictors_only():
    code = ("from atlas import verify_public as v, predictors as p; n = len(p.PREDICTORS); "
            "v._without_withheld(); "
            "assert not set(p.PREDICTORS) & set(p.RESTRICTED_PREDICTORS); "
            "assert len(p.PREDICTORS) == n - 5 and 'cadd' in p.EXTERNAL and 'avi' not in p.EXTERNAL; "
            "assert p.GROUPS['splice_family'] is p.SPLICE_FAMILY and 'alphagenome' not in p.SPLICE_FAMILY")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert r.returncode == 0, r.stderr[-500:]


def test_the_paired_comparisons_draw_as_in_the_full_run(tmp_path, monkeypatch):
    """robustness.head_to_head draws every pair's bootstrap from one generator; without the
    withheld column, the replay leaves the other pairs' rows as the full run wrote them."""
    import numpy as np

    from atlas import robustness as rob
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(5)]
    n = 40 * len(genes)
    full = pd.DataFrame({"gene": np.repeat(genes, 40), "hgvs_c": [f"c.{i + 1}A>G" for i in range(n)],
                         "functional_pathogenicity": rng.normal(size=n)})
    for m in ("alphagenome", "cadd", "evo2", "gpn_msa"):
        full[m] = full["functional_pathogenicity"] * rng.uniform(0.2, 1.0) + rng.normal(size=n)
    monkeypatch.setattr(rob, "HEAD_TO_HEAD", [("alphagenome", "cadd", "all"), ("evo2", "cadd", "all"),
                                              ("alphagenome", "evo2", "all"), ("evo2", "gpn_msa", "all")])
    monkeypatch.setattr(rob, "head_to_head", rob.head_to_head)
    delivered = rob.head_to_head(full, n_boot=60)
    delivered.to_csv(tmp_path / "h.tsv", sep="\t", index=False)
    vp.replay_head_to_head(rob, tmp_path / "h.tsv")
    got = rob.head_to_head(full.drop(columns="alphagenome"), n_boot=60)
    keep = ~delivered["model_a"].eq("alphagenome")
    pd.testing.assert_frame_equal(got, delivered[keep].reset_index(drop=True))
    assert len(rob.HEAD_TO_HEAD) == 4


def test_a_delivered_table_without_the_withheld_rows_keeps_every_value(tmp_path):
    """The copy that matched_ceilings' own checks read here: the other predictors' rows, every
    float bit for bit (17 significant digits, tiny, huge, empty)."""
    import numpy as np
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(size=6), [1e-300, 1.7976931348623157e308, np.nan]])
    t = pd.DataFrame({"gene": [f"G{i}" for i in range(9)],
                      "model": ["cadd", "alphagenome", "avi", "evo2", "cadd", "spliceai_ds",
                                "avi_splice_sites", "gpn_msa", "cadd"],
                      "rho": x, "n": range(9), "estimable": [True, False] * 4 + [True]})
    src = tmp_path / "d" / "t.tsv"
    src.parent.mkdir()
    t.to_csv(src, sep="\t", index=False)
    out = vp.without_withheld_rows(src, tmp_path)
    back = pd.read_csv(out, sep="\t", float_precision="round_trip")
    want = pd.read_csv(src, sep="\t", float_precision="round_trip")
    want = want[~want["model"].isin(["alphagenome", "avi", "avi_splice_sites"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(back, want, check_exact=True)
    assert len(back) == 6


def test_a_layer_selects_its_analyses():
    names = lambda only: [m for m, _, _ in vp.selected(only)]  # noqa: E731
    assert names(["manuscript"]) == ["manuscript_summaries", "main_tables", "figures",
                                     "supplement_tables"]
    assert names(["robustness", "manuscript"])[-1] == "robustness"
    assert len(names(None)) == len(vp.RUNS)
    assert "mavedb_estimator_comparison" in vp.NETWORK


# --------------------------------------------------------------------------------------
# an output whose bytes differ: compared by its content
# --------------------------------------------------------------------------------------
def test_numbers_within_the_tolerance_are_equal_and_beyond_it_differ(tmp_path):
    rho = 0.123456789012345
    d = _tsv(tmp_path / "d.tsv", [{"gene": "G", "rho": rho, "zero": 0.0, "n": 5}])
    near = _tsv(tmp_path / "near.tsv", [{"gene": "G", "rho": rho * (1 + 3e-14), "zero": 1e-13, "n": 5}])
    r = vp.compare_file(d, near, "ceilings")
    assert r["status"] == vp.EQUAL == "equal to 1e-9"
    assert 0 < r["max_rel_diff"] <= vp.REL_TOL and r["cells_equal_not_same"] == 2
    far = _tsv(tmp_path / "far.tsv", [{"gene": "G", "rho": rho * (1 + 1e-7), "zero": 0.0, "n": 5}])
    tiny = _tsv(tmp_path / "tiny.tsv", [{"gene": "G", "rho": rho, "zero": 1e-11, "n": 5}])
    for got in (far, tiny):
        r = vp.compare_file(d, got, "ceilings")
        assert r["status"] == vp.DIFFERS and r["max_rel_diff"] > vp.REL_TOL, got.name
    # two integers only where they are the same (a count, a seed beyond two to the 53)
    assert vp.compare_cell("5", "6")[0] == vp.compare_cell(
        "12345678901234567890", "12345678901234567891")[0] == "differs"
    assert vp.compare_cell("7", "7.0")[0] == "equal"


def test_a_cell_that_is_not_a_number_must_be_the_same(tmp_path):
    d = _tsv(tmp_path / "d.tsv", [{"gene": "BRCA1", "rho": 0.5}, {"gene": "BRCA2", "rho": 0.25}])
    g = _tsv(tmp_path / "g.tsv", [{"gene": "BRCA1", "rho": 0.5}, {"gene": "PALB2", "rho": 0.25}])
    r = vp.compare_file(d, g, "ceilings")
    assert r["status"] == vp.DIFFERS and r["first_cells_that_differ"] == ["row 2, gene"]
    assert r["identical"] == 1
    a = {"x": 0.1, "s": "a", "l": [1, 2.5], "b": True}
    files = {k: tmp_path / f"{k}.json" for k in ("a", "near", "text", "key", "length", "bool")}
    for k, v in (("a", a), ("near", {**a, "x": 0.1 * (1 + 1e-13)}), ("text", {**a, "s": "b"}),
                 ("key", {**a, "y": 1}), ("length", {**a, "l": [1]}), ("bool", {**a, "b": 1})):
        files[k].write_text(json.dumps(v))
    assert vp.compare_file(files["a"], files["near"], "ceilings")["status"] == vp.EQUAL
    for k in ("text", "key", "length", "bool"):
        assert vp.compare_file(files["a"], files[k], "ceilings")["status"] == vp.DIFFERS, k


def _book(p: Path, sheets: dict) -> Path:
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(p)
    return p


def _stored(src: Path, dst: Path) -> Path:
    """The same workbook, its parts stored instead of compressed: other bytes, the same cells."""
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as w:
        for i in z.infolist():
            w.writestr(i.filename, z.read(i.filename))
    return dst


def test_a_workbook_is_compared_by_its_sheets_rows_and_cells(tmp_path):
    base = {"Description": [["Rows", "two"]], "t": [["gene", "rho"], ["G", 0.25], ["H", 0.5]]}
    d = _book(tmp_path / "d.xlsx", base)
    same = _stored(d, tmp_path / "same.xlsx")
    assert same.read_bytes() != d.read_bytes()
    assert vp.compare_file(d, same, "manuscript")["status"] == vp.CELLS_IDENTICAL
    near = _book(tmp_path / "near.xlsx", {**base, "t": [["gene", "rho"], ["G", 0.25 * (1 + 1e-14)], ["H", 0.5]]})
    assert vp.compare_file(d, near, "manuscript")["status"] == vp.CELLS_EQUAL == "cells equal to 1e-9"
    more = _book(tmp_path / "more.xlsx", {**base, "u": [["a"]]})
    less = _book(tmp_path / "less.xlsx", {**base, "t": base["t"][:2]})
    text = _book(tmp_path / "text.xlsx", {**base, "t": [["gene", "rho"], ["G", 0.25], ["K", 0.5]]})
    for got in (more, less, text):
        assert vp.compare_file(d, got, "manuscript")["status"] == vp.DIFFERS, got.name


def test_an_image_whose_bytes_differ_is_not_compared(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"\x89PNG one")
    b.write_bytes(b"\x89PNG two")
    assert vp.compare_file(a, b, "manuscript") == {"status": vp.IMAGE, "max_rel_diff": None}
    b.write_bytes(a.read_bytes())
    assert vp.compare_file(a, b, "manuscript")["status"] == vp.IDENTICAL


def test_the_other_predictors_rows_are_compared_by_value_where_their_text_differs(tmp_path):
    rows = [{"model": "cadd", "gene": "G", "rho": 0.1}, {"model": "alphagenome", "gene": "G", "rho": 0.2}]
    d = _tsv(tmp_path / "d.tsv", rows)
    near = _tsv(tmp_path / "near.tsv", [dict(rows[0], rho=0.1 * (1 + 1e-13))])
    r = vp.compare_file(d, near, "predictors")
    assert r["status"] == vp.ROWS_EQUAL and (r["compared"], r["identical"], r["not_recomputed"]) == (1, 0, 1)
    same = _tsv(tmp_path / "same.tsv", rows[:1])
    assert vp.compare_file(d, same, "predictors")["status"] == vp.ROWS_IDENTICAL
    far = _tsv(tmp_path / "far.tsv", [dict(rows[0], rho=0.11)])
    assert vp.compare_file(d, far, "predictors")["status"] == vp.DIFFERS


def test_with_bytes_only_identical_and_the_two_states_by_design_pass():
    every = list(vp.STATES)
    report = {"runs": [{"module": "m", "exit": 0, "outputs": {
        f"o{i}": {"status": s, "max_rel_diff": 1e-14 if s == vp.EQUAL else 0.0}
        for i, s in enumerate(every)}}]}
    assert vp.failed(report) == [f"m: o{every.index(vp.DIFFERS)} ({vp.DIFFERS})"]
    strict = [x.split(" (")[1][:-1] for x in vp.failed(report, strict=True)]
    assert strict == [s for s in every if s not in (vp.IDENTICAL, vp.ROWS_IDENTICAL, vp.SUMMARY)]
    assert vp.IMAGE in strict and vp.CELLS_IDENTICAL in strict and vp.EQUAL in strict
    line = vp.summary_line(report)
    assert line.startswith(f"{len(every)} outputs: identical 1, equal to 1e-9 1, ")
    assert line.endswith("largest relative difference 1e-14")
    report["runs"][0]["exit"] = 2
    assert vp.failed(report)[0] == "m: exit 2"
