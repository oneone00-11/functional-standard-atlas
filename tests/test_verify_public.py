"""make verify-public (atlas.verify_public): the comparison of a table's rows by predictor,
and the predictor lists without the withheld predictors. The analyses themselves run where
only the public score tables are (an extracted release archive); here, synthetic tables."""
from __future__ import annotations

import os
import subprocess
import sys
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
