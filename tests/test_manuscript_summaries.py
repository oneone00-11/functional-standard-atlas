"""The manuscript's derived quantities (A5.1): rows sampled from every section, their values
and texts written out here; the text rule; the bound statements; the constants; and the
module computed again gives the delivered bytes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import manuscript_summaries as ms  # noqa: E402
from atlas import paths  # noqa: E402

TSV = paths.path("manuscript_summaries")
JSON = paths.path("manuscript_summaries_summary")
MINUS = "−"

# key, value, text: at least two per section of the manuscript
SAMPLES = {
    "abstract": [("ceiling.coding_and_3_10.min", 0.4692544421520265, "0.47"),
                 ("variance.coding_and_3_10.max", 0.9922019816746012, "0.99"),
                 ("mavedb.rank.human.rank_below_0_90", 0.7949479940564635, "79%")],
    "author_summary": [("atlas.genes_error_information", 9, "9"),
                       ("share.splice_3_10.splice3_medians.max", 0.5761381214907636, "about half")],
    "results_1": [("atlas.variants_core", 64178, "64,178"), ("atlas.snvs_external", 5095, "5,095"),
                  ("atlas.predictors_external", 13, "13")],
    "results_2": [("rho.pooled.splice3.splice_3_10.min", 0.4444210693200453, "0.44"),
                  ("rho.pooled.splice3.splice_11_50.max", 0.17455504475051925, "0.17")],
    "results_3": [("selftest.no_effect.estimate_mean.max", 0.21551836862661997, "0.22"),
                  ("validation.replicate.diff_min", -0.06155736497513675, MINUS + "0.06"),
                  ("error_scale.bin1.max", 2.4535743497326408, "2.45")],
    "results_4": [("ceiling.coding_or_utr.median", 0.6311921696136924, "0.63"),
                  ("ceiling.splice_11_50.estimable", 3, "3"),
                  ("sensitivity.threshold.max_abs", 0.08741872368668119, "0.09"),
                  ("variance.splice_3_10.median", 0.934965644559699, "0.93")],
    "results_5": [("share.splice_3_10.spliceai_ds.median", 0.46136888351485184, "0.46"),
                  ("auroc.splice_11_50.medians.max", 0.7763842104417584, "0.78")],
    "results_6": [("canonical.rho.min", -0.4246191660236074, MINUS + "0.42"),
                  ("controls.spread_ratio.max", 9.753588958592527, "9.8"),
                  ("canonical.lof_share.max", 0.9747899159663865, "97%")],
    "results_7": [("pairs.splice3.splice_3_10.max_abs_delta", 0.01599173268514642, "0.016"),
                  ("pairs.splice7.ci_excludes_0", 14, "14")],
    "results_8": [("mavedb.audit.implied", 2436.8, "2,437"),
                  ("mavedb.rank.sge.rank_max", 0.8145261805377755, "0.81"),
                  ("mavedb.rank.human.variance_median", 0.8951012699391547, "0.90"),
                  ("mavedb.published.designed_stability", 1623, "1,623"),
                  ("mavedb.published.designed_stability_share", 0.5790224759186586, "more than half"),
                  ("mavedb.published.human", 1020, "1,020"),
                  ("mavedb.ceilings.candidates.human_share", 0.7519607843137255, "75%")],
    "discussion": [("ceiling.coding_and_3_10.max_about", 0.7631152009897525, "0.8"),
                   ("mavedb.rank.human.rank_lower", 584, "most")],
    "methods": [("error_models.neutral_class.max", 1807, "1,807"),
                ("mavedb.latest_published", "2026-07-29", "29 July 2026"),
                ("selftest.settings", 10, "10"), ("selftest.patterns", 5, "5"),
                ("selftest.patterns.sparse", 2, "2"), ("selftest.patterns.continuous", 1, "1"),
                ("selftest.patterns.absent", 2, "2"), ("selftest.signal.cases", 6, "6"),
                ("selftest.no_signal.cases", 4, "4"), ("mavedb.groups", 3, "3")],
    "table_2": [("variance.splice_1_2.median", 0.8440287268038432, "0.84"),
                ("variance.splice_11_50.min", 0.25031370814836595, "0.25"),
                ("variance.splice_deep.max", 0.22217225031932614, "0.22"),
                ("ceiling.splice_11_50.median", 0.4739642289226925, "0.47"),
                ("share.splice_11_50.spliceai_ds.median", 0.13114004249668754, "0.13"),
                ("ceiling.splice_1_2.in_range", 0, "Outside the model's range"),
                ("ceiling.splice_deep.estimable_count", 0, "0")],
    "figure_1": [("atlas.snvs_by_region.coding_or_utr", 36903, "36,903"),
                 ("atlas.snvs_by_region.splice_11_50", 7759, "7,759"),
                 ("atlas.snvs_all", 51487, "51,487")],
    "figure_5": [("controls.n_nonsense.RAD51D", 86, "86"), ("controls.n_nonsense.BRCA1", 138, "138")],
    "figure_6": [("mavedb.published.other_natural", 160, "160"),
                 ("mavedb.ceilings.candidates.other_natural", 77, "77"),
                 ("mavedb.ceilings.ok.designed_stability", 80, "80")],
}


def _table() -> pd.DataFrame:
    if not TSV.exists():
        pytest.skip(f"{TSV.name} not built in this checkout")
    return pd.read_csv(TSV, sep="\t", dtype=str, keep_default_na=False).set_index("key")


@pytest.mark.parametrize("section", sorted(SAMPLES))
def test_sampled_rows_of_every_section(section):
    t = _table()
    for key, value, text in SAMPLES[section]:
        assert section in t.at[key, "section"].split("; "), key
        got = t.at[key, "value"]
        if isinstance(value, str):
            assert got == value, key
        else:
            assert float(got) == value, key
        assert t.at[key, "text"] == text, key


def test_text_is_one_rounding_half_up_of_the_value():
    assert ms.dec(0.125, 2) == "0.13"               # an exact tie rounds up
    assert ms.dec(0.8145261805377755, 2) == "0.81"   # not 0.815 rounded again
    assert ms.dec(-0.4246191660236074, 2) == MINUS + "0.42"
    assert ms.signed(0.00933999239360149, 2) == "+0.01"
    assert ms.pct(0.7949479940564635) == "79%"
    assert ms.pct(0.9937448559670782, 1) == "99.4%"
    assert ms.cnt(2436.8) == "2,437" and ms.cnt(1458) == "1,458"


def test_every_row_text_follows_from_its_value():
    """A numeric text is its value rounded once at the printed precision; words stand
    for a value the text states in words (most, every, about half, ...)."""
    t = _table().reset_index()
    checked = 0
    for r in t.itertuples():
        bare = r.text.replace(MINUS, "-").lstrip("+").rstrip("%").replace(",", "")
        try:
            float(bare)
            v = float(r.value)
        except ValueError:
            continue
        d = len(bare.split(".")[1]) if "." in bare else 0
        if r.text.endswith("%"):
            want = ms.pct(v, d)
        elif r.text.startswith("+"):
            want = ms.signed(v, d)
        elif d == 0:
            want = ms.cnt(v)
        else:
            want = ms.dec(v, d)
        assert want == r.text, r.key
        checked += 1
    assert checked > 280


def test_the_bound_statements_hold_and_the_constants_resolve():
    if not JSON.exists():
        pytest.skip(f"{JSON.name} not built in this checkout")
    js = json.loads(JSON.read_text())
    assert js["checks"]["holds"]
    assert all(b["holds"] for b in js["bound_statements"])
    assert {b["key"] for b in js["bound_statements"]} >= {
        "selftest.signal.mean_bias.max_abs", "pairs.splice3.splice_3_10.max_abs_delta",
        "canonical.spliceai_median.min", "auroc.splice_11_50.CTCF.max"}
    c = js["constants"]
    assert c["all_resolved"]
    code = {(e["file"], e["number"]) for e in c["code"]}
    for need in (("src/atlas/external_coding.py", "112"), ("src/atlas/mavedb_survey.py", "100"),
                 ("src/atlas/mavedb_ceilings.py", "50"), ("src/atlas/mavedb_ceilings.py", "0"),
                 ("src/atlas/mavedb_ceilings.py", "0.99")):
        assert need in code, need
    assert all("value" not in e for e in c["output_fields"])
    d = js["definition"]
    assert "ROUND_HALF_UP" in d["text"]
    assert d["nonuniform_nonsense"]["genes_uniform"] == ["BRCA1", "BRCA2"]
    assert len(d["sge_score_sets"]["urns"]) == 13
    # the least SNVs of a set for a ceiling: the constant and the record
    assert ("src/atlas/reliability.py", "30") in code and ("src/atlas/external_reliability.py", "30") in code
    assert ("reliability_v2.json", "definition.min_n") in {(e["file"], e["field"]) for e in c["output_fields"]}
    more = [b for b in js["bound_statements"] if b["key"] == "mavedb.published.designed_stability_share"]
    assert len(more) == 1 and more[0]["relation"] == ">" and more[0]["bound"] == 0.5 and more[0]["holds"]
    assert "every gene with error information" in d["variance_scale"]


def test_the_variance_scale_takes_every_gene_with_error_information():
    """Each region's variance-scale summary, computed again from the two layer tables over
    every main SNV row (estimable or not)."""
    t = _table()
    lay = pd.concat([pd.read_csv(paths.path(k), sep="\t", low_memory=False,
                                 float_precision="round_trip")
                     for k in ("reliability", "external_reliability")], ignore_index=True)
    lay = lay[(lay["population"] == "snv") & (lay["gene"] != "TP53")
              & (lay["role"].fillna("main") == "main")]
    for r in ms.REGIONS:
        v = lay[lay["stratum"] == r]["ceiling_v2"]
        assert int(t.at[f"variance.{r}.genes", "value"]) == len(v), r
        for stat in ("median", "min", "max"):
            assert float(t.at[f"variance.{r}.{stat}", "value"]) == float(getattr(v, stat)()), (r, stat)


def test_the_groups_of_mavedb_add_up_and_the_human_rows_are_s12s():
    t = _table()
    val = lambda k: int(float(t.at[k, "value"]))
    for stage, total in (("mavedb.published.{}", "mavedb.published"),
                         ("mavedb.ceilings.candidates.{}", "mavedb.permit"),
                         ("mavedb.ceilings.ok.{}", "mavedb.ceilings.ok")):
        assert sum(val(stage.format(g)) for g in ms.MAVEDB_GROUPS) == val(total)
    for k in ("mavedb.human", "mavedb.human_permit", "mavedb.human_permit_share"):
        assert t.at[k, "section"] == "s12_table", k
    regions = sum(val(f"atlas.snvs_by_region.{r}") for r in ms.REGIONS)
    assert regions == val("atlas.snvs_all") == val("atlas.snvs_core") + val("atlas.snvs_external")


def test_computed_again_the_same_bytes(tmp_path):
    if not TSV.exists() or not JSON.exists():
        pytest.skip("manuscript_summaries_v1 not built in this checkout")
    assert ms.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / TSV.name).read_bytes() == TSV.read_bytes()
    assert (tmp_path / JSON.name).read_bytes() == JSON.read_bytes()
