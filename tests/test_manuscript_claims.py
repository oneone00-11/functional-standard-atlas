"""The claims of the manuscript (atlas.manuscript_claims): every sentence of the abstract, the
author summary, the results and the discussion is bound, by the number gate or by a claim of
config/manuscript_claims.yaml; the anchors are found once; what a claim rests on exists and
holds; the modules behind the claims are the producers of current products, none retired; and
on a synthetic text each check fails where it should."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import manuscript_claims as mc  # noqa: E402
from atlas import number_gate as ng  # noqa: E402
from atlas import paths  # noqa: E402


def test_every_product_has_a_producer_that_exists():
    assert set(paths.PRODUCER) == set(paths.NAMES)
    for k, m in paths.PRODUCER.items():
        f = paths.REPO / ("src/" + m.replace(".", "/") + ".py" if m.startswith("atlas.") else m)
        assert f.exists(), (k, m)


def test_the_claims_file_is_well_formed():
    claims = mc.load_claims()
    ids = [c["id"] for c in claims]
    assert len(ids) == len(set(ids))
    for c in claims:
        assert c["status"] in mc.STATUS, c["id"]
        if c["status"] != "verified":
            assert c.get("reason"), c["id"]


def _gate() -> ng.Gate:
    try:
        return ng.Gate(ng.load()).run()
    except FileNotFoundError as e:
        pytest.skip(f"not in this checkout: {Path(e.filename).name}")


def test_every_sentence_is_bound_and_every_claim_holds():
    g = _gate()
    bound, problems = mc.check(g, mc.load_claims())
    assert problems == [], problems[:5]
    assert len(bound) > 150
    assert {b["how"] for b in bound} == {"numbered", "claimed"}
    for b in bound:
        assert not set(b["modules"]) & set(mc.RETIRED), b["sentence"][:60]


# --------------------------------------------------------------------- synthetic
TEXT = """A title

# Abstract

We studied 12 genes. Predictors reach about half of what the data allow.

# References

[0 references, not reproduced here]

# Supporting information

S1 Table. A table.
"""


def _world(claims):
    rows = pd.DataFrame([{"key": "a.genes", "value": "12", "text": "12", "section": "abstract",
                          "definition": "", "sources": paths.name("eval_ext")},
                         {"key": "a.half", "value": "0.5", "text": "0.50", "section": "s2_table",
                          "definition": "", "sources": paths.name("matched_ceilings")}]).set_index("key")
    cfg = {"rows": [{"key": "a.genes", "doc": "manuscript", "context": "We studied 12 genes", "hits": 1}],
           "structure": {"references": {"manuscript": 1}}}
    inp = ng.Inputs(texts={"manuscript": TEXT}, rows=rows,
                    record={"constants": {"code": [], "output_fields": []}, "bound_statements": []},
                    config=cfg, tables={}, selftest=None)
    g = ng.Gate(inp).run()
    assert g.failures == [], g.failures
    return mc.check(g, claims)


CLAIM = {"id": "x", "anchor": "Predictors reach about half", "status": "verified", "keys": ["a.half"]}


def test_a_synthetic_claim_binds_its_sentence():
    bound, problems = _world([CLAIM])
    assert problems == []
    assert [b["how"] for b in bound] == ["numbered", "claimed"]
    assert bound[1]["modules"] == ["atlas.matched_ceilings"]


def test_an_unbound_sentence_and_a_missing_row_are_problems():
    _, problems = _world([])
    assert any("bound to nothing" in p for p in problems)
    c = copy.deepcopy(CLAIM); c["keys"] = ["a.none"]
    _, problems = _world([c])
    assert any("no row a.none" in p for p in problems)


def test_an_anchor_not_found_once_and_a_claim_resting_on_nothing():
    c = copy.deepcopy(CLAIM); c["anchor"] = "reach about two thirds"
    _, problems = _world([c])
    assert any("found 0 times" in p for p in problems)
    c = {"id": "y", "anchor": "Predictors reach about half", "status": "verified"}
    _, problems = _world([c])
    assert any("resting on nothing" in p for p in problems)
    c = {"id": "z", "anchor": "Predictors reach about half", "status": "narrative"}
    _, problems = _world([c])
    assert any("no reason" in p for p in problems)


def test_a_retired_module_behind_a_claim_is_a_problem(monkeypatch):
    monkeypatch.setitem(paths.PRODUCER, "matched_ceilings", "atlas.matched_realisation")
    _, problems = _world([CLAIM])
    assert any("retired module atlas.matched_realisation" in p for p in problems)
