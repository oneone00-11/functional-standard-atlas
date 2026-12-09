"""The number gate (atlas.number_gate): each class of failure on a synthetic text; the gate on
the repository's own text passes and gives its registration; the configuration names rows and
constants that exist; and, where the pipeline's outputs are present, every constant still
resolves to the value the record holds."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import number_gate as ng  # noqa: E402
from atlas import paths  # noqa: E402

TEXT = """A title

# Abstract

We studied 12 genes, and 0.47 of the sets fell below 0.5 [1]. Only 12–23% were abnormal, from −0.42 to 0.52.

[Table 1: 3 rows, 2 columns]
Gene\tValue
A\t1,458
B\t0.5
[End of Table 1]

# References

[1 references, not reproduced here]

# Supporting information

S1 Table. Values for 12 genes.
"""
ROWS = [("a.genes", "12", "12", "abstract"), ("a.share", "0.47", "0.47", "abstract"),
        ("a.min", "0.12", "12%", "abstract"), ("a.max", "0.23", "23%", "abstract"),
        ("a.lo", "-0.42", "−0.42", "abstract"), ("a.hi", "0.52", "0.52", "abstract")]
CONFIG = {
    "rows": [{"key": "a.genes", "doc": "manuscript", "context": "We studied 12 genes", "hits": 1},
             {"key": "a.genes", "doc": "manuscript", "context": "Values for 12 genes", "hits": 1},
             {"key": "a.share", "doc": "manuscript", "context": "and 0.47 of the sets", "hits": 1},
             {"key": "a.min", "doc": "manuscript", "context": "Only 12–23% were abnormal", "hits": 1},
             {"key": "a.max", "doc": "manuscript", "context": "Only 12–23% were abnormal", "hits": 1},
             {"key": "a.lo", "doc": "manuscript", "context": "from −0.42 to 0.52", "hits": 1},
             {"key": "a.hi", "doc": "manuscript", "context": "from −0.42 to 0.52", "hits": 1}],
    "constants": [{"constant": {"file": "f.py", "name": "X", "number": "0.5"}, "doc": "manuscript",
                   "contexts": [{"context": "fell below 0.5", "hits": 1}]}],
    "bounds": [{"key": "a.share", "doc": "manuscript", "phrase": "fell below 0.5"}],
    "tables": {"t": {"number": 1, "header_rows": 1, "header": [["Gene", "Value"]]}},
    "structure": {"citation": {"manuscript": 1}, "references": {"manuscript": 1},
                  "table marker": {"manuscript": 4}},
}
RECORD = {"constants": {"code": [{"file": "f.py", "constant": "X", "number": "0.5", "resolved": True}],
                        "output_fields": []},
          "bound_statements": [{"key": "a.share", "holds": True}]}


def _run(text=TEXT, rows=ROWS, config=CONFIG, record=RECORD, table=None) -> ng.Gate:
    t = pd.DataFrame([dict(zip(["key", "value", "text", "section"], r), definition="", sources="")
                      for r in rows]).set_index("key")
    tab = table if table is not None else pd.DataFrame({"Gene": ["A", "B"], "Value": ["1,458", "0.5"]})
    inp = ng.Inputs(texts={"manuscript": text}, rows=t, record=record, config=config,
                    tables={"t": tab}, selftest=None)
    return ng.Gate(inp).run()


def _classes(g: ng.Gate) -> set[str]:
    return {f["class"] for f in g.failures}


def test_the_synthetic_text_passes():
    g = _run()
    assert g.failures == [], g.failures
    c = g.counts()
    assert c["tokens"]["manuscript"] == 16
    # the range that prints its percent sign once, the U+2212 minus, the thousands comma
    assert c["claimed_by"]["manuscript"]["row"] == 7 and c["claimed_by"]["manuscript"]["cell"] == 2


def test_a_number_without_a_source_is_unclaimed():
    g = _run(text=TEXT.replace("fell below 0.5 [1].", "fell below 0.5 [1], 7 of them."))
    assert _classes(g) == {"UNCLAIMED"} and "'7'" in g.failures[0]["message"]
    assert "abstract" in g.failures[0]["where"]


def test_a_supporting_description_is_read():
    """The old gate stopped at the reference list and never read the descriptions."""
    cfg = copy.deepcopy(CONFIG)
    cfg["rows"] = [r for r in cfg["rows"] if r["context"] != "Values for 12 genes"]
    g = _run(config=cfg)
    assert _classes(g) == {"UNCLAIMED"} and "supporting_information" in g.failures[0]["where"]


def test_a_changed_value_is_not_printing():
    rows = [r if r[0] != "a.share" else ("a.share", "0.48", "0.48", "abstract") for r in ROWS]
    g = _run(rows=rows)
    assert "NOT_PRINTING" in _classes(g)


def test_a_rewritten_sentence_misses_its_context():
    g = _run(text=TEXT.replace("We studied 12 genes", "We examined 12 genes"))
    assert _classes(g) == {"MISSING_CONTEXT", "UNCLAIMED"}


def test_a_context_found_more_often_than_registered():
    cfg = copy.deepcopy(CONFIG)
    cfg["rows"][0]["hits"] = 2
    assert _classes(_run(config=cfg)) == {"HITS"}


def test_a_citation_outside_the_reference_list_and_a_changed_count():
    g = _run(text=TEXT.replace("[1].", "[2]."))
    assert _classes(g) == {"STRUCTURE"}
    cfg = copy.deepcopy(CONFIG)
    cfg["structure"]["citation"] = {"manuscript": 2}
    assert _classes(_run(config=cfg)) == {"STRUCTURE"}


def test_the_prefix_of_a_doi_in_its_web_address_is_an_identifier():
    """The rule identifier claims the prefix of a DOI in its web address, with its count
    registered; the same number outside a DOI's address has no source."""
    text = TEXT.replace("fell below 0.5 [1].",
                        "fell below 0.5 [1], archived under https://doi.org/10.5281/zenodo.123.")
    cfg = copy.deepcopy(CONFIG)
    cfg["structure"]["identifier"] = {"manuscript": 1}
    assert _run(text=text, config=cfg).failures == []
    assert _classes(_run(text=text)) == {"STRUCTURE"}
    g = _run(text=text.replace("https://doi.org/10.5281/", "the DOI 10.5281/"), config=cfg)
    assert _classes(g) == {"UNCLAIMED", "STRUCTURE"}
    assert any("'10.5281'" in f["message"] for f in g.failures if f["class"] == "UNCLAIMED")


def test_a_bound_that_fails_or_whose_phrase_is_gone():
    rec = copy.deepcopy(RECORD)
    rec["bound_statements"][0]["holds"] = False
    assert _classes(_run(record=rec)) == {"BOUND"}
    cfg = copy.deepcopy(CONFIG)
    cfg["bounds"][0]["phrase"] = "fell under 0.5"
    assert _classes(_run(config=cfg)) == {"BOUND"}


def test_a_table_cell_that_differs_from_its_file():
    g = _run(table=pd.DataFrame({"Gene": ["A", "B"], "Value": ["1,459", "0.5"]}))
    assert _classes(g) == {"TABLE", "UNCLAIMED"}
    assert any("1,459" in f["message"] for f in g.failures if f["class"] == "TABLE")


def test_a_constant_that_is_not_resolved():
    rec = copy.deepcopy(RECORD)
    rec["constants"]["code"][0]["resolved"] = False
    assert _classes(_run(record=rec)) == {"CONSTANT"}


# --------------------------------------------------------------------- the repository's text
def _inputs() -> ng.Inputs:
    try:
        return ng.load()
    except FileNotFoundError as e:
        pytest.skip(f"not in this checkout: {Path(e.filename).name}")


def test_the_gate_passes_on_the_repositorys_text_and_gives_its_registration():
    inp = _inputs()
    g = ng.Gate(inp).run()
    assert g.failures == [], g.failures[:5]
    reg = ng.registration(inp, g)
    assert json.loads(ng.REGISTRATION.read_text(encoding="utf-8")) == reg
    assert all(n == 0 for n in reg["failures"].values())
    assert reg["tokens"]["manuscript"] > 700 and reg["tokens"]["s1_text"] > 300


def test_the_configuration_names_rows_and_constants_that_exist():
    inp = _inputs()
    g = ng.Gate(inp)
    for e in inp.config["rows"]:
        assert e["key"] in inp.rows.index, e["key"]
    for e in inp.config["constants"]:
        assert g.constant_entry(e["constant"]) is not None, e["constant"]
    keys = {e["key"] for e in inp.config["rows"]} | {e["key"] for e in inp.config["unprinted"]}
    for key, sec in inp.rows["section"].items():
        if any(p.startswith(ng.TEXTUAL) for p in sec.split("; ")):
            assert key in keys, key


def test_every_constant_still_resolves_to_the_recorded_value():
    """Where the pipeline's outputs and code are present, the constants computed again
    equal the record's (the gate itself uses the record)."""
    from atlas import manuscript_summaries as ms
    rec = json.loads(paths.path("manuscript_summaries_summary").read_text()) \
        if paths.path("manuscript_summaries_summary").exists() else None
    if rec is None:
        pytest.skip("manuscript_summaries_v1.json not in this checkout")
    try:
        now = ms.constants(ms.Inputs(paths.RESULTS))
    except FileNotFoundError as e:
        pytest.skip(f"an output the constants read is not in this checkout: {Path(e.filename).name}")
    assert now == rec["constants"]


def _with_references(printed_a: str = "[1]", id_b: str = "doi:10.1/y"):
    """The synthetic text with a reference column: the file gives identifiers, the text numbers."""
    text = TEXT.replace("[Table 1: 3 rows, 2 columns]\nGene\tValue\nA\t1,458\nB\t0.5",
                        f"[Table 1: 3 rows, 3 columns]\nGene\tValue\tReference\nA\t1,458\t{printed_a}\nB\t0.5\t[2]")
    text = text.replace("[1 references, not reproduced here]", "[2 references, not reproduced here]")
    cfg = copy.deepcopy(CONFIG)
    cfg["tables"]["t"].update({"header": [["Gene", "Value", "Reference"]], "citations": ["Reference"],
                               "references": {"doi:10.1/x": 1, "doi:10.1/y": 2}})
    cfg["structure"]["citation"] = {"manuscript": 3}
    tab = pd.DataFrame({"Gene": ["A", "B"], "Value": ["1,458", "0.5"], "Reference": ["doi:10.1/x", id_b]})
    return _run(text=text, config=cfg, table=tab)


def test_a_reference_number_is_checked_through_its_identifier():
    """Table 1's Reference column: the file gives the cited source's identifier, the text its
    number; a number that is not the identifier's is a TABLE failure, as is an identifier the
    configuration does not map."""
    assert _with_references().failures == []
    g = _with_references(printed_a="[2]")
    assert _classes(g) == {"TABLE", "UNCLAIMED"}
    assert any("doi:10.1/x" in f["message"] and "[1]" in f["message"] for f in g.failures if f["class"] == "TABLE")
    g = _with_references(id_b="doi:10.1/z")
    assert "TABLE" in _classes(g)
    assert any("no reference number" in f["message"] for f in g.failures)
