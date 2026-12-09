"""The manuscript's text under manuscript/ (atlas.manuscript_text): the record names the files
as they are, the title page's personal lines and the reference list are not in it, the rules
on a synthetic Word file, and, where the three source files are given, the text taken again
gives the same bytes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import manuscript_text as mt  # noqa: E402

M = REPO / "manuscript"


def _record() -> dict:
    return json.loads((M / mt.SOURCE).read_text(encoding="utf-8"))


def test_the_record_names_the_files_as_they_are():
    rec = _record()
    assert rec["rule_version"] == mt.RULE_VERSION
    for name in (mt.TEXT, mt.S1):
        assert hashlib.sha256((M / name).read_bytes()).hexdigest() == rec["written"][name], name
    assert set(rec["read"]) == {"manuscript", "s1_text_source", "s1_text_pdf"}
    assert all("/" not in r["file"] for r in rec["read"].values())     # names, not paths


def test_the_text_holds_no_personal_line_and_no_reference_list():
    t = (M / mt.TEXT).read_text(encoding="utf-8")
    assert "@" not in t and "ORCID" not in t and "Corresponding author" not in t
    lines = t.split("\n")
    assert lines[0].startswith("Rank-scale reliability ceilings")
    heads = [l for l in lines if l.startswith("# ")]
    assert heads == ["# Abstract", "# Author summary", "# Introduction", "# Results", "# Discussion",
                     "# Materials and methods", "# Acknowledgments", "# References",
                     "# Supporting information"]
    i = lines.index("# References")
    assert lines[i + 2].endswith("references, not reproduced here]")
    si = lines[lines.index("# Supporting information") + 1:]
    assert sum(1 for l in si if l.startswith("S") and (" Text. " in l or " Table. " in l)) == 14
    assert "[Table 1: 14 rows, 13 columns]" in lines and "[Table 2: 7 rows, 11 columns]" in lines
    s1 = (M / mt.S1).read_text(encoding="utf-8")
    assert s1.startswith(mt.S1_START)


def test_the_rules_on_a_synthetic_word_file(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("A title")
    p = d.add_paragraph("A. Author")
    p.add_run("1,*").font.superscript = True
    p = d.add_paragraph("")
    p.add_run("1").font.superscript = True
    p.add_run(" A department")
    d.add_paragraph("* Corresponding author")
    d.add_paragraph("E-mail: someone at example")
    d.add_paragraph("ORCID: 0000")
    d.add_paragraph("Short title: Short")
    d.add_heading("Abstract", level=1)
    d.add_paragraph("Twelve genes, 3–10 bp.")
    d.add_heading("Results", level=1)
    d.add_heading("A subsection", level=2)
    t = d.add_table(rows=2, cols=3)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Merged"
    t.cell(1, 0).text = "A"
    c = t.cell(1, 1).paragraphs[0]
    c.add_run("4,692")
    c.add_run("a").font.superscript = True
    t.cell(1, 2).text = "0.5"
    d.add_heading("References", level=1)
    d.add_paragraph("1. A reference.")
    d.add_paragraph("2. Another.")
    d.add_heading("Supporting information", level=1)
    d.add_paragraph("S1 Table. A table.")
    f = tmp_path / "m.docx"
    d.save(str(f))
    text = mt.extract(f)
    assert text == mt.extract(f)                                   # the same file, the same text
    assert text.split("\n\n") == [
        "A title", "Short title: Short", "# Abstract", "Twelve genes, 3–10 bp.", "# Results",
        "## A subsection", "[Table 1: 2 rows, 3 columns]\nMerged\t\t\nA\t4,692^a\t0.5\n[End of Table 1]",
        "# References", "[2 references, not reproduced here]", "# Supporting information",
        "S1 Table. A table.\n"]
    assert "Author" not in text and "department" not in text and "ORCID" not in text


def test_taken_again_from_the_sources_gives_the_same_bytes():
    src = mt.sources()
    missing = [mt.ENV[k] for k, v in src.items() if v is None]
    if missing:
        pytest.skip("source files not given: " + ", ".join(missing))
    rec = _record()["read"]
    for k, r in (("docx", "manuscript"), ("s1", "s1_text_source"), ("s1_pdf", "s1_text_pdf")):
        assert mt.sha256(src[k]) == rec[r]["sha256"], f"{mt.ENV[k]} is not the file manuscript/ was taken from"
    files = mt.build(src["docx"], src["s1"], src["s1_pdf"])
    for name, data in files.items():
        assert (M / name).read_bytes() == data, name
