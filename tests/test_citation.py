"""CITATION.cff: its abstract is the manuscript's abstract, word for word, and the DOI for
all versions and the repository that the manuscript prints are its own."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def manuscript_abstract(text: str) -> str:
    """The paragraph under '# Abstract' in manuscript/manuscript.txt."""
    lines = text.split("\n")
    body = []
    for line in lines[lines.index("# Abstract") + 1:]:
        if line.startswith("# "):
            break
        body.append(line)
    return "\n".join(body).strip()


def test_the_abstract_is_the_manuscripts():
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    text = (REPO / "manuscript" / "manuscript.txt").read_text(encoding="utf-8")
    abstract = manuscript_abstract(text)
    assert abstract and "\n" not in abstract
    assert cff["abstract"] == abstract


def test_the_doi_for_all_versions_and_the_repository_are_the_citations():
    """Data and code availability prints the concept DOI and the repository-code of
    CITATION.cff. The number gate claims the DOI's prefix as an identifier; its value is
    checked here."""
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    text = (REPO / "manuscript" / "manuscript.txt").read_text(encoding="utf-8")
    concept = [i["value"] for i in cff["identifiers"] if i["description"].startswith("Concept DOI")]
    assert len(concept) == 1
    assert re.search(r"https://doi\.org/" + re.escape(concept[0]) + r"(?!\d)", text)
    assert re.search(re.escape(cff["repository-code"]) + r"(?![\w/-])", text)
