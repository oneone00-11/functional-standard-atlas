"""CITATION.cff: its abstract is the manuscript's abstract, word for word."""
from __future__ import annotations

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
