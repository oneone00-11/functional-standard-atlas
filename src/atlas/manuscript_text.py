"""The manuscript's text, as the number gate reads it (A6 part two, step 1).

Readers have no Word file. This module takes the text out of the assembled manuscript and
out of the text of S1 Text, and writes it under manuscript/, so that the gate
(atlas.number_gate) can be run by anyone, without the Word file:

  manuscript/manuscript.txt  the title and short title; every paragraph from Abstract to
                             the reference list (the Acknowledgments included), with the
                             figure legends and the tables' titles and notes where they
                             stand; the two tables row by row; the descriptions of the
                             supporting information. Not taken: the title page's authors,
                             affiliation, corresponding author, e-mail and ORCID lines,
                             and the reference list, of which one line gives the number
                             of entries.
  manuscript/s1_text.md      the text of S1 Text from the line that begins "**S1 Text." to
                             its end, byte for byte; its references carry the numbers of
                             the main text (S1 Text is a PDF typeset from the same source).
  manuscript/SOURCE.json     the sha256 of the three files read (the Word manuscript, the
                             text of S1 Text and the PDF of S1 Text) and of the two
                             written, with the version of these rules.

The text file, rule version 1: one paragraph per line, a blank line between paragraphs, in
the order in which the Word file holds its paragraphs and tables. A heading of level 1 is
written "# " + its text, of level 2 "## " + its text. A run set as superscript is written
"^" + its text (in braces when longer than one character), a subscript "_{" + its text +
"}"; other formatting is dropped. A table is written between the lines "[Table N: R rows,
C columns]" and "[End of Table N]", one row per line with its cells separated by a tab; a
cell merged across columns is written once, in its first column, and the others are left
empty. The same Word file gives the same bytes.

The source files are named on the command line or by the environment (ATLAS_MANUSCRIPT_DOCX,
ATLAS_S1_TEXT, ATLAS_S1_PDF); no path to them is written in the repository.

Usage (PYTHONPATH=src):
    python -m atlas.manuscript_text --docx M.docx --s1 S1.md --s1-pdf S1.pdf [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from atlas import paths

RULE_VERSION = 1
OUT = paths.REPO / "manuscript"
TEXT, S1, SOURCE = "manuscript.txt", "s1_text.md", "SOURCE.json"
ENV = {"docx": "ATLAS_MANUSCRIPT_DOCX", "s1": "ATLAS_S1_TEXT", "s1_pdf": "ATLAS_S1_PDF"}
S1_START = "**S1 Text."
# the title page between the title and the first heading: what is taken and what is not
SHORT_TITLE = re.compile(r"^Short title: ")
TITLE_PAGE_LEFT_OUT = [re.compile(p) for p in (
    r"\^\{1,\*\}$",                            # the author line ends in its affiliation mark
    r"^\^1 ",                                  # the affiliation
    r"^\* Corresponding author$",
    r"^E-mail: ",
    r"^ORCID: ",
)]
REFERENCES, SUPPORTING = "References", "Supporting information"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _runs_text(paragraph) -> str:
    """A paragraph's text with superscripts and subscripts marked (rule version 1)."""
    out = []
    for r in paragraph.runs:
        t = r.text
        if not t:
            continue
        if r.font.superscript:
            out.append("^" + (t if len(t) == 1 else "{" + t + "}"))
        elif r.font.subscript:
            out.append("_{" + t + "}")
        else:
            out.append(t)
    text = "".join(out)
    # a paragraph whose text lives outside runs (fields, hyperlinks): python-docx's own text
    if not text and paragraph.text:
        text = paragraph.text
    return re.sub(r"[ \t\r\n]+", " ", text).strip()


def _cell_text(cell) -> str:
    return " ".join(t for t in (_runs_text(p) for p in cell.paragraphs) if t)


def _table_lines(table, number: int) -> list[str]:
    rows = table.rows
    ncol = len(table.columns)
    lines = [f"[Table {number}: {len(rows)} rows, {ncol} columns]"]
    for row in rows:
        cells, seen = [], set()
        for cell in row.cells:
            key = id(cell._tc)
            if key in seen:               # a merged cell, already written in its first column
                cells.append("")
                continue
            seen.add(key)
            cells.append(_cell_text(cell))
        if any("\t" in c for c in cells):
            raise ValueError(f"Table {number}: a tab inside a cell")
        lines.append("\t".join(cells))
    lines.append(f"[End of Table {number}]")
    return lines


def extract(docx_path: Path) -> str:
    """The text of the Word manuscript (rule version 1)."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(docx_path))
    items = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            items.append(("p", p.style.name if p.style is not None else "", p))
        elif tag == "tbl":
            items.append(("tbl", "", Table(child, d)))
    heads = [i for i, (k, s, _) in enumerate(items) if k == "p" and s.startswith("Heading")]
    if not heads or _runs_text(items[heads[0]][2]) != "Abstract":
        raise ValueError("the first heading is not Abstract")
    first = heads[0]
    out, tables, state = [], 0, "body"
    # the title page: the title, the short title; the lines left out are named and checked
    for i, (kind, style, obj) in enumerate(items[:first]):
        if kind != "p":
            raise ValueError("a table before the abstract")
        text = _runs_text(obj)
        if not text:
            continue
        if i == 0:
            out.append(text)
        elif SHORT_TITLE.match(text):
            out.append(text)
        elif not any(p.search(text) for p in TITLE_PAGE_LEFT_OUT):
            raise ValueError(f"a title-page line this rule does not place: {text[:40]!r}")
    refs = 0
    for kind, style, obj in items[first:]:
        if kind == "tbl":
            if state != "body":
                raise ValueError("a table outside the body")
            tables += 1
            out.append("\n".join(_table_lines(obj, tables)))   # one block, a row per line
            continue
        text = _runs_text(obj)
        if not text:
            continue
        if style == "Heading 1":
            if text == REFERENCES:
                state = "references"
                out.append("# " + text)
                continue
            if text == SUPPORTING:
                if state != "references":
                    raise ValueError("Supporting information before the references")
                out.append(f"[{refs} references, not reproduced here]")
                state = "supporting"
            elif state != "body":
                raise ValueError(f"a heading after the references: {text!r}")
            out.append("# " + text)
        elif style == "Heading 2":
            if state != "body":
                raise ValueError(f"a subheading after the references: {text!r}")
            out.append("## " + text)
        elif style.startswith("Heading"):
            raise ValueError(f"a heading of a level this rule does not write: {style}")
        elif state == "references":
            refs += 1
        else:
            out.append(text)
    if state != "supporting" or refs == 0:
        raise ValueError("no reference list followed by the supporting information")
    text = "\n\n".join(out) + "\n"
    if "@" in text or "ORCID" in text:
        raise ValueError("the text holds an e-mail address or an ORCID line")
    return text


def s1_source(path: Path) -> str:
    raw = Path(path).read_text(encoding="utf-8")
    starts = [m.start() for m in re.finditer(r"(?m)^" + re.escape(S1_START), raw)]
    if len(starts) != 1:
        raise ValueError(f"S1 Text: {len(starts)} lines begin {S1_START!r}")
    return raw[starts[0]:]


def sources(docx_path=None, s1_path=None, s1_pdf=None) -> dict[str, Path | None]:
    """The source files, from the arguments or the environment; None where not given or
    not present."""
    given = {"docx": docx_path, "s1": s1_path, "s1_pdf": s1_pdf}
    out = {}
    for k, v in given.items():
        v = v or os.environ.get(ENV[k])
        out[k] = Path(v) if v and Path(v).is_file() else None
    return out


def build(docx_path: Path, s1_path: Path, s1_pdf: Path) -> dict[str, bytes]:
    """The three files of manuscript/ that this module writes, as bytes."""
    text = extract(docx_path).encode("utf-8")
    s1 = s1_source(s1_path).encode("utf-8")
    record = {
        "rule_version": RULE_VERSION,
        "read": {
            "manuscript": {"file": Path(docx_path).name, "sha256": sha256(docx_path)},
            "s1_text_source": {"file": Path(s1_path).name, "sha256": sha256(s1_path)},
            "s1_text_pdf": {"file": Path(s1_pdf).name, "sha256": sha256(s1_pdf)},
        },
        "written": {TEXT: hashlib.sha256(text).hexdigest(), S1: hashlib.sha256(s1).hexdigest()},
        "rules": "see the docstring of atlas.manuscript_text (rule version "
                 f"{RULE_VERSION}) and manuscript/README.md",
    }
    rec = (json.dumps(record, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    return {TEXT: text, S1: s1, SOURCE: rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docx", type=Path, help=f"the Word manuscript (or ${ENV['docx']})")
    ap.add_argument("--s1", type=Path, help=f"the text of S1 Text (or ${ENV['s1']})")
    ap.add_argument("--s1-pdf", type=Path, help=f"the PDF of S1 Text (or ${ENV['s1_pdf']})")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    src = sources(a.docx, a.s1, a.s1_pdf)
    missing = [ENV[k] for k, v in src.items() if v is None]
    if missing:
        raise SystemExit(f"[manuscript_text] not given or not present: {', '.join(missing)}")
    files = build(src["docx"], src["s1"], src["s1_pdf"])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (a.out / name).write_bytes(data)
    print(f"[manuscript_text] {', '.join(files)} -> {a.out.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
