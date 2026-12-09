"""The number gate: every number of the manuscript and of S1 Text has its source (A6 part two).

Reads the manuscript's text (manuscript/manuscript.txt, or a Word file with --docx, taken by
atlas.manuscript_text), the source of S1 Text (manuscript/s1_text.md), the derived quantities
(results/manuscript_summaries_v1.tsv and .json), Tables 1 and 2 with their keys tables, and
the self-test table behind S1 Text's Tables A and B. It reads no score matrix and calls no
service. The contexts, the registered counts and the checks of the rows that print no
number are in config/manuscript_contexts.yaml.

Every number token of the two texts must be claimed by one of
  row        a row of the derived quantities, through a context (a verbatim passage of the
             text, asterisks removed and white space collapsed) in which the row's text is
             printed; a context's own further number (a q, a threshold) is claimed as extra
  constant   an entry of the derived quantities' constants (a code constant or a field of
             an output's record), through a context of its own; the gate uses the value the
             record holds, and the entry must be resolved
  cell       a cell of Table 1 or 2, or of S1 Text's Table A or B, the table checked cell
             for cell against its file
  structure  a rule of this module (citations, cross-references, regions, formulas, the
             prefix of a DOI in its web address ...), each with the number of tokens it
             claims registered per text
and the gate fails, by class, where
  UNCLAIMED        a number has no source
  NOT_PRINTING     a context is there but does not print its row's text (a number changed)
  MISSING_CONTEXT  a context is not found (a sentence rewritten), or a row of a part of the
                   text has neither a context nor a check of its own
  HITS             a context is found a number of times other than registered
  STRUCTURE        a rule claims a number of tokens other than registered, or a citation is
                   outside 1 to the number of references
  BOUND            a bound statement's phrase is missing or the bound does not hold, or the
                   check of a row that prints no number fails
  TABLE            a table cell differs from its file, or a reference number differs from
                   the one the configuration gives the cited source's identifier
  CONSTANT         a constant a context names is not in the record or not resolved
Any failure gives exit status 1. manifests/manuscript_gate.json registers the sha256 of what
was read and the counts of each class; the gate also fails where that registration is not
what this run gives (rewrite it with --write once the run is clean).

Usage (PYTHONPATH=src):
    python -m atlas.number_gate                 # check (make check-manuscript)
    python -m atlas.number_gate --write         # check, then rewrite the registration
    python -m atlas.number_gate --docx M.docx   # check the text of a Word file instead
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from atlas import paths

CONTEXTS = paths.REPO / "config" / "manuscript_contexts.yaml"
REGISTRATION = paths.REPO / "manifests" / "manuscript_gate.json"
TEXTS = {"manuscript": paths.REPO / "manuscript" / "manuscript.txt",
         "s1_text": paths.REPO / "manuscript" / "s1_text.md"}
CLASSES = ["UNCLAIMED", "NOT_PRINTING", "MISSING_CONTEXT", "HITS", "STRUCTURE", "BOUND", "TABLE",
           "CONSTANT"]
KINDS = ["row", "extra", "constant", "cell", "structure"]
MINUS = "−"
TEXTUAL = ("abstract", "author_summary", "introduction", "results_", "discussion", "methods",
           "s1_text")

# a number: not inside a word or an identifier (BRCA1, N20, GRCh38, v2, SHA-256, ESM-1b, a
# superscript ^1), with thousands commas, decimals, a percent sign or an ordinal; U+2212 minus
NUM = re.compile(r"(?<![\w.\-−^])−?\d+(?:,\d{3})*(?:\.\d+)?(?:%|st|nd|rd|th)?(?![\w])")


# ======================================================================================
# the texts
# ======================================================================================
class Text:
    """One text, asterisks removed and white space collapsed (the form the contexts are
    written in), with each character's line in the file and each line's part."""

    def __init__(self, name: str, raw: str) -> None:
        self.name, self.raw = name, raw
        self.lines = raw.split("\n")
        out, line_of, sp = [], [], False
        line = 1
        for ch in raw:
            if ch == "\n":
                line += 1
            if ch == "*":
                continue
            if ch.isspace():
                if sp:
                    continue
                out.append(" "); line_of.append(line); sp = True
            else:
                out.append(ch); line_of.append(line); sp = False
        self.flat, self.line_of = "".join(out), line_of
        self.part_of = parts(name, self.lines)
        self.tokens = [{"start": m.start(), "end": m.end(), "token": m.group(),
                        "line": line_of[m.start()], "claims": []} for m in NUM.finditer(self.flat)]

    def occurrences(self, ctx: str) -> list[int]:
        out, i = [], self.flat.find(ctx)
        while i >= 0:
            out.append(i)
            i = self.flat.find(ctx, i + 1)
        return out

    def tokens_in(self, a: int, b: int) -> list[dict]:
        return [t for t in self.tokens if a <= t["start"] and t["end"] <= b]

    def where(self, pos_or_line: int, is_line: bool = False) -> str:
        line = pos_or_line if is_line else (self.line_of[pos_or_line] if self.line_of else 1)
        return f"{self.name}:{line} ({self.part_of.get(line, '')})"


def parts(name: str, lines: list[str]) -> dict[int, str]:
    """Each line's part: the heading it falls under; figure legends, table titles, bodies
    and notes by name; S1 Text's sections and tables."""
    out, part, sub, body, note = {}, "title", "", None, None
    for i, l in enumerate(lines, 1):
        if name == "s1_text":
            m = re.match(r"^\*\*(\d)\. ", l)
            if m:
                part = f"s1_text section {m.group(1)}"
            elif l.startswith("**Table A") or l.startswith("**Table B"):
                part = "s1_text table " + l[8]
            out[i] = part
            continue
        if l.startswith("# "):
            part, sub = l[2:].strip().lower().replace(" ", "_"), ""
        elif l.startswith("## "):
            sub = l[3:].strip()
        m = re.match(r"^\[Table (\d+):", l)
        if m:
            body = m.group(1)
        if body is not None:
            out[i] = f"table_{body} body"
            if l.startswith(f"[End of Table {body}]"):
                body, note = None, body
            continue
        if not l.strip():
            out[i] = ""
            continue
        if re.match(r"^Fig \d\. ", l):
            out[i] = f"figure_{l[4]} legend"
        elif re.match(r"^Table \d\. ", l):
            out[i] = f"table_{l[6]} title"
        elif note is not None:
            out[i] = f"table_{note} note"
        else:
            out[i] = part + (f" / {sub}" if sub else "")
        note = None
    return out


# ======================================================================================
# the inputs
# ======================================================================================
@dataclass
class Inputs:
    texts: dict[str, str]                      # text name -> its content
    rows: pd.DataFrame                         # the derived quantities, indexed by key
    record: dict                               # their JSON
    config: dict                               # config/manuscript_contexts.yaml
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)   # table1, table2, keys
    selftest: pd.DataFrame | None = None       # S1 Text's Tables A and B
    sha256: dict[str, str] = field(default_factory=dict)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load(results: Path = paths.RESULTS, texts: dict[str, Path] | None = None,
         docx: Path | None = None, config: Path = CONTEXTS) -> Inputs:
    import yaml
    texts = dict(texts or TEXTS)
    raw, sha = {}, {}
    for k, p in texts.items():
        b = Path(p).read_bytes()
        raw[k], sha[f"manuscript/{Path(p).name}"] = b.decode("utf-8"), _sha(b)
    if docx is not None:
        from atlas.manuscript_text import extract
        raw["manuscript"] = extract(docx)
        sha["manuscript/manuscript.txt"] = _sha(raw["manuscript"].encode("utf-8"))
    files = {"rows": paths.path("manuscript_summaries", results),
             "record": paths.path("manuscript_summaries_summary", results),
             "table1": paths.path("table1", results), "table2": paths.path("table2", results),
             "table1_keys": paths.path("table1_keys", results),
             "table2_keys": paths.path("table2_keys", results),
             "selftest": paths.path("rank_ceiling_selftest", results)}
    for k, p in files.items():
        sha[f"results/{p.name}"] = _sha(p.read_bytes())
    sha[f"config/{Path(config).name}"] = _sha(Path(config).read_bytes())
    rows = pd.read_csv(files["rows"], sep="\t", dtype=str, keep_default_na=False).set_index("key")
    tabs = {k: pd.read_csv(files[k], sep="\t", dtype=str, keep_default_na=False)
            for k in ("table1", "table2", "table1_keys", "table2_keys")}
    st = pd.read_csv(files["selftest"], sep="\t", float_precision="round_trip")
    return Inputs(texts=raw, rows=rows, record=json.loads(files["record"].read_text("utf-8")),
                  config=yaml.safe_load(Path(config).read_text("utf-8")), tables=tabs,
                  selftest=st, sha256=sha)


# ======================================================================================
# the gate
# ======================================================================================
NUMERIC = re.compile(r"[−+]?\d[\d,]*(?:\.\d+)?%?")


def bare(tok: str) -> str:
    return re.sub(r"(st|nd|rd|th)$", "", tok.replace(",", "").lstrip("+"))


class Gate:
    def __init__(self, inp: Inputs) -> None:
        self.inp = inp
        self.t = {k: Text(k, v) for k, v in inp.texts.items()}
        self.failures: list[dict] = []
        self.found: list[dict] = []     # each context found: its text, span, kind and source
        self.hits: dict[str, int] = {}
        self.structure_counts: dict[str, dict[str, int]] = {}

    # --------------------------------------------------------------- reporting
    def fail(self, cls: str, where: str, message: str) -> None:
        self.failures.append({"class": cls, "where": where, "message": message})

    # --------------------------------------------------------------- claiming
    def _prints(self, text: str, tok: dict, doc: Text) -> bool:
        t, k = bare(text), bare(tok["token"])
        if t == k:
            return True
        if t.endswith("%") and not k.endswith("%"):
            after = doc.flat[tok["end"]:tok["end"] + 14]
            return t[:-1] == k and re.match(r"(?:–| to | and )−?\d+(?:\.\d+)?%", after) is not None
        return False

    def claim(self, doc: str, ctx: str, text: str, kind: str, source: str, hits: int) -> None:
        d = self.t[doc]
        occ = d.occurrences(ctx)
        label = f"{kind} {source}"
        if not occ:
            self.fail("MISSING_CONTEXT", doc, f"{source}: {ctx!r} is not in {doc}")
            return
        if len(occ) != hits:
            self.fail("HITS", d.where(occ[0]), f"{ctx!r} is found {len(occ)} times, registered {hits}")
        for o in occ:
            self.found.append({"doc": doc, "start": o, "end": o + len(ctx), "kind": kind,
                               "source": source})
            span = d.tokens_in(o, o + len(ctx))
            if NUMERIC.fullmatch(text):
                cand = [t for t in span if self._prints(text, t, d)]
                pick = ([t for t in cand if not t["claims"]]
                        or [t for t in cand if not any(c[0] in ("row", "constant") for c in t["claims"])]
                        or cand)[:1]
            elif re.search(r"\d", text):
                j = d.flat.find(text, o, o + len(ctx))
                pick = d.tokens_in(j, j + len(text)) if j >= 0 else None
                if pick is None:
                    self.fail("NOT_PRINTING", d.where(o), f"{source} prints {text!r}; not in {ctx!r}")
                    continue
                for t in pick:
                    t["claims"].append((kind, source))
                continue
            else:
                if text.lower() not in d.flat[o:o + len(ctx)].lower():
                    self.fail("NOT_PRINTING", d.where(o), f"{source} prints {text!r}; not in {ctx!r}")
                continue
            if not pick:
                self.fail("NOT_PRINTING", d.where(o), f"{source} prints {text!r}; not in {ctx!r}")
                continue
            pick[0]["claims"].append((kind, source))

    def claim_rule(self, doc: str, rule: str, rx: str, group: int = 1) -> None:
        d = self.t.get(doc)
        if d is None:
            return
        n = 0
        for m in re.finditer(rx, d.flat):
            for g in range(1, (m.re.groups or 0) + 1) if group == 0 else (group,):
                if m.group(g) is None:
                    continue
                a, b = m.span(g)
                for t in d.tokens_in(a, b):
                    t["claims"].append(("structure", rule))
                    n += 1
        self.structure_counts.setdefault(rule, {})[doc] = \
            self.structure_counts.get(rule, {}).get(doc, 0) + n

    # --------------------------------------------------------------- the parts
    def rows(self) -> None:
        T = self.inp.rows
        for e in self.inp.config.get("rows", []):
            key = e["key"]
            if key not in T.index:
                raise ValueError(f"config: no row {key}")
            self.claim(e["doc"], e["context"], T.at[key, "text"], "row", key, e.get("hits", 1))
        for e in self.inp.config.get("extra", []):
            if e["source"] not in T.index:
                raise ValueError(f"config: extra names no row {e['source']}")
            self.claim(e["doc"], e["context"], e["number"], "extra",
                       f"{e['source']} ({e['what']})", e.get("hits", 1))

    def constant_entry(self, ref: dict) -> dict | None:
        c = self.inp.record.get("constants", {})
        if "name" in ref:
            pool = [x for x in c.get("code", []) if x["file"] == ref["file"]
                    and x["constant"] == ref["name"] and x["number"] == ref["number"]]
        else:
            pool = [x for x in c.get("output_fields", []) if x["file"] == ref["file"]
                    and x["field"] == ref["field"] and x["number"] == ref["number"]]
        return pool[0] if len(pool) == 1 else None

    def constants(self) -> None:
        for e in self.inp.config.get("constants", []):
            ref = e["constant"]
            ent = self.constant_entry(ref)
            label = f"{ref['file']}:{ref.get('name', ref.get('field'))} = {ref['number']}"
            if ent is None:
                self.fail("CONSTANT", e["doc"], f"{label}: not in the record's constants")
                continue
            if not ent.get("resolved"):
                self.fail("CONSTANT", e["doc"], f"{label}: not resolved")
            for ctx in e["contexts"]:
                self.claim(e["doc"], ctx["context"], ref["number"], "constant", label,
                           ctx.get("hits", 1))

    def structure(self) -> None:
        S = self.claim_rule
        for doc in self.t:
            S(doc, "citation", r"\[(\d+(?:\s*(?:–|,)\s*\d+)*)\]")
            S(doc, "cross-reference", r"(?<!\[)(?<!of )\b(?:Figs?|Tables?) (\d+)(?![\w])")
            S(doc, "cross-reference", r"\b(?:Figs?|Tables?) \d+(?:[A-C])? and (\d+)(?![\w])")
            S(doc, "equation", r"\b[Ee]quation \((\d)\)")
            S(doc, "region", r"(±1–2) bp")
            S(doc, "region", r"\b(3–10)(?= bp| and 11–50 bp)")
            S(doc, "region", r"\b(11–50) bp")
            S(doc, "region", r"(>50) bp")
            S(doc, "region", r"\b(?:beyond|Beyond|within) (10|50) bp")
            S(doc, "companion range", r"\b(3–50) bp")
            # the prefix of a DOI in its web address (https://doi.org/10.5281/...): a name, not
            # a quantity (the suffix's number follows a point and is no token)
            S(doc, "identifier", r"\bhttps://doi\.org/(10\.\d{4,9})/")
        S("manuscript", "table marker", r"\[Table (\d+): (\d+) rows, (\d+) columns\]|\[End of Table (\d+)\]",
          group=0)                      # the lines of manuscript.txt that open and close a table
        S("manuscript", "list", r"(?<![\w)])\((\d)\)(?= [a-z])")
        S("manuscript", "references", r"\[(\d+) references, not reproduced here\]")
        S("manuscript", "name", r"\b(?:Evo (2)|CC BY (4\.0))\b", group=0)
        S("manuscript", "zero of a difference", r"\b(?:included|excluded|include|exclude) (0)\b")
        S("manuscript", "formula", r"√\((1) − q³\)|taken as (1) minus the share", group=0)
        S("s1_text", "equation", r"[.,] \((\d)\)(?= )")
        for h in self.inp.config.get("s1_headings", []):
            S("s1_text", "heading", rf"(?:^| )(\d)\. {re.escape(h)}")
        for f in self.inp.config.get("s1_formulas", []):
            S("s1_text", "formula", "(" + re.escape(f) + ")")
        # citations: within 1 to the number of references
        refs = re.search(r"\[(\d+) references, not reproduced here\]", self.t["manuscript"].flat) \
            if "manuscript" in self.t else None
        n_refs = int(refs.group(1)) if refs else None
        for doc in self.t:
            for m in re.finditer(r"\[(\d+(?:\s*(?:–|,)\s*\d+)*)\]", self.t[doc].flat):
                for x in re.findall(r"\d+", m.group(1)):
                    if n_refs is None or not 1 <= int(x) <= n_refs:
                        self.fail("STRUCTURE", self.t[doc].where(m.start()),
                                  f"citation {x} outside 1 to {n_refs}")
        want = self.inp.config.get("structure", {})
        for rule in sorted(set(want) | set(self.structure_counts)):
            got = {d: n for d, n in self.structure_counts.get(rule, {}).items() if n}
            reg = {d: n for d, n in (want.get(rule) or {}).items() if n}
            if got != reg:
                self.fail("STRUCTURE", rule, f"{rule} claims {got}, registered {reg}")

    # --------------------------------------------------------------- tables
    def _block(self, n: int) -> tuple[int, list[list[str]]] | None:
        d = self.t["manuscript"]
        lines = d.lines
        try:
            i = next(k for k, l in enumerate(lines) if l.startswith(f"[Table {n}:"))
            j = next(k for k, l in enumerate(lines) if l.startswith(f"[End of Table {n}]"))
        except StopIteration:
            return None
        return i + 1, [l.split("\t") for l in lines[i + 1:j]]

    def tables(self) -> None:
        if "manuscript" not in self.t:
            return
        conf = self.inp.config.get("tables", {})
        for name, spec in conf.items():
            n = int(spec["number"])
            blk = self._block(n)
            if blk is None:
                self.fail("TABLE", f"table {n}", f"Table {n} is not in the text")
                continue
            first, rows = blk
            tsv = self.inp.tables[name]
            hdr = spec["header_rows"]
            ok, bad = True, set()          # bad: the file's lines of rows with a cell that differs
            body = rows[hdr:]
            cols = [c for c in tsv.columns if c not in spec.get("not_printed", [])]
            if len(body) != len(tsv) or any(len(r) != len(cols) for r in rows):
                self.fail("TABLE", f"manuscript:{first}", f"Table {n}: {len(body)} rows of "
                          f"{len(rows[0]) if rows else 0} cells, the file {len(tsv)} rows of {len(cols)}")
                continue
            for k, (r, (_, want)) in enumerate(zip(body, tsv.iterrows())):
                line = first + 1 + hdr + k
                for c, got in zip(cols, r):
                    w = str(want[c])
                    g = got
                    for col, mark in spec.get("marks", {}).items():
                        if c == col and want.get(mark["when"], ""):
                            w = w + mark["write"]
                    if c in spec.get("citations", []):
                        # the file gives the cited source's identifier, the text its reference
                        # number: the configuration maps one to the other (tables.<name>.references)
                        num = spec.get("references", {}).get(w)
                        if num is None:
                            bad.add(line)
                            self.fail("TABLE", f"manuscript:{line}", f"Table {n}, {want.iloc[0]}, {c}: "
                                      f"the file's {w!r} has no reference number in the configuration")
                        elif g != f"[{num}]":
                            bad.add(line)
                            self.fail("TABLE", f"manuscript:{line}", f"Table {n}, {want.iloc[0]}, {c}: "
                                      f"{g!r}, the file's {w!r} is [{num}]")
                        continue
                    if g != w:
                        bad.add(line)
                        self.fail("TABLE", f"manuscript:{line}", f"Table {n}, {want.iloc[0]}, {c}: {g!r}, the file {w!r}")
            for i, (got, want) in enumerate(zip(rows[:hdr], spec["header"])):
                if got != want:
                    bad.add(first + 1 + i)
                    self.fail("TABLE", f"manuscript:{first + 1 + i}", f"Table {n} header row {i}: {got}")
            lines = set(range(first + 1, first + 1 + len(rows))) - bad
            for tok in self.t["manuscript"].tokens:
                if tok["line"] in lines:
                    tok["claims"].append(("cell", f"Table {n}"))

    def s1_tables(self) -> None:
        if "s1_text" not in self.t or self.inp.selftest is None:
            return
        spec = self.inp.config.get("s1_tables")
        if not spec:
            return
        d = self.t["s1_text"]
        st = self.inp.selftest
        want = {"A": [], "B": []}
        for r in st[st["part"] == "known_truth"].itertuples(index=False):
            sig = str(r.signal).lower() == "true"
            want["A"].append([spec["case_words"][r.case], f"{int(r.n):,}", spec["error_words"][r.error],
                              _three(r.truth_mean), _three(r.estimate_mean),
                              _three(r.mean_bias) if sig else "—", _three(r.max_abs_error) if sig else "—"])
        rc = st[st["part"] == "real_cells"].copy()
        rc[["gene", "region"]] = rc["case"].str.split(" ", n=1, expand=True)
        order = {g: i for i, g in enumerate(spec["gene_order"])}
        rc = rc.assign(o=rc["gene"].map(order), e=rc["error"].map({"neutral": 0, "own": 1}),
                       r=rc["region"].map({"splice_3_10": 0, "splice_11_50": 1})).sort_values(["e", "o", "r"])
        for r in rc.itertuples(index=False):
            want["B"].append([f"*{r.gene}*", spec["region_words"][r.region], spec["model_words"][r.error],
                              f"{int(r.n):,}", _three(r.truth_mean), _three(r.estimate_mean),
                              _three(r.mean_bias), _three(r.max_abs_error)])
        for name in ("A", "B"):
            lines = d.lines
            try:
                i = next(k for k, l in enumerate(lines) if l.startswith(f"**Table {name}."))
            except StopIteration:
                self.fail("TABLE", "s1_text", f"Table {name} is not in S1 Text")
                continue
            k = i + 1
            while k < len(lines) and not lines[k].startswith("|"):
                k += 1
            k += 2
            got, numbers = [], []
            while k < len(lines) and lines[k].startswith("|"):
                got.append([c.strip() for c in lines[k].strip().strip("|").split("|")])
                numbers.append(k + 1)
                k += 1
            if len(got) != len(want[name]):
                self.fail("TABLE", f"s1_text:{i + 1}", f"Table {name}: {len(got)} rows, the file {len(want[name])}")
            good = set()
            for line, g, w in zip(numbers, got, want[name]):
                if g != w:
                    self.fail("TABLE", f"s1_text:{line}", f"Table {name}: {g}, the file {w}")
                else:
                    good.add(line)
            for tok in d.tokens:
                if tok["line"] in good:
                    tok["claims"].append(("cell", f"Table {name}"))

    # --------------------------------------------------------------- bounds and checks
    def bounds(self) -> None:
        rec = {b["key"]: b for b in self.inp.record.get("bound_statements", [])}
        seen = set()
        for e in self.inp.config.get("bounds", []):
            key = e["key"]
            seen.add(key)
            if e["phrase"] not in self.t[e["doc"]].flat:
                self.fail("BOUND", e["doc"], f"{key}: the phrase {e['phrase']!r} is not in {e['doc']}")
            b = rec.get(key)
            if b is None or not b.get("holds"):
                self.fail("BOUND", e["doc"], f"{key}: the bound statement does not hold")
        for key in rec:
            if key not in seen:
                self.fail("BOUND", "record", f"{key}: a bound statement with no phrase")

    def value(self, key: str) -> float:
        return float(self.inp.rows.at[key, "value"])

    def unprinted(self) -> None:
        """Every row made for a part of the text has a context, or a check of its own."""
        T = self.inp.rows
        with_ctx = {e["key"] for e in self.inp.config.get("rows", [])}
        checks = {e["key"]: e for e in self.inp.config.get("unprinted", [])}
        bound_keys = {b["key"] for b in self.inp.record.get("bound_statements", [])}
        t2 = set(k for ks in self.inp.tables.get("table2_keys", pd.DataFrame({"Keys": []}))["Keys"]
                 for k in str(ks).split("; ") if k)
        for key, sec in T["section"].items():
            parts_ = sec.split("; ")
            if key in with_ctx or not any(p.startswith(TEXTUAL) for p in parts_):
                continue
            e = checks.get(key)
            if e is None:
                self.fail("MISSING_CONTEXT", key, f"{key} ({sec}) has no context and no check")
                continue
            for how in e["by"]:
                kind = how["kind"]
                ok = True
                if kind == "bound":
                    ok = key in bound_keys
                elif kind == "table":
                    ok = key in t2
                elif kind == "component":
                    rel, of = how["relation"], how["of"]
                    vals = [self.value(k) for k in how["with"]]
                    target = self.value(of)
                    ok = {"max_abs": lambda: target == max(abs(v) for v in vals),
                          "min": lambda: target == min(vals), "max": lambda: target == max(vals),
                          "equals": lambda: all(v == target for v in vals)}[rel]()
                elif kind == "statement":
                    a, b = self.value(how["left"]), self.value(how["right"])
                    ok = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[how["relation"]]
                    if how["phrase"] not in self.t[how["doc"]].flat:
                        ok = False
                elif kind == "phrase":
                    ok = how["phrase"] in self.t[how["doc"]].flat
                elif kind == "figure":
                    ok = True                       # recorded: the figure draws the value
                if not ok:
                    self.fail("BOUND", key, f"{key}: the check {how} does not hold")

    # --------------------------------------------------------------- run
    def run(self) -> "Gate":
        # the rules first: a context's number is then the token that no rule has claimed
        # ("at 3–10 bp the 3 splice predictors": the 3 of the predictors, not of the region)
        self.structure()
        self.rows()
        self.constants()
        self.tables()
        self.s1_tables()
        self.bounds()
        self.unprinted()
        for name, d in self.t.items():
            for tok in d.tokens:
                if not tok["claims"]:
                    snippet = d.flat[max(0, tok["start"] - 50):tok["end"] + 50]
                    self.fail("UNCLAIMED", d.where(tok["start"]), f"{tok['token']!r} in …{snippet}…")
        return self

    def counts(self) -> dict:
        tokens = {k: len(d.tokens) for k, d in self.t.items()}
        by_kind = {k: {kind: 0 for kind in KINDS} for k in self.t}
        for k, d in self.t.items():
            for tok in d.tokens:
                for kind in {c[0] for c in tok["claims"]}:
                    by_kind[k][kind] += 1
        return {"tokens": tokens, "claimed_by": by_kind,
                "structure": {r: dict(sorted(v.items())) for r, v in sorted(self.structure_counts.items())},
                "failures": {c: sum(f["class"] == c for f in self.failures) for c in CLASSES}}


def _three(x: float) -> str:
    v = Decimal(float(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    v = v.copy_abs() if v == 0 else v
    return f"{v:f}".replace("-", MINUS)


def registration(inp: Inputs, g: Gate) -> dict:
    return {"note": "atlas.number_gate: what was read (sha256) and the counts of each class; "
                    "rewritten with --write once a run is clean",
            "read": dict(sorted(inp.sha256.items())), **g.counts()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--docx", type=Path, help="check the text of this Word file")
    ap.add_argument("--write", action="store_true", help="rewrite the registration after a clean run")
    ap.add_argument("--report", type=Path, help="write every number with its claims here (JSON)")
    a = ap.parse_args(argv)
    inp = load(a.results, docx=a.docx)
    g = Gate(inp).run()
    c = g.counts()
    for f in g.failures:
        print(f"{f['class']:16s} {f['where']}  {f['message']}")
    print(f"[gate] numbers {c['tokens']}; failures " +
          ", ".join(f"{k} {v}" for k, v in c["failures"].items()))
    if a.report:
        rep = [{"text": k, "line": t["line"], "token": t["token"],
                "claims": [list(x) for x in t["claims"]]} for k, d in g.t.items() for t in d.tokens]
        a.report.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    reg = registration(inp, g)
    if g.failures:
        return 1
    if a.write:
        REGISTRATION.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[gate] wrote {REGISTRATION.relative_to(paths.REPO)}")
        return 0
    if a.docx is None:
        have = json.loads(REGISTRATION.read_text("utf-8")) if REGISTRATION.exists() else None
        if have != reg:
            print("REGISTRATION     manifests/manuscript_gate.json is not what this run gives "
                  "(rewrite it with --write once the run is clean)")
            return 1
    print("[gate] every number has its source")
    return 0


if __name__ == "__main__":
    sys.exit(main())
