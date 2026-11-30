"""The manuscript's claims bound to the derived quantities and the modules behind them (A6
part two, step 4).

Every sentence of the abstract, the author summary, the results and the discussion (the
figure legends and the tables' titles and notes aside) is bound in one of two ways:

  numbered  the sentence holds a context of the number gate (atlas.number_gate): its keys are
            the rows, extras and constants the gate found in it; bound automatically
  claimed   config/manuscript_claims.yaml names the sentence by an anchor, a verbatim passage
            found exactly once, with what it rests on: rows of the derived quantities (keys),
            bound statements, constants, S1 Text's sections; and a status:
              verified   the claim rests on what it names
              narrative  a statement of background, scope, method or recommendation, which
                         no number of this study settles (a reason is given)
              open       a judgment whose support is not settled here (a reason is given)

The modules behind a claim are not written by hand: each key's sources lead, through
atlas.paths.PRODUCER, to the module that writes them. The checks: every anchor is found once
and lies in a sentence of those parts; every key, bound, constant and section exists, every
bound holds; every key of a part of the text that a claim rests on is checked by the number
gate (a context, a table cell, or its check of the rows that print no number); every source is
a product of the current generation with its producer, none of them a retired module; every
sentence is bound.

Usage (PYTHONPATH=src):
    python -m atlas.manuscript_claims [--table OUT.tsv]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from atlas import number_gate as ng
from atlas import paths

CLAIMS = paths.REPO / "config" / "manuscript_claims.yaml"
PARTS = ("abstract", "author_summary", "results", "discussion")
STATUS = ("verified", "narrative", "open")
RETIRED = ("atlas.definition_sweep", "atlas.lr_basis_check", "atlas.matched_realisation",
           "atlas.estimator_consistency", "atlas.simulate_attenuation", "atlas.ensemble",
           "atlas.release_state", "atlas.pipeline_facts")
SENTENCE = re.compile(r"[^.!?]+(?:[.!?](?!\d)[^.!?]*)*?[.!?](?=\s+[A-Z(]|\s*$)|[^.!?]+$")


def sentences(g: ng.Gate) -> list[dict]:
    """The sentences of the four parts, in the gate's text (asterisks removed, white space
    collapsed), each with its part and span; legends, table titles and notes left out."""
    d = g.t["manuscript"]
    pos, out = 0, []
    for i, raw in enumerate(d.lines, 1):
        f = re.sub(r"\s+", " ", raw.replace("*", "")).strip()
        if not f:
            continue
        j = d.flat.find(f, pos)
        if j < 0:
            raise ValueError(f"line {i} is not in the gate's text")
        pos = j + len(f)
        part = d.part_of.get(i, "")
        if not part.startswith(PARTS) or f.startswith("#"):
            continue
        for m in SENTENCE.finditer(f):
            out.append({"part": part, "line": i, "start": j + m.start(), "end": j + m.end(),
                        "text": m.group().strip()})
    return out


def numbered(g: ng.Gate, s: dict) -> list[str]:
    """The rows, extras and constants whose contexts the gate found in the sentence."""
    return sorted({x["source"] for x in g.found if x["doc"] == "manuscript"
                   and x["start"] < s["end"] and x["end"] > s["start"]
                   and x["kind"] in ("row", "extra", "constant")})


def producer(source: str) -> str | None:
    by_name = {v: k for k, v in paths.NAMES.items()}
    key = by_name.get(source)
    return paths.PRODUCER.get(key) if key else None


def modules(rows: pd.DataFrame, keys: list[str]) -> tuple[list[str], list[str]]:
    """The modules behind the keys (through their sources), and the sources that have none."""
    mods, lost = set(), set()
    for k in keys:
        for s in rows.at[k, "sources"].split("; "):
            if s == "formula":
                continue
            m = producer(s)
            (mods.add(m) if m else lost.add(s))
    return sorted(mods), sorted(lost)


def check(g: ng.Gate, claims: list[dict]) -> tuple[list[dict], list[str]]:
    """The bound sentences (numbered and claimed) and the problems found."""
    import json
    inp = g.inp
    rows, rec = inp.rows, inp.record
    bounds = {b["key"]: b for b in rec.get("bound_statements", [])}
    tables = {k for name in ("table1_keys", "table2_keys") if name in inp.tables
              for ks in inp.tables[name]["Keys"] for k in str(ks).split("; ") if k}
    checked = ({e["key"] for e in inp.config.get("rows", [])}
               | {e["key"] for e in inp.config.get("unprinted", [])} | tables)
    manifest = json.loads((paths.REPO / "manifests" / "artefacts.json").read_text())["files"]
    delivered = {Path(p).name for p in (manifest if isinstance(manifest, dict) else
                                        [f["path"] for f in manifest])}
    tracked = {paths.name(k) for k in paths.TRACKED_RESULTS}
    S = sentences(g)
    flat = g.t["manuscript"].flat
    problems, bound = [], []
    claimed = {}
    for c in claims:
        cid = c.get("id", c["anchor"][:40])
        occ = [m.start() for m in re.finditer(re.escape(c["anchor"]), flat)]
        if len(occ) != 1:
            problems.append(f"{cid}: the anchor is found {len(occ)} times")
            continue
        home = [s for s in S if s["start"] <= occ[0] < s["end"]]
        if not home:
            problems.append(f"{cid}: the anchor is in no sentence of {', '.join(PARTS)}")
            continue
        claimed.setdefault(home[0]["start"], []).append(c)
        if c.get("status") not in STATUS:
            problems.append(f"{cid}: status {c.get('status')!r}")
        if c.get("status") in ("narrative", "open") and not c.get("reason"):
            problems.append(f"{cid}: a {c['status']} claim with no reason")
        if c.get("status") == "verified" and not (c.get("keys") or c.get("bounds")
                                                  or c.get("constants") or c.get("s1")):
            problems.append(f"{cid}: verified, but resting on nothing")
        for k in c.get("keys", []):
            if k not in rows.index:
                problems.append(f"{cid}: no row {k}")
            elif (k not in checked and k not in bounds
                  and any(x.startswith(ng.TEXTUAL) for x in rows.at[k, "section"].split("; "))):
                # a row of a part of the text must be checked by the gate (a context, a table
                # cell, or its check of the rows that print no number); a row of a figure, a
                # table or a supplementary table only is checked where that is made
                problems.append(f"{cid}: {k} is not checked by the number gate")
        for k in c.get("bounds", []):
            if k not in bounds or not bounds[k].get("holds"):
                problems.append(f"{cid}: the bound statement {k} is missing or does not hold")
        for ref in c.get("constants", []):
            e = g.constant_entry(ref)
            if e is None or not e.get("resolved"):
                problems.append(f"{cid}: the constant {ref} is not in the record or not resolved")
        for n in c.get("s1", []):
            if not re.search(rf"(?m)^\*\*{int(n)}\. ", inp.texts.get("s1_text", "")):
                problems.append(f"{cid}: S1 Text has no section {n}")
    for s in S:
        auto = numbered(g, s)
        manual = claimed.get(s["start"], [])
        if not auto and not manual:
            problems.append(f"line {s['line']} ({s['part']}): a sentence bound to nothing: {s['text'][:80]!r}")
        keys = sorted({k for k in auto if k in rows.index}
                      | {k for c in manual for k in c.get("keys", [])} | {
                          k for c in manual for k in c.get("bounds", [])})
        mods, lost = modules(rows, [k for k in keys if k in rows.index])
        for src in lost:
            problems.append(f"line {s['line']}: the source {src} has no producer in atlas.paths")
        for k in keys:
            if k not in rows.index:
                continue
            for src in rows.at[k, "sources"].split("; "):
                if src == "formula":
                    continue
                if src not in paths.NAMES.values():
                    problems.append(f"{k}: the source {src} is not of the current generation")
                elif src not in delivered and src not in tracked and not src.endswith(".parquet"):
                    problems.append(f"{k}: the source {src} is not delivered (manifests/artefacts.json)")
        for m in mods:
            if m in RETIRED:
                problems.append(f"line {s['line']}: rests on the retired module {m}")
        bound.append({"part": s["part"], "line": s["line"], "sentence": s["text"],
                      "how": "numbered" if auto else "claimed", "auto": auto,
                      "claims": manual, "modules": mods})
    return bound, problems


def load_claims(path: Path = CLAIMS) -> list[dict]:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["claims"]


def table(bound: list[dict]) -> pd.DataFrame:
    """The claimed sentences for review: the sentence, its status, what it rests on, why."""
    out = []
    for b in bound:
        for c in b["claims"]:
            out.append({"part": b["part"], "line": b["line"], "sentence": b["sentence"],
                        "status": c["status"],
                        "rests_on": "; ".join([*c.get("keys", []), *[f"bound {k}" for k in c.get("bounds", [])],
                                               *[f"constant {r['file']}:{r.get('name', r.get('field'))}={r['number']}"
                                                 for r in c.get("constants", [])],
                                               *[f"S1 Text section {n}" for n in c.get("s1", [])]]),
                        "modules": "; ".join(b["modules"]), "reason": c.get("reason", "")})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, help="write the claimed sentences for review (TSV)")
    a = ap.parse_args(argv)
    g = ng.Gate(ng.load()).run()
    bound, problems = check(g, load_claims())
    for p in problems:
        print("CLAIM ", p)
    n = {"numbered": sum(b["how"] == "numbered" for b in bound),
         "claimed": sum(b["how"] == "claimed" for b in bound)}
    st = {s: sum(c["status"] == s for b in bound for c in b["claims"]) for s in STATUS}
    print(f"[claims] sentences {len(bound)}: numbered {n['numbered']}, claimed {n['claimed']} "
          f"({', '.join(f'{k} {v}' for k, v in st.items())}); problems {len(problems)}")
    if a.table:
        table(bound).to_csv(a.table, sep="\t", index=False)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
