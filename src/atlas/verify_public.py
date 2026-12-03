"""What a reader without an AlphaGenome key can check on this release (CONVENTIONS.md rule 7):
`make verify-public`.

The release holds no AlphaGenome or AlphaGenome Atlas score; the score matrix and the external
genes' table are public versions without those columns (atlas.public_tables). On them, this
module runs the analyses again into a scratch directory and compares every output with the
delivered file:

  manuscript   the derived quantities, Tables 1 and 2, the six figures and the supplementary
               tables (the manuscript's layer reads no withheld column)
  ceilings     the analyses that use no predictor (the ceilings, the error models and the
               self-test, the validation, the control classes, the MaveDB score sets); the
               comparison of the MaveDB estimators fetches its score tables from the MaveDB
               API and runs only with ATLAS_NETWORK_TESTS=1
  predictors   the analyses by predictor (rho, rho / ceiling, AUROC, the paired comparisons,
               the RNA readout): run with the withheld predictors taken out of
               atlas.predictors' lists, so that each runs as it was written for the others;
               each table's rows of the other predictors compared with the delivered rows,
               the rows of a withheld predictor (or of a pair with one) counted as not
               recomputed; a summary over all predictors (a JSON record) that differs is
               reported with the keys that differ. The paired comparisons draw their
               bootstrap from one generator, pair after pair; the draws of the withheld
               pairs are replayed (replay_head_to_head)

Every output is compared byte for byte first: in the recorded environment
(atlas.paths.RECORDED_PLATFORM) each is rebuilt so. Where the bytes differ, its content is
compared (the comparisons, below): a table or a JSON record cell by cell, a workbook sheet by
sheet and cell by cell; an image file is not compared. The exit status is 1 where an output
differs or an analysis fails; with --bytes, wherever an output is not identical, apart from
the predictor layer's two states by design (the other predictors' rows identical; a summary
that differs).

Each analysis runs in a process of its own. The report gives, for every output, its state
and the largest relative difference of its numbers, and for a table the rows compared, the
rows identical and the rows not recomputed; the last lines count the states.

    python -m atlas.verify_public [--bytes] [--scratch DIR] [--only module|layer,...] [--report FILE]

A layer is manuscript, ceilings or predictors (--only manuscript: the manuscript's layer
alone). The report (JSON, with each analysis's seconds) goes to --report, or into the
scratch directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import paths, predictors

PY = sys.executable
# (module, kind, extra arguments)
RUNS = [
    ("manuscript_summaries", "manuscript", []),
    ("main_tables", "manuscript", []),
    ("figures", "manuscript", []),
    ("supplement_tables", "manuscript", []),
    ("canonical_saturation", "ceilings", []),
    ("control_classes", "ceilings", []),
    ("error_models", "ceilings", ["--workers", "8"]),
    ("rank_ceiling_validation", "ceilings", ["--workers", "8"]),
    ("lof_end", "ceilings", ["--workers", "8"]),
    ("neutral_sensitivity", "ceilings", ["--workers", "8"]),
    ("external_reliability", "ceilings", ["--workers", "8"]),
    ("mavedb_rank_trial", "ceilings", ["--workers", "8"]),
    ("mavedb_rank_ceilings", "ceilings", ["run", "--workers", "8"]),
    ("mavedb_accounting", "ceilings", []),
    ("mavedb_estimator_comparison", "ceilings", []),
    ("evaluate_ext", "predictors", []),
    ("rna_readout", "predictors", []),
    ("deposit_classes", "predictors", []),
    ("robustness", "predictors", []),
    ("reliability", "predictors", ["--workers", "8"]),
    ("matched_ceilings", "predictors", ["--workers", "8"]),
]
# the analyses that rest on the withheld columns alone: nothing to rerun
NOT_RUN = {"alphagenome_definition_change": "compares two AlphaGenome definitions",
           "tie_shares": "counts the ties of AlphaGenome's scores among others"}
# the analyses that fetch their inputs over the network: run where that is allowed
# (ATLAS_NETWORK_TESTS=1, as for the tests; README level 4), elsewhere reported as not run
NETWORK = {"mavedb_estimator_comparison": "fetches its score tables from the MaveDB API"}
# the modules whose --out names their output file, not a directory
OUT_FILE = {"mavedb_estimator_comparison"}


def network_allowed() -> bool:
    return os.environ.get("ATLAS_NETWORK_TESTS") == "1"
MODEL_COLUMNS = ("model", "model_a", "model_b", "predictor")


# --------------------------------------------------------------------------------------
# one analysis, in its own process
# --------------------------------------------------------------------------------------
def _without_withheld() -> None:
    """Take the withheld predictors out of atlas.predictors' lists, in place."""
    gone = set(predictors.RESTRICTED_PREDICTORS)
    for name in ("PREDICTORS", "V5", "ATLAS", "AUXILIARY", "SPLICE_FAMILY", "EXTERNAL", "META",
                 "ALLELE_FREQUENCY"):
        lst = getattr(predictors, name)
        lst[:] = [m for m in lst if m not in gone]


def replay_head_to_head(mod, delivered: Path | None = None) -> None:
    """atlas.robustness.head_to_head draws the bootstrap of every pair from one generator, pair
    after pair, and its first pairs have a withheld predictor. Skipped here, they would leave
    the generator where the full run did not, and every later pair would draw other resamples.
    The stream is replayed instead: the delivered table lists, in order, every pair that drew
    (n_boot resamples of its k_genes genes, with replacement); a pair with a withheld predictor
    has its draws consumed and left unused, and every other pair is computed by the module's
    own head_to_head on the same generator (numpy returns a Generator passed as the seed
    unaltered). The rows of the other pairs can equal the delivered rows only if the replay is
    exact, so the comparison checks it."""
    import numpy as np
    real = mod.head_to_head
    gone = set(predictors.RESTRICTED_PREDICTORS)
    d = pd.read_csv(delivered or paths.RESULTS / paths.name("head_to_head"), sep="\t")
    drew = list(zip(d["model_a"], d["model_b"], d["stratum"], d["k_genes"].astype(int)))

    def replayed(mat, n_boot=4000, seed=20260803):
        pairs = list(mod.HEAD_TO_HEAD)
        mine = iter(p for p in pairs if not set(p[:2]) & gone)
        if not all(p in mine for p in ((a, b, s) for a, b, s, _ in drew if not {a, b} & gone)):
            raise SystemExit("robustness: the delivered pairs are not the module's, in its order")
        rng = np.random.default_rng(seed)
        rows, done = [], set()
        try:
            for a, b, st, k in drew:
                if {a, b} & gone:
                    for _ in range(n_boot):
                        rng.choice(np.arange(k), size=k, replace=True)
                    continue
                mod.HEAD_TO_HEAD = [(a, b, st)]
                rows += real(mat, n_boot=n_boot, seed=rng).to_dict("records")
                done.add((a, b, st))
            # the module's other pairs, none of which drew in the delivered run
            mod.HEAD_TO_HEAD = [p for p in pairs if p not in done and not set(p[:2]) & gone]
            rows += real(mat, n_boot=n_boot, seed=rng).to_dict("records")
        finally:
            mod.HEAD_TO_HEAD = pairs
        return pd.DataFrame(rows)

    mod.head_to_head = replayed


def without_withheld_rows(path: Path, into: Path | None = None) -> Path:
    """A copy of a delivered table without the rows of the withheld predictors (its model
    column), in a temporary directory; read and written so that every value comes back bit
    for bit (round-trip floats)."""
    f = pd.read_csv(path, sep="\t", float_precision="round_trip")
    gone = set(predictors.RESTRICTED_PREDICTORS)
    into = into or Path(tempfile.mkdtemp(prefix="verify_public_"))
    target = into / Path(path).name
    f[~f["model"].isin(gone)].to_csv(target, sep="\t", index=False)
    return target


def checks_on_the_other_predictors(mod) -> None:
    """atlas.matched_ceilings computes its second and third generations again and checks them
    against their delivered files, bit for bit, before it writes anything (check_v2 and
    atlas.rank_cells.check_v3); those files hold the withheld predictors' rows too. Here each
    check reads its delivered file without those rows: the other predictors' rows are checked
    bit for bit, by the module's own checks."""
    from atlas import rank_cells
    real_v2, real_v3 = mod.check_v2, rank_cells.check_v3

    def check_v2(t2, path=mod.TABLE_V2):
        return real_v2(t2, without_withheld_rows(path))

    def check_v3(here, path, keys, first=None, realisation=False):
        return real_v3(here, without_withheld_rows(path), keys, first, realisation)

    mod.check_v2 = check_v2
    rank_cells.check_v3 = check_v3


def run_one(module: str, out: Path, extra: list[str]) -> None:
    kind = next(k for m, k, _ in RUNS if m == module)
    if kind == "predictors":
        _without_withheld()
    import importlib
    mod = importlib.import_module(f"atlas.{module}")
    if module == "robustness":
        # the withheld pairs are skipped by the module itself (their columns are absent)
        replay_head_to_head(mod)
    if module == "matched_ceilings":
        checks_on_the_other_predictors(mod)
    if module == "deposit_classes":
        # its own check compares the tables with the delivered files, which hold the withheld
        # predictors' rows too; this module compares the rows itself (compare_rows), so the
        # check keeps its consistency part only (the AUROC table against within_class_rho)
        real = mod.auroc_checks

        def consistency_only(t, rho, texts):
            c = real(t, rho, {})
            one = c["same_as_within_class_rho"]
            c["same_as_within_class_rho"] = {"computed_here": one["computed_here"],
                                             "holds": one["computed_here"]["holds"]}
            return c
        mod.auroc_checks = consistency_only
    target = out / paths.name(module) if module in OUT_FILE else out
    rc = mod.main(["--out", str(target)] + extra)
    if rc not in (None, 0):
        raise SystemExit(rc)


# --------------------------------------------------------------------------------------
# the comparisons
# --------------------------------------------------------------------------------------
# Byte for byte first. Where an output's bytes differ from the delivered file's, its content
# is compared (README.md, 'What "byte-identical" means here'): a cell that is not a number must
# be the same; two numbers are equal where their relative difference is at most REL_TOL or
# their absolute difference at most ABS_TOL (math.isclose); two integers (a JSON or workbook
# int, or text written as one: a count, a seed) only where they are the same. The relative
# difference reported is |a - b| / max(|a|, |b|, ABS_TOL / REL_TOL): the usual one for numbers
# of at least 1e-3 in size, and at most REL_TOL exactly where the two numbers are equal. The
# tolerance, written here only:
REL_TOL_TEXT = "1e-9"
REL_TOL = float(REL_TOL_TEXT)
ABS_TOL = 1e-12

# the states of an output in the report
IDENTICAL = "identical"                         # the same bytes
EQUAL = f"equal to {REL_TOL_TEXT}"              # a table or a JSON record: every cell equal
CELLS_IDENTICAL = "cells identical"             # a workbook: every cell the same
CELLS_EQUAL = f"cells equal to {REL_TOL_TEXT}"  # a workbook: every cell equal
IMAGE = "image not compared"                    # an image file whose bytes differ
ROWS_IDENTICAL = "rows identical"               # the predictor layer: the other predictors'
ROWS_EQUAL = f"rows equal to {REL_TOL_TEXT}"    # rows the same, or equal
SUMMARY = "summary differs"                     # the predictor layer: a summary over all
NOT_DELIVERED = "not delivered"
DIFFERS = "differs"
STATES = (IDENTICAL, EQUAL, CELLS_IDENTICAL, CELLS_EQUAL, IMAGE, ROWS_IDENTICAL, ROWS_EQUAL,
          SUMMARY, NOT_DELIVERED, DIFFERS)
# the predictor layer's two states by design: with --bytes, these and IDENTICAL pass, no other
BY_DESIGN = (ROWS_IDENTICAL, SUMMARY)
IMAGE_SUFFIXES = (".pdf", ".png", ".tif", ".tiff")
_INTEGER = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf|nan)", re.I)


def _read(p: Path, sep: str = "\t") -> pd.DataFrame:
    return pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False)


def _number(cell):
    """A cell's number (int or float), or None: a JSON or workbook number as it is, a text
    cell where it is written as a number; a bool is not a number."""
    if isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        return cell
    if isinstance(cell, str):
        if _INTEGER.fullmatch(cell):
            return int(cell)
        if _FLOAT.fullmatch(cell):
            return float(cell)
    return None


def compare_cell(a, b) -> tuple[str, float | None, float | None]:
    """Two cells: 'same' (the same text or value), 'equal' (two numbers within the tolerance)
    or 'differs'; with the two numbers' relative and absolute differences (None where a cell
    is not a number)."""
    if type(a) is type(b) and a == b:
        return "same", 0.0, 0.0
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return "differs", None, None
    if isinstance(x, int) and isinstance(y, int):
        if x == y:
            return "equal", 0.0, 0.0
        d = abs(x - y)
        return "differs", d / max(abs(x), abs(y)), float(d)
    x, y = float(x), float(y)
    if x == y or (math.isnan(x) and math.isnan(y)):
        return "equal", 0.0, 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return "differs", math.inf, math.inf
    d = abs(x - y)
    rel = d / max(abs(x), abs(y), ABS_TOL / REL_TOL)
    return ("equal" if math.isclose(x, y, rel_tol=REL_TOL, abs_tol=ABS_TOL) else "differs"), rel, d


class Cells:
    """The cells of two outputs, compared one by one; where they differ is written down by
    place (a row and a column, a JSON key, a sheet's cell), never by value."""

    def __init__(self) -> None:
        self.same = self.equal = self.differ = 0
        self.max_rel, self.max_abs = 0.0, 0.0
        self.where: list[str] = []
        self.broken: str | None = None

    def cell(self, a, b, at: str) -> str:
        how, rel, d = compare_cell(a, b)
        if how == "same":
            self.same += 1
            return how
        if rel is not None:
            self.max_rel, self.max_abs = max(self.max_rel, rel), max(self.max_abs, d)
        if how == "equal":
            self.equal += 1
        else:
            self.differ += 1
            if len(self.where) < 10:
                self.where.append(at)
        return how

    def shape(self, why: str) -> None:
        """The two outputs' shapes differ (columns, rows, keys, sheets): not all their cells
        pair up."""
        self.broken = self.broken or why

    def frames(self, d: pd.DataFrame, g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Two tables of text of one shape, cell by cell; by row, whether its text differs and
        whether a cell differs beyond the tolerance."""
        a, b = d.to_numpy(dtype=object), g.to_numpy(dtype=object)
        ne = np.asarray(a != b, dtype=bool).reshape(a.shape)
        bad = np.zeros(len(d), dtype=bool)
        self.same += int((~ne).sum())
        for i, j in zip(*np.nonzero(ne)):
            if self.cell(a[i, j], b[i, j], f"row {i + 1}, {d.columns[j]}") == "differs":
                bad[i] = True
        return ne.any(axis=1), bad

    def state(self, equal: str, same: str | None = None) -> str:
        if self.broken or self.differ:
            return DIFFERS
        return same if (same and not self.equal) else equal

    def record(self) -> dict:
        out = {"max_rel_diff": None if self.broken else self.max_rel,
               "max_abs_diff": None if self.broken else self.max_abs,
               "cells_equal_not_same": self.equal, "cells_that_differ": self.differ}
        if self.broken:
            out["note"] = self.broken
        if self.where:
            out["first_cells_that_differ"] = self.where
        return out


def compare_table(delivered: Path, got: Path) -> dict:
    """A table (tsv, csv) whose bytes differ: its columns, its rows and every cell."""
    c = Cells()
    try:
        sep = "," if got.suffix.lower() == ".csv" else "\t"
        d, g = _read(delivered, sep), _read(got, sep)
    except ValueError as err:
        c.shape(f"not read as a table ({type(err).__name__})")
        return {"status": DIFFERS, **c.record()}
    changed = np.ones(len(d), dtype=bool)
    if list(d.columns) != list(g.columns):
        c.shape("the columns differ")
    elif len(d) != len(g):
        c.shape(f"{len(g)} rows computed, {len(d)} delivered")
    else:
        changed, _ = c.frames(d, g)
    return {"status": c.state(EQUAL), "rows": len(d), "compared": len(d),
            "identical": int((~changed).sum()), "not_recomputed": 0, **c.record()}


def compare_json(delivered: Path, got: Path) -> dict:
    """A JSON record whose bytes differ: its keys, its lists' lengths and every value."""
    c = Cells()
    try:
        a = json.loads(delivered.read_text(encoding="utf-8"))
        b = json.loads(got.read_text(encoding="utf-8"))
    except ValueError as err:
        c.shape(f"not read as JSON ({type(err).__name__})")
        return {"status": DIFFERS, **c.record()}

    def walk(x, y, at: str) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                c.shape(f"{at or '.'}: the keys differ")
            for k in x:
                if k in y:
                    walk(x[k], y[k], f"{at}.{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                c.shape(f"{at or '.'}: {len(y)} items computed, {len(x)} delivered")
            else:
                for i, (u, v) in enumerate(zip(x, y)):
                    walk(u, v, f"{at}[{i}]")
        elif isinstance(x, (dict, list)) or isinstance(y, (dict, list)):
            c.shape(f"{at or '.'}: not the same kind of value")
        else:
            c.cell(x, y, at or ".")

    walk(a, b, "")
    return {"status": c.state(EQUAL), **c.record()}


def compare_workbook(delivered: Path, got: Path) -> dict:
    """A workbook whose bytes differ (its compressed bytes can differ by platform): the
    sheets' names and order, each sheet's rows and columns, every cell."""
    import openpyxl
    from openpyxl.utils import get_column_letter
    c = Cells()
    try:
        a, b = openpyxl.load_workbook(delivered), openpyxl.load_workbook(got)
    except Exception as err:                       # not a workbook: a zip or XML error
        c.shape(f"not read as a workbook ({type(err).__name__})")
        return {"status": DIFFERS, **c.record()}
    if a.sheetnames != b.sheetnames:
        c.shape("the sheets differ (their names or their order)")
    else:
        for s in a.sheetnames:
            x, y = a[s], b[s]
            if (x.max_row, x.max_column) != (y.max_row, y.max_column):
                c.shape(f"{s}: {y.max_row} rows and {y.max_column} columns computed, "
                        f"{x.max_row} and {x.max_column} delivered")
                continue
            for i, (r, q) in enumerate(zip(x.iter_rows(values_only=True),
                                           y.iter_rows(values_only=True)), 1):
                for j, (u, v) in enumerate(zip(r, q), 1):
                    c.cell(u, v, f"{s}!{get_column_letter(j)}{i}")
    return {"status": c.state(CELLS_EQUAL, CELLS_IDENTICAL), **c.record()}


def compare_rows(delivered: Path, got: Path) -> dict | None:
    """The delivered table's rows of the predictors that are not withheld against the rows
    computed again: as text, and where the text differs, cell by cell with the tolerance;
    the withheld predictors' rows counted as not recomputed. None for a table without a
    predictor column (compared whole: compare_table)."""
    d, g = _read(delivered), _read(got)
    cols = [c for c in MODEL_COLUMNS if c in d.columns]
    if not cols:
        return None
    gone = set(predictors.RESTRICTED_PREDICTORS)
    withheld = d[cols].isin(gone).any(axis=1)
    keep = d[~withheld].reset_index(drop=True)
    out = {"rows": len(d), "compared": len(keep), "not_recomputed": int(withheld.sum()),
           "how": "rows by predictor"}
    if list(g.columns) != list(d.columns) or len(g) != len(keep):
        return {"status": DIFFERS, **out, "identical": 0, "max_rel_diff": None,
                "note": f"columns or row count differ ({len(g)} computed, {len(keep)} expected)"}
    c = Cells()
    changed, bad = c.frames(keep, g)
    out = {"status": DIFFERS if bad.any() else ROWS_EQUAL if changed.any() else ROWS_IDENTICAL,
           **out, "identical": int((~changed).sum()), **c.record()}
    if bad.any():
        rows = keep[bad]
        out["differing"] = [{k: rows.iloc[i][k] for k in cols + [x for x in ("gene", "stratum")
                                                                if x in rows.columns]}
                            for i in range(min(10, len(rows)))]
    return out


def _json_keys(a, b, p="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{p}.{k}")
            else:
                out += _json_keys(a[k], b[k], f"{p}.{k}")
        return out
    return [] if a == b else [p or "."]


def compare_file(delivered: Path, got: Path, kind: str) -> dict:
    """One output against the delivered file: its bytes, and where they differ its content."""
    if not delivered.exists():
        return {"status": NOT_DELIVERED, "max_rel_diff": None}
    suffix = got.suffix.lower()
    if delivered.read_bytes() == got.read_bytes():
        n = len(_read(got)) if suffix == ".tsv" else None
        return {"status": IDENTICAL, "rows": n, "compared": n, "identical": n,
                "not_recomputed": 0, "max_rel_diff": 0.0}
    if suffix in IMAGE_SUFFIXES:
        return {"status": IMAGE, "max_rel_diff": None}
    if suffix == ".xlsx":
        return compare_workbook(delivered, got)
    if suffix == ".json":
        r = compare_json(delivered, got)
        unread = r.get("note", "").startswith("not read")
        if kind == "predictors" and r["status"] == DIFFERS and not unread:
            # a predictor analysis's record summarises over all predictors: it differs where
            # the withheld ones are left out, and is reported, not compared
            keys = _json_keys(json.loads(delivered.read_text(encoding="utf-8")),
                              json.loads(got.read_text(encoding="utf-8")))
            return {"status": SUMMARY, "max_rel_diff": None,
                    "json_keys_that_differ": keys[:20], "n_json_keys_that_differ": len(keys)}
        return r
    if suffix in (".tsv", ".csv"):
        r = compare_rows(delivered, got) if kind == "predictors" and suffix == ".tsv" else None
        return r if r is not None else compare_table(delivered, got)
    return {"status": DIFFERS, "max_rel_diff": None}


def delivered_for(module: str, rel: Path) -> Path:
    if module == "figures":
        return paths.path("figures") / rel
    if module == "supplement_tables":
        return paths.path("supplement") / rel
    return paths.RESULTS / rel


def selected(only: list[str] | None = None) -> list[tuple]:
    """The analyses to run: all, or those named, or those of the layers named."""
    return [r for r in RUNS if not only or r[0] in only or r[1] in only]


def verify(scratch: Path, only: list[str] | None = None) -> dict:
    report = {"not_run": NOT_RUN, "not_run_here": {}, "runs": []}
    for module, kind, extra in selected(only):
        if module in NETWORK and not network_allowed():
            report["not_run_here"][module] = NETWORK[module] + "; set ATLAS_NETWORK_TESTS=1"
            print(f"{module:30s} {kind:11s} not run: {report['not_run_here'][module]}", flush=True)
            continue
        out = scratch / module
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        cmd = ([PY, "-B", str(paths.REPO / "figures" / "v6" / "build_all.py"), "--out", str(out)]
               if module == "figures" else
               [PY, "-B", "-m", "atlas.verify_public", "--one", module, "--out", str(out),
                "--extra", " ".join(extra)])
        r = subprocess.run(cmd,
                           cwd=paths.REPO, env={**os.environ, "PYTHONPATH": str(paths.REPO / "src")},
                           capture_output=True, text=True)
        entry = {"module": module, "kind": kind, "seconds": round(time.time() - t0, 1),
                 "exit": r.returncode, "outputs": {}}
        if r.returncode:
            entry["error"] = r.stderr[-600:]
        for got in sorted(p for p in out.rglob("*") if p.is_file()):
            rel = got.relative_to(out)
            if module == "figures" and rel.parts[0] == paths.name("figures"):
                rel = Path(*rel.parts[1:])
            entry["outputs"][str(rel)] = compare_file(delivered_for(module, rel), got, kind)
        report["runs"].append(entry)
        print(_line(entry), flush=True)
    return report


def _line(e: dict) -> str:
    o = e["outputs"].values()
    st = {}
    for x in o:
        st[x["status"]] = st.get(x["status"], 0) + 1
    comp = sum(x.get("compared") or 0 for x in o)
    same = sum(x.get("identical") or 0 for x in o)
    nr = sum(x.get("not_recomputed") or 0 for x in o)
    rel = max((x.get("max_rel_diff") or 0.0 for x in o), default=0.0)
    return (f"{e['module']:30s} {e['kind']:11s} exit {e['exit']} {e['seconds']:7.1f}s  "
            f"{len(e['outputs'])} outputs {st}; rows compared {comp}, identical {same}, "
            f"not recomputed {nr}; largest relative difference {_g(rel)}")


def failed(report: dict, strict: bool = False) -> list[str]:
    """The analyses that failed and the outputs that differ; with strict (--bytes), every
    output that is not identical, apart from the predictor layer's two states by design."""
    ok = (IDENTICAL,) + BY_DESIGN
    bad = []
    for e in report["runs"]:
        if e["exit"]:
            bad.append(f"{e['module']}: exit {e['exit']}")
        for f, x in e["outputs"].items():
            if x["status"] == DIFFERS or (strict and x["status"] not in ok):
                bad.append(f"{e['module']}: {f} ({x['status']})")
    return bad


def states(report: dict) -> tuple[dict, float]:
    """How many outputs are in each state, and the largest relative difference of all."""
    n, rel = {}, 0.0
    for e in report["runs"]:
        for x in e["outputs"].values():
            n[x["status"]] = n.get(x["status"], 0) + 1
            if x.get("max_rel_diff") is not None:
                rel = max(rel, x["max_rel_diff"])
    order = [s for s in STATES if s in n] + sorted(s for s in n if s not in STATES)
    return {s: n[s] for s in order}, rel


def summary_line(report: dict) -> str:
    """The states' counts and the largest relative difference: a run whose outputs are all
    byte for byte the delivered ones reads apart from one that passes by the tolerance."""
    n, rel = states(report)
    return (f"{sum(n.values())} outputs: " + ", ".join(f"{s} {k}" for s, k in n.items())
            + f"; largest relative difference {_g(rel)}")


def _g(x: float) -> str:
    return "0" if x == 0 else f"{x:.2g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--only", default="",
                    help="analyses or layers (manuscript, ceilings, predictors), comma-separated")
    ap.add_argument("--report", type=Path, default=None,
                    help="write the report (JSON) here (default: the scratch directory)")
    ap.add_argument("--bytes", action="store_true",
                    help="byte for byte: every output identical, apart from the predictor "
                         "layer's two states by design (the recorded environment)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--extra", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:
        run_one(a.one, a.out, a.extra.split())
        return 0
    if paths.full_path("score_matrix").exists() or paths.full_path("external_scores").exists():
        print("[verify-public] the full score tables are present: this checks the public "
              "versions only where they are the tables read (an extracted release archive)",
              file=sys.stderr)
    scratch = a.scratch or Path(tempfile.mkdtemp(prefix="verify_public_"))
    report = verify(scratch, [m for m in a.only.split(",") if m] or None)
    bad = failed(report, a.bytes)
    report["mode"] = "bytes" if a.bytes else "content where the bytes differ"
    report["platform"] = " ".join(paths.this_platform())
    report["recorded_platform"] = paths.on_recorded_platform()
    report["states"], report["max_rel_diff"] = states(report)
    report["failed"] = bad
    report["seconds"] = round(sum(e["seconds"] for e in report["runs"]), 1)
    target = a.report or scratch / "verify_public_report.json"
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    here = report["not_run_here"]
    slow = sorted(report["runs"], key=lambda e: -e["seconds"])[:3]
    slowest = ", ".join(e["module"] + " " + _hours(e["seconds"]) for e in slow)
    print(f"[verify-public] {len(report['runs'])} analyses in {_hours(report['seconds'])}"
          + (f"; the slowest: {slowest}" if slow else ""))
    print(f"[verify-public] report: {target}")
    print(f"[verify-public] {summary_line(report)}")
    verdict = (f"{len(bad)} failed: " + "; ".join(bad[:10]) if bad else
               "byte for byte (--bytes): every output identical, or in one of the predictor "
               "layer's two states by design" if a.bytes else
               "no output differs (compared by content where the bytes differ)")
    print(f"[verify-public] {len(report['runs'])} analyses"
          + (f" ({len(here)} not run here: {', '.join(here)})" if here else "") + "; " + verdict)
    return 1 if bad else 0


def _hours(seconds: float) -> str:
    h, m = divmod(int(round(seconds / 60)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min" if m else f"{seconds:.0f} s"


if __name__ == "__main__":
    raise SystemExit(main())
