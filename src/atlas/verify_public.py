"""What a reader without an AlphaGenome key can check on this release (CONVENTIONS.md rule 7):
`make verify-public`.

The release holds no AlphaGenome or AlphaGenome Atlas score; the score matrix and the external
genes' table are public versions without those columns (atlas.public_tables). On them, this
module runs the analyses again into a scratch directory and compares every output with the
delivered file:

  manuscript   the derived quantities, Tables 1 and 2, the six figures and the supplementary
               tables: byte for byte (the manuscript's layer reads no withheld column)
  ceilings     the analyses that use no predictor (the ceilings, the error models and the
               self-test, the validation, the control classes, the MaveDB score sets): byte
               for byte; the comparison of the MaveDB estimators fetches its score tables
               from the MaveDB API and runs only with ATLAS_NETWORK_TESTS=1
  predictors   the analyses by predictor (rho, rho / ceiling, AUROC, the paired comparisons,
               the RNA readout): run with the withheld predictors taken out of
               atlas.predictors' lists, so that each runs as it was written for the others;
               each table's rows of the other predictors compared value for value with the
               delivered rows, the rows of a withheld predictor (or of a pair with one)
               counted as not recomputed; a summary over all predictors (a JSON record) is
               compared whole and, where it differs, reported with the keys that differ.
               The paired comparisons draw their bootstrap from one generator, pair after
               pair; the draws of the withheld pairs are replayed (replay_head_to_head)

Each analysis runs in a process of its own. The report gives, for every output, the rows
compared, the rows identical and the rows not recomputed; the exit status is 1 where a
compared row or a file of the first two kinds differs.

    python -m atlas.verify_public [--scratch DIR] [--only module|layer,...] [--report FILE]

A layer is manuscript, ceilings or predictors (--only manuscript: the manuscript's layer
alone). The report (JSON, with each analysis's seconds) goes to --report, or into the
scratch directory.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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
def _read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def compare_rows(delivered: Path, got: Path) -> dict:
    """The delivered table's rows of the predictors that are not withheld against the rows
    computed again (both read as text); the others counted as not recomputed."""
    d, g = _read(delivered), _read(got)
    cols = [c for c in MODEL_COLUMNS if c in d.columns]
    if not cols:
        same = delivered.read_bytes() == got.read_bytes()
        return {"rows": len(d), "compared": len(d), "identical": len(d) if same else None,
                "not_recomputed": 0, "how": "whole file"}
    gone = set(predictors.RESTRICTED_PREDICTORS)
    withheld = d[cols].isin(gone).any(axis=1)
    keep = d[~withheld].reset_index(drop=True)
    if list(g.columns) != list(d.columns) or len(g) != len(keep):
        return {"rows": len(d), "compared": len(keep), "identical": 0,
                "not_recomputed": int(withheld.sum()), "how": "rows by predictor",
                "note": f"columns or row count differ ({len(g)} computed, {len(keep)} expected)"}
    same = (keep == g).all(axis=1)
    out = {"rows": len(d), "compared": len(keep), "identical": int(same.sum()),
           "not_recomputed": int(withheld.sum()), "how": "rows by predictor"}
    if not same.all():
        bad = keep[~same]
        out["differing"] = [{c: bad.iloc[i][c] for c in cols + [x for x in ("gene", "stratum")
                                                             if x in bad.columns]}
                            for i in range(min(10, len(bad)))]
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
    if not delivered.exists():
        return {"status": "not delivered"}
    if delivered.read_bytes() == got.read_bytes():
        n = len(_read(got)) if got.suffix == ".tsv" else None
        return {"status": "identical", "rows": n, "compared": n, "identical": n, "not_recomputed": 0}
    if kind == "predictors" and got.suffix == ".tsv":
        r = compare_rows(delivered, got)
        ok = r.get("identical") == r["compared"] and "note" not in r
        return {"status": "rows identical" if ok else "differs", **r}
    if got.suffix == ".json":
        keys = _json_keys(json.loads(delivered.read_text()), json.loads(got.read_text()))
        # a predictor analysis's record summarises over all predictors: it differs where the
        # withheld ones are left out, and is reported, not compared row by row
        return {"status": "summary differs" if kind == "predictors" else "differs",
                "json_keys_that_differ": keys[:20], "n_json_keys_that_differ": len(keys)}
    return {"status": "differs"}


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
    return (f"{e['module']:30s} {e['kind']:11s} exit {e['exit']} {e['seconds']:7.1f}s  "
            f"{len(e['outputs'])} outputs {st}; rows compared {comp}, identical {same}, "
            f"not recomputed {nr}")


def failed(report: dict) -> list[str]:
    bad = []
    for e in report["runs"]:
        if e["exit"]:
            bad.append(f"{e['module']}: exit {e['exit']}")
        for f, x in e["outputs"].items():
            if x["status"] == "differs":
                bad.append(f"{e['module']}: {f}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--only", default="",
                    help="analyses or layers (manuscript, ceilings, predictors), comma-separated")
    ap.add_argument("--report", type=Path, default=None,
                    help="write the report (JSON) here (default: the scratch directory)")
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
    bad = failed(report)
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
    print(f"[verify-public] {len(report['runs'])} analyses"
          + (f" ({len(here)} not run here: {', '.join(here)})" if here else "") + "; "
          + ("every output as delivered or its rows of the other predictors identical"
             if not bad else f"{len(bad)} differ: " + "; ".join(bad[:10])))
    return 1 if bad else 0


def _hours(seconds: float) -> str:
    h, m = divmod(int(round(seconds / 60)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min" if m else f"{seconds:.0f} s"


if __name__ == "__main__":
    raise SystemExit(main())
