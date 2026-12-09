"""The rank-scale ceiling of a table of scores and standard errors (A8).

The manuscript recommends reporting each correlation against a measurement beside the
rank-scale ceiling of the same variants. This module estimates that ceiling for any table
that gives each variant a score and a standard error, under the manuscript's
deposited-error model: Gaussian errors on one pooled scale, sqrt(mean(SE^2)) of the
variants, the model of the MaveDB score sets (atlas.mavedb_rank_ceilings) and of the atlas
genes' own errors (atlas.error_models, model own). The estimate is
atlas.rank_ceiling.estimate_cell, unchanged: the point estimate, its bootstrap interval,
the no-signal floor and, for a predictor, rho / ceiling on the same resamples. This module
reads the table, applies the rules below and reports the result.

Not done here: the neutral-variant model, which needs a neutral class (in the manuscript,
synonymous SNVs with a SpliceAI delta score below 0.1) that a table of scores and errors
does not give (atlas.error_models, model neutral); standard errors from replicate columns;
parallel processes.

The rules:
  rows       a row counts where its score and standard error are finite numbers and the
             standard error is above 0; the other rows are dropped and counted. Fewer than
             MIN_N (30) rows counted: refused, as the manuscript estimates no ceiling on
             fewer variants.
  ids        the variants' identifiers (--id), unique over the rows counted; without
             them, the row number (1 for the first row below the header).
  seeds      from the key ("rank", "table", NAME, "all", "all", "own", the sha256 of the
             sorted identifiers joined by newlines), as atlas.rank_ceiling.cell_key builds
             one; NAME is --name, by default the table's file name. The same table gives
             the same numbers on every run, and another name other resamples. The function
             also takes a key itself (the tests reproduce MaveDB's ceilings with theirs).
  predictor  a column with a finite value on every row counted (else refused: restrict
             the table to the variants the predictor scored first). Its Spearman rho with
             the score (average ranks for ties) and, where the ceiling is estimable, rho /
             ceiling with the 2.5% and 97.5% quantiles of rho / ceiling over the same
             resamples (each resample its own rho and ceiling). Where the ceiling is not
             estimable, rho / ceiling is not given, as in the manuscript. The direction is
             the user's: a predictor whose high values go with low scores gives a negative
             rho.

The result (and the JSON the command writes):
  n, n_dropped           the rows counted and the rows dropped
  pooled_se              the error scale, sqrt(mean(SE^2)) of the rows counted
  ceiling                the rank-scale ceiling: the square root of the expected Spearman rho
                         between two independent measurements of the same variants
  ceiling_lo, ceiling_hi its 95% interval, from bootstrap resamples of the variants
  floor                  the no-signal floor: the 95th percentile of the estimates on data
                         sets without any effect (pooled_se times standard normal errors)
  estimable              the interval's lower bound above the floor
  variance_scale_ceiling sqrt(max(0, 1 - mean(SE^2) / var(score))), the variance with ddof
                         1 on the rows counted in the table's order, as
                         atlas.mavedb_rank_ceilings computes it
  rank_reliability       the expected Spearman rho itself
  predictors             per predictor: rho, rho_over_ceiling, rho_over_ceiling_lo and
                         rho_over_ceiling_hi, and a note where rho / ceiling is not given
  bootstrap, nulls       the bootstrap resamples and the data sets without effect
  seed, null_seed        the seeds of the resamples and of the data sets without effect
  name, seconds          the name in the key; the time taken
The defaults are the manuscript's: 1,000 resamples and 500 data sets without effect.

Usage (PYTHONPATH=src):
    python -m atlas.ceiling TABLE [--score score] [--se se] [--id COLUMN]
                                  [--predictor COLUMN ...] [--name NAME]
                                  [--bootstrap 1000] [--nulls 500] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import rank_ceiling as rc
from atlas.error_models import MIN_N


class TableError(ValueError):
    """A table the rules refuse."""


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


def _finite(x) -> np.ndarray:
    return pd.to_numeric(pd.Series(x).reset_index(drop=True), errors="coerce").to_numpy(float)


def _json_value(v):
    if isinstance(v, dict):
        return {k: _json_value(x) for k, x in v.items()}
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return v


def estimate_table(score, se, ids=None, predictors: dict | None = None, *, name: str = "table",
                   key: tuple | None = None, bootstrap: int = rc.B, nulls: int = rc.NULLS) -> dict:
    """The rank-scale ceiling of the variants with a score and a standard error (the rules
    and the fields in the module's docstring). score, se, ids and each predictor's values
    are aligned, one per variant; key, if given, replaces the one built from name and ids."""
    t0 = time.time()
    y_all, se_all = _finite(score), _finite(se)
    if len(y_all) != len(se_all):
        raise TableError("the scores and the standard errors differ in length")
    n_all = len(y_all)
    ids_all = [str(i) for i in range(1, n_all + 1)] if ids is None else list(ids)
    if len(ids_all) != n_all:
        raise TableError("the identifiers and the scores differ in length")
    keep = np.isfinite(y_all) & np.isfinite(se_all) & (se_all > 0)
    n, n_dropped = int(keep.sum()), int(n_all - keep.sum())
    if n < MIN_N:
        raise TableError(f"{n} rows have a finite score and a standard error above 0 "
                         f"({n_dropped} dropped); a ceiling needs at least {MIN_N}")
    ids_c = [ids_all[i] for i in np.flatnonzero(keep)]
    if any(_missing(i) for i in ids_c):
        raise TableError("a row counted has no identifier")
    ids_c = [str(i) for i in ids_c]
    seen, twice = set(), []
    for i in ids_c:
        if i in seen and i not in twice:
            twice.append(i)
        seen.add(i)
    if twice:
        raise TableError(f"{len(twice)} identifiers come more than once among the rows "
                         f"counted, e.g. {', '.join(twice[:3])}")
    y, s = y_all[keep], se_all[keep]
    preds = {}
    for p, values in (predictors or {}).items():
        x = _finite(values)
        if len(x) != n_all:
            raise TableError(f"the predictor {p} and the scores differ in length")
        x = x[keep]
        bad = int((~np.isfinite(x)).sum())
        if bad:
            raise TableError(f"the predictor {p} has no value on {bad} of the {n} rows counted; "
                             f"restrict the table to the variants it scored first")
        preds[p] = x
    # the variance-scale ceiling, as atlas.mavedb_rank_ceilings computes it (pandas, in the
    # table's order, the variance with ddof 1)
    var = float(pd.Series(y).var())
    if not var > 0:
        raise TableError("the scores of the rows counted do not vary")
    rel_v = 1 - float((pd.Series(s) ** 2).mean()) / var
    vsc = float(np.sqrt(max(0.0, rel_v)))
    if key is None:
        key = rc.cell_key("table", name, "all", "all", "own", rc.set_sha(ids_c))
    res = rc.estimate_cell(ids_c, y, s, key, em=rc.ErrorModel(), b=bootstrap, nulls=nulls,
                           predictors=preds or None, pooled=True)
    order = np.argsort(np.asarray(ids_c), kind="stable")       # estimate_cell's order
    out_p = {}
    for p, x in preds.items():
        rho = rc.spearman(x[order], y[order])
        real = res["realisation"][p]
        e = {"rho": rho, "rho_over_ceiling": None, "rho_over_ceiling_lo": None,
             "rho_over_ceiling_hi": None, "note": None}
        if not math.isfinite(rho):
            e["note"] = "the predictor gives every variant the same score: rho is undefined"
        elif not (res["estimable"] and res["ceiling"] > 0):
            e["note"] = ("the ceiling is not estimable (the lower bound of its interval does "
                         "not exceed the no-signal floor): rho / ceiling is not given")
        else:
            e |= {"rho_over_ceiling": rho / res["ceiling"],
                  "rho_over_ceiling_lo": real["realisation_lo"],
                  "rho_over_ceiling_hi": real["realisation_hi"]}
        out_p[p] = e
    out = {"n": n, "n_dropped": n_dropped, "pooled_se": res["pooled_scale"],
           "ceiling": res["ceiling"], "ceiling_lo": res["ceiling_lo"],
           "ceiling_hi": res["ceiling_hi"], "floor": res["floor"], "estimable": res["estimable"],
           "variance_scale_ceiling": vsc, "rank_reliability": res["rank_reliability"],
           "predictors": out_p, "bootstrap": res["bootstrap_B"], "nulls": res["nulls"],
           "seed": res["seed"], "null_seed": res["null_seed"], "name": name,
           "seconds": round(time.time() - t0, 1)}
    return _json_value(out)


# ======================================================================================
# the command
# ======================================================================================
def _f(v, d: int = 2) -> str:
    return "undefined" if v is None else f"{v:.{d}f}"


def paragraph(r: dict, table: str) -> str:
    """The result in words, the numbers rounded (the JSON holds them in full)."""
    t = (f"{table}: {r['n']:,} variants counted, {r['n_dropped']:,} dropped (a variant counts "
         f"where its score and standard error are finite and the standard error is above 0). "
         f"Deposited-error model: Gaussian errors with one pooled standard error, "
         f"{r['pooled_se']:.3g}. Rank-scale ceiling {_f(r['ceiling'])} (95% interval "
         f"{_f(r['ceiling_lo'])} to {_f(r['ceiling_hi'])}, {r['bootstrap']:,} bootstrap "
         f"resamples); no-signal floor {_f(r['floor'])} ({r['nulls']:,} data sets without "
         f"effect). ")
    t += ("The ceiling is estimable: the lower bound of its interval is above the floor. "
          if r["estimable"] else
          "The ceiling is not estimable: the lower bound of its interval does not exceed the "
          "floor, so no rho / ceiling is reported. ")
    t += f"Variance-scale ceiling of the same variants: {_f(r['variance_scale_ceiling'])}."
    for p, e in r["predictors"].items():
        t += f" {p}: rho {_f(e['rho'])}"
        if e["rho_over_ceiling"] is not None:
            t += (f", rho / ceiling {_f(e['rho_over_ceiling'])} (95% interval "
                  f"{_f(e['rho_over_ceiling_lo'])} to {_f(e['rho_over_ceiling_hi'])}).")
        else:
            t += "; rho / ceiling not given."
    t += f" Seeds {r['seed']} and {r['null_seed']}."
    return textwrap.fill(t, 88)


def _positive(v: str) -> int:
    k = int(v)
    if k < 1:
        raise argparse.ArgumentTypeError("a whole number above 0")
    return k


def read_table(path: Path, id_column: str | None = None) -> pd.DataFrame:
    """A CSV or TSV file in UTF-8: a tab in the header line makes it TSV. The identifiers
    are read as text; the numbers as atlas.mavedb_rank_ceilings reads a score table."""
    with open(path, encoding="utf-8-sig") as fh:
        head = fh.readline()
    sep = "\t" if "\t" in head else ","
    return pd.read_csv(path, sep=sep, low_memory=False, encoding="utf-8-sig",
                       dtype={id_column: str} if id_column else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m atlas.ceiling",
        usage="%(prog)s TABLE [--score COLUMN] [--se COLUMN] [--id COLUMN]\n"
              "       [--predictor COLUMN ...] [--name NAME] [--bootstrap N] [--nulls N]\n"
              "       [--out FILE]",
        description="The rank-scale ceiling of a table of scores and standard errors, with its "
                    "95% interval and no-signal floor, under the deposited-error model "
                    "(Gaussian errors on one pooled scale). One row per variant.",
        epilog="The rules and the fields of the JSON are in the docstring of atlas.ceiling and "
               "in the README. The neutral-variant model needs a neutral class, which a table "
               "of scores and errors does not give: atlas.error_models.")
    ap.add_argument("table", type=Path, metavar="TABLE",
                    help="a CSV or TSV file with a header line, one row per variant")
    ap.add_argument("--score", default="score", metavar="COLUMN",
                    help="the column of scores (default: score)")
    ap.add_argument("--se", default="se", metavar="COLUMN",
                    help="the column of standard errors (default: se)")
    ap.add_argument("--id", metavar="COLUMN", help="the column of the variants' identifiers, "
                                                   "unique (default: the row number)")
    ap.add_argument("--predictor", action="extend", nargs="+", default=[], metavar="COLUMN",
                    help="a predictor's column, scored on every variant counted: its "
                         "Spearman rho with the score and rho / ceiling (may be given "
                         "more than once)")
    ap.add_argument("--name", help="the name that, with the identifiers, sets the seeds "
                                   "(default: the table's file name)")
    ap.add_argument("--bootstrap", type=_positive, default=rc.B, metavar="N",
                    help=f"bootstrap resamples (default: {rc.B})")
    ap.add_argument("--nulls", type=_positive, default=rc.NULLS, metavar="N",
                    help=f"data sets without effect for the floor (default: {rc.NULLS})")
    ap.add_argument("--out", type=Path, metavar="FILE", help="also write the JSON to this file")
    a = ap.parse_args(argv)
    try:
        df = read_table(a.table, a.id)
        cols = [a.score, a.se] + ([a.id] if a.id else []) + a.predictor
        missing = [c for c in dict.fromkeys(cols) if c not in df.columns]
        if missing:
            raise TableError(f"no column {', '.join(missing)} in {a.table.name} (its columns: "
                             f"{', '.join(map(str, df.columns))})")
        r = estimate_table(df[a.score], df[a.se], ids=df[a.id] if a.id else None,
                           predictors={p: df[p] for p in dict.fromkeys(a.predictor)},
                           name=a.name or a.table.name, bootstrap=a.bootstrap, nulls=a.nulls)
    except (TableError, OSError, pd.errors.ParserError) as e:
        print(f"atlas.ceiling: {e}", file=sys.stderr)
        return 1
    text = json.dumps(r, indent=1, ensure_ascii=False)
    print(paragraph(r, a.table.name))
    print()
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
