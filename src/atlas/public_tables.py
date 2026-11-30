"""The public versions of the score tables a reader without an AlphaGenome key needs
(CONVENTIONS.md rule 7): the score matrix (results/score_matrix_atlas_v3_public.parquet) and
the external genes' table (results/external_scores_v2_public.parquet), each the full table
without its AlphaGenome and AlphaGenome Atlas columns (atlas.predictors.RESTRICTED_COLUMNS),
the rows and the other columns as they are. The full tables stay where they are, unchanged;
the release archive leaves them out (atlas.package_release).

Each public table has a record (<name>_public.record.json) that holds no value and no
statistic of the withheld columns:
  full, public          the two files and their sha256
  rows, kept_columns    the public table's rows and columns
  withheld_columns      for each withheld column: its rows, its non-empty values and the
                        SHA-256 of its values (values_sha256_serialisation says how), so that
                        a column recomputed by a reader with a key can be checked against it
  full_provenance       the full table's own provenance record, its fields with no value of
                        the withheld columns (checked: no number of the record equals one of
                        them), home paths written as ~

A reader with an AlphaGenome key rebuilds the full tables from the public versions (see
README.md, 'Recomputing the withheld columns'): the scorers write their outputs, atlas.
alphagenome_official and atlas.alphagenome_atlas assemble them, and --restore puts the columns
back where they were, as atlas.matrix_v3 and atlas.external_scores built them; each column's
values_sha256 and each full table's sha256 are checked against the record.

    python -m atlas.public_tables [--out DIR]     the public versions and their records
    python -m atlas.public_tables --restore       the full tables, from the public versions
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import paths, predictors

TABLES = {"score_matrix": ("score_matrix_public", "score_matrix_public_record",
                           "score_matrix_provenance"),
          "external_scores": ("external_scores_public", "external_scores_public_record",
                              "external_scores_provenance")}
SERIALISATION = ("the column's values in the table's row order, each as the 8-byte IEEE 754 "
                 "double, little-endian; an empty value as the NaN whose bits are "
                 "0x7FF8000000000000; the SHA-256 of these bytes")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def values_sha256(s: pd.Series) -> str:
    a = pd.to_numeric(s, errors="raise").to_numpy(dtype="<f8", na_value=np.nan)
    a = np.where(np.isnan(a), np.float64(np.nan), a).astype("<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def _tilde(x):
    home = str(Path.home())
    if isinstance(x, dict):
        return {k: _tilde(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_tilde(v) for v in x]
    if isinstance(x, str):
        return x.replace(home, "~")
    return x


def _numbers(x, out: list) -> list:
    if isinstance(x, dict):
        for v in x.values():
            _numbers(v, out)
    elif isinstance(x, list):
        for v in x:
            _numbers(v, out)
    elif isinstance(x, float) and x == x and x != int(x):
        out.append(x)
    return out


def public(key: str, results: Path = paths.RESULTS, out: Path = paths.RESULTS) -> dict:
    """Write the public version of one score table and its record; return the record."""
    pub_key, rec_key, prov_key = TABLES[key]
    full = paths.full_path(key, results)
    df = pd.read_parquet(full)
    withheld = predictors.restricted_in(df.columns)
    if not withheld:
        raise SystemExit(f"{full.name}: no withheld column")
    pub = df.drop(columns=withheld)
    if predictors.restricted_in(pub.columns):
        raise SystemExit(f"{full.name}: a withheld column is left")
    target = paths.full_path(pub_key, out)
    out.mkdir(parents=True, exist_ok=True)
    pub.to_parquet(target, index=False)
    back = pd.read_parquet(target)
    if not back.equals(df[list(pub.columns)]):
        raise SystemExit(f"{target.name}: the kept columns are not the full table's")
    prov = json.loads(paths.full_path(prov_key, results).read_text(encoding="utf-8"))
    values = set()
    for c in withheld:
        v = pd.to_numeric(df[c], errors="raise").dropna().to_numpy(float)
        values.update(float(x) for x in v if x != int(x))
    clash = [x for x in _numbers(prov, []) if x in values]
    if clash:
        raise SystemExit(f"{full.name}'s provenance holds {len(clash)} value(s) of a withheld "
                         "column; not merged")
    record = {
        "written_by": "atlas.public_tables",
        "full": {"file": f"results/{full.name}", "sha256": sha256_file(full)},
        "public": {"file": f"results/{target.name}", "sha256": sha256_file(target)},
        "rows": int(len(pub)),
        "full_columns": list(df.columns),
        "kept_columns": list(pub.columns),
        "withheld_columns": {c: {"rows": int(len(df)), "non_empty": int(df[c].notna().sum()),
                                 "values_sha256": values_sha256(df[c])} for c in withheld},
        "values_sha256_serialisation": SERIALISATION,
        "why": ("AlphaGenome and AlphaGenome Atlas scores are for non-commercial research use "
                "and are not redistributed (CONVENTIONS.md rule 7)"),
        "full_provenance": {"file": f"results/{paths.name(prov_key)}", "content": _tilde(prov)},
    }
    paths.full_path(rec_key, out).write_text(json.dumps(record, indent=1, ensure_ascii=False)
                                             + "\n", encoding="utf-8")
    return record


# --------------------------------------------------------------------------------------
# the full tables again, for a reader with a key
# --------------------------------------------------------------------------------------
def withheld_values(key: str, pub: pd.DataFrame) -> pd.DataFrame:
    """The withheld columns, recomputed, in the public table's rows: from the assembled
    AlphaGenome and Atlas tables (results/), as atlas.matrix_v3 and atlas.external_scores
    put them in the full tables."""
    from atlas import external_scores as xs
    from atlas import matrix_v3 as mv
    at = pd.read_parquet(paths.full_path("alphagenome_atlas_scores"))
    if key == "score_matrix":
        frozen = pd.read_parquet(paths.FROZEN, columns=["variant_id"])["variant_id"]
        mv._in_order(pub, frozen, "the public matrix")
        ag = mv._in_order(pd.read_parquet(paths.full_path("alphagenome_official_scores")),
                          frozen, "alphagenome_official_scores")
        snv = mv.is_snv(pub["ref"], pub["alt"]).to_numpy()
        at = mv._in_order(at[at["set"] == "core"].reset_index(drop=True), frozen[snv],
                          "alphagenome_atlas_scores (core)")
        out = pd.DataFrame(index=pub.index)
        for col, src in mv.AG_COLUMNS.items():
            out[col] = ag[src].to_numpy()
        for col in mv.ATLAS_COLUMNS:
            vals = np.full(len(pub), np.nan)
            vals[snv] = at[col].to_numpy(np.float64)
            out[col] = vals
        return out
    ag = xs.read_ag(xs.AG_OUT / "external_scores.tsv")
    ag = ag[["variant_id", "alphagenome_official", *xs.AG_COMPONENTS]].rename(
        columns={**xs.AG_COMPONENTS, **xs.RENAMED})
    at = at[at["set"] == "external"].reset_index(drop=True)
    t = pub[["variant_id"]].merge(ag, on="variant_id", how="left", validate="one_to_one") \
        .merge(at[["variant_id", *predictors.ATLAS]], on="variant_id", how="left",
               validate="one_to_one")
    if not t["variant_id"].equals(pub["variant_id"]):
        raise SystemExit("external genes: the recomputed rows are not the public table's")
    return t.drop(columns="variant_id")


def restore(key: str) -> dict:
    """Write the full table from its public version and the recomputed columns; check them."""
    import hashlib
    pub_key, rec_key, _ = TABLES[key]
    rec = json.loads(paths.full_path(rec_key).read_text(encoding="utf-8"))
    pub = pd.read_parquet(paths.full_path(pub_key))
    w = withheld_values(key, pub)
    full = pub.copy()
    for c in rec["withheld_columns"]:
        full[c] = w[c].to_numpy()
    full = full[rec["full_columns"]]
    bad = [c for c, x in rec["withheld_columns"].items()
           if values_sha256(full[c]) != x["values_sha256"]
           or int(full[c].notna().sum()) != x["non_empty"]]
    target = paths.full_path(key)
    if target.exists():
        raise SystemExit(f"{target.name} is here already; nothing written")
    full.to_parquet(target, index=False)
    got = hashlib.sha256(target.read_bytes()).hexdigest()
    return {"file": f"results/{target.name}", "columns_differing_from_the_record": bad,
            "sha256_equals_the_record": got == rec["full"]["sha256"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    ap.add_argument("--restore", action="store_true",
                    help="the full tables from the public versions and the recomputed columns")
    a = ap.parse_args(argv)
    if a.restore:
        ok = True
        for key in TABLES:
            r = restore(key)
            ok &= r["sha256_equals_the_record"] and not r["columns_differing_from_the_record"]
            print(f"[public] restored {r['file']}: sha256 "
                  f"{'as recorded' if r['sha256_equals_the_record'] else 'DIFFERS from the record'}"
                  + (f"; columns differing: {', '.join(r['columns_differing_from_the_record'])}"
                     if r["columns_differing_from_the_record"] else ""))
        return 0 if ok else 1
    for key in TABLES:
        r = public(key, out=a.out)
        print(f"[public] {r['public']['file']}: {r['rows']:,} rows, {len(r['kept_columns'])} "
              f"columns kept, {len(r['withheld_columns'])} withheld")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
