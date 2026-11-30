"""The functional measurements of the five additional genes, one row per SNV the analysis
uses: results/additional_genes_measurements_v1.tsv and its provenance record.

With the frozen matrix of the seven atlas genes (data/frozen/frozen-matrix-v1.parquet),
this table is the matrix of functional measurements the manuscript describes: it holds no
predictor score and no annotation of the variants' consequence.

The rows: every SNV of the five score sets of atlas.external_reliability (CTCF, SFPQ,
RAD51D, XRCC2, SBDS), each with a score and a standard error. The coding and UTR SNVs
serve the ceilings and the control classes (Table 1's coding and UTR column); the
intronic ones are the SNVs of results/external_scores_v2.parquet, the table the analysis
reads for them.

The columns:
  gene, score_set              the gene and the MaveDB score set (URN)
  variant_urn, hgvs_nt, hgvs_c the variant's URN and its name on the score set's
                               transcript, with and without the transcript
  variant_id, chrom, pos, ref, alt
                               GRCh38: the variant placed by atlas.mapping on the score
                               set's transcript, as atlas.external_coding places it (the
                               transcript model, anchored by the MANE Select exons, on the
                               release-112 sequence; the reference base checked there).
                               The intronic SNVs land on results/external_scores_v2's
                               coordinates and the synonymous ones on
                               results/external_coding_consequence_v1's (checked); empty
                               where the mapping fails (counted in the record)
  region                       atlas.evaluate.classify_region on hgvs_c
  score, standard_error        as deposited
  functional_pathogenicity     -score: higher means more damaging (atlas.mapping's rule)
  deposited_probability_abnormal
                               the score set's gmm_density_abnormal; the analysis calls a
                               variant abnormal above 0.5 (atlas.deposit_classes)

The checks (each failure stops the module): the rows of each gene and region are Table
1's numbers (results/table1_v6.tsv); the scores, standard errors and functional
pathogenicity equal, value for value, those of the tables the analysis reads (the
deposits; external_scores_v2 for the intronic SNVs; external_coding_consequence_v1 for
the coding SNVs); the coordinates of the intronic and synonymous SNVs are those of the same
two tables; no column bears the name of a predictor of atlas.predictors. Placing the
variants needs data/refs/ and the transcript models under data/raw/reference/ (as
atlas.external_coding does).

The score sets are CC0 (their MaveDB records); this table is released under CC BY 4.0.

    python -m atlas.additional_measurements [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import external_reliability as er
from atlas import paths, population, predictors

COLUMNS = ["gene", "score_set", "variant_urn", "hgvs_nt", "hgvs_c", "variant_id", "chrom",
           "pos", "ref", "alt", "region", "score", "standard_error", "functional_pathogenicity",
           "deposited_probability_abnormal"]
GENES = ["CTCF", "RAD51D", "SBDS", "SFPQ", "XRCC2"]
REGION_COLUMN = {"coding_or_utr": "Coding and UTR", "splice_1_2": "±1–2 bp",
                 "splice_3_10": "3–10 bp", "splice_11_50": "11–50 bp", "splice_deep": ">50 bp"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deposits() -> pd.DataFrame:
    """Every SNV of the five score sets, as deposited, with its region."""
    out = []
    for urn, spec in er.EXTERNAL.items():
        if spec["method"] != "se":
            continue
        d = er.load_deposit(urn)
        d = d[er.deposit_population(d["hgvs_c"]) == population.SNV]
        score = pd.to_numeric(d["score"], errors="coerce")
        se = pd.to_numeric(d[spec["se"]], errors="coerce")
        out.append(pd.DataFrame({
            "gene": spec["gene"], "score_set": urn, "variant_urn": d["accession"].to_numpy(),
            "hgvs_nt": d["hgvs_nt"].to_numpy(), "hgvs_c": d["hgvs_c"].to_numpy(),
            "region": d["region"].to_numpy(), "score": score.to_numpy(float),
            "standard_error": se.to_numpy(float), "functional_pathogenicity": -score.to_numpy(float),
            "deposited_probability_abnormal": pd.to_numeric(
                d["gmm_density_abnormal"], errors="coerce").to_numpy(float)}))
    t = pd.concat(out, ignore_index=True)
    if t[["score", "standard_error"]].isna().any().any():
        raise SystemExit("a deposited SNV without a score or a standard error")
    return t


def place(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """GRCh38 for every SNV, by atlas.external_coding's transcript maps."""
    from atlas import external_coding as ec
    from atlas.mapping import MappingFailure, map_variant
    fasta = ec.Fasta()
    t = t.copy()
    t["chrom"], t["pos"], t["ref"], t["alt"] = None, pd.NA, None, None
    failures = {}
    for gene in GENES:
        tmap, rseq, check, _ = ec.transcript_map(gene, fasta)
        if not check["spliced_genome_equals_model"]:
            raise SystemExit(f"{gene}: the spliced genome is not the transcript model")
        rows = t.index[t["gene"] == gene]
        for i in rows:
            try:
                pos, ref, alt = map_variant(tmap, rseq, t.at[i, "hgvs_c"])
            except MappingFailure as exc:
                failures[f"{gene} {exc.category}"] = failures.get(f"{gene} {exc.category}", 0) + 1
                continue
            t.at[i, "chrom"], t.at[i, "pos"], t.at[i, "ref"], t.at[i, "alt"] = tmap.chrom, pos, ref, alt
    t["pos"] = t["pos"].astype("Int64")
    ok = t["pos"].notna()
    t["variant_id"] = None
    t.loc[ok, "variant_id"] = (t.loc[ok, "chrom"].astype(str) + "-" + t.loc[ok, "pos"].astype(str)
                               + "-" + t.loc[ok, "ref"].astype(str) + "-" + t.loc[ok, "alt"].astype(str))
    return t, failures


def build() -> tuple[pd.DataFrame, dict]:
    t, failures = place(deposits())
    ext = pd.read_parquet(paths.path("external_scores"))
    cod = pd.read_parquet(paths.path("external_coding_consequence"))
    t = t[COLUMNS].sort_values(["gene", "region", "variant_urn"], kind="stable").reset_index(drop=True)
    chk = checks(t, ext, cod)
    chk["mapping_failures"] = failures
    return t, chk


def _bitwise(a: pd.Series, b: pd.Series) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))


def checks(t: pd.DataFrame, ext: pd.DataFrame, cod: pd.DataFrame) -> dict:
    out = {}
    # the rows of each gene and region: Table 1's numbers
    t1 = pd.read_csv(paths.path("table1"), sep="\t", dtype=str).set_index("Gene")
    got = t.groupby(["gene", "region"]).size()
    bad = []
    for g in GENES:
        for r, col in REGION_COLUMN.items():
            want = int(str(t1.at[g, col]).replace(",", ""))
            if int(got.get((g, r), 0)) != want:
                bad.append(f"{g} {r}: {int(got.get((g, r), 0))} rows, Table 1 {want}")
    out["rows_by_gene_and_region_equal_table_1"] = not bad
    # the intronic SNVs: external_scores_v2's rows, values equal
    intr = t[t["region"] != "coding_or_utr"].set_index("variant_urn")
    e = ext.set_index("variant_urn")
    same_set = set(intr.index) == set(e.index) and len(intr) == len(e)
    out["intronic_rows_are_external_scores_rows"] = same_set
    if same_set:
        e = e.loc[intr.index]
        out["intronic_values_equal_external_scores"] = all(
            _bitwise(intr[c], e[c]) for c in ("score", "standard_error", "functional_pathogenicity"))
        out["intronic_region_equals_external_scores_stratum"] = bool((intr["region"] == e["stratum"]).all())
    # the coding SNVs the consequence table holds: values equal
    c = cod.set_index("variant_urn")
    cr = t[t["region"] == "coding_or_utr"].set_index("variant_urn")
    held = cr.index.intersection(c.index)
    out["coding_rows_in_the_consequence_table"] = int(len(held))
    out["coding_rows_not_in_the_consequence_table"] = int(len(cr) - len(held))
    out["consequence_table_rows_all_here"] = bool(set(c.index) <= set(cr.index))
    out["coding_values_equal_consequence_table"] = all(
        _bitwise(cr.loc[held, k], c.loc[held, k]) for k in ("score", "standard_error", "functional_pathogenicity"))
    # the coordinates: those of the two tables where they give them
    loc = ["variant_id", "chrom", "pos", "ref", "alt"]
    tt = t.set_index("variant_urn")
    for name, src in (("intronic", e if same_set else ext.set_index("variant_urn")),
                      ("synonymous", c[c["variant_id"].notna()])):
        k = src.index.intersection(tt.index)
        a = tt.loc[k, loc].astype(str)
        b = src.loc[k, loc].astype(str)
        out[f"{name}_coordinates_equal_the_analysis"] = bool(len(k) == len(src) and (a.values == b.values).all())
    out["placed"] = int(t["variant_id"].notna().sum())
    # no predictor's column
    names = set(predictors.PREDICTORS) | set(predictors.AUXILIARY) | set(predictors.EXTERNAL) \
        | set(getattr(predictors, "RESTRICTED_COLUMNS", ())) | {"consequence"}
    out["no_predictor_column"] = not (set(t.columns) & names)
    out["holds"] = all(v for k, v in out.items() if isinstance(v, bool))
    if bad:
        out["row_count_differences"] = bad
    return out


def record(t: pd.DataFrame, chk: dict, out: Path) -> dict:
    deps = {urn: {"file": f"data/raw/mavedb_external/urn_mavedb_{urn.split(':')[-1]}/scores.csv",
                  "sha256": sha256_file(er.RAW / f"urn_mavedb_{urn.split(':')[-1]}" / "scores.csv")}
            for urn, spec in er.EXTERNAL.items() if spec["method"] == "se"}
    return {
        "file": f"results/{paths.name('additional_measurements')}",
        "sha256": sha256_file(out),
        "written_by": "atlas.additional_measurements",
        "rows": int(len(t)),
        "rows_by_gene_and_region": {f"{g} {r}": int(n) for (g, r), n in
                                    t.groupby(["gene", "region"]).size().items()},
        "columns": COLUMNS,
        "read": {"deposits": deps,
                 "external_scores": {"file": f"results/{paths.name('external_scores')}",
                                     "sha256": sha256_file(paths.path("external_scores"))},
                 "external_coding_consequence": {
                     "file": f"results/{paths.name('external_coding_consequence')}",
                     "sha256": sha256_file(paths.path("external_coding_consequence"))},
                 "table1": {"file": f"results/{paths.name('table1')}",
                            "sha256": sha256_file(paths.path("table1"))}},
        "licence": {"score_sets": "CC0 1.0 (their MaveDB records)", "this_table": "CC BY 4.0"},
        "checks": chk,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    t, chk = build()
    if not chk["holds"]:
        print(json.dumps(chk, indent=1), file=sys.stderr)
        raise SystemExit("[additional_measurements] a check fails; nothing written")
    a.out.mkdir(parents=True, exist_ok=True)
    out = paths.path("additional_measurements", a.out)
    t.to_csv(out, sep="\t", index=False, lineterminator="\n")
    prov = record(t, chk, out)
    paths.path("additional_measurements_provenance", a.out).write_text(
        json.dumps(prov, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[additional_measurements] {len(t):,} rows -> {out}; checks hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
