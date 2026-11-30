"""The manuscript's two main tables (A5.4): results/table1_v6.tsv, results/table2_v6.tsv and
a Markdown preview of both, results/tables_v6_preview.md.

Table 1, the twelve genes: the group (atlas or additional), the MaveDB score set, the
identifier of the source it cites (a DOI, or the score set's URN), the transcript, the error information and how it was checked,
the SNVs in each region, the number of predictors scored, and the rule by which the
score set calls a variant abnormal. Table 2, one row per region: the genes with error
information, the genes with an estimable ceiling, the ceiling's median (range), the
variance-scale ceiling over every gene with error information, rho / ceiling and the
AUROC against the functional calls, each median with its number of genes.

The counts and statistics of both tables are texts of rows of
results/manuscript_summaries_v1.tsv, as the manuscript prints them (two decimals, rounded
once from the full value; counts with thousands separators); nothing is estimated again.
results/table2_v6_keys.tsv names the rows behind every cell of Table 2, and
results/table1_v6_keys.tsv those behind Table 1's counts (A6: the number gate reads both). Names are atlas.manuscript_names'. A dash marks a cell
the manuscript does not report: rho / ceiling where the sets lie outside the model's
range or none is estimable, and the splice predictors' AUROC in the coding and UTR region
and beyond 50 bp. The only typed entries are labels: the identifiers of the cited sources
(the manuscript prints their reference numbers; the number gate maps one to the other,
config/manuscript_contexts.yaml), and the wording of the error-information categories and of the call rules (atlas.manuscript_names.call_rule,
the thresholds read from the rules).

    python -m atlas.main_tables [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from atlas import paths
from atlas.manuscript_names import GENE_GROUP, PREDICTOR as NAME, REGION as REGION_LABEL, call_rule

REGIONS = ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"]
ATLAS_GENES = ["BAP1", "BARD1", "BRCA1", "BRCA2", "PALB2", "RAD51C", "VHL"]
ADDITIONAL_GENES = ["CTCF", "RAD51D", "SBDS", "SFPQ", "XRCC2"]
GENES = ATLAS_GENES + ADDITIONAL_GENES
SPLICE3 = ["spliceai_ds", "pangolin_score", "alphagenome"]
CODING3 = ["bayesdel_addaf", "cadd", "alphamissense"]
# the source each score set cites, by its identifier: a DOI, or for SBDS, whose score set
# has no publication, the score set's URN. PALB2, CTCF and SFPQ are reported in one preprint,
# RAD51D and XRCC2 in another. The manuscript prints the reference numbers; the number gate
# maps each identifier to its number (config/manuscript_contexts.yaml, tables.table1.references)
REFERENCE = {"BRCA1": "doi:10.1038/s41586-018-0461-z", "BAP1": "doi:10.1038/s41588-024-01799-3",
             "RAD51C": "doi:10.1016/j.cell.2024.08.039", "VHL": "doi:10.1038/s41588-024-01800-z",
             "BRCA2": "doi:10.1038/s41586-024-08388-8", "PALB2": "doi:10.64898/2026.02.14.705848",
             "CTCF": "doi:10.64898/2026.02.14.705848", "SFPQ": "doi:10.64898/2026.02.14.705848",
             "BARD1": "doi:10.1101/2025.11.03.25339440", "RAD51D": "doi:10.64898/2026.06.12.731983",
             "XRCC2": "doi:10.64898/2026.06.12.731983", "SBDS": "urn:mavedb:00001284-a-1"}
DASH = "—"
EN = "–"
CODING_NOTE = ("Coding and UTR: the SNVs with a score and a standard error; they serve to "
               "estimate ceilings and to define the control classes only")

TABLE1 = ["Gene", "Group", "MaveDB score set", "Reference", "Transcript", "Error information",
          "Coding and UTR", "±1–2 bp", "3–10 bp", "11–50 bp", ">50 bp",
          "Predictors", "Functional calls", "Note"]
TABLE2 = ["Region", "Genes with error information", "Genes with an estimable ceiling",
          "Ceiling, median (range)", "Variance-scale ceiling, median (range)",
          "ρ / ceiling, median (genes): 1", "ρ / ceiling, median (genes): 2",
          "ρ / ceiling, median (genes): 3", "AUROC, median (genes): SpliceAI",
          "AUROC, median (genes): Pangolin", "AUROC, median (genes): AlphaGenome"]


class Summaries:
    def __init__(self, results: Path) -> None:
        t = pd.read_csv(paths.path("manuscript_summaries", results), sep="\t", dtype=str,
                        keep_default_na=False)
        self.t = t.set_index("key")

    def value(self, key: str) -> float:
        return float(self.t.at[key, "value"])

    def text(self, key: str) -> str:
        return self.t.at[key, "text"]


# --------------------------------------------------------------------------------------
# Table 1
# --------------------------------------------------------------------------------------
def error_information(results: Path) -> dict[str, str]:
    """Per gene, from the records of the checks (assay_aux_v2's provenance for the atlas
    genes, external_reliability_v4's se_check for the additional genes)."""
    prov = json.loads(paths.path("assay_aux_provenance", results).read_text())["assays"]
    out = {}
    for rec in prov.values():
        carried = " ".join(rec["carried"])
        if "fitness_reps" in carried:
            out[rec["gene"]] = "Replicate scores (their mean is the score)"
        elif "validated, by ci" in carried:
            out[rec["gene"]] = "Standard errors, checked against the deposited 95% interval"
        elif "validated, by test_statistic" in carried:
            out[rec["gene"]] = "Standard errors, checked against the deposited test statistic"
        elif "scale_mismatch" in carried:
            out[rec["gene"]] = "Standard errors not on the scale of the score"
        elif "se=" not in carried:
            out[rec["gene"]] = "None"
        else:
            raise ValueError(f"{rec['gene']}: an error record this table does not word: {carried}")
    ext = json.loads(paths.path("external_reliability_summary", results).read_text())["checks"]
    for urn, rec in ext.items():
        if not urn.startswith("urn:") or rec["gene"] not in ADDITIONAL_GENES:
            continue
        if rec["se_check"]["status"] != "validated":
            raise ValueError(f"{rec['gene']}: se_check {rec['se_check']['status']}")
        out[rec["gene"]] = "Standard errors, checked against the deposited 95% interval"
    return out


def table1(results: Path = paths.RESULTS) -> pd.DataFrame:
    S = Summaries(results)
    m = pd.read_parquet(paths.path("score_matrix", results), columns=["gene", "urn", "transcript"])
    core = m.drop_duplicates("gene").set_index("gene")
    if (m.groupby("gene")[["urn", "transcript"]].nunique() != 1).any().any():
        raise ValueError("an atlas gene with more than one score set or transcript")
    ext = json.loads(paths.path("external_reliability_summary", results).read_text())["checks"]
    ext = {rec["gene"]: (urn, rec["transcript"]) for urn, rec in ext.items()
           if urn.startswith("urn:") and rec["gene"] in ADDITIONAL_GENES}
    err = error_information(results)
    calls = json.loads(paths.path("deposit_call_auroc_summary", results).read_text())[
        "definition"]["calls"]
    rows = []
    for g in GENES:
        atlas = g in ATLAS_GENES
        urn, tx = (core.at[g, "urn"], core.at[g, "transcript"]) if atlas else ext[g]
        row = {"Gene": g, "Group": GENE_GROUP["core" if atlas else "external"].capitalize(),
               "MaveDB score set": urn, "Reference": REFERENCE[g], "Transcript": tx,
               "Error information": err[g]}
        for r, col in zip(REGIONS, TABLE1[6:11]):
            row[col] = S.text(f"snv_count.{g}.{r}")
        row["Predictors"] = S.text("atlas.predictors_core" if atlas else "atlas.predictors_external")
        row["Functional calls"] = call_rule(calls[g]) if g in calls else "None deposited"
        row["Note"] = "" if atlas else CODING_NOTE
        rows.append(row)
    return pd.DataFrame(rows, columns=TABLE1)


KEY_COLUMNS_1 = ["Gene", "Column", "Cell", "Keys"]


def table1_keys(t1: pd.DataFrame, results: Path = paths.RESULTS) -> pd.DataFrame:
    """The rows of manuscript_summaries_v1 behind Table 1's cells: the SNVs of each region
    (snv_count.<gene>.<region>) and the predictors (atlas.predictors_core or _external);
    the other cells are words or identifiers, with no row. Each cell is checked to be the
    text of its row."""
    S = Summaries(results)
    out = []
    for _, r in t1.iterrows():
        g = r["Gene"]
        for c in TABLE1:
            if c in TABLE1[6:11]:
                keys = [f"snv_count.{g}.{REGIONS[TABLE1[6:11].index(c)]}"]
            elif c == "Predictors":
                keys = ["atlas.predictors_core" if g in ATLAS_GENES else "atlas.predictors_external"]
            else:
                keys = []
            if keys and r[c] != S.text(keys[0]):
                raise ValueError(f"Table 1, {g}, {c}: {r[c]!r} is not the text of {keys[0]}")
            out.append({"Gene": g, "Column": c, "Cell": r[c], "Keys": "; ".join(keys)})
    return pd.DataFrame(out, columns=KEY_COLUMNS_1)


# --------------------------------------------------------------------------------------
# Table 2
# --------------------------------------------------------------------------------------
ESTIMABLE = {"coding_or_utr": "ceiling.coding_or_utr.genes", "splice_3_10": "ceiling.splice_3_10.genes",
             "splice_11_50": "ceiling.splice_11_50.estimable",
             "splice_deep": "ceiling.splice_deep.estimable_count"}
KEY_COLUMNS = ["Region", "Column", "Cell", "Keys"]


class Cells:
    """Table 2's cells, each made of the texts of named rows of the derived quantities."""

    def __init__(self, S: Summaries) -> None:
        self.S, self.keys = S, []

    def put(self, row: dict, column: str, template: str, *keys: str) -> None:
        cell = template.format(*(self.S.text(k) for k in keys))
        row[column] = cell
        self.keys.append({"Region": row["Region"], "Column": column, "Cell": cell,
                          "Keys": "; ".join(keys)})

    def dash(self, row: dict, column: str) -> None:
        row[column] = DASH
        self.keys.append({"Region": row["Region"], "Column": column, "Cell": DASH, "Keys": ""})


def table2(results: Path = paths.RESULTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 2, and the rows of manuscript_summaries_v1 behind each of its cells."""
    C = Cells(Summaries(results))
    span = "{} ({}" + EN + "{})"
    rows = []
    for r in REGIONS:
        row = {"Region": REGION_LABEL[r]}
        C.put(row, "Genes with error information", "{}", f"variance.{r}.genes")
        if r == "splice_1_2":            # every set outside the neutral-variant model's range
            C.dash(row, "Genes with an estimable ceiling")
            C.put(row, "Ceiling, median (range)", "{}", "ceiling.splice_1_2.in_range")
        elif r == "splice_deep":         # no set estimable
            C.put(row, "Genes with an estimable ceiling", "{}", ESTIMABLE[r])
            C.dash(row, "Ceiling, median (range)")
        else:
            C.put(row, "Genes with an estimable ceiling", "{}", ESTIMABLE[r])
            C.put(row, "Ceiling, median (range)", span, f"ceiling.{r}.median", f"ceiling.{r}.min",
                  f"ceiling.{r}.max")
        C.put(row, "Variance-scale ceiling, median (range)", span, f"variance.{r}.median",
              f"variance.{r}.min", f"variance.{r}.max")
        for k, p in enumerate(CODING3 if r == "coding_or_utr" else SPLICE3, 1):
            col = f"ρ / ceiling, median (genes): {k}"
            if r == "coding_or_utr":
                C.put(row, col, NAME[p] + " {} ({})", f"share.coding_or_utr.{p}.median",
                      "share.coding_or_utr.genes")
            elif r in ("splice_3_10", "splice_11_50"):
                C.put(row, col, NAME[p] + " {} ({})", f"share.{r}.{p}.median",
                      f"share.{r}.{p}.genes")
            else:
                C.dash(row, col)
        for p in SPLICE3:
            col = f"AUROC, median (genes): {NAME[p]}"
            if r in ("splice_1_2", "splice_3_10", "splice_11_50"):
                C.put(row, col, "{} ({})", f"auroc.{r}.{p}.median", f"auroc.{r}.genes")
            else:
                C.dash(row, col)
        rows.append(row)
    return pd.DataFrame(rows, columns=TABLE2), pd.DataFrame(C.keys, columns=KEY_COLUMNS)


# --------------------------------------------------------------------------------------
def _md(t: pd.DataFrame, italic_first: bool = False) -> str:
    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in t.iterrows():
        cells = [str(r[c]) for c in cols]
        if italic_first:
            cells[0] = f"*{cells[0]}*"
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def preview(t1: pd.DataFrame, t2: pd.DataFrame) -> str:
    t1 = t1.copy()
    mark = t1["Group"] == "Additional"
    t1.loc[mark, "Coding and UTR"] = t1.loc[mark, "Coding and UTR"] + "ᵃ"
    t1 = t1.drop(columns=["Note"])
    return "\n".join([
        "# Tables 1 and 2 (preview)", "",
        "Written by `atlas.main_tables` from `table1_v6.tsv` and `table2_v6.tsv`; the "
        "captions and the final layout are written at assembly.", "",
        "## Table 1. The twelve genes", "", _md(t1, italic_first=True), "",
        "ᵃ " + CODING_NOTE + ". Reference: the identifier of the cited source (the "
        "manuscript prints its reference number).", "",
        "## Table 2. The regions", "", _md(t2), "",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    t1 = table1(a.results)
    t2, keys = table2(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    t1.to_csv(a.out / paths.name("table1"), sep="\t", index=False)
    table1_keys(t1, a.results).to_csv(a.out / paths.name("table1_keys"), sep="\t", index=False)
    t2.to_csv(a.out / paths.name("table2"), sep="\t", index=False)
    keys.to_csv(a.out / paths.name("table2_keys"), sep="\t", index=False)
    (a.out / paths.name("tables_preview")).write_text(preview(t1, t2), encoding="utf-8")
    print(f"[tables] table 1 {t1.shape}, table 2 {t2.shape} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
