"""The manuscript's two main tables (A5.4): results/table1_v6.tsv, results/table2_v6.tsv and
a Markdown preview of both, results/tables_v6_preview.md.

Table 1, the twelve genes: the group (atlas or additional), the MaveDB score set, the
working reference number, the transcript, the error information and how it was checked,
the SNVs in each region, the number of predictors scored, and the rule by which the
score set calls a variant abnormal. Table 2, one row per region: the genes with error
information, the genes with an estimable ceiling, the ceiling's median (range), the
variance-scale ceiling on the same genes, rho / ceiling and the AUROC against the
functional calls, each median with its number of genes.

Every number is read from results/manuscript_summaries_v1.tsv (its value, at the table's
precision) or from the outputs that table reads; nothing is estimated again. Decimals
carry three places, rounded once, half up (atlas.manuscript_summaries.dec); counts carry
thousands separators. The only typed entries are labels: the working reference numbers of
the manuscript draft's reference list (renumbered at assembly), and the wording of the
error-information and call-rule categories, whose thresholds are read from the outputs.

    python -m atlas.main_tables [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from atlas import paths
from atlas.manuscript_summaries import cnt, dec

REGIONS = ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"]
REGION_LABEL = {"coding_or_utr": "Coding and UTR", "splice_1_2": "±1–2 bp",
                "splice_3_10": "3–10 bp", "splice_11_50": "11–50 bp",
                "splice_deep": ">50 bp"}
ATLAS_GENES = ["BAP1", "BARD1", "BRCA1", "BRCA2", "PALB2", "RAD51C", "VHL"]
ADDITIONAL_GENES = ["CTCF", "RAD51D", "SBDS", "SFPQ", "XRCC2"]
GENES = ATLAS_GENES + ADDITIONAL_GENES
SPLICE3 = ["spliceai_ds", "pangolin_score", "alphagenome"]
CODING3 = ["bayesdel_addaf", "cadd", "alphamissense"]
NAME = {"spliceai_ds": "SpliceAI", "pangolin_score": "Pangolin", "alphagenome": "AlphaGenome",
        "bayesdel_addaf": "BayesDel", "cadd": "CADD", "alphamissense": "AlphaMissense"}
# the manuscript draft's working reference numbers (v5's, and N for the new ones); the
# score sets of CTCF, SFPQ and SBDS are cited themselves, having no publication
REFERENCE = {"BRCA1": "19", "BRCA2": "38", "BARD1": "40", "PALB2": "39", "BAP1": "35",
             "RAD51C": "36", "VHL": "37", "RAD51D": "N5", "XRCC2": "N5", "CTCF": "N13",
             "SFPQ": "N15", "SBDS": "N16"}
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


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _read(key: str, results: Path) -> pd.DataFrame:
    return pd.read_csv(paths.path(key, results), sep="\t", low_memory=False,
                       float_precision="round_trip")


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


def call_rule(rule: str) -> str:
    """deposit_call_auroc_v1.json's rule in words; the thresholds read from the rule."""
    m = re.fullmatch(r"(?:assay_aux label_abnormal|deposit gmm_density_abnormal) > ([\d.]+)", rule)
    if m:
        return f"Probability of abnormal function above {m.group(1)}"
    m = re.fullmatch(r"deposit processed_BH_FDR_continuous < ([\d.]+) and "
                     r"processed_LFC_continuous < ([\d.-]+)", rule)
    if m:
        return (f"False discovery rate below {m.group(1)} and log fold change below "
                f"{m.group(2)}")
    m = re.fullmatch(r"assay_aux label_class (.+)", rule)
    if m:
        return f"Deposited class {m.group(1)}"
    raise ValueError(f"a call rule this table does not word: {rule}")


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
        row = {"Gene": g, "Group": "Atlas" if atlas else "Additional",
               "MaveDB score set": urn, "Reference": REFERENCE[g], "Transcript": tx,
               "Error information": err[g]}
        for r, col in zip(REGIONS, TABLE1[6:11]):
            row[col] = S.text(f"snv_count.{g}.{r}")
        row["Predictors"] = S.text("atlas.predictors_core" if atlas else "atlas.predictors_external")
        row["Functional calls"] = call_rule(calls[g]) if g in calls else "None deposited"
        row["Note"] = "" if atlas else CODING_NOTE
        rows.append(row)
    return pd.DataFrame(rows, columns=TABLE1)


# --------------------------------------------------------------------------------------
# Table 2
# --------------------------------------------------------------------------------------
def _span(x: pd.Series) -> str:
    return f"{dec(x.median(), 3)} ({dec(x.min(), 3)}{EN}{dec(x.max(), 3)})"


def table2(results: Path = paths.RESULTS) -> pd.DataFrame:
    S = Summaries(results)
    lay = pd.concat([_read("reliability", results), _read("external_reliability", results)],
                    ignore_index=True)
    lay = lay[(lay["population"] == "snv") & (lay["gene"] != "TP53")
              & (lay["role"].fillna("main") == "main")]
    m = _read("matched_ceilings", results)
    m = m[m["population"] == "snv"]
    m = m[_true(m["estimable_neutral"]) & _true(m["neutral_in_range"])
          & ~_true(m["selection_overlap"]) & m["realisation_neutral"].notna()]
    a = _read("deposit_call_auroc", results)
    a = a[a["model"].isin(SPLICE3) & a["auroc"].notna() & ~_true(a["selection_overlap"])]
    rows = []
    for r in REGIONS:
        x = lay[lay["stratum"] == r]
        in_range = _true(x["neutral_in_range"])
        est = x[_true(x["estimable_neutral"]) & in_range]
        row = {"Region": REGION_LABEL[r], "Genes with error information": cnt(len(x))}
        if not in_range.any():
            row["Genes with an estimable ceiling"] = DASH
            row["Ceiling, median (range)"] = f"Outside the model's range ({cnt(len(x))} genes)"
            row["Variance-scale ceiling, median (range)"] = DASH
        elif len(est) == 0:
            row["Genes with an estimable ceiling"] = cnt(0)
            row["Ceiling, median (range)"] = f"0 / {cnt(len(x))} estimable"
            row["Variance-scale ceiling, median (range)"] = DASH
        else:
            row["Genes with an estimable ceiling"] = cnt(len(est))
            row["Ceiling, median (range)"] = _span(est["ceiling_neutral"])
            row["Variance-scale ceiling, median (range)"] = _span(est["ceiling_v2"])
        preds = CODING3 if r == "coding_or_utr" else SPLICE3
        for k, p in enumerate(preds, 1):
            y = m[(m["stratum"] == r) & (m["model"] == p)]["realisation_neutral"]
            if r == "splice_1_2" or not len(y):
                row[f"ρ / ceiling, median (genes): {k}"] = DASH
            else:
                row[f"ρ / ceiling, median (genes): {k}"] = f"{NAME[p]} {dec(y.median(), 3)} ({cnt(len(y))})"
        for p in SPLICE3:
            y = a[(a["stratum"] == r) & (a["model"] == p)]["auroc"]
            row[f"AUROC, median (genes): {NAME[p]}"] = (f"{dec(y.median(), 3)} ({cnt(len(y))})"
                                                        if len(y) else DASH)
        rows.append(row)
    t = pd.DataFrame(rows, columns=TABLE2)
    check_table2(t, S)
    return t


def check_table2(t: pd.DataFrame, S: Summaries) -> None:
    """The cells the manuscript also prints agree with manuscript_summaries_v1's values."""
    v = t.set_index("Region")
    want = {("Coding and UTR", "Ceiling, median (range)"):
            f"{dec(S.value('ceiling.coding_or_utr.median'), 3)} ({dec(S.value('ceiling.coding_or_utr.min'), 3)}"
            f"{EN}{dec(S.value('ceiling.coding_or_utr.max'), 3)})",
            ("3–10 bp", "Ceiling, median (range)"):
            f"{dec(S.value('ceiling.splice_3_10.median'), 3)} ({dec(S.value('ceiling.splice_3_10.min'), 3)}"
            f"{EN}{dec(S.value('ceiling.splice_3_10.max'), 3)})",
            ("Coding and UTR", "Variance-scale ceiling, median (range)"):
            f"{dec(S.value('variance.coding_or_utr.median'), 3)} ({dec(S.value('variance.coding_or_utr.min'), 3)}"
            f"{EN}{dec(S.value('variance.coding_or_utr.max'), 3)})",
            ("3–10 bp", "Variance-scale ceiling, median (range)"):
            f"{dec(S.value('variance.splice_3_10.median'), 3)} ({dec(S.value('variance.splice_3_10.min'), 3)}"
            f"{EN}{dec(S.value('variance.splice_3_10.max'), 3)})"}
    for p, k in zip(SPLICE3, (1, 2, 3)):
        want[("3–10 bp", f"ρ / ceiling, median (genes): {k}")] = (
            f"{NAME[p]} {dec(S.value(f'share.splice_3_10.{p}.median'), 3)} "
            f"({S.text(f'share.splice_3_10.{p}.genes')})")
        for r in ("splice_3_10", "splice_11_50", "splice_1_2"):
            want[(REGION_LABEL[r], f"AUROC, median (genes): {NAME[p]}")] = (
                f"{dec(S.value(f'auroc.{r}.{p}.median'), 3)} ({S.text(f'auroc.{r}.genes')})")
    for p, k in zip(CODING3, (1, 2, 3)):
        want[("Coding and UTR", f"ρ / ceiling, median (genes): {k}")] = (
            f"{NAME[p]} {dec(S.value(f'share.coding_or_utr.{p}.median'), 3)} "
            f"({S.text('share.coding_or_utr.genes')})")
    bad = {k: (v.at[k], w) for k, w in want.items() if v.at[k] != w}
    if bad:
        raise ValueError(f"table 2 differs from manuscript_summaries_v1: {bad}")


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
        "ᵃ " + CODING_NOTE + ". Reference: the manuscript draft's working number.", "",
        "## Table 2. The regions", "", _md(t2), "",
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    t1, t2 = table1(a.results), table2(a.results)
    a.out.mkdir(parents=True, exist_ok=True)
    t1.to_csv(a.out / paths.name("table1"), sep="\t", index=False)
    t2.to_csv(a.out / paths.name("table2"), sep="\t", index=False)
    (a.out / paths.name("tables_preview")).write_text(preview(t1, t2), encoding="utf-8")
    print(f"[tables] table 1 {t1.shape}, table 2 {t2.shape} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
