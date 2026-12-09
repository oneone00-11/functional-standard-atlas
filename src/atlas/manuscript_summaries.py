"""The derived quantities the manuscript cites, in one table (A5.1).

Every range, median, count, share and cross-table that the manuscript quotes, and that
no file under results/ holds as a value, is computed here from the outputs that do,
with its filter written beside it, so that the number gate can find it. Nothing is
estimated again: the module selects rows of existing tables and takes minima, maxima,
medians, counts and shares. It reads results/ only (CONVENTIONS.md rule 5).

One row per number:
  key         a stable name, by topic (``ceiling.splice_3_10.median``)
  value       at full precision: a count, a fraction, a correlation, or a name
  text        as the manuscript prints it (0.47, 52%, 1,458, none)
  definition  one sentence: the rows, the filter, what is computed
  sources     the files read, separated by "; "
  section     the part of the manuscript the row was first made for: abstract,
              author_summary, introduction, results_1 ... results_7, discussion, methods,
              table_1, s1_text, figure_N (several separated by "; "); where each number is
              printed is given by config/manuscript_contexts.yaml (atlas.number_gate)

Unless a row says otherwise: SNVs (population snv); the merged score of AlphaGenome
Atlas (``avi``) in BRCA1 and RAD51C enters no quantity across genes
(``selection_overlap``, atlas.predictors.SELECTION_OVERLAP); a ceiling is estimable when
``estimable_neutral`` and ``neutral_in_range`` both hold; medians and ranges are across
genes; a summary of the variance-scale ceiling across genes takes every gene with error
information in the region, whether or not the ceiling is estimable there. Text is the
full-precision value rounded once: decimal round-half-up on the exact decimal expansion of
the stored value (a percentage multiplied by 100 first); negative numbers carry U+2212;
predictor names as atlas.manuscript_names writes them. Where the text states a bound ("at
most 0.03", "at least 0.92"), the bound is the row's own text, and the statement must hold
for the full-precision value (BOUNDS; checked on every run).

The JSON beside the table records the definition, the checks, the bound statements and a
section ``constants``: the source of every number of Materials and methods that is no row
here, either a field of an output's record (named, not copied) or a constant of the code
(its value read from the source file and checked against the number printed).

Further groups, for the tables and figures: the SNVs of each gene in each region (Table
1) and of the atlas in each region (Fig 1B); every number of Table 2 (section table_2);
the counts the figures print; sqrt(1 - q^3) at q = 0.5, 0.85 and 0.97 and 1 - q^3 at q =
0.85 (S1 Text). For S1 Text (A6.1): the self-test on data simulated from the atlas (the
part real_cells of the self-test table: its rows, those whose mean bias lies within 0.05,
and the region, true ceilings and mean biases of the others), and the share of tied
scores (ties.*): in each 3-10 bp set of Fig 2B (the genes with an estimable ceiling x
SpliceAI, Pangolin and AlphaGenome), the SNVs whose score another SNV of the set shares,
the set rebuilt as atlas.matched_ceilings builds it and checked against the cell's set_sha;
per predictor the largest share across genes. The constants also hold the parameters of
the self-test and the figure scripts' own numbers that the legends print.

Usage (PYTHONPATH=src):
    python -m atlas.manuscript_summaries                # results/manuscript_summaries_v1.*
    python -m atlas.manuscript_summaries --out DIR      # the same two files in DIR
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import paths
from atlas.evaluate import classify_region
from atlas.manuscript_names import PREDICTOR as NAMES
from atlas.predictors import SELECTION_OVERLAP

COLUMNS = ["key", "value", "text", "definition", "sources", "section"]
REGIONS = ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"]
INTRONIC = REGIONS[1:]
WITHIN_50 = ["splice_1_2", "splice_3_10", "splice_11_50"]
SPLICE3 = ["spliceai_ds", "pangolin_score", "alphagenome"]
ATLAS4 = ["avi", "avi_splice_sites", "avi_splice_site_usage", "avi_splice_junctions"]
SPLICE7 = SPLICE3 + ATLAS4[1:] + ["avi"]       # the seven splice scores of the paired tests
THRESHOLDS = ["d_syn_all", "d_ds_lt_0_2", "d_ds_lt_0_05", "d_ds_lt_0_02"]
BINS = ["d_bins_3", "d_bins_8"]
MAVEDB_GROUPS = ["human", "other_natural", "designed_stability"]
FIG5_NONSENSE = ["RAD51D", "BRCA1"]     # the two genes whose nonsense SNVs Fig 5B draws
SGE_TITLE = re.compile(r"SGE|saturation genome editing", re.I)
NONUNIFORM_RATIO = 2.0    # nonsense scatter at least twice the neutral class's
Q_VALUES = (0.5, 0.85, 0.97)
Q_TIES = 0.85             # 1 - q^3: the expected correlation of a predictor without ties (S1 Text)
CEILING_LOW = 0.90        # the share of human score sets with a ceiling below this (Fig 6C)
TIES_AT_MOST = 0.05       # "nearly every variant a score of its own": no share of ties above this
NORMAL_ABS_GT_3 = math.erfc(3 / math.sqrt(2))   # a normal distribution's share beyond 3 SDs (0.27%)
MINUS = "−"


# --------------------------------------------------------------------------------------
# text as the manuscript prints it
# --------------------------------------------------------------------------------------
def half_up(x, d: int, scale: int = 0) -> Decimal:
    """x x 10^scale rounded once to d decimals, half up, on the exact decimal expansion of
    the stored value (no intermediate rounding: the context is wide enough for any double)."""
    if isinstance(x, np.integer):
        x = int(x)
    elif isinstance(x, np.floating):
        x = float(x)
    with localcontext() as ctx:
        ctx.prec = 1100
        v = Decimal(x).scaleb(scale).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return v.copy_abs() if v == 0 else v


def dec(x: float, d: int = 2) -> str:
    """0.46; -0.42 with U+2212."""
    return f"{half_up(x, d):f}".replace("-", MINUS)


def signed(x: float, d: int = 2) -> str:
    """+0.01; -0.06 with U+2212."""
    return f"{half_up(x, d):+f}".replace("-", MINUS)


def pct(x: float, d: int = 0) -> str:
    """0.517 -> 52%."""
    return f"{half_up(x, d, scale=2):f}%"


def cnt(n) -> str:
    """1458 -> 1,458 (a non-integer is rounded once, half up)."""
    return f"{int(half_up(n, 0)):,}"


def word(n: int) -> str:
    return "none" if n == 0 else cnt(n)


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


# --------------------------------------------------------------------------------------
# the rows
# --------------------------------------------------------------------------------------
class Rows:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, key: str, value, text: str, definition: str, sources, section: str) -> None:
        if any(r["key"] == key for r in self.rows):
            raise ValueError(f"key written twice: {key}")
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key}: value {value}")
        srcs = [sources] if isinstance(sources, str) else list(sources)
        self.rows.append({"key": key, "value": value, "text": text, "definition": definition,
                          "sources": "; ".join(srcs), "section": section})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)


class Inputs:
    """The outputs read, each once."""

    def __init__(self, results: Path) -> None:
        self.results = Path(results)
        self._cache: dict[str, object] = {}

    def tsv(self, key: str) -> pd.DataFrame:
        if key not in self._cache:
            self._cache[key] = pd.read_csv(paths.path(key, self.results), sep="\t",
                                           low_memory=False, float_precision="round_trip")
        return self._cache[key]

    def json(self, key: str) -> dict:
        if key not in self._cache:
            self._cache[key] = json.loads(paths.path(key, self.results).read_text())
        return self._cache[key]

    def layer(self) -> pd.DataFrame:
        """The main SNV rows of the two layer tables, TP53 aside."""
        if "layer" not in self._cache:
            lay = pd.concat([self.tsv("reliability").assign(group="core"),
                             self.tsv("external_reliability").assign(group="external")],
                            ignore_index=True)
            lay = lay[(lay["population"] == "snv") & (lay["gene"] != "TP53")
                      & (lay["role"].fillna("main") == "main")].copy()
            lay["entering"] = _true(lay["estimable_neutral"]) & _true(lay["neutral_in_range"])
            self._cache["layer"] = lay
        return self._cache["layer"]

    def matched(self) -> pd.DataFrame:
        """matched_ceilings_v4's SNV rows, with the filter of every rho / ceiling."""
        if "matched" not in self._cache:
            m = self.tsv("matched_ceilings")
            m = m[m["population"] == "snv"].copy()
            m["entering"] = (_true(m["estimable_neutral"]) & _true(m["neutral_in_range"])
                             & ~_true(m["selection_overlap"]) & m["realisation_neutral"].notna())
            self._cache["matched"] = m
        return self._cache["matched"]

    def matrix_provenance(self) -> dict:
        """The score matrix's provenance record; where it is withheld with the full matrix
        (CONVENTIONS.md rule 7), its content as the public version's record keeps it."""
        if paths.path("score_matrix_provenance", self.results).exists():
            return self.json("score_matrix_provenance")
        return self.json("score_matrix_public_record")["full_provenance"]["content"]

    def auroc(self) -> pd.DataFrame:
        if "auroc_rows" not in self._cache:
            a = self.tsv("deposit_call_auroc")
            self._cache["auroc_rows"] = a[~_true(a["selection_overlap"])].copy()
        return self._cache["auroc_rows"]


F = paths.name     # a file name, for the sources column


# --------------------------------------------------------------------------------------
# results 1: the atlas
# --------------------------------------------------------------------------------------
def composition(R: Rows, I: Inputs) -> None:
    mc = I.json("matched_ceilings_summary")["definition"]
    core, ext = list(mc["core"]), list(mc["external_genes"])
    src = F("matched_ceilings_summary")
    R.add("atlas.genes", len(core) + len(ext), cnt(len(core) + len(ext)),
          "genes of the atlas: definition.core and definition.external_genes", src,
          "abstract; introduction; results_1")
    R.add("atlas.genes_core", len(core), cnt(len(core)),
          "the atlas genes, all variants of their score sets: definition.core", src,
          "results_1; methods")
    R.add("atlas.genes_external", len(ext), cnt(len(ext)),
          "the additional genes, intronic SNVs: definition.external_genes", src,
          "results_1; methods")
    R.add("atlas.predictors_core", len(mc["predictors_core"]), cnt(len(mc["predictors_core"])),
          "predictors scored in the atlas genes: definition.predictors_core", src,
          "abstract; introduction; results_1; methods")
    R.add("atlas.predictors_external", len(mc["predictors_external"]),
          cnt(len(mc["predictors_external"])),
          "predictors scored in the additional genes: definition.predictors_external", src,
          "results_1; methods")

    nv = I.json("error_models_summary")["neutral_variants"]
    genes = set(core) | set(ext)
    R.add("atlas.genes_error_information", len(nv), cnt(len(nv)),
          "genes with error information: the genes of error_models_v2.json neutral_variants "
          "(BRCA1 by replicates, the others by standard errors)", F("error_models_summary"),
          "abstract; author_summary; results_1; results_4; discussion; methods")
    R.add("atlas.genes_error_se", len(nv) - 1, cnt(len(nv) - 1),
          "of these, the genes with standard errors: all but BRCA1", F("error_models_summary"),
          "results_1; methods")
    R.add("atlas.genes_without_ceiling", len(genes - set(nv)), cnt(len(genes - set(nv))),
          "atlas genes without error information (" + ", ".join(sorted(genes - set(nv)))
          + "): correlations only", [src, F("error_models_summary")], "methods")
    dc = I.tsv("deposit_classes")
    R.add("atlas.genes_functional_calls", dc["gene"].nunique(), cnt(dc["gene"].nunique()),
          "genes whose score set calls each variant normal or abnormal: the genes of "
          "deposit_classes_v1.tsv", F("deposit_classes"), "results_1; methods")

    m = pd.read_parquet(paths.path("score_matrix", I.results),
                        columns=["gene", "hgvs_c", "variant_class"])
    snv = m[m["variant_class"] == "snv"].copy()
    snv["region"] = snv["hgvs_c"].map(classify_region)
    R.add("atlas.variants_core", len(m), cnt(len(m)),
          "variants of the atlas genes: the rows of the score matrix", F("score_matrix"),
          "results_1; methods")
    R.add("atlas.snvs_core", len(snv), cnt(len(snv)),
          "SNVs of the atlas genes: variant_class snv", F("score_matrix"), "results_1; methods")
    e = pd.read_parquet(paths.path("external_scores", I.results), columns=["gene", "stratum"])
    R.add("atlas.snvs_external", len(e), cnt(len(e)),
          "intronic SNVs of the additional genes: the rows of the external score table",
          F("external_scores"), "results_1; methods")
    intr = snv[snv["region"].isin(INTRONIC)]
    R.add("atlas.intronic_within_50bp.core", float(intr["region"].isin(WITHIN_50).mean()), "most",
          f"atlas genes: intronic SNVs within 50 bp (±1–2, 3–10, 11–50 bp) over all intronic "
          f"SNVs ({int(intr['region'].isin(WITHIN_50).sum()):,} of {len(intr):,}); regions by "
          f"atlas.evaluate.classify_region", F("score_matrix"), "results_1")
    R.add("atlas.intronic_within_50bp.external", float(e["stratum"].isin(WITHIN_50).mean()), "most",
          f"additional genes: the same share ({int(e['stratum'].isin(WITHIN_50).sum()):,} of "
          f"{len(e):,})", F("external_scores"), "results_1")

    # the SNVs of each gene in each region (Table 1)
    lay = I.layer()
    for g in core:
        c = snv[snv["gene"] == g]["region"].value_counts()
        for r in REGIONS:
            R.add(f"snv_count.{g}.{r}", int(c.get(r, 0)), cnt(c.get(r, 0)),
                  f"{g}, {r}: SNVs of the score matrix", F("score_matrix"), "table_1; figure_1")
    for g in ext:
        c = e[e["gene"] == g]["stratum"].value_counts()
        x = lay[(lay["gene"] == g) & (lay["stratum"] == "coding_or_utr")]
        if len(x) != 1:
            raise ValueError(f"{g}: {len(x)} coding_or_utr rows in the layer table")
        R.add(f"snv_count.{g}.coding_or_utr", int(x["n"].iloc[0]), cnt(x["n"].iloc[0]),
              f"{g}, coding_or_utr: the SNVs of the layer table's main row (the score set's "
              f"coding and UTR SNVs with a score and a standard error; ceilings and control "
              f"classes only)", F("external_reliability"), "table_1; figure_1")
        for r in INTRONIC:
            R.add(f"snv_count.{g}.{r}", int(c.get(r, 0)), cnt(c.get(r, 0)),
                  f"{g}, {r}: SNVs of the external score table", F("external_scores"),
                  "table_1; figure_1")

    # the SNVs of the atlas in each region (Fig 1B): the atlas genes' SNVs, and in the
    # intronic regions the additional genes' too (their coding and UTR SNVs serve the
    # ceilings and the control classes only and are no part of the atlas)
    if (e["stratum"] == "coding_or_utr").any():
        raise ValueError("the external score table holds coding_or_utr SNVs")
    for r in REGIONS:
        n_core, n_ext = int((snv["region"] == r).sum()), int((e["stratum"] == r).sum())
        if r == "coding_or_utr":
            d = (f"SNVs of the atlas at {r}: the atlas genes' SNVs of the score matrix "
                 f"({n_core:,}); the additional genes' coding and UTR SNVs are no part of it")
            src = F("score_matrix")
        else:
            d = (f"SNVs of the atlas at {r}: the atlas genes' ({n_core:,}, score matrix) and "
                 f"the additional genes' ({n_ext:,}, external score table)")
            src = [F("score_matrix"), F("external_scores")]
        R.add(f"atlas.snvs_by_region.{r}", n_core + n_ext, cnt(n_core + n_ext), d, src, "figure_1")
    R.add("atlas.snvs_all", len(snv) + len(e), cnt(len(snv) + len(e)),
          f"SNVs of the atlas: the atlas genes' {len(snv):,} SNVs and the additional genes' "
          f"{len(e):,} intronic SNVs", [F("score_matrix"), F("external_scores")], "figure_1")


# --------------------------------------------------------------------------------------
# results 2: rank correlation by region
# --------------------------------------------------------------------------------------
def pooled_rho(R: Rows, I: Inputs) -> None:
    ev = I.tsv("eval_ext")
    ev = ev[(ev["population"] == "snv") & ev["model"].isin(SPLICE3)]
    for s in REGIONS:
        x = ev[(ev["stratum"] == s) & ev["pooled_rho"].notna()]
        if len(x) != 3:
            raise ValueError(f"pooled rho at {s}: {len(x)} of the three splice predictors")
        k = x["k_genes"].unique()
        if len(k) != 1:
            raise ValueError(f"pooled rho at {s}: k_genes differ ({k})")
        sec = "results_2" if s != "coding_or_utr" else "figure_2"
        base = f"rho.pooled.splice3.{s}"
        d = f"pooled rho (eval_ext_v3, snv) of SpliceAI, Pangolin and AlphaGenome at {s}"
        if s == "splice_deep":
            mx = float(x["pooled_rho"].abs().max())
            R.add(f"{base}.max_abs", mx, "close to 0", d + ": the largest absolute value",
                  F("eval_ext"), sec)
        else:
            R.add(f"{base}.min", float(x["pooled_rho"].min()), dec(x["pooled_rho"].min()),
                  d + ": the lowest", F("eval_ext"), sec)
            R.add(f"{base}.max", float(x["pooled_rho"].max()), dec(x["pooled_rho"].max()),
                  d + ": the highest", F("eval_ext"), sec)
        R.add(f"{base}.k_genes", int(k[0]), cnt(k[0]), d + ": genes pooled (k_genes)",
              F("eval_ext"), sec)


# --------------------------------------------------------------------------------------
# results 3: the concept, the self-test, the validation, the error scale
# --------------------------------------------------------------------------------------
def concept(R: Rows) -> None:
    for q in Q_VALUES:
        v = math.sqrt(1 - q ** 3)
        R.add("concept.sqrt_1_minus_q3.q_" + str(q).replace(".", "_"), v, dec(v), f"sqrt(1 - q^3) at q = {q}: the Spearman ceiling of an error-free "
              f"measurement when a fraction q of the variants share one true value", "formula",
              "results_3; s1_text" if q == 0.85 else "s1_text")
    v = 1 - Q_TIES ** 3
    R.add("concept.one_minus_q3.q_" + str(Q_TIES).replace(".", "_"), v, dec(v),
          f"1 - q^3 at q = {Q_TIES}: the expected Spearman correlation with an error-free "
          f"measurement of a predictor that orders every variant with an effect correctly and "
          f"gives distinct scores to the variants without effect (the square of the ceiling)",
          "formula", "s1_text")


def calls(R: Rows, I: Inputs) -> None:
    dc = I.tsv("deposit_classes")
    c = dc[dc["stratum"] == "coding_or_utr"]
    src = F("deposit_classes")
    d = "share of SNVs the score set calls abnormal (share_abnormal), coding_or_utr"
    R.add("calls.share_abnormal.coding_or_utr.min", float(c["share_abnormal"].min()),
          pct(c["share_abnormal"].min()), d + ": the lowest gene", src, "results_3")
    R.add("calls.share_abnormal.coding_or_utr.max", float(c["share_abnormal"].max()),
          pct(c["share_abnormal"].max()), d + ": the highest gene", src, "results_3")
    R.add("calls.share_abnormal.coding_or_utr.genes", len(c), cnt(len(c)), d + ": genes", src,
          "results_3")
    x = dc[dc["stratum"] == "splice_11_50"]
    R.add("calls.share_abnormal.splice_11_50.max", float(x["share_abnormal"].max()),
          pct(x["share_abnormal"].max()),
          f"the same share at splice_11_50: the highest of {len(x)} genes", src, "results_3")
    b = x[x["gene"] == "BARD1"].iloc[0]
    R.add("calls.BARD1.splice_11_50.n_abnormal", int(b["n_abnormal"]), cnt(b["n_abnormal"]),
          "BARD1, splice_11_50: SNVs called abnormal", src, "results_4")
    R.add("calls.BARD1.splice_11_50.n", int(b["n"]), cnt(b["n"]),
          "BARD1, splice_11_50: SNVs", src, "results_4")


def selftest(R: Rows, I: Inputs) -> None:
    s = I.tsv("rank_ceiling_selftest")
    k = s[s["part"] == "known_truth"]
    src = F("rank_ceiling_selftest")
    z = k[k["case"].isin(["no_effect", "no_effect_n300"])]
    if len(z) != 4:
        raise ValueError(f"self-test: {len(z)} rows without effect")
    d = "self-test with known truth, the four settings without effect (two errors x n 1,500 and 300): estimate_mean"
    R.add("selftest.no_effect.estimate_mean.min", float(z["estimate_mean"].min()),
          dec(z["estimate_mean"].min()), d + ", the lowest", src, "results_3; s1_text")
    R.add("selftest.no_effect.estimate_mean.max", float(z["estimate_mean"].max()),
          dec(z["estimate_mean"].max()), d + ", the highest", src, "results_3; s1_text")
    # the settings: each pattern of true values (the record's cases) with each error
    # distribution (its errors)
    kt = I.json("rank_ceiling_selftest_summary")["selftest"]["known_truth"]
    cases, errors = list(kt["cases"]), list(kt["errors"])
    if (sorted(k["case"].unique()) != sorted(cases) or sorted(k["error"].unique()) != sorted(errors)
            or len(k) != len(cases) * len(errors)):
        raise ValueError("self-test: the table's settings are not the record's cases x errors")
    src2 = [src, F("rank_ceiling_selftest_summary")]
    R.add("selftest.settings", len(k), cnt(len(k)),
          f"self-test with known truth: settings, the rows of part known_truth (each pattern of "
          f"true values with each of the {len(errors)} error distributions, "
          f"selftest.known_truth.errors: {', '.join(errors)})", src2, "methods; s1_text")
    R.add("selftest.patterns", len(cases), cnt(len(cases)),
          "self-test with known truth: patterns of true values, selftest.known_truth.cases ("
          + ", ".join(cases) + ")", src2, "methods; s1_text")
    kinds = {"sparse": [c for c in cases if c.startswith("sparse_")],
             "continuous": [c for c in cases if c == "continuous"],
             "absent": [c for c in cases if c.startswith("no_effect")]}
    if sorted(c for v in kinds.values() for c in v) != sorted(cases):
        raise ValueError(f"self-test: a pattern of no kind: {cases}")
    for kind, cs in kinds.items():
        R.add(f"selftest.patterns.{kind}", len(cs), cnt(len(cs)),
              f"self-test with known truth: patterns whose effects are {kind} ("
              + ", ".join(cs) + "; selftest.known_truth.case_text)", src2, "methods")
    w = k[_true(k["signal"])]
    d = "self-test with known truth, the settings with signal (truth >= 0.25)"
    R.add("selftest.signal.cases", len(w), cnt(len(w)), d + ": rows", src,
          "results_3; methods; s1_text")
    n0 = int((~_true(k["signal"])).sum())
    R.add("selftest.no_signal.cases", n0, cnt(n0),
          "self-test with known truth, the settings without signal (truth below 0.25): rows", src,
          "methods; s1_text")
    R.add("selftest.signal.mean_bias.min", float(w["mean_bias"].min()), dec(w["mean_bias"].min()),
          d + ": mean_bias, the lowest", src, "s1_text")
    R.add("selftest.signal.mean_bias.max", float(w["mean_bias"].max()), dec(w["mean_bias"].max()),
          d + ": mean_bias, the highest", src, "s1_text")
    R.add("selftest.signal.mean_bias.max_abs", float(w["mean_bias"].abs().max()),
          dec(w["mean_bias"].abs().max()), d + ": the largest absolute mean_bias", src, "results_3")
    R.add("selftest.signal.max_abs_error.max", float(w["max_abs_error"].max()),
          dec(w["max_abs_error"].max()), d + ": max_abs_error, the largest", src, "s1_text")
    real_cells(R, I, s)


def real_cells(R: Rows, I: Inputs, s: pd.DataFrame) -> None:
    """S1 Text, section 5: the part real_cells, one row per gene x region x error model,
    each data set drawn from the true-value distribution estimated on the cell; a row's mean
    bias is within 0.05 unless the table flags it (bias_above_0.05: |mean_bias| above
    atlas.rank_ceiling.REAL_BIAS_TOL)."""
    from atlas.manuscript_names import REGION as REGION_WORDS
    from atlas.rank_ceiling import REAL_BIAS_TOL
    rc = s[s["part"] == "real_cells"].copy()
    rec = I.json("rank_ceiling_selftest_summary")
    gene_region = rc["case"].str.split(" ", n=1, expand=True)
    rc["gene"], rc["region"] = gene_region[0], gene_region[1]
    beyond = _true(rc["bias_above_0.05"])
    if not (beyond == (rc["mean_bias"].abs() > REAL_BIAS_TOL)).all():
        raise ValueError("self-test, real cells: the flag is not |mean_bias| > the tolerance")
    acc = rec["acceptance"]
    if not (len(rc) == acc["real_cells_done"] == acc["real_cells_planned"]
            == rc["gene"].nunique() * rc["region"].nunique() * rc["error"].nunique()
            and int(beyond.sum()) == acc["real_cells_bias_above_0.05"]):
        raise ValueError("self-test, real cells: the table and its record disagree")
    lay = I.layer()
    with_error = {r: set(lay[lay["stratum"] == r]["gene"]) for r in rc["region"].unique()}
    if any(set(rc[rc["region"] == r]["gene"]) != g for r, g in with_error.items()):
        raise ValueError("self-test, real cells: not the genes with error information")
    src = [F("rank_ceiling_selftest"), F("rank_ceiling_selftest_summary")]
    d = ("self-test on data simulated from the atlas (part real_cells: gene x region x error "
         "model, " + ", ".join(sorted(rc["region"].unique())) + ")")
    R.add("selftest.real_cells.genes", rc["gene"].nunique(), cnt(rc["gene"].nunique()),
          d + ": genes, those with error information in both regions", src, "s1_text")
    R.add("selftest.real_cells.rows", len(rc), cnt(len(rc)), d + ": rows", src, "s1_text")
    R.add("selftest.real_cells.within_0_05", int((~beyond).sum()), cnt((~beyond).sum()),
          d + ": rows whose mean bias is within 0.05 in absolute value", src, "s1_text")
    b = rc[beyond]
    R.add("selftest.real_cells.beyond_0_05", len(b), cnt(len(b)),
          d + ": rows whose mean bias exceeds 0.05 in absolute value (bias_above_0.05)", src,
          "s1_text")
    regions = sorted(b["region"].unique())
    R.add("selftest.real_cells.beyond_0_05.regions", " and ".join(regions),
          " and ".join(REGION_WORDS[r] for r in regions),
          d + ": the regions of the rows beyond 0.05", src, "s1_text")
    for col, tag in (("truth_mean", "truth"), ("mean_bias", "mean_bias")):
        R.add(f"selftest.real_cells.beyond_0_05.{tag}.min", float(b[col].min()),
              dec(b[col].min()), d + f": the rows beyond 0.05, {col}, the lowest", src, "s1_text")
        R.add(f"selftest.real_cells.beyond_0_05.{tag}.max", float(b[col].max()),
              dec(b[col].max()), d + f": the rows beyond 0.05, {col}, the highest", src, "s1_text")


def validation(R: Rows, I: Inputs) -> None:
    v = I.tsv("rank_ceiling_validation")
    ap = v[_true(v["acceptance_applies"])]
    src = F("rank_ceiling_validation")
    d = "validation against replicates, the rows the acceptance applies to"
    R.add("validation.rows", len(ap), cnt(len(ap)), d + ": rows", src, "results_3")
    x = ap["pred_minus_obs_replicate"]
    R.add("validation.replicate.diff_min", float(x.min()), signed(x.min()),
          d + ": pred_minus_obs_replicate, the lowest", src, "results_3")
    R.add("validation.replicate.diff_max", float(x.max()), signed(x.max()),
          d + ": pred_minus_obs_replicate, the highest", src, "results_3")
    R.add("validation.r_obs.min", float(ap["r_obs"].min()), dec(ap["r_obs"].min()),
          d + ": r_obs, the lowest", src, "results_3")
    R.add("validation.r_obs.max", float(ap["r_obs"].max()), dec(ap["r_obs"].max()),
          d + ": r_obs, the highest", src, "results_3")
    top = ap["pred_minus_obs_per_variant"].dropna().nlargest(2)
    R.add("validation.per_variant.second", float(top.iloc[1]), dec(top.iloc[1]),
          d + ": pred_minus_obs_per_variant, the second largest ("
          + ap.loc[top.index[1], "experiment"] + ")", src, "results_3")
    R.add("validation.per_variant.largest", float(top.iloc[0]), dec(top.iloc[0]),
          d + ": pred_minus_obs_per_variant, the largest (" + ap.loc[top.index[0], "experiment"]
          + ")", src, "results_3")
    n = ap[ap["pred_minus_obs_neutral"].notna()]
    neg = n[n["pred_minus_obs_neutral"] < 0]["pred_minus_obs_neutral"].abs()
    d2 = d + " with a neutral-variant prediction (pred_minus_obs_neutral not empty)"
    R.add("validation.neutral.rows", len(n), cnt(len(n)), d2 + ": rows", src, "results_3")
    R.add("validation.neutral.negative", len(neg), cnt(len(neg)), d2 + ": rows below 0", src,
          "results_3")
    R.add("validation.neutral.negative_abs_min", float(neg.min()), dec(neg.min()),
          d2 + ": of the rows below 0, the smallest absolute difference", src, "results_3")
    R.add("validation.neutral.negative_abs_max", float(neg.max()), dec(neg.max()),
          d2 + ": of the rows below 0, the largest absolute difference", src, "results_3")
    dep = I.json("rank_ceiling_validation_summary")["definition"]["deposits"]
    R.add("validation.score_sets", len(dep) - 1, cnt(len(dep) - 1),
          "MaveDB score sets of the validation: definition.deposits without BRCA1's SGE set",
          F("rank_ceiling_validation_summary"), "methods")


def error_scale(R: Rows, I: Inputs) -> None:
    es = I.tsv("error_scale")
    src = F("error_scale")
    R.add("error_scale.genes", es["gene"].nunique(), cnt(es["gene"].nunique()),
          "genes with standard errors in error_scale_v1.tsv", src, "results_3")
    for b, name in ((1, "smallest"), (5, "largest")):
        x = es[es["bin"] == b]["sigma_b_over_rms_se"]
        d = (f"neutral variants, the bin with the {name} standard errors (bin {b}): "
             f"sigma_b_over_rms_se across genes")
        R.add(f"error_scale.bin{b}.min", float(x.min()), dec(x.min()), d + ", the lowest", src,
              "results_3")
        R.add(f"error_scale.bin{b}.max", float(x.max()), dec(x.max()), d + ", the highest", src,
              "results_3")
    nv = I.json("error_models_summary")["neutral_variants"]
    R.add("error_models.neutral_class.min", min(nv.values()), cnt(min(nv.values())),
          "SNVs of the neutral class, the smallest gene (" + min(nv, key=nv.get) + ")",
          F("error_models_summary"), "methods")
    R.add("error_models.neutral_class.max", max(nv.values()), cnt(max(nv.values())),
          "SNVs of the neutral class, the largest gene (" + max(nv, key=nv.get) + ")",
          F("error_models_summary"), "methods")
    z = neutral_with_se(I)
    heavy = z[z["share_abs_gt_3"] > NORMAL_ABS_GT_3]
    other = z[~z.index.isin(heavy.index)]
    R.add("error_models.heavy_tails.genes", len(heavy), cnt(len(heavy)),
          f"genes with standard errors ({len(z)}) whose neutral-variant residuals, standardised by "
          f"the deposited errors, exceed 3 in absolute value more often than in a normal "
          f"distribution ({pct(NORMAL_ABS_GT_3, 2)}): share_abs_gt_3 of the neutral model; the "
          "others: " + (", ".join(f"{g} ({pct(x, 2)})" for g, x in
                                  zip(other["gene"], other["share_abs_gt_3"])) or "none"),
          F("error_models"), "results_3")


def neutral_with_se(I: Inputs) -> pd.DataFrame:
    """The neutral-variant model of the genes with standard errors: one row per gene."""
    em = I.tsv("error_models")
    z = em[(em["model"] == "neutral") & em["kind"].str.contains("sigma(SE)", regex=False)]
    if not z["gene"].is_unique:
        raise ValueError("error models: more than one neutral row with standard errors per gene")
    return z


# --------------------------------------------------------------------------------------
# results 4: ceilings by gene and region
# --------------------------------------------------------------------------------------
def ceilings(R: Rows, I: Inputs) -> None:
    lay = I.layer()
    src = [F("reliability"), F("external_reliability")]
    cells = {}
    for s in ("coding_or_utr", "splice_3_10"):
        x = lay[(lay["stratum"] == s) & lay["entering"]]
        cells[s] = x
        c = x["ceiling_neutral"]
        d = f"ceiling (neutral model) at {s}, estimable genes"
        sec = "results_4; table_2"
        R.add(f"ceiling.{s}.genes", len(x), cnt(len(x)), d + ": genes", src, sec)
        R.add(f"ceiling.{s}.median", float(c.median()), dec(c.median()), d + ": median", src, sec)
        R.add(f"ceiling.{s}.min", float(c.min()), dec(c.min()), d + ": the lowest", src,
              "figure_4; table_2")
        R.add(f"ceiling.{s}.max", float(c.max()), dec(c.max()), d + ": the highest", src,
              "figure_4; table_2")
    both = pd.concat(cells.values())["ceiling_neutral"]
    d = "ceiling (neutral model), coding_or_utr and splice_3_10 together, estimable cells"
    R.add("ceiling.coding_and_3_10.min", float(both.min()), dec(both.min()), d + ": the lowest",
          src, "abstract")
    R.add("ceiling.coding_and_3_10.max", float(both.max()), dec(both.max()), d + ": the highest",
          src, "abstract; results_4")
    R.add("ceiling.coding_and_3_10.min_about", float(both.min()), dec(both.min(), 1),
          d + ": the lowest, to one decimal", src, "discussion")
    R.add("ceiling.coding_and_3_10.max_about", float(both.max()), dec(both.max(), 1),
          d + ": the highest, to one decimal", src, "discussion")

    # the variance scale: in each region, every gene with error information there (its
    # main SNV row), whether or not the ceiling is estimable
    sections = {"coding_or_utr": ("table_2", "results_4; table_2", "figure_4; table_2"),
                "splice_1_2": ("table_2", "table_2", "table_2"),
                "splice_3_10": ("table_2", "results_4; table_2", "figure_4; table_2"),
                "splice_11_50": ("results_4; table_2", "results_4; table_2", "table_2"),
                "splice_deep": ("table_2", "table_2", "table_2")}
    var = {}
    for s in REGIONS:
        x = lay[lay["stratum"] == s]
        if x["ceiling_v2"].isna().any():
            raise ValueError(f"a main row at {s} without a variance-scale ceiling")
        v = x["ceiling_v2"]
        var[s] = v
        d = (f"variance-scale ceiling (ceiling_v2) at {s}, the {len(x)} genes with error "
             f"information there, estimable or not")
        sec_n, sec_med, sec_range = sections[s]
        R.add(f"variance.{s}.genes", len(x), cnt(len(x)), d + ": genes", src, sec_n)
        R.add(f"variance.{s}.median", float(v.median()), dec(v.median()), d + ": median", src,
              sec_med)
        R.add(f"variance.{s}.min", float(v.min()), dec(v.min()), d + ": the lowest", src, sec_range)
        R.add(f"variance.{s}.max", float(v.max()), dec(v.max()), d + ": the highest", src, sec_range)
    v = pd.concat([var["coding_or_utr"], var["splice_3_10"]])
    d = ("variance-scale ceiling, coding_or_utr and splice_3_10 together, every gene with error "
         "information in each")
    R.add("variance.coding_and_3_10.min", float(v.min()), dec(v.min()), d + ": the lowest", src,
          "abstract; results_4")
    R.add("variance.coding_and_3_10.max", float(v.max()), dec(v.max()), d + ": the highest", src,
          "abstract")

    # the canonical splice sites: outside the neutral-variant model's range
    x = lay[lay["stratum"] == "splice_1_2"]
    n_in = int(_true(x["neutral_in_range"]).sum())
    R.add("ceiling.splice_1_2.in_range", n_in,
          "Outside the model's range" if n_in == 0 else cnt(n_in),
          f"ceiling (neutral model) at splice_1_2: genes whose set lies within the model's range "
          f"(neutral_in_range), of the {len(x)} with error information", src, "table_2")

    # further from the splice site
    x = lay[lay["stratum"] == "splice_11_50"]
    e = x[x["entering"]]
    d = "ceiling (neutral model) at splice_11_50"
    R.add("ceiling.splice_11_50.genes", len(x), cnt(len(x)), d + ": genes with error information",
          src, "abstract; results_4")
    R.add("ceiling.splice_11_50.estimable", len(e), cnt(len(e)),
          d + ": estimable genes (" + ", ".join(sorted(e["gene"])) + ")", src,
          "abstract; results_4; table_2")
    R.add("ceiling.splice_11_50.not_estimable", len(x) - len(e), cnt(len(x) - len(e)),
          d + ": genes not estimable", src, "results_4")
    R.add("ceiling.splice_11_50.median", float(e["ceiling_neutral"].median()),
          dec(e["ceiling_neutral"].median()), d + ": estimable genes, median", src, "table_2")
    R.add("ceiling.splice_11_50.min", float(e["ceiling_neutral"].min()),
          dec(e["ceiling_neutral"].min()), d + ": estimable genes, the lowest", src,
          "results_4; table_2")
    R.add("ceiling.splice_11_50.max", float(e["ceiling_neutral"].max()),
          dec(e["ceiling_neutral"].max()), d + ": estimable genes, the highest", src,
          "results_4; table_2")
    b = x[x["gene"] == "BARD1"].iloc[0]
    R.add("ceiling.BARD1.splice_11_50.lower_bound", float(b["ceiling_neutral_lo"]),
          dec(b["ceiling_neutral_lo"]), "BARD1, splice_11_50: the lower bound of the ceiling's "
          "95% interval", src, "results_4")
    R.add("ceiling.BARD1.splice_11_50.floor", float(b["floor_neutral"]), dec(b["floor_neutral"]),
          "BARD1, splice_11_50: the no-signal floor", src, "results_4")
    x = lay[lay["stratum"] == "splice_deep"]
    R.add("ceiling.splice_deep.genes", len(x), cnt(len(x)),
          "ceiling (neutral model) beyond 50 bp: genes with a row", src, "results_4")
    R.add("ceiling.splice_deep.estimable", int(x["entering"].sum()), word(int(x["entering"].sum())),
          "ceiling (neutral model) beyond 50 bp: estimable genes", src, "abstract; results_4")
    R.add("ceiling.splice_deep.estimable_count", int(x["entering"].sum()),
          cnt(int(x["entering"].sum())),
          "the same as a count (Table 2 prints the number)", src, "table_2")


def sensitivity(R: Rows, I: Inputs) -> None:
    se = I.tsv("rank_ceiling_sensitivity")
    src = F("rank_ceiling_sensitivity")
    s5 = se[se["stratum"].isin(REGIONS)]
    R.add("sensitivity.sets", len(s5), cnt(len(s5)),
          "gene-by-region SNV sets of the sensitivity table in the five regions (the unions all "
          "and splice_region aside)", src, "methods")
    e = s5[_true(s5["estimable_neutral"]) & _true(s5["neutral_in_range"])]
    d = "sensitivity, the five regions, estimable cells"
    R.add("sensitivity.cells", len(e), cnt(len(e)), d + ": cells", src, "results_4")
    b = e[BINS].abs().stack()
    R.add("sensitivity.bins.max_abs", float(b.max()), dec(b.max()),
          d + ": d_bins_3 and d_bins_8, the largest absolute change", src, "results_4")
    t = e[THRESHOLDS].stack()
    R.add("sensitivity.threshold.min", float(t.min()), dec(t.min()),
          d + ": the four neutral-class columns (d_syn_all, d_ds_lt_0_2, d_ds_lt_0_05, "
          "d_ds_lt_0_02), the lowest", src, "results_4")
    R.add("sensitivity.threshold.max", float(t.max()), dec(t.max()),
          d + ": the same columns, the highest", src, "results_4")
    R.add("sensitivity.threshold.max_abs", float(t.abs().max()), dec(t.abs().max()),
          d + ": the same columns, the largest absolute change", src, "results_4")
    big = sorted(e[(e[THRESHOLDS].abs() > 0.05).any(axis=1)]["gene"].unique())
    R.add("sensitivity.threshold.genes_beyond_0_05", " and ".join(big), " and ".join(big),
          d + ": genes with a change beyond 0.05 in absolute value in those columns", src,
          "results_4")
    lof = e["d_lof_end"]
    R.add("sensitivity.lof_end.median_fall", float(-lof.median()), dec(-lof.median()),
          d + ": d_lof_end, minus its median (the ceilings fall)", src, "results_4")
    R.add("sensitivity.lof_end.cells_lower", int((lof < 0).sum()),
          "every" if (lof < 0).all() else cnt((lof < 0).sum()),
          d + ": cells with d_lof_end below 0", src, "results_4")
    lay = I.layer()
    x = lay[lay["stratum"] == "splice_11_50"]
    own = set(x[_true(x["estimable_own"])]["gene"])
    main = set(x[x["entering"]]["gene"])
    R.add("sensitivity.own.splice_11_50.estimable", len(own), cnt(len(own)),
          "the deposited-error model at splice_11_50: estimable genes (" + ", ".join(sorted(own))
          + ")", [F("reliability"), F("external_reliability")], "results_4")
    R.add("sensitivity.own.splice_11_50.shared_with_main", len(own & main), cnt(len(own & main)),
          "of these, genes estimable under the neutral model too (" + ", ".join(sorted(own & main))
          + ")", [F("reliability"), F("external_reliability")], "results_4")
    R.add("sensitivity.main.splice_11_50.estimable", len(main), cnt(len(main)),
          "the neutral model at splice_11_50: estimable genes",
          [F("reliability"), F("external_reliability")], "results_4")


# --------------------------------------------------------------------------------------
# results 5: rho / ceiling and AUROC
# --------------------------------------------------------------------------------------
def shares(R: Rows, I: Inputs) -> None:
    m = I.matched()
    src = F("matched_ceilings")
    inc = m[m["entering"]]
    s = inc[inc["stratum"] == "splice_3_10"]
    for p in SPLICE3 + ATLAS4:
        y = s[s["model"] == p]["realisation_neutral"]
        d = f"rho / ceiling (realisation_neutral) at splice_3_10, {p}, estimable genes"
        sec = "results_5; table_2" if p in SPLICE3 else "results_5; s4_table"
        R.add(f"share.splice_3_10.{p}.median", float(y.median()), dec(y.median()), d + ": median",
              src, sec)
        R.add(f"share.splice_3_10.{p}.genes", len(y), cnt(len(y)), d + ": genes", src, sec)
        if p in SPLICE3:
            R.add(f"share.splice_3_10.{p}.min", float(y.min()), dec(y.min()), d + ": the lowest",
                  src, "figure_2")
            R.add(f"share.splice_3_10.{p}.max", float(y.max()), dec(y.max()), d + ": the highest",
                  src, "figure_2")
    s3 = s[s["model"].isin(SPLICE3)]
    meds = s3.groupby("model")["realisation_neutral"].median()
    d = "rho / ceiling at splice_3_10, the medians of SpliceAI, Pangolin and AlphaGenome"
    R.add("share.splice_3_10.splice3_medians.min", float(meds.min()), "about half",
          d + ": the lowest", src, "abstract; author_summary; discussion")
    R.add("share.splice_3_10.splice3_medians.max", float(meds.max()), "about half",
          d + ": the highest", src, "abstract; author_summary; discussion")
    for gs, tag in ((["BARD1", "BRCA1"], "BARD1_BRCA1"), (["XRCC2"], "XRCC2")):
        y = s3[s3["gene"].isin(gs)]["realisation_neutral"]
        d = f"rho / ceiling at splice_3_10, {' and '.join(gs)}, the three splice predictors"
        R.add(f"share.splice_3_10.{tag}.min", float(y.min()), dec(y.min()), d + ": the lowest",
              src, "results_5")
        R.add(f"share.splice_3_10.{tag}.max", float(y.max()), dec(y.max()), d + ": the highest",
              src, "results_5")

    c = inc[inc["stratum"] == "coding_or_utr"]
    g4 = sorted(c[c["model"] == "alphamissense"]["gene"])
    c4 = c[c["gene"].isin(g4)]
    full = c4.groupby("model")["gene"].nunique()
    meds = c4[c4["model"].isin(full[full == len(g4)].index)].groupby("model")[
        "realisation_neutral"].median().sort_values(ascending=False)
    d = (f"rho / ceiling at coding_or_utr on the {len(g4)} atlas genes with error information "
         f"({', '.join(g4)})")
    R.add("share.coding_or_utr.genes", len(g4), cnt(len(g4)), d + ": genes", src,
          "results_5; table_2")
    for p in ("bayesdel_addaf", "cadd", "alphamissense"):
        R.add(f"share.coding_or_utr.{p}.median", float(meds[p]), dec(meds[p]),
              d + f": {p}, median", src, "results_5; table_2")
    R.add("share.coding_or_utr.highest", NAMES.get(meds.index[0], meds.index[0]),
          NAMES.get(meds.index[0], meds.index[0]),
          d + ": the predictor with the highest median, over predictors scored in all of them",
          src, "results_5")
    R.add("share.coding_or_utr.second", NAMES.get(meds.index[1], meds.index[1]),
          NAMES.get(meds.index[1], meds.index[1]), d + ": the second highest", src, "results_5")
    y = s3[s3["gene"].isin(g4)].groupby("model")["realisation_neutral"].median()
    d = f"rho / ceiling at splice_3_10 on the same {len(g4)} genes: the medians of the three splice predictors"
    R.add("share.splice_3_10.coding_genes.min", float(y.min()), dec(y.min()), d + ", the lowest",
          src, "results_5")
    R.add("share.splice_3_10.coding_genes.max", float(y.max()), dec(y.max()), d + ", the highest",
          src, "results_5")

    s = inc[(inc["stratum"] == "splice_11_50") & inc["model"].isin(SPLICE3)]
    d = "rho / ceiling at splice_11_50, the estimable genes x the three splice predictors"
    R.add("share.splice_11_50.genes", s["gene"].nunique(), cnt(s["gene"].nunique()), d + ": genes",
          src, "results_5")
    R.add("share.splice_11_50.splice3.min", float(s["realisation_neutral"].min()),
          dec(s["realisation_neutral"].min()), d + ": the lowest", src, "results_5")
    R.add("share.splice_11_50.splice3.max", float(s["realisation_neutral"].max()),
          dec(s["realisation_neutral"].max()), d + ": the highest", src, "results_5")
    for p in SPLICE3:
        y = s[s["model"] == p]["realisation_neutral"]
        d = f"rho / ceiling (realisation_neutral) at splice_11_50, {p}, estimable genes"
        R.add(f"share.splice_11_50.{p}.median", float(y.median()), dec(y.median()),
              d + ": median", src, "table_2")
        R.add(f"share.splice_11_50.{p}.genes", len(y), cnt(len(y)), d + ": genes", src, "table_2")
    pg = s[s["model"] == "pangolin_score"].set_index("gene")["realisation_neutral"]
    for g, v in pg.items():
        R.add(f"share.splice_11_50.pangolin_score.{g}", float(v), dec(v),
              f"rho / ceiling at splice_11_50, Pangolin, {g}", src, "results_5")
    R.add("share.splice_11_50.pangolin_score.min", float(pg.min()), dec(pg.min()),
          "rho / ceiling at splice_11_50, Pangolin: the lowest gene", src, "results_5")
    R.add("share.splice_11_50.pangolin_score.max", float(pg.max()), dec(pg.max()),
          "rho / ceiling at splice_11_50, Pangolin: the highest gene", src, "results_5")
    top = s.loc[s.groupby("gene")["realisation_neutral"].idxmax()]
    n = int((top["model"] == "pangolin_score").sum())
    R.add("share.splice_11_50.pangolin_highest", n, "each" if n == len(top) else cnt(n),
          "genes at splice_11_50 in which Pangolin has the highest rho / ceiling of the three "
          "splice predictors", src, "results_5")


def ties(R: Rows, I: Inputs) -> None:
    """The share of tied scores in the 3-10 bp sets of Fig 2B: per gene with an estimable
    ceiling and per splice predictor, the SNVs whose score at least one other SNV of the same
    set shares exactly, over the SNVs of the set. The shares are read from
    results/tie_shares_v1.tsv (atlas.tie_shares, which rebuilds each set from the full score
    tables as atlas.matched_ceilings builds its cells and checks it against the cell); here
    each is matched to its cell again by set_sha and n, so that the share is taken on the
    variants of the rho / ceiling it qualifies. No score is read (CONVENTIONS.md rule 7)."""
    m = I.matched()
    e = m[(m["stratum"] == "splice_3_10") & m["model"].isin(SPLICE3) & m["entering"]]
    t = I.tsv("tie_shares").set_index(["group", "gene", "model"])
    share = {}
    for r in e.itertuples(index=False):
        x = t.loc[(r.group, r.gene, r.model)]
        if x["set_sha"] != r.set_sha or int(x["n"]) != int(r.n):
            raise ValueError(f"ties: the set of {r.gene} x {r.model} is not the cell's")
        share[(r.gene, r.model)] = float(x["share_tied"])
    genes = sorted({g for g, _ in share})
    if any((g, p) not in share for g in genes for p in SPLICE3):
        raise ValueError("ties: a gene without all three splice predictors")
    src = [F("tie_shares")]
    for p in SPLICE3:
        by_gene = {g: share[(g, p)] for g in genes}
        top = max(by_gene, key=by_gene.get)
        R.add(f"ties.splice_3_10.{p}.max", by_gene[top], pct(by_gene[top], 1),
              f"{NAMES[p]} at splice_3_10, the {len(genes)} genes with an estimable ceiling "
              f"({', '.join(genes)}): the share of the cell's SNVs whose score another SNV of the "
              f"cell shares exactly, the highest gene ({top})", src, "s1_text; discussion")


def aurocs(R: Rows, I: Inputs) -> None:
    a = I.auroc()
    src = F("deposit_call_auroc")
    for s, sec in (("splice_3_10", "results_5"), ("splice_11_50", "abstract; results_5"),
                   ("splice_1_2", "results_6")):
        x = a[(a["stratum"] == s) & a["model"].isin(SPLICE3) & a["auroc"].notna()]
        meds = x.groupby("model")["auroc"].median()
        rmeds = x.groupby("model")["rho"].median()
        genes = x.groupby("model")["gene"].nunique()
        if genes.nunique() != 1 or len(genes) != 3:
            raise ValueError(f"AUROC at {s}: the splice predictors cover different genes")
        d = f"AUROC against the functional calls at {s}, the three splice predictors"
        for p in SPLICE3:
            R.add(f"auroc.{s}.{p}.median", float(meds[p]), dec(meds[p]), d + f": {p}, median",
                  src, ("figure_2" if s != "splice_1_2" else "results_6") + "; table_2")
        R.add(f"auroc.{s}.genes", int(genes.iloc[0]), cnt(genes.iloc[0]),
              d + ": genes with both classes of at least 10 variants", src, sec + "; table_2")
        R.add(f"auroc.{s}.medians.min", float(meds.min()), dec(meds.min()),
              d + ": the medians, the lowest", src, sec)
        R.add(f"auroc.{s}.medians.max", float(meds.max()), dec(meds.max()),
              d + ": the medians, the highest", src, sec)
        if s != "splice_1_2":
            d2 = d + ": the median rho on the same rows (rho_all of within_class_rho_v1)"
            R.add(f"auroc.{s}.rho_medians.min", float(rmeds.min()), dec(rmeds.min()),
                  d2 + ", the lowest", src, "results_5")
            R.add(f"auroc.{s}.rho_medians.max", float(rmeds.max()), dec(rmeds.max()),
                  d2 + ", the highest", src, "results_5")
    x = a[(a["stratum"] == "splice_11_50") & a["model"].isin(SPLICE3) & a["auroc"].notna()]
    ct = x[x["gene"] == "CTCF"].set_index("model")["auroc"]
    for p in SPLICE3:
        R.add(f"auroc.splice_11_50.CTCF.{p}", float(ct[p]), dec(ct[p]),
              f"AUROC at splice_11_50, CTCF, {p}", src, "results_5")
    R.add("auroc.splice_11_50.CTCF.max", float(ct.max()), "below 0.5",
          "AUROC at splice_11_50, CTCF: the highest of the three splice predictors", src,
          "results_5")
    ab = x.drop_duplicates("gene")["n_abnormal"]
    R.add("auroc.splice_11_50.n_abnormal.min", int(ab.min()), cnt(ab.min()),
          "splice_11_50, the genes with an AUROC: SNVs called abnormal, the fewest", src,
          "results_5")
    R.add("auroc.splice_11_50.n_abnormal.max", int(ab.max()), cnt(ab.max()),
          "splice_11_50, the genes with an AUROC: SNVs called abnormal, the most", src,
          "results_5")


# --------------------------------------------------------------------------------------
# results 6: canonical splice sites and the control classes
# --------------------------------------------------------------------------------------
def canonical(R: Rows, I: Inputs) -> None:
    m = I.matched()
    x = m[(m["stratum"] == "splice_1_2") & m["model"].isin(SPLICE3) & m["rho"].notna()]
    src = F("matched_ceilings")
    d = "rho at splice_1_2 (matched_ceilings_v4), the three splice predictors x the genes with a value"
    R.add("canonical.rho.min", float(x["rho"].min()), dec(x["rho"].min()), d + ": the lowest", src,
          "results_6")
    R.add("canonical.rho.max", float(x["rho"].max()), dec(x["rho"].max()), d + ": the highest", src,
          "results_6")
    R.add("canonical.rho.genes", x["gene"].nunique(), cnt(x["gene"].nunique()), d + ": genes", src,
          "results_6")
    R.add("canonical.rho.cells", len(x), cnt(len(x)), d + ": cells", src, "results_6")
    R.add("canonical.rho.negative", int((x["rho"] < 0).sum()), cnt((x["rho"] < 0).sum()),
          d + ": cells below 0", src, "results_6")

    lo = I.tsv("lof_level_by_stratum")
    s = lo[(lo["stratum"] == "splice_1_2") & (lo["n"] >= 30)]
    src = F("lof_level_by_stratum")
    d = "splice_1_2, genes with at least 30 SNVs: the share at the loss-of-function level (lof_share)"
    R.add("canonical.lof_share.genes", len(s), cnt(len(s)), d + ": genes", src, "results_6")
    R.add("canonical.lof_share.min", float(s["lof_share"].min()), pct(s["lof_share"].min()),
          d + ": the lowest", src, "results_6")
    R.add("canonical.lof_share.max", float(s["lof_share"].max()), pct(s["lof_share"].max()),
          d + ": the highest", src, "results_6")
    z = lo[(lo["stratum"] == "splice_1_2") & lo["sd_lof_level_over_gap"].notna()]
    d = ("splice_1_2, genes with sd_lof_level_over_gap: the spread of the SNVs at the "
         "loss-of-function level over the gap between the neutral and nonsense medians")
    R.add("canonical.lof_spread.genes", len(z), cnt(len(z)), d + ": genes", src, "results_6")
    R.add("canonical.lof_spread.min", float(z["sd_lof_level_over_gap"].min()),
          pct(z["sd_lof_level_over_gap"].min()), d + ": the lowest", src, "results_6")
    R.add("canonical.lof_spread.max", float(z["sd_lof_level_over_gap"].max()),
          pct(z["sd_lof_level_over_gap"].max()), d + ": the highest", src, "results_6")

    cs = I.tsv("canonical_site_saturation")
    src = F("canonical_site_saturation")
    R.add("canonical.spliceai_median.min", float(cs["spliceai_ds_median"].min()),
          dec(cs["spliceai_ds_median"].min()),
          f"splice_1_2: the median SpliceAI delta score of each gene, the lowest of {len(cs)}",
          src, "results_6")
    R.add("canonical.pangolin_median.min", float(cs["pangolin_score_median"].min()),
          dec(cs["pangolin_score_median"].min()),
          "splice_1_2: the median Pangolin score of each gene, the lowest", src, "s7_table")
    R.add("canonical.pangolin_median.max", float(cs["pangolin_score_median"].max()),
          dec(cs["pangolin_score_median"].max()),
          "splice_1_2: the median Pangolin score of each gene, the highest", src, "s7_table")

    se = I.tsv("rank_ceiling_sensitivity")
    x = se[se["stratum"] == "splice_1_2"]
    src = F("rank_ceiling_sensitivity")
    d = "sensitivity at splice_1_2 (the genes with error information and at least 30 SNVs)"
    R.add("canonical.sensitivity.genes", len(x), cnt(len(x)), d + ": genes", src, "results_6")
    R.add("canonical.sensitivity.lof_share_above_half", int((x["lof_share"] > 0.5).sum()),
          "all" if (x["lof_share"] > 0.5).all() else cnt((x["lof_share"] > 0.5).sum()),
          d + ": genes with lof_share above 0.5", src, "results_6")
    R.add("canonical.sensitivity.lof_share.min", float(x["lof_share"].min()), "more than half",
          d + ": lof_share, the lowest gene", src, "results_6")
    for c in ("base", "lof_end"):
        R.add(f"canonical.sensitivity.{c}.min", float(x[c].min()), dec(x[c].min()),
              d + f": {c}, the lowest", src, "results_6")
        R.add(f"canonical.sensitivity.{c}.max", float(x[c].max()), dec(x[c].max()),
              d + f": {c}, the highest", src, "results_6")


def controls(R: Rows, I: Inputs) -> None:
    cc = I.tsv("control_classes")
    src = F("control_classes")
    ten = cc[cc["spread_ratio"] >= NONUNIFORM_RATIO]
    rest = cc[cc["spread_ratio"] < NONUNIFORM_RATIO]
    d = (f"the {len(ten)} genes whose nonsense class scatters at least {NONUNIFORM_RATIO:g} times "
         f"as widely as the neutral class (spread_ratio; all but {', '.join(sorted(rest['gene']))})")
    R.add("controls.genes", len(cc), cnt(len(cc)), "genes of control_classes_v1.tsv", src,
          "results_6; discussion")
    R.add("controls.genes_nonuniform", len(ten), cnt(len(ten)), d + ": genes", src,
          "results_6; discussion")
    R.add("controls.spread_ratio.min", float(ten["spread_ratio"].min()),
          dec(ten["spread_ratio"].min(), 1), d + ": spread_ratio, the lowest", src, "results_6")
    R.add("controls.spread_ratio.max", float(ten["spread_ratio"].max()),
          dec(ten["spread_ratio"].max(), 1), d + ": spread_ratio, the highest", src, "results_6")
    for g in ("BRCA1", "BRCA2"):
        v = float(cc[cc["gene"] == g]["spread_ratio"].iloc[0])
        R.add(f"controls.spread_ratio.{g}", v, dec(v, 1), f"{g}: spread_ratio", src, "results_6")
    for g in FIG5_NONSENSE:
        n = int(cc[cc["gene"] == g]["n_nonsense"].iloc[0])
        R.add(f"controls.n_nonsense.{g}", n, cnt(n),
              f"{g}: SNVs of the nonsense class (n_nonsense; the SNVs Fig 5B draws)", src, "figure_5")
    R.add("controls.sd_nonsense_over_gap.min", float(ten["sd_nonsense_over_gap"].min()),
          pct(ten["sd_nonsense_over_gap"].min()), d + ": sd_nonsense_over_gap, the lowest", src,
          "results_6")
    R.add("controls.sd_nonsense_over_gap.max", float(ten["sd_nonsense_over_gap"].max()),
          pct(ten["sd_nonsense_over_gap"].max()), d + ": sd_nonsense_over_gap, the highest", src,
          "results_6")
    R.add("controls.local_corr_nonsense.min", float(ten["local_corr_nonsense"].min()),
          dec(ten["local_corr_nonsense"].min()), d + ": local_corr_nonsense, the lowest", src,
          "s7_table")
    R.add("controls.local_corr_nonsense.max", float(ten["local_corr_nonsense"].max()),
          dec(ten["local_corr_nonsense"].max()), d + ": local_corr_nonsense, the highest", src,
          "s7_table")


# --------------------------------------------------------------------------------------
# results 5 (its end): paired comparisons; the readout (methods)
# --------------------------------------------------------------------------------------
def pairs(R: Rows, I: Inputs) -> None:
    h = I.tsv("head_to_head")
    src = F("head_to_head")
    x = h[h["model_a"].isin(SPLICE3) & h["model_b"].isin(SPLICE3) & (h["stratum"] == "splice_3_10")]
    if len(x) != 3:
        raise ValueError(f"{len(x)} pairs of the three splice predictors at splice_3_10")
    d = "paired tests at splice_3_10, SpliceAI, Pangolin and AlphaGenome against each other"
    R.add("pairs.splice3.splice_3_10.genes", int(x["k_genes"].iloc[0]), cnt(x["k_genes"].iloc[0]),
          d + ": genes (k_genes)", src, "results_5")
    R.add("pairs.splice3.splice_3_10.max_abs_delta", float(x["delta_rho"].abs().max()),
          dec(x["delta_rho"].abs().max(), 3), d + ": the largest absolute difference of the "
          "pooled rho (delta_rho)", src, "results_5")
    inc0 = int(((x["boot_ci_lo"] <= 0) & (x["boot_ci_hi"] >= 0)).sum())
    R.add("pairs.splice3.splice_3_10.ci_include_0", inc0, cnt(inc0),
          d + ": intervals of the difference that include 0", src, "results_5")
    fam = h[h["model_a"].isin(SPLICE7) & h["model_b"].isin(SPLICE7)
            & h["stratum"].isin(["splice_3_10", "splice_11_50", "splice_region"])]
    d = ("paired tests among the seven splice scores (SpliceAI, Pangolin, AlphaGenome and the four "
         "scores of AlphaGenome Atlas) at splice_3_10, splice_11_50 and splice_region")
    R.add("pairs.splice7.scores", len(set(fam["model_a"]) | set(fam["model_b"])),
          cnt(len(set(fam["model_a"]) | set(fam["model_b"]))), d + ": scores", src,
          "results_5; methods")
    R.add("pairs.splice7.pairs", len(fam), cnt(len(fam)), d + ": pairs", src, "results_5; methods")
    ex = fam[(fam["boot_ci_lo"] > 0) | (fam["boot_ci_hi"] < 0)]
    R.add("pairs.splice7.ci_excludes_0", len(ex), cnt(len(ex)),
          d + ": pairs whose interval excludes 0", src, "results_5")
    for s in ("splice_3_10", "splice_11_50", "splice_region"):
        n = int((ex["stratum"] == s).sum())
        R.add(f"pairs.splice7.ci_excludes_0.{s}", n, cnt(n),
              d + f": pairs whose interval excludes 0, at {s}", src, "s10_table")
    atlas = ex["model_a"].isin(ATLAS4) | ex["model_b"].isin(ATLAS4)
    R.add("pairs.splice7.ci_excludes_0.with_atlas", int(atlas.sum()),
          "each" if atlas.all() else cnt(atlas.sum()),
          d + ": of those, pairs with a score of AlphaGenome Atlas", src, "results_5")
    s3 = ex["model_a"].isin(SPLICE3) & ex["model_b"].isin(SPLICE3)
    R.add("pairs.splice7.ci_excludes_0.splice3", int(s3.sum()), word(int(s3.sum())),
          d + ": of those, pairs between SpliceAI, Pangolin and AlphaGenome", src, "results_5")
    g = I.json("rna_readout_summary")["genes"]
    R.add("readout.genes", len(g), cnt(len(g)), "atlas genes with an RNA readout ("
          + ", ".join(g) + ")", F("rna_readout_summary"), "methods")


# --------------------------------------------------------------------------------------
# results 7: MaveDB
# --------------------------------------------------------------------------------------
def mavedb(R: Rows, I: Inputs) -> None:
    sv = I.tsv("mavedb_survey")
    src = F("mavedb_survey")
    ok = sv["permits"].isin(["errors", "replicates"])
    R.add("mavedb.published", len(sv), cnt(len(sv)), "published MaveDB score sets: the rows of "
          "the survey", src, "results_7; figure_6")
    R.add("mavedb.permit", int(ok.sum()), cnt(ok.sum()),
          "score sets with a per-variant error column or replicates that reproduce the score "
          "(permits errors or replicates)", src, "results_7; figure_6")
    R.add("mavedb.permit_share", float(ok.mean()), pct(ok.mean()), "the same over all published",
          src, "results_7")
    hu = _true(sv["human"])
    R.add("mavedb.human", int(hu.sum()), cnt(hu.sum()),
          "score sets with a human target (human), in every group: the human targets of the "
          "stability platform included", src, "s12_table")
    R.add("mavedb.human_permit", int((hu & ok).sum()), cnt((hu & ok).sum()),
          "of these, score sets with error information (the platform's human targets included)",
          src, "s12_table")
    R.add("mavedb.human_permit_share", float((hu & ok).sum() / hu.sum()),
          pct((hu & ok).sum() / hu.sum()),
          "the same over all score sets with a human target (the platform's included)", src,
          "s12_table")

    # the three groups: the stability platform, whatever the target; otherwise human score
    # sets (a human target); otherwise score sets of other natural targets
    grp = pd.Series(np.where(sv["platform"].astype(str) == "designed_stability", "designed_stability",
                             np.where(hu, "human", "other_natural")), index=sv.index)
    cand = I.tsv("mavedb_ceilings")
    if (len(cand) != int(ok.sum())
            or dict(zip(sv.loc[ok, "urn"], grp[ok])) != dict(zip(cand["urn"], cand["stratum"]))):
        raise ValueError("the survey's groups differ from mavedb_ceilings_v2's strata")
    R.add("mavedb.groups", len(MAVEDB_GROUPS), cnt(len(MAVEDB_GROUPS)),
          "groups the score sets are summarised in: the stability platform (platform "
          "designed_stability, whatever the target), human score sets (otherwise a human target), "
          "score sets of other natural targets (the rest); the strata of mavedb_ceilings_v2.tsv",
          [src, F("mavedb_ceilings")], "methods")
    pub = grp.value_counts()
    words = {"human": "human score sets (a human target, outside the stability platform)",
             "other_natural": "score sets of other natural targets (outside the platform)",
             "designed_stability": "score sets of the stability platform"}
    for g in MAVEDB_GROUPS:
        R.add(f"mavedb.published.{g}", int(pub[g]), cnt(pub[g]), "published " + words[g], src,
              ("results_7; " if g != "other_natural" else "") + "figure_6; s12_table")
    share = float(pub["designed_stability"] / len(sv))
    R.add("mavedb.published.designed_stability_share", share,
          "more than half" if share > 0.5 else pct(share),
          "published score sets of the stability platform over all published", src, "results_7")
    n_hc = int((grp[ok] == "human").sum())
    R.add("mavedb.ceilings.candidates.human_share", n_hc / int(pub["human"]),
          pct(n_hc / int(pub["human"])),
          "human score sets with error information (the ceiling candidates of the group human) "
          "over the published human score sets", [src, F("mavedb_ceilings")], "results_7")
    md = I.tsv("mavedb_metadata")
    last = str(md["published_date"].max())
    y, mo, dd = (int(t) for t in last.split("-"))
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]
    R.add("mavedb.latest_published", last, f"{dd} {months[mo - 1]} {y}",
          "the latest published_date of the survey's score sets", F("mavedb_metadata"), "methods")

    ra = I.json("mavedb_survey_reaudit_summary")
    src = F("mavedb_survey_reaudit_summary")
    w = ra["weighted"]["proportion"]
    R.add("mavedb.audit.weighted", float(w), pct(w, 1),
          "the audit: the share of sampled score sets with an error column judged correctly "
          "classified, weighted by stratum size", src, "results_7")
    im = ra["implied_permits"]["all"]
    R.add("mavedb.audit.implied", float(im["permits"]), cnt(im["permits"]),
          "the audit: score sets implied to permit a ceiling", src, "results_7")
    R.add("mavedb.audit.implied_lo", float(im["range"][0]), cnt(im["range"][0]),
          "the same: the lower end (the strata's Wilson 95% bounds, weighted)", src, "results_7")
    R.add("mavedb.audit.implied_hi", float(im["range"][1]), cnt(im["range"][1]),
          "the same: the upper end", src, "results_7")
    R.add("mavedb.audit.none_sampled", int(ra["none"]["sampled"]), cnt(ra["none"]["sampled"]),
          "the audit: sampled score sets the survey classed as carrying neither", src,
          "results_7; methods")
    R.add("mavedb.audit.none_missed", int(ra["none"]["missed"]), cnt(ra["none"]["missed"]),
          "of these, score sets with usable information", src, "results_7")
    draw = ra["draw"]
    R.add("mavedb.audit.draw_large", int(draw["conventional"]), cnt(draw["conventional"]),
          "the audit: score sets drawn from each of the larger strata", src, "methods")
    large = [k for k in ("conventional", "interval_prefix", "sigma") if draw[k] == draw["conventional"]]
    R.add("mavedb.audit.large_strata", len(large), cnt(len(large)),
          "the audit: strata with that draw", src, "methods")
    R.add("mavedb.audit.draw_small", int(draw["err"]), cnt(draw["err"]),
          "the audit: the smallest stratum, drawn whole (" + str(ra["sizes"]["err"]) + ")", src,
          "methods")

    c = I.tsv("mavedb_ceilings")
    src = F("mavedb_ceilings")
    tab = pd.crosstab(c["status"], c["stratum"])
    for st in tab.index:
        for g in tab.columns:
            if st == "ok":
                sec = "results_7; figure_6; s12_table"
            elif (st, g) == ("suspicious", "designed_stability"):
                sec = "results_7; s12_table"
            else:
                sec = "s12_table"
            R.add(f"mavedb.ceilings.{st}.{g}", int(tab.loc[st, g]), cnt(tab.loc[st, g]),
                  f"ceiling candidates with status {st} in the group {g}", src, sec)
    for g in tab.columns:
        R.add(f"mavedb.ceilings.candidates.{g}", int(tab[g].sum()), cnt(tab[g].sum()),
              f"ceiling candidates in the group {g}: its score sets with error information", src,
              ("results_7; " if g != "other_natural" else "") + "figure_6; s12_table")
    R.add("mavedb.ceilings.ok", int(tab.loc["ok"].sum()), cnt(tab.loc["ok"].sum()),
          "score sets with a usable ceiling (status ok)", src, "results_7; figure_6")
    okc = c[c["status"] == "ok"]
    R.add("mavedb.ceilings.sd_as_se", int((okc["method"] == "sd_as_se").sum()),
          cnt((okc["method"] == "sd_as_se").sum()),
          "of these, score sets whose standard error is a deposited standard deviation "
          "(method sd_as_se)", src, "results_7")

    r = I.tsv("mavedb_rank_ceilings")
    src = F("mavedb_rank_ceilings")
    ok = r[(r["status"] == "ok") & _true(r["reproduces_v2"])]
    nf = ok[~_true(ok["above_floor"])]
    R.add("mavedb.rank.not_above_floor", len(nf), cnt(len(nf)),
          "score sets whose rank-scale ceiling does not exceed its no-signal floor", src,
          "results_7")
    exp = nf["urn"].str.extract(r"urn:mavedb:(\d+)-")[0].value_counts()
    R.add("mavedb.rank.not_above_floor.one_experiment", int(exp.iloc[0]), cnt(exp.iloc[0]),
          f"of these, the most from one experiment ({exp.index[0]})", src, "s12_table")
    er = ok[ok["method"] != "replicates"]
    rp = ok[ok["method"] == "replicates"]
    R.add("mavedb.rank.error_column", len(er), cnt(len(er)),
          "score sets estimated from an error column", src, "results_7")
    R.add("mavedb.rank.error_column_lower", int((er["difference"] < 0).sum()),
          cnt((er["difference"] < 0).sum()),
          "of these, the rank-scale ceiling below the variance-scale one (difference < 0)", src,
          "results_7")
    R.add("mavedb.rank.replicates", len(rp), cnt(len(rp)),
          "score sets estimated from replicates", src, "results_7")
    R.add("mavedb.rank.replicates_lower", int((rp["difference"] < 0).sum()),
          cnt((rp["difference"] < 0).sum()),
          "of these, the rank-scale ceiling below the variance-scale one ("
          + ("all" if (rp["difference"] < 0).all() else "not all") + ")", src, "results_7")
    h = er[er["stratum"] == "human"]
    d = "human score sets estimated from an error column"
    R.add("mavedb.rank.human.n", len(h), cnt(len(h)), d, src, "results_7")
    R.add("mavedb.rank.human.variance_median", float(h["ceiling_v2"].median()),
          dec(h["ceiling_v2"].median()), d + ": the variance-scale ceiling, median", src,
          "results_7")
    R.add("mavedb.rank.human.rank_median", float(h["ceiling_rank_own"].median()),
          dec(h["ceiling_rank_own"].median()), d + ": the rank-scale ceiling, median", src,
          "results_7")
    R.add("mavedb.rank.human.variance_below_0_90", float((h["ceiling_v2"] < CEILING_LOW).mean()),
          pct((h["ceiling_v2"] < CEILING_LOW).mean()), d + ": share with a variance-scale ceiling "
          "below 0.90", src, "abstract; results_7")
    R.add("mavedb.rank.human.rank_below_0_90", float((h["ceiling_rank_own"] < CEILING_LOW).mean()),
          pct((h["ceiling_rank_own"] < CEILING_LOW).mean()), d + ": share with a rank-scale "
          "ceiling below 0.90", src, "abstract; results_7")
    R.add("mavedb.rank.human.rank_lower", int((h["difference"] < 0).sum()), "most",
          d + f": the rank-scale ceiling the lower of the two ({int((h['difference'] < 0).sum())}"
          f" of {len(h)})", src, "discussion")
    if sorted(ok["stratum"].unique()) != sorted(MAVEDB_GROUPS):
        raise ValueError(f"MaveDB rank ceilings: groups {sorted(ok['stratum'].unique())}")
    for g in MAVEDB_GROUPS:
        x = ok[ok["stratum"] == g]
        drop = float(x["ceiling_v2"].median() - x["ceiling_rank_own"].median())
        R.add(f"mavedb.rank.median_drop.{g}", drop, dec(drop),
              f"score sets with a usable ceiling (status ok) in the group {g} ({len(x)}): the "
              "median variance-scale ceiling minus the median rank-scale ceiling", src,
              "results_7")
    sg = ok[ok["title"].astype(str).str.contains(SGE_TITLE)]
    d = "score sets whose title names saturation genome editing (SGE)"
    R.add("mavedb.rank.sge.n", len(sg), cnt(len(sg)), d, src, "results_7")
    for col, tag in (("ceiling_v2", "variance"), ("ceiling_rank_own", "rank")):
        R.add(f"mavedb.rank.sge.{tag}_min", float(sg[col].min()), dec(sg[col].min()),
              d + f": {col}, the lowest", src, "results_7")
        R.add(f"mavedb.rank.sge.{tag}_max", float(sg[col].max()), dec(sg[col].max()),
              d + f": {col}, the highest", src, "results_7")


# --------------------------------------------------------------------------------------
# bound statements: the text's number is the row's own text (or a fixed threshold), and the
# statement must hold for the full-precision value
# --------------------------------------------------------------------------------------
BOUNDS = {   # key: (relation, bound: "text" or a number, the statement)
    "selftest.signal.mean_bias.max_abs": ("<=", "text", "the mean bias was at most 0.03 in absolute value"),
    "sensitivity.bins.max_abs": ("<=", "text", "moved the ceiling by no more than 0.03"),
    "sensitivity.threshold.max_abs": ("<=", "text", "moved it by up to 0.09"),
    "pairs.splice3.splice_3_10.max_abs_delta": ("<=", "text", "no difference ... exceeded 0.016"),
    "calls.share_abnormal.splice_11_50.max": ("<=", "text", "at 11-50 bp no more than 10%"),
    "canonical.spliceai_median.min": (">=", "text", "the median SpliceAI delta score was at least 0.92 in every gene"),
    "auroc.splice_11_50.CTCF.max": ("<", 0.5, "CTCF ... with AUROCs below 0.5 at 11-50 bp"),
    "canonical.sensitivity.lof_share.min": (">", 0.5, "more than half of these SNVs scored at the loss-of-function level"),
    "canonical.lof_share.min": (">", 0.5, "most variants at canonical splice sites scored at the loss-of-function level: above half in every gene"),
    "mavedb.published.designed_stability_share": (">", 0.5, "More than half of the published score sets, 1,623, came from a single protein-stability platform"),
    "selftest.signal.max_abs_error.max": ("<=", "text", "no data set was off by more than 0.05 (S1 Text)"),
    **{f"ties.splice_3_10.{p}.max": ("<=", TIES_AT_MOST,
                                     "these predictors give nearly every variant a score of its own "
                                     "(no share of tied scores above 0.05; S1 Text, discussion)")
       for p in SPLICE3},
}
OPS = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b,
       ">": lambda a, b: a > b}


def text_number(text: str) -> float:
    """The number a row's text prints: 0.03; 10% -> 0.10; U+2212 as minus."""
    t = text.replace(MINUS, "-").replace(",", "")
    return float(t[:-1]) / 100 if t.endswith("%") else float(t)


def bound_checks(t: pd.DataFrame, I: Inputs) -> dict:
    v = t.set_index("key")
    out = []
    for key, (rel, bound, statement) in BOUNDS.items():
        value = float(v.at[key, "value"])
        b = text_number(v.at[key, "text"]) if bound == "text" else float(bound)
        out.append({"key": key, "statement": statement, "relation": rel, "bound": b,
                    "value": value, "holds": bool(OPS[rel](value, b))})
    # "changes beyond 0.05 confined to BAP1 and RAD51D": the genes over the threshold, again
    se = I.tsv("rank_ceiling_sensitivity")
    e = se[se["stratum"].isin(REGIONS) & _true(se["estimable_neutral"]) & _true(se["neutral_in_range"])]
    genes = " and ".join(sorted(e[(e[THRESHOLDS].abs() > 0.05).any(axis=1)]["gene"].unique()))
    out.append({"key": "sensitivity.threshold.genes_beyond_0_05",
                "statement": "changes beyond 0.05 confined to the genes named", "relation": "genes with |change| > 0.05",
                "bound": 0.05, "value": genes,
                "holds": genes == v.at["sensitivity.threshold.genes_beyond_0_05", "value"]})
    # "heavier tails than a normal distribution": in more than half of the genes with errors
    n_se = len(neutral_with_se(I))
    k = int(v.at["error_models.heavy_tails.genes", "value"])
    out.append({"key": "error_models.heavy_tails.genes",
                "statement": "heavier tails than a normal distribution: in more than half of the "
                             "genes with standard errors", "relation": ">", "bound": n_se / 2,
                "value": k, "holds": bool(k > n_se / 2)})
    # "most of all for human score sets": the human group's drop is the largest of the groups
    drop = {g: float(v.at[f"mavedb.rank.median_drop.{g}", "value"]) for g in MAVEDB_GROUPS}
    rest = max(x for g, x in drop.items() if g != "human")
    out.append({"key": "mavedb.rank.median_drop.human",
                "statement": "most of all for human score sets: the drop from the median "
                             "variance-scale to the median rank-scale ceiling is the largest in "
                             "the human group", "relation": "> every other group", "bound": rest,
                "value": drop["human"], "holds": bool(drop["human"] > rest)})
    return {"rows": out, "holds": all(r["holds"] for r in out)}


# --------------------------------------------------------------------------------------
# the numbers of Materials and methods that are no row of the table
# --------------------------------------------------------------------------------------
# a constant of the code: (number as printed, meaning, file, pattern, name, value -> number)
CODE = [
    ("112", "the Ensembl release whose MANE Select exons anchor the additional genes' transcript models",
     "src/atlas/external_coding.py", r"Ensembl release (\d+) \(data/refs/grch38_external\.gtf\)",
     "module docstring", None),
    ("2", "the region cut: canonical splice sites are intronic offsets 1-2",
     "src/atlas/evaluate.py", r"if off <= (\d+):\n\s+return \"splice_1_2\"", "classify_region", None),
    ("10", "the region cut: offsets 3-10", "src/atlas/evaluate.py",
     r"if off <= (\d+):\n\s+return \"splice_3_10\"", "classify_region", None),
    ("50", "the region cut: offsets 11-50; beyond 50 bp the rest", "src/atlas/evaluate.py",
     r"if off <= (\d+):\n\s+return \"splice_11_50\"", "classify_region", None),
    ("1.96", "the deposited 95% interval equals the score +- 1.96 SE (additional genes)",
     "src/atlas/external_reliability.py", r"^CI_Z = ([\d.]+)$", "CI_Z", None),
    ("1.96", "the same check for BARD1 and PALB2", "src/atlas/assay_aux.py",
     r"np\.allclose\(ratio\.dropna\(\), ([\d.]+), atol", "literal in the interval check", None),
    ("5", "neighbours on each side for the local median of a control class",
     "src/atlas/control_classes.py", r"^NEIGHBOURS = (\d+)$", "NEIGHBOURS", None),
    ("50", "SpliceAI's distance in bp (full-precision rescoring)", "models/spliceai/score_fullprec.py",
     r"^DISTANCE = (\d+)$", "DISTANCE", None),
    ("50", "Pangolin's distance in bp", "models/pangolin/score_fullprec.py", r"^DISTANCE = (\d+)$",
     "DISTANCE", None),
    ("2", "decimal places of the released delta scores", "models/spliceai/score_fullprec.py",
     r'formats them with ``"\{:\.(\d)f\}"``', "module docstring", None),
    ("16", "the window of the older AlphaGenome definition, 2**14 bp (16 kb)", "models/alphagenome/score.py",
     r"^DEFAULT_WIDTH = 2\*\*14  # (\d+) kb", "DEFAULT_WIDTH", None),
    ("30", "the least SNVs scored for a rho", "src/atlas/evaluate_ext.py", r"^MIN_N = (\d+)$", "MIN_N", None),
    ("30", "the least SNVs of a gene-by-region set for a ceiling", "src/atlas/reliability.py",
     r"^MIN_N = (\d+)$", "MIN_N", None),
    ("30", "the same for the additional genes: the constant imported from atlas.reliability",
     "src/atlas/external_reliability.py", r"^from atlas\.reliability import \((MIN_N),", "MIN_N",
     "import:src/atlas/reliability.py"),
    ("2", "the least genes for a pooled rho", "src/atlas/evaluate_ext.py", r"if len\(use\) >= (\d+):",
     "literal in pooled_row", None),
    ("0", "a negative mean taken as 0 (the rank-scale ceiling)", "src/atlas/rank_ceiling.py",
     r"return float\(np\.sqrt\(max\(r, (\d)\.0\)\)\), r", "literal in estimate", None),
    ("95%", "the bootstrap interval of a ceiling: the 2.5% and 97.5% quantiles", "src/atlas/rank_ceiling.py",
     r"lo, hi = np\.quantile\(boot, \[([\d.]+), 0\.975\]\)", "literal in interval", "two_sided"),
    ("95%", "the interval of rho / ceiling: the same quantiles over the resamples", "src/atlas/rank_ceiling.py",
     r'"realisation_lo": float\(np\.quantile\(ok, ([\d.]+)\)\)', "literal in realisation_interval", "two_sided"),
    ("0", "resamples with a ceiling of 0 left out of the interval of rho / ceiling", "src/atlas/rank_ceiling.py",
     r"real = np\.where\(boot > (\d), rho / boot, np\.nan\)", "literal in realisation_interval", None),
    ("1", "kappa* = max(1, kappa)", "src/atlas/lof_end.py", r'"kappa_star": max\((\d)\.0, kappa\)',
     "literal in the task list", None),
    ("0", "a negative reliability taken as 0 (the variance-scale ceiling)", "src/atlas/reliability.py",
     r'"ceiling": np\.sqrt\(max\(rel, (\d)\.0\)\), "status": "validated"', "literal", None),
    ("30", "the least variants a gene needs in a paired test", "src/atlas/robustness.py", r"^MIN_N = (\d+)$",
     "MIN_N", None),
    ("95%", "the interval of a difference: the 2.5 and 97.5 percentiles of the gene resamples",
     "src/atlas/robustness.py", r'"boot_ci_lo": float\(np\.percentile\(deltas, ([\d.]+)\)\)',
     "literal", "two_sided_percent"),
    ("100", "the most records the MaveDB search endpoint returns", "src/atlas/mavedb_survey.py",
     r"if len\(batch\) >= (\d+):", "literal in search_score_sets", None),
    ("2", "replicate columns: every subset of 2 or more is tried", "src/atlas/mavedb_survey.py",
     r"if not \((\d) <= len\(reps\) <= MAX_REP_COLS\)", "literal in the replicate check", None),
    ("50", "the least scored variants for a MaveDB ceiling", "src/atlas/mavedb_ceilings.py",
     r"^MIN_N = (\d+)$", "MIN_N", None),
    ("0", "a variance-scale reliability at or below 0: degenerate", "src/atlas/mavedb_ceilings.py",
     r"if rel <= (\d+):\n\s+return \"degenerate\"", "literal in classify_rel", None),
    ("0.99", "a variance-scale reliability at or above 0.99: suspicious", "src/atlas/mavedb_ceilings.py",
     r"if rel >= ([\d.]+):\n\s+return \"suspicious\"", "literal in classify_rel", None),
    # A6.1: numbers of the legends, table notes, S1 Text and supporting information
    ("95%", "the deposited 95% interval: the two-sided coverage of z = 1.96 (CI_Z)",
     "src/atlas/external_reliability.py", r"^CI_Z = ([\d.]+)$", "CI_Z", "z_two_sided"),
    ("95%", "Fig 2A: the interval of a pooled rho, the pooled estimate +- 1.96 standard errors "
     "(DerSimonian-Laird on Fisher's z)", "src/atlas/evaluate.py",
     r'"ci_lo": pooled - ([\d.]+) \* se', "literal in dl_pool", "z_two_sided"),
    ("0.05", "self-test on the atlas's cells: a mean bias beyond 0.05 in absolute value is flagged "
     "(bias_above_0.05)", "src/atlas/rank_ceiling.py", r"^REAL_BIAS_TOL = ([\d.]+)$",
     "REAL_BIAS_TOL", None),
    ("2", "the error models: the neutral-variant and the deposited-error model",
     "src/atlas/rank_cells.py", r"^MODELS = (\([^)]*\))$", "MODELS", "count"),
    ("3", "the splice predictors read against the ceiling: SpliceAI, Pangolin and AlphaGenome",
     "src/atlas/manuscript_summaries.py", r"^SPLICE3 = (\[[^\]]*\])$", "SPLICE3", "count"),
    ("3", "Table 2: the splice predictors of the intronic regions", "src/atlas/main_tables.py",
     r"^SPLICE3 = (\[[^\]]*\])$", "SPLICE3", "count"),
    ("3", "Table 2: the predictors of coding variants in the coding and UTR region",
     "src/atlas/main_tables.py", r"^CODING3 = (\[[^\]]*\])$", "CODING3", "count"),
    ("3", "Fig 2C: the splice predictors", "figures/v6/style.py", r"^SPLICE3 = (\[[^\]]*\])$",
     "SPLICE3", "count"),
    ("0.90", "the ceiling below which human score sets are counted (mavedb.rank.human.*_below_0_90)",
     "src/atlas/manuscript_summaries.py", r"^CEILING_LOW = ([\d.]+)", "CEILING_LOW", "number"),
    ("0.90", "Fig 6C: the dotted line, with the shares below it", "figures/v6/fig6_mavedb.py",
     r"^THRESHOLD = ([\d.]+)$", "THRESHOLD", "number"),
    ("0.85", "Fig 3A: the point at q = 0.85", "figures/v6/fig3_ceiling.py", r"^    q85 = ([\d.]+)$",
     "q85", None),
    ("0.10", "Fig 3C: the band of differences within 0.10", "figures/v6/fig3_ceiling.py",
     r"^BAND = ([\d.]+)$", "BAND", None),
    ("−1", "Fig 1B: the vertical axis from -1", "figures/v6/fig1_atlas.py",
     r"^YLIM = \((-?[\d.]+), [\d.]+\)$", "YLIM", "number"),
    ("2.5", "Fig 1B: the vertical axis to 2.5", "figures/v6/fig1_atlas.py",
     r"^YLIM = \(-?[\d.]+, ([\d.]+)\)$", "YLIM", "number"),
    ("−1", "Fig 5A, on the scale of Fig 1B: the vertical axis from -1", "figures/v6/fig5_canonical.py",
     r"^YLIM = \((-?[\d.]+), [\d.]+\)$", "YLIM", "number"),
    ("2.5", "Fig 5A, on the scale of Fig 1B: the vertical axis to 2.5", "figures/v6/fig5_canonical.py",
     r"^YLIM = \(-?[\d.]+, ([\d.]+)\)$", "YLIM", "number"),
    ("250", "Fig 5B: the local-median line is not drawn across more than 250 positions",
     "figures/v6/fig5_canonical.py", r"^GAP = (\d+)", "GAP", None),
    ("0.5", "Fig 1B: the dashed line at the loss-of-function level, midway between the class "
     "medians at 0 and 1", "figures/v6/fig1_atlas.py",
     r'ax\.axhline\(([\d.]+), color="black", lw=0\.7, ls=\(0, \(3, 2\)\)\)', "literal (the dashed line)",
     "number"),
    ("0", "Fig 1B: the dotted line at the median of the neutral class", "figures/v6/fig1_atlas.py",
     r"for yv in \((\d), 1\):", "literal (the dotted lines)", None),
    ("1", "Fig 1B: the dotted line at the median of the nonsense class", "figures/v6/fig1_atlas.py",
     r"for yv in \(0, (\d)\):", "literal (the dotted lines)", None),
    ("0", "Fig 5A: the dotted line at the median of the neutral class", "figures/v6/fig5_canonical.py",
     r"for yv in \((\d), 1\):", "literal (the dotted lines)", None),
    ("1", "Fig 5A: the dotted line at the median of the nonsense class", "figures/v6/fig5_canonical.py",
     r"for yv in \(0, (\d)\):", "literal (the dotted lines)", None),
    ("0.5", "Fig 2C: the dashed line at an AUROC of 0.5", "figures/v6/fig2_correlation.py",
     r'\("auroc", "AUROC", \(0\.3, 1\.0\), ([\d.]+)\)', "literal (the reference lines)", "number"),
    ("0", "Fig 2C: the dotted line at a rho of 0", "figures/v6/fig2_correlation.py",
     r'\("rho", "ρ", \(-0\.1, 0\.65\), (-?[\d.]+)\)', "literal (the reference lines)", "number"),
]
# a field of an output's record: (number as printed, meaning, file key, field, how to find the number)
OUTPUT = [
    ("0.1", "the neutral class: synonymous SNVs with a SpliceAI delta score below 0.1",
     "error_models_summary", "definition.neutral.variants", "in_text"),
    ("1.4826", "the robust standard deviation: 1.4826 x the median absolute deviation",
     "error_models_summary", "definition.neutral.sigma.sigma_b", "in_text"),
    ("5", "bins of standard error", "error_models_summary", "definition.neutral.sigma.bins", "value"),
    ("1", "BRCA1, neutral-variant model: the scale", "error_models_summary", "definition.neutral.BRCA1", "in_text"),
    ("1", "BRCA1, deposited-error model: the scale", "error_models_summary", "definition.own.BRCA1", "in_text"),
    ("200", "the grid: quantiles of the scores", "reliability_summary", "definition.rank_ceiling.grid", "in_text"),
    ("120", "the grid: evenly spaced points", "reliability_summary", "definition.rank_ceiling.grid", "in_text"),
    ("3", "the grid: median error scales beyond the scores", "reliability_summary", "definition.rank_ceiling.grid", "in_text"),
    ("1,000", "EM iterations, point estimate", "reliability_summary", "definition.rank_ceiling.em_iterations.point", "value"),
    ("20", "simulated remeasurements, point estimate", "reliability_summary", "definition.rank_ceiling.remeasure_repeats.point", "value"),
    ("1,000", "bootstrap resamples", "reliability_summary", "definition.rank_ceiling.bootstrap_B", "value"),
    ("95", "the floor: the 95th percentile", "reliability_summary", "definition.rank_ceiling.floor_quantile", "percent"),
    ("500", "null data sets", "reliability_summary", "definition.rank_ceiling.nulls", "value"),
    ("300", "EM iterations, resamples and null data sets", "reliability_summary", "definition.rank_ceiling.em_iterations.resample", "value"),
    ("10", "simulated remeasurements, resamples and null data sets", "reliability_summary", "definition.rank_ceiling.remeasure_repeats.resample", "value"),
    ("0.5", "the neutral-variant model's range: lof_share at most 0.5 (more than half: out of range)",
     "reliability_summary", "definition.neutral_range", "in_text"),
    ("8", "self-test data sets per setting", "rank_ceiling_selftest_summary", "selftest.known_truth.data_sets", "value"),
    ("30", "a ceiling: at least 30 SNVs in the set (the fourth generation's cells are the second's main rows)",
     "reliability_v2.json", "definition.min_n", "value"),
    ("0.25", "self-test: settings with signal have a true ceiling of at least 0.25",
     "rank_ceiling_selftest_summary", "selftest.known_truth.acceptance", "in_text"),
    ("0.05", "self-test: the mean bias within +-0.05", "rank_ceiling_selftest_summary", "selftest.known_truth.acceptance", "in_text"),
    ("0.10", "self-test: no data set off by more than 0.10", "rank_ceiling_selftest_summary", "selftest.known_truth.acceptance", "in_text"),
    ("0.10", "validation: agreement within 0.10", "rank_ceiling_validation_summary", "acceptance.rule", "in_text"),
    ("300", "validation: score sets with at least 300 variants", "rank_ceiling_validation_summary", "acceptance.rule", "in_text"),
    ("100", "validation: BRCA1 regions with at least 100 variants", "rank_ceiling_validation_summary", "acceptance.rule", "in_text"),
    ("3", "sensitivity: 3 bins", "rank_ceiling_sensitivity_summary", "definition.estimates.bins_3.se_bins", "value"),
    ("8", "sensitivity: 8 bins", "rank_ceiling_sensitivity_summary", "definition.estimates.bins_8.se_bins", "value"),
    ("0.2", "sensitivity: SpliceAI below 0.2", "rank_ceiling_sensitivity_summary", "definition.estimates.ds_lt_0_2.spliceai_below", "value"),
    ("0.05", "sensitivity: SpliceAI below 0.05", "rank_ceiling_sensitivity_summary", "definition.estimates.ds_lt_0_05.spliceai_below", "value"),
    ("0.02", "sensitivity: SpliceAI below 0.02", "rank_ceiling_sensitivity_summary", "definition.estimates.ds_lt_0_02.spliceai_below", "value"),
    ("30", "rho / ceiling cells: at least 30 SNVs", "matched_ceilings_summary", "definition.min_n", "value"),
    ("3", "the splicing scores of AlphaGenome Atlas", "matched_ceilings_summary", "definition.predictors_core", "count_avi_splice"),
    ("2", "the genes of the Atlas's validation set (selection_overlap)", "deposit_call_auroc_summary", "definition.selection_overlap.avi", "count"),
    ("4,000", "resamples of genes in the paired tests", "robustness_summary", "n_boot", "value"),
    ("0.5", "functional calls: probability of abnormal function above 0.5", "deposit_call_auroc_summary", "definition.calls.BARD1", "in_text"),
    ("0.01", "functional calls: BAP1's false discovery rate below 0.01", "deposit_call_auroc_summary", "definition.calls.BAP1", "in_text"),
    ("10", "AUROC: each class at least 10 variants", "deposit_call_auroc_summary", "definition.auroc", "in_text"),
    ("95%", "AUROC: the interval, 1.96 x the Hanley-McNeil standard error on the logit scale",
     "deposit_call_auroc_summary", "definition.interval", "z_1.96"),
    ("95%", "the audit: Wilson 95% intervals", "mavedb_survey_reaudit_summary", "weighted.interval_method", "in_text_percent"),
    ("95%", "MaveDB: the SE from a 95% interval", "mavedb_rank_ceilings_summary", "definition.se.ci", "in_text_percent"),
    ("100", "MaveDB: null data sets for the floor", "mavedb_rank_ceilings_summary", "definition.floor", "in_text"),
    ("1", "AlphaGenome: a 1-Mb interval centred on the variant", "predictor_resources",
     "predictor AlphaGenome: version_or_resource", "tsv_in_text"),
    # A6.1: the self-test's parameters (S1 Text, section 4) and the supporting information
    ("1,500", "self-test: variants of the pattern with effects in 15%", "rank_ceiling_selftest_summary",
     "selftest.known_truth.cases.sparse_15pct.n", "value"),
    ("1,500", "self-test: variants of the pattern with effects in 3%", "rank_ceiling_selftest_summary",
     "selftest.known_truth.cases.sparse_3pct.n", "value"),
    ("500", "self-test: variants of the pattern with continuous effects", "rank_ceiling_selftest_summary",
     "selftest.known_truth.cases.continuous.n", "value"),
    ("1,500", "self-test: variants of the larger pattern without effect", "rank_ceiling_selftest_summary",
     "selftest.known_truth.cases.no_effect.n", "value"),
    ("300", "self-test: variants of the smaller pattern without effect", "rank_ceiling_selftest_summary",
     "selftest.known_truth.cases.no_effect_n300.n", "value"),
    ("15%", "self-test: effects in 15% of the variants", "rank_ceiling_selftest_summary",
     "selftest.known_truth.case_text.sparse_15pct", "token_in_text"),
    ("3%", "self-test: effects in 3% of the variants", "rank_ceiling_selftest_summary",
     "selftest.known_truth.case_text.sparse_3pct", "token_in_text"),
    ("0", "self-test: the true values of the patterns without effect are all 0, so is their ceiling",
     "rank_ceiling_selftest_summary", "selftest.known_truth.case_text.no_effect", "token_in_text"),
    ("95%", "self-test, heavy-tailed errors: 95% standard normal", "rank_ceiling_selftest_summary",
     "selftest.known_truth.errors.heavy_tailed", "token_in_text"),
    ("5%", "self-test, heavy-tailed errors: 5% normal with a larger standard deviation",
     "rank_ceiling_selftest_summary", "selftest.known_truth.errors.heavy_tailed", "token_in_text"),
    ("3.5", "self-test, heavy-tailed errors: that standard deviation", "rank_ceiling_selftest_summary",
     "selftest.known_truth.errors.heavy_tailed", "token_in_text"),
    ("1,300", "self-test, heavy-tailed errors: the further draws of noise alone behind the empirical "
     "model", "rank_ceiling_selftest_summary", "selftest.known_truth.errors.heavy_tailed", "token_in_text"),
    ("40", "self-test: the true ceiling over 40 repeats of two simulated measurements",
     "rank_ceiling_selftest_summary", "selftest.known_truth.truth", "token_in_text"),
    ("8", "self-test on the atlas's cells: data sets per combination", "rank_ceiling_selftest_summary",
     "selftest.real_cells.procedure", "token_in_text"),
    ("4", "validation: the predictions", "rank_ceiling_validation_summary", "definition.predictions",
     "count"),
    ("2", "S13 Table: the two definitions of the AlphaGenome score (older and official)",
     "alphagenome_definition_change", "rho_older, rho_official", "tsv_columns"),
]


def _field(d, dotted: str):
    for part in dotted.split("."):
        d = d[part]
    return d


def _numbers(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)]


def constants(I: Inputs) -> dict:
    """Every entry resolved: a code constant read from its source file, an output field found."""
    code, out = [], []
    for number, meaning, rel, pattern, name, how in CODE:
        src = (paths.REPO / rel).read_text(encoding="utf-8")
        m = re.search(pattern, src, flags=re.M)
        got = m.group(1) if m else None
        if got is not None and how and how.startswith("import:"):
            # the file imports the constant: its value is the defining file's
            home = (paths.REPO / how.split(":", 1)[1]).read_text(encoding="utf-8")
            d = re.search(rf"^{re.escape(name)} = (\d+)$", home, flags=re.M)
            got = d.group(1) if d else None
        if got is not None and how == "two_sided":
            got = pct(1 - 2 * float(got))
        elif got is not None and how == "two_sided_percent":
            got = pct(1 - 2 * float(got) / 100)
        elif got is not None and how == "z_two_sided":       # z -> the coverage of +- z
            got = pct(math.erf(float(got) / math.sqrt(2)))
        elif got is not None and how == "count":             # a list or tuple: its items
            got = str(len(ast.literal_eval(got)))
        if how == "number":                                  # the same number, however written
            ok = got is not None and float(got) == text_number(number)
        else:
            ok = got is not None and (got == number or (number.replace(",", "").replace("%", "")
                                                        == got.replace("%", "") and not number.endswith("%")))
        value = got
        if got is not None and re.fullmatch(r"-?\d+", got):
            value = int(got)
        elif got is not None and re.fullmatch(r"-?\d*\.\d+", got):
            value = float(got)
        code.append({"number": number, "meaning": meaning, "file": rel, "constant": name,
                     "value": value, "resolved": bool(ok)})
    for number, meaning, key, field, how in OUTPUT:
        n = text_number(number) if not number.endswith("%") else float(number[:-1])
        ok = False
        if how == "tsv_in_text":
            pr = I.tsv(key).set_index("predictor")
            ok = "1-Mb" in str(pr.at["AlphaGenome", "version_or_resource"])
        elif how == "tsv_columns":                           # columns, one per item counted
            cols = [c.strip() for c in field.split(",")]
            ok = all(c in I.tsv(key).columns for c in cols) and len(cols) == n
        else:
            # a key of atlas.paths, or the file name of an earlier generation's record
            rec = (json.loads((I.results / key).read_text()) if key.endswith(".json")
                   else I.json(key))
            v = _field(rec, field)
            if how == "value":
                ok = float(v) == n
            elif how == "percent":
                ok = round(100 * float(v), 9) == n
            elif how == "count":
                ok = len(v) == n
            elif how == "count_avi_splice":
                ok = sum(str(x).startswith("avi_splice_") for x in v) == n
            elif how in ("in_text", "in_text_percent"):
                ok = n in _numbers(str(v))
            elif how == "token_in_text":                     # the printed token itself, 5% not 95%
                tok = re.escape(number.replace(",", ""))
                ok = re.search(rf"(?<![\w.]){tok}(?![\d.])", str(v)) is not None
            elif how == "z_1.96":
                ok = "1.96" in str(v)
        out.append({"number": number, "meaning": meaning,
                    "file": key if key.endswith(".json") else paths.name(key), "field": field,
                    "resolved": bool(ok)})
    return {"note": "the numbers of Materials and methods that are no row of the table; a code "
                    "constant carries its value as read from the source, an output field is "
                    "named and not copied",
            "code": code, "output_fields": out,
            "all_resolved": all(c["resolved"] for c in code + out)}


# --------------------------------------------------------------------------------------
def build(results: Path = paths.RESULTS) -> pd.DataFrame:
    R, I = Rows(), Inputs(results)
    composition(R, I)
    pooled_rho(R, I)
    concept(R)
    calls(R, I)
    selftest(R, I)
    validation(R, I)
    error_scale(R, I)
    ceilings(R, I)
    sensitivity(R, I)
    shares(R, I)
    ties(R, I)
    aurocs(R, I)
    canonical(R, I)
    controls(R, I)
    pairs(R, I)
    mavedb(R, I)
    return R.frame()


def accounting_agrees(v: pd.Series, I: Inputs) -> bool:
    """The counts mavedb_accounting_v2.tsv also holds: the human candidates and their usable
    ceilings, all candidates and all usable ceilings."""
    ac = I.tsv("mavedb_accounting").set_index("metric")["count"]
    return (int(ac["paper counting class: human ceiling candidates"])
            == int(v["mavedb.ceilings.candidates.human"])
            and int(ac["ceilings computed (paper class)"]) == int(v["mavedb.ceilings.ok.human"])
            and int(ac["ceiling candidates, all deposits"]) == int(v["mavedb.permit"])
            and int(ac["ceilings computed, all deposits"]) == int(v["mavedb.ceilings.ok"])
            and int(ac["human score sets"]) == int(v["mavedb.human"])
            and int(ac["human permitting an estimate"]) == int(v["mavedb.human_permit"]))


def checks(t: pd.DataFrame, I: Inputs) -> dict:
    """Consistency of the inputs the rows rest on, the bound statements, the constants."""
    v = t.set_index("key")["value"]
    prov = I.matrix_provenance()
    pr = I.tsv("predictor_resources")
    core = r"snv_count\.(BRCA1|BRCA2|BARD1|PALB2|BAP1|RAD51C|VHL)\."
    ext = r"snv_count\.(CTCF|SFPQ|RAD51D|XRCC2|SBDS)\.splice"
    out = {
        "keys_unique": bool(t["key"].is_unique),
        "matrix_rows_as_provenance": int(prov["rows"]) == int(v["atlas.variants_core"]),
        "predictor_resources_rows_as_predictors_core": len(pr) == int(v["atlas.predictors_core"]),
        "snv_counts_core_sum": int(t[t["key"].str.match(core)]["value"].astype(int).sum())
        == int(v["atlas.snvs_core"]),
        "snv_counts_external_intronic_sum": int(t[t["key"].str.match(ext)]["value"].astype(int).sum())
        == int(v["atlas.snvs_external"]),
        "snvs_by_region_sum": int(t[t["key"].str.match(r"atlas\.snvs_by_region\.")]["value"]
                                  .astype(int).sum()) == int(v["atlas.snvs_all"])
        == int(v["atlas.snvs_core"]) + int(v["atlas.snvs_external"]),
        "mavedb_groups_sum": (
            sum(int(v[f"mavedb.published.{g}"]) for g in MAVEDB_GROUPS) == int(v["mavedb.published"])
            and sum(int(v[f"mavedb.ceilings.candidates.{g}"]) for g in MAVEDB_GROUPS)
            == int(v["mavedb.permit"])
            and sum(int(v[f"mavedb.ceilings.ok.{g}"]) for g in MAVEDB_GROUPS)
            == int(v["mavedb.ceilings.ok"])),
        "mavedb_accounting_agrees": accounting_agrees(v, I),
        "selftest_settings": int(v["selftest.settings"]) == int(v["selftest.signal.cases"])
        + int(v["selftest.no_signal.cases"]),
    }
    b = bound_checks(t, I)
    c = constants(I)
    out["bound_statements_hold"] = b["holds"]
    out["constants_resolved"] = c["all_resolved"]
    out["holds"] = all(out.values())
    return out, b, c


def summary(t: pd.DataFrame, chk: dict, bounds: dict, consts: dict, I: Inputs) -> dict:
    sec = {}
    for k, s in zip(t["key"], t["section"]):
        for part in s.split("; "):
            sec.setdefault(part, []).append(k)
    cc = I.tsv("control_classes")
    ten = cc[cc["spread_ratio"] >= NONUNIFORM_RATIO].sort_values("spread_ratio")
    rest = cc[cc["spread_ratio"] < NONUNIFORM_RATIO].sort_values("spread_ratio")
    lo, hi = rest.iloc[-1], ten.iloc[0]
    r = I.tsv("mavedb_rank_ceilings")
    ok = r[(r["status"] == "ok") & _true(r["reproduces_v2"])]
    sge = ok[ok["title"].astype(str).str.contains(SGE_TITLE)].sort_values("urn")
    return {
        "definition": {
            "rows": "one per number the manuscript cites that no output holds as a value; "
                    "key, value (full precision), text (as printed), definition, sources, section",
            "section": "the part of the manuscript the row was first made for; where each number "
                       "is printed is given by config/manuscript_contexts.yaml, which the number "
                       "gate (atlas.number_gate) reads",
            "filters": "SNVs; avi in BRCA1 and RAD51C in no quantity across genes; estimable = "
                       "estimable_neutral and neutral_in_range; medians and ranges across genes",
            "variance_scale": "a summary of the variance-scale ceiling (ceiling_v2) across genes "
                              "takes every gene with error information in the region (its main "
                              "SNV row), whether or not the ceiling is estimable there",
            "names": "predictors as the manuscript names them (atlas.manuscript_names.PREDICTOR)",
            "mavedb_groups": "the stability platform (the survey's platform designed_stability), "
                             "whatever the target; otherwise human score sets (a human target); "
                             "otherwise score sets of other natural targets. The same as "
                             "mavedb_ceilings_v2's stratum for every candidate (checked). "
                             "mavedb.human and its two companions count every human target, the "
                             "platform's included (S12 Table only)",
            "text": "the full-precision value rounded once: decimal round-half-up "
                    "(decimal.ROUND_HALF_UP) on the exact decimal expansion of the stored value, "
                    "with no intermediate rounding; a percentage is the value multiplied by 100, "
                    "then rounded; counts carry thousands separators; U+2212 for minus; words "
                    "(none, most, every, about half, close to 0) where the manuscript prints words",
            "bounds": "where the manuscript states a bound (at most, no more than, up to, at least, "
                      "below, more than half), the number is the row's own text or the fixed "
                      "threshold named, and the statement holds for the full-precision value "
                      "(bound_statements)",
            "nonuniform_nonsense": {
                "rule": f"spread_ratio >= {NONUNIFORM_RATIO:g}: the nonsense class scatters at "
                        f"least twice as widely as the neutral class",
                "same_genes_for": f"any threshold above {dec(lo['spread_ratio'])} ({lo['gene']}) and "
                                  f"up to {dec(hi['spread_ratio'])} ({hi['gene']})",
                "genes_not_uniform": sorted(ten["gene"]),
                "genes_uniform": sorted(rest["gene"]),
            },
            "sge_score_sets": {"rule": "status ok and reproduces_v2 in mavedb_rank_ceilings_v1.tsv, "
                                       "title matching " + SGE_TITLE.pattern + " (case ignored)",
                               "urns": sge["urn"].tolist()},
            "q_values": list(Q_VALUES),
            "q_ties": Q_TIES,
            "ties": "ties.splice_3_10.<predictor>.max: in each 3-10 bp set of Fig 2B (the genes "
                    "with an estimable ceiling x SpliceAI, Pangolin and AlphaGenome), the share of "
                    "the SNVs whose score another SNV of the set shares exactly; the set rebuilt "
                    "as atlas.matched_ceilings builds its cells and checked against the cell's "
                    "set_sha and n; per predictor the highest gene. The statement that these "
                    f"predictors give nearly every variant a score of its own holds while no "
                    f"share exceeds {TIES_AT_MOST:g} (bound_statements)",
            "selftest_real_cells": "selftest.real_cells.*: the part real_cells of the self-test "
                                   "table (gene x region x error model); within 0.05 unless "
                                   "bias_above_0.05 (|mean_bias| above atlas.rank_ceiling."
                                   "REAL_BIAS_TOL), checked against the record's acceptance",
            "reads": "results/ only, and the source files named in constants; nothing is "
                     "estimated again",
        },
        "checks": chk,
        "bound_statements": bounds["rows"],
        "constants": consts,
        "n_rows": int(len(t)),
        "by_section": {k: len(v) for k, v in sorted(sec.items())},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    t = build(a.results)
    I = Inputs(a.results)
    chk, bounds, consts = checks(t, I)
    out = a.out if chk["holds"] else a.out / "_failed"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / paths.name("manuscript_summaries"), sep="\t", index=False)
    (out / paths.name("manuscript_summaries_summary")).write_text(
        json.dumps(summary(t, chk, bounds, consts, I), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"[summaries] {len(t)} rows -> {out}; checks hold: {chk['holds']}")
    return 0 if chk["holds"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
