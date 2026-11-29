"""The look the six main figures share (A5.3): size, type, colour, order, saving.

Every figure script imports this module and reads results/ only. A figure is drawn at its
final size (width 19.05 cm, the full page width; height at most 22.23 cm), in Arial at
8-10 pt, without a title; panels carry bold capital letters. It is written to
results/figures_v6/ as

  FigN.tif   RGB, 8 bit per channel, no alpha channel, one layer, LZW, 600 dpi
  FigN.pdf   vector, for review
  FigN.png   150 dpi, for review
  figN_data.tsv  every value drawn (DATA_COLUMNS)
in the directory atlas.paths registers as "figures" (FILES gives the names inside). No
text is smaller than 8 pt: save() refuses a figure that has any.

Colours. Predictors carry one colour throughout (Okabe-Ito): SpliceAI, Pangolin and
AlphaGenome one each; the four scores of AlphaGenome Atlas shades of one hue; BayesDel,
CADD and AlphaMissense one each. Points: filled where the ceiling is estimable, hollow
where it is not; grey where a set lies outside the range of the neutral-variant model.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from atlas import paths  # noqa: E402

RESULTS = paths.RESULTS
FILES = {"tif": "Fig{n}.tif", "pdf": "Fig{n}.pdf", "png": "Fig{n}.png", "data": "fig{n}_data.tsv",
         "legend_facts": "legend_facts.md"}


def figure_file(kind: str, n: int | None = None, results=None):
    """A file of the figures' directory, under results/ or another root."""
    return paths.path("figures", results or RESULTS) / FILES[kind].format(n=n)

CM = 1 / 2.54
WIDTH = 19.05 * CM            # inches, the full page width
MAX_HEIGHT = 22.23 * CM
DPI_TIFF = 600
DPI_PNG = 150
FONT = 8                      # pt, at the final size
FONT_LABEL = 10               # panel letters

REGIONS = ["coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"]
REGION_LABEL = {"coding_or_utr": "Coding and UTR", "splice_1_2": "±1–2 bp",
                "splice_3_10": "3–10 bp", "splice_11_50": "11–50 bp",
                "splice_deep": ">50 bp"}
ATLAS_GENES = ["BAP1", "BARD1", "BRCA1", "BRCA2", "PALB2", "RAD51C", "VHL"]
ADDITIONAL_GENES = ["CTCF", "RAD51D", "SBDS", "SFPQ", "XRCC2"]
GENES = ATLAS_GENES + ADDITIONAL_GENES

OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky_blue": "#56B4E9",
             "bluish_green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
             "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}


def _mix(hex_colour: str, other: str, share: float) -> str:
    a = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    b = np.array([int(other[i:i + 2], 16) for i in (1, 3, 5)], float)
    c = np.round(a * (1 - share) + b * share).astype(int)
    return "#" + "".join(f"{v:02X}" for v in c)


ATLAS_HUE = OKABE_ITO["reddish_purple"]
COLOUR = {
    "spliceai_ds": OKABE_ITO["blue"],
    "pangolin_score": OKABE_ITO["orange"],
    "alphagenome": OKABE_ITO["bluish_green"],
    "avi": _mix(ATLAS_HUE, "#000000", 0.35),            # the merged score, the darkest shade
    "avi_splice_sites": ATLAS_HUE,
    "avi_splice_site_usage": _mix(ATLAS_HUE, "#FFFFFF", 0.30),
    "avi_splice_junctions": _mix(ATLAS_HUE, "#FFFFFF", 0.55),
    "bayesdel_addaf": OKABE_ITO["vermillion"],
    "cadd": OKABE_ITO["sky_blue"],
    "alphamissense": OKABE_ITO["black"],
}
NAME = {"spliceai_ds": "SpliceAI", "pangolin_score": "Pangolin", "alphagenome": "AlphaGenome",
        "avi": "AlphaGenome Atlas", "avi_splice_sites": "Atlas splice sites",
        "avi_splice_site_usage": "Atlas splice-site usage",
        "avi_splice_junctions": "Atlas splice junctions", "bayesdel_addaf": "BayesDel",
        "cadd": "CADD", "alphamissense": "AlphaMissense"}
SPLICE3 = ["spliceai_ds", "pangolin_score", "alphagenome"]
OUT_OF_RANGE = "#BBBBBB"      # sets outside the neutral-variant model's range
GREY = "#777777"
LIGHT = "#DDDDDD"

DATA_COLUMNS = ["panel", "element", "gene", "region", "predictor", "group", "x", "y",
                "y_lo", "y_hi", "filled", "marker", "label", "source"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FONT, "axes.labelsize": FONT,
        "axes.titlesize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
        "legend.fontsize": FONT, "legend.title_fontsize": FONT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "mathtext.default": "regular",
        # gene symbols are set in italics with mathtext: keep it in Arial
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
    })


def italic(gene: str) -> str:
    """A gene symbol in italics (mathtext, the regular face otherwise)."""
    return r"$\it{" + gene + "}$"


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FONT_LABEL, fontweight="bold",
            va="bottom", ha="left")


def read_tsv(key: str) -> pd.DataFrame:
    return pd.read_csv(paths.path(key), sep="\t", low_memory=False,
                       float_precision="round_trip")


def true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def summary_text(key: str) -> str:
    """A number as the manuscript prints it: results/manuscript_summaries_v1.tsv's text."""
    t = pd.read_csv(paths.path("manuscript_summaries"), sep="\t", dtype=str,
                    keep_default_na=False).set_index("key")
    return t.at[key, "text"]


class Data:
    """The values a figure draws, one row each (DATA_COLUMNS)."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, **kw) -> None:
        bad = set(kw) - set(DATA_COLUMNS)
        if bad:
            raise KeyError(bad)
        self.rows.append(kw)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=DATA_COLUMNS)


def smallest_text(fig) -> float:
    """The smallest font size of any visible, non-empty text of the figure (pt)."""
    from matplotlib.text import Text
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return min(sizes)


def save(fig, number: int, data: Data, results: Path = RESULTS) -> dict:
    """The TIFF (via a 600 dpi raster, flattened to RGB, LZW), the PDF, the PNG and the data,
    under results/ (or another root) at the names atlas.paths gives."""
    target = {k: figure_file(k, number, results) for k in ("tif", "pdf", "png", "data")}
    target["tif"].parent.mkdir(parents=True, exist_ok=True)
    w, h = fig.get_size_inches()
    if w > WIDTH + 1e-9 or h > MAX_HEIGHT + 1e-9:
        raise ValueError(f"Fig{number}: {w / CM:.2f} x {h / CM:.2f} cm exceeds the page")
    small = smallest_text(fig)
    if small < FONT:
        raise ValueError(f"Fig{number}: text at {small} pt, below {FONT} pt")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI_TIFF)
    im = Image.open(buf).convert("RGB")
    im.save(target["tif"], compression="tiff_lzw", dpi=(DPI_TIFF, DPI_TIFF))
    fig.savefig(target["pdf"], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(target["png"], dpi=DPI_PNG)
    plt.close(fig)
    data.frame().to_csv(target["data"], sep="\t", index=False)
    return {"tif": target["tif"], "width_cm": w / CM, "height_cm": h / CM, "pixels": im.size,
            "bytes": target["tif"].stat().st_size, "smallest_text_pt": small}


def main_figure(build, number: int, argv: list[str] | None = None) -> int:
    """The entry point every figure script shares. Inputs are always read from results/;
    --out DIR is the root the outputs are written under (default results/, so the files
    land in results/figures_v6/; DIR/figures_v6/ otherwise)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    setup()
    fig, data = build()
    info = save(fig, number, data, a.out)
    print(f"[Fig{number}] {info['width_cm']:.2f} x {info['height_cm']:.2f} cm, "
          f"{info['pixels'][0]} x {info['pixels'][1]} px, {info['bytes']:,} bytes, smallest "
          f"text {info['smallest_text_pt']:g} pt -> {info['tif'].parent}")
    return 0
