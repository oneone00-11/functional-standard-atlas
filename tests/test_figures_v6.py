"""The six main figures (A5.3): the scripts run, and run again they give the delivered data
files byte for byte everywhere, and the delivered image files byte for byte on the recorded
platform (atlas.paths.RECORDED_PLATFORM; elsewhere their bytes may differ); the TIFF files
meet the figure specification (RGB, LZW, 600 dpi, one layer, the page's width, at most its
height, at most 10 MB); the data files carry the numbers the figures print, from
manuscript_summaries_v1."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402
from atlas.verify_public import IMAGE_SUFFIXES  # noqa: E402

DELIVERED = paths.path("figures")
ELSEWHERE = (f"the image files are rebuilt byte for byte on the recorded platform "
             f"({' '.join(paths.RECORDED_PLATFORM)}) only, not here "
             f"({' '.join(paths.this_platform())}); the data files are compared everywhere")
PX_WIDTH = round(19.05 / 2.54 * 600)
PX_MAX_HEIGHT = round(22.23 / 2.54 * 600)


def _delivered() -> Path:
    if not DELIVERED.is_dir() or not any(DELIVERED.iterdir()):
        pytest.skip("results/figures_v6 not built in this checkout")
    return DELIVERED


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory) -> Path:
    _delivered()
    out = tmp_path_factory.mktemp("figures")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    r = subprocess.run([sys.executable, str(REPO / "figures" / "v6" / "build_all.py"), "--out", str(out)],
                       cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return paths.path("figures", out)


def _split(names: list[str]) -> tuple[list[str], list[str]]:
    """The data files (the six figN_data.tsv and legend_facts.md) and the image files."""
    image = [n for n in names if Path(n).suffix.lower() in IMAGE_SUFFIXES]
    return [n for n in names if n not in image], image


def test_every_script_runs_and_gives_the_delivered_data_files(rebuilt):
    names = sorted(p.name for p in DELIVERED.iterdir())
    assert len(names) == 25
    assert names == sorted(p.name for p in rebuilt.iterdir())
    data, image = _split(names)
    assert (len(data), len(image)) == (7, 18)
    for n in data:
        assert (rebuilt / n).read_bytes() == (DELIVERED / n).read_bytes(), n


@pytest.mark.skipif(not paths.on_recorded_platform(), reason=ELSEWHERE)
def test_the_image_files_are_the_delivered_bytes_on_the_recorded_platform(rebuilt):
    _, image = _split(sorted(p.name for p in DELIVERED.iterdir()))
    assert len(image) == 18
    for n in image:
        assert (rebuilt / n).read_bytes() == (DELIVERED / n).read_bytes(), n


def test_the_tiff_files_meet_the_specification():
    from PIL import Image
    _delivered()
    for k in range(1, 7):
        p = DELIVERED / f"Fig{k}.tif"
        im = Image.open(p)
        assert im.mode == "RGB", p.name
        assert im.info.get("compression") == "tiff_lzw", p.name
        assert tuple(round(x) for x in im.info.get("dpi")) == (600, 600), p.name
        assert getattr(im, "n_frames", 1) == 1, p.name
        w, h = im.size
        assert w == PX_WIDTH and h <= PX_MAX_HEIGHT, (p.name, im.size)
        assert p.stat().st_size <= 10 * 1024 * 1024, p.name


def test_the_printed_numbers_are_the_summaries_texts():
    _delivered()
    s = pd.read_csv(paths.path("manuscript_summaries"), sep="\t", dtype=str,
                    keep_default_na=False).set_index("key")["text"]
    f3 = pd.read_csv(DELIVERED / "fig3_data.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert f3[(f3["panel"] == "A") & (f3["element"] == "point")]["label"].tolist() == [
        s["concept.sqrt_1_minus_q3.q_0_85"]]
    f6 = pd.read_csv(DELIVERED / "fig6_data.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert sorted(f6[f6["element"] == "total"]["label"]) == sorted(
        [s["mavedb.published"], s["mavedb.permit"], s["mavedb.ceilings.ok"]])
    assert sorted(f6[f6["element"] == "share_below_0_90"]["label"]) == sorted(
        [s["mavedb.rank.human.variance_below_0_90"], s["mavedb.rank.human.rank_below_0_90"]])
    f2 = pd.read_csv(DELIVERED / "fig2_data.tsv", sep="\t", dtype=str, keep_default_na=False)
    labels = f2[(f2["panel"] == "A") & (f2["element"] == "label")]["label"].tolist()
    assert labels == [f"{s[f'rho.pooled.splice3.{r}.k_genes']} genes" for r in
                      ("coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep")]


def test_the_legend_facts_name_every_figure():
    t = (_delivered() / "legend_facts.md").read_text(encoding="utf-8")
    for k in range(1, 7):
        assert f"## Fig {k}." in t


def _summaries() -> pd.Series:
    p = paths.path("manuscript_summaries")
    if not p.exists():
        pytest.skip(f"{p.name} not in this checkout")
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False).set_index("key")


def test_fig1b_draws_the_snvs_of_the_atlas_with_the_summaries_numbers():
    """The coding and UTR violin holds the atlas genes' SNVs only (the additional genes'
    coding SNVs, Fig 1A's hatched cells, are no part of the atlas); the numbers above the
    violins are the derived quantities' texts and count the values drawn."""
    d = _delivered()
    s = _summaries()
    f1 = pd.read_csv(d / "fig1_data.tsv", sep="\t", dtype=str, keep_default_na=False)
    v = f1[(f1["panel"] == "B") & (f1["element"] == "value")]
    atlas = {"BAP1", "BARD1", "BRCA1", "BRCA2", "PALB2", "RAD51C", "VHL"}
    assert set(v[v["region"] == "coding_or_utr"]["gene"]) == atlas
    lab = f1[(f1["panel"] == "B") & (f1["element"] == "label")].set_index("region")["label"]
    n = v.groupby("region").size()
    for r in ("coding_or_utr", "splice_1_2", "splice_3_10", "splice_11_50", "splice_deep"):
        assert lab[r] == s.at[f"atlas.snvs_by_region.{r}", "text"], r
        assert int(lab[r].replace(",", "")) == n[r], r
    assert len(v) == int(s.at["atlas.snvs_all", "value"])


def test_fig2b_follows_the_order_of_the_regions():
    f2 = pd.read_csv(_delivered() / "fig2_data.tsv", sep="\t", low_memory=False)
    b = f2[(f2["panel"] == "B") & (f2["element"] == "point")]
    assert list(b.groupby("region")["x"].mean().sort_values().index) == [
        "coding_or_utr", "splice_3_10", "splice_11_50"]
    assert f2[(f2["panel"] == "B") & (f2["element"] == "label")]["label"].tolist() == [
        "Coding and UTR (4 genes)", "3–10 bp (8 genes)", "11–50 bp (3 genes)"]


def test_fig6a_segments_are_the_rows_of_the_derived_quantities():
    d = _delivered()
    s = _summaries()
    f6 = pd.read_csv(d / "fig6_data.tsv", sep="\t", low_memory=False)
    seg = f6[(f6["panel"] == "A") & (f6["element"] == "segment")]
    keys = ["mavedb.published.{}", "mavedb.ceilings.candidates.{}", "mavedb.ceilings.ok.{}"]
    for (stage, x), key in zip(seg.groupby("region", sort=False), keys):
        for g, y in zip(x["group"], x["y"]):
            assert int(y) == int(s.at[key.format(g), "value"]), (stage, g)
    facts = (_delivered() / "legend_facts.md").read_text(encoding="utf-8")
    assert "human score sets 1,020" in facts and "Human targets" not in facts
    assert "51,487 in all" in facts

