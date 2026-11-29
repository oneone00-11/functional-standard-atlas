"""The six main figures (A5.3): the scripts run, and run again they give the delivered
bytes; the TIFF files meet the figure specification (RGB, LZW, 600 dpi, one layer, the
page's width, at most its height, at most 10 MB); the data files carry the numbers the
figures print, from manuscript_summaries_v1."""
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

DELIVERED = paths.path("figures")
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


def test_every_script_runs_and_gives_the_delivered_bytes(rebuilt):
    names = sorted(p.name for p in DELIVERED.iterdir())
    assert len(names) == 25
    assert names == sorted(p.name for p in rebuilt.iterdir())
    for n in names:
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
