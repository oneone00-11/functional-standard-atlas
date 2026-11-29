"""The outputs tracked in git so that a clone can run the number gate (atlas.paths.
TRACKED_RESULTS): .gitignore leaves exactly these out of its rule for results/, rebuilt they
give the tracked bytes, and the release archive's list holds each once."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from atlas import paths  # noqa: E402

NAMES = sorted(paths.name(k) for k in paths.TRACKED_RESULTS)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                          env={"GIT_OPTIONAL_LOCKS": "0", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})


def test_gitignore_leaves_out_exactly_the_tracked_outputs():
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").split("\n")
    assert "results/*" in lines and "results/" not in lines
    kept = sorted(l[len("!results/"):] for l in lines if l.startswith("!results/"))
    assert kept == NAMES


def test_git_ignores_the_other_outputs_and_not_these():
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    for n in NAMES:
        assert _git("check-ignore", "-q", f"results/{n}").returncode == 1, n      # not ignored
    for n in (paths.name("score_matrix"), "figures_v6/Fig1.tif", "_scratch/x.tsv"):
        assert _git("check-ignore", "-q", f"results/{n}").returncode == 0, n      # ignored


def test_rebuilt_they_give_the_tracked_bytes(tmp_path):
    """On a machine with the pipeline's outputs: the derived quantities and the two tables
    with their keys, computed again, are byte for byte the tracked files. The self-test table
    is pinned by its hash in manifests/artefacts.json (computing it again takes the
    simulations of atlas.rank_ceiling)."""
    from atlas import main_tables, manuscript_summaries
    need = [paths.path(k) for k in ("score_matrix", "matched_ceilings", "reliability", "mavedb_survey")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        pytest.skip("the pipeline's outputs are not in this checkout: " + ", ".join(missing))
    assert manuscript_summaries.main(["--out", str(tmp_path)]) == 0
    assert main_tables.main(["--out", str(tmp_path)]) == 0
    for k in paths.TRACKED_RESULTS:
        if k == "rank_ceiling_selftest":
            continue
        assert (tmp_path / paths.name(k)).read_bytes() == paths.path(k).read_bytes(), k
    m = json.loads((REPO / "manifests" / "artefacts.json").read_text())["files"]
    rec = {f["path"]: f for f in m} if isinstance(m, list) else m
    st = rec[f"results/{paths.name('rank_ceiling_selftest')}"]
    import hashlib
    sha = st["sha256"] if isinstance(st, dict) else st
    assert hashlib.sha256(paths.path("rank_ceiling_selftest").read_bytes()).hexdigest() == sha


def test_the_archive_lists_each_file_once():
    from atlas import package_release as pr
    lst = pr.manifest()
    assert len(lst) == len(set(lst))
    if _git("rev-parse", "--git-dir").returncode == 0:
        for n in NAMES:
            if (REPO / "results" / n).exists():
                assert lst.count(f"results/{n}") == 1, n
