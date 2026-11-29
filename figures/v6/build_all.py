"""The six main figures and their legend facts, in order (A5.3).

    PYTHONPATH=src python figures/v6/build_all.py [--out DIR]

Each figure script runs on its own as well; this runs them one after another, then
legend_facts.py, which reads their data files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import style as S

FIGURES = ["fig1_atlas", "fig2_correlation", "fig3_ceiling", "fig4_ceilings",
           "fig5_canonical", "fig6_mavedb"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=S.RESULTS)
    a = ap.parse_args(argv)
    import importlib
    for k, name in enumerate(FIGURES, 1):
        mod = importlib.import_module(name)
        rc = S.main_figure(mod.build, k, ["--out", str(a.out)])
        if rc:
            return rc
    import legend_facts
    return legend_facts.main(["--out", str(a.out)])


if __name__ == "__main__":
    sys.exit(main())
