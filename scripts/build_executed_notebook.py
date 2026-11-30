#!/usr/bin/env python3
"""
Programmatically construct and EXECUTE `notebooks/reproduce_main_figures.ipynb`
so that every cell's real stdout and high-DPI matplotlib PNG outputs are embedded
directly in valid Jupyter nbformat v4.5 JSON (renders inline on GitHub!).
"""
import base64
import contextlib
import io
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

CELLS = [
    ("markdown", """# GlueEmu — Reproducing Main Figures, Tables, and Headline Statistics

This notebook reproduces all quantitative tables, statistical audits, **Figures 1–4**, and **Extended Data Figure 1** from:

> **Decoupling generative geometry from atomistic physics reveals non-canonical molecular glue degrons** (Ronco, 2026)

Every calculation runs directly from the packaged `glueemu` library and curated `data/` artifacts with zero hardcoded numbers."""),

    ("code", """from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

import glueemu
from glueemu.analysis import load_tables, verify_headline_statistics
from glueemu.clinical import ALK_ATP_TKI_RESISTANCE_RESIS, enumerate_1nt_missense
from glueemu.fps import generate_patches_from_file
from glueemu.plotting import (
    plot_figure1,
    plot_figure2,
    plot_figure3,
    plot_figure5_clinical,
    plot_extended_data_fig1,
    plot_extended_data_fig2,
)

DATA_DIR = Path("../data")
print(f"glueemu version: {glueemu.__version__}")"""),

    ("markdown", "## 1. Audit Headline Statistical Claims & Source Data Tables"),

    ("code", """stats = verify_headline_statistics(DATA_DIR)
print(json.dumps(stats, indent=2))

tables = load_tables(DATA_DIR)
print("\\nTable 1 — Post-Cutoff Multi-E3 Benchmark (n = 10, exact single-frame audit):")
print(tables["Table1_pillar1"][[
    "pdb", "e3", "target", "blind_boltz2_max_DockQ", "blind_bioemu2_max_DockQ",
    "steered_boltz2_max_DockQ", "fps_bioemu2_max_DockQ", "fps_bioemu2_lig_rmsd_A", "posebusters"
]].to_string(index=False))

print("\\nTable 2 — End-to-End Zero-Oracle Blind Pipeline (3/3 Acceptable Pre-MD Seeds):")
print(tables["Table_end_to_end_blind"][[
    "pdb", "rank_dG_bridge", "pre_md_seed_DockQ", "pre_md_seed_posebusters",
    "md_start_DockQ", "md_end_DockQ", "blind_patch_deep20_med_DockQ", "blind_patch_deep20_max_DockQ"
]].to_string(index=False))"""),

    ("markdown", "## 2. Figure 1 — Post-Cutoff Multi-E3 Benchmark, ipTM Hallucination & Pocket-Anchoring Gate"),

    ("code", """fig1, _ = plot_figure1(DATA_DIR)
plt.show()"""),

    ("markdown", "## 3. Figure 2 — 9XZG 5-Patch Induced-Fit Scan, Specificity Controls & Gate B Null Control"),

    ("code", """fig2, _ = plot_figure2(DATA_DIR)
plt.show()"""),

    ("markdown", "## 4. Figure 3 — Explicit-Solvent OpenMM + OpenFF 2.2 Blind Patch Selection (`3/3` Rank #1 by $\\Delta G_{\\mathrm{bridge}}$)"),

    ("code", """fig3, _ = plot_figure3(DATA_DIR)
plt.show()"""),

    ("markdown", "## 5. Figure 5 — Dedicated Part II Prospective Clinical `NCT07491497` Resistance Atlas (`n = 3`, 15 ALK & CRBN Variants)"),

    ("code", """fig5, _ = plot_figure5_clinical(DATA_DIR)
plt.show()

variants = enumerate_1nt_missense()
cpg = [v.mutation for v in variants if v.is_cpg_hotspot]
overlap = [v.mutation for v in variants if v.resi in ALK_ATP_TKI_RESISTANCE_RESIS]
print(f"1-nt ALK degron missense variants: {len(variants)} | ATP-site overlap: {len(overlap)}/{len(variants)} | CpG hotspots: {len(cpg)}")"""),

    ("markdown", "## 6. Extended Data Figures 1 & 2 — Contact Map (`9XZG`), MD Convergence, `0.15 M` Salt Cross-Check & Zero-Oracle FPS"),

    ("code", """fig_ed1, _ = plot_extended_data_fig1(DATA_DIR)
plt.show()
fig_ed2, _ = plot_extended_data_fig2(DATA_DIR)
plt.show()

patches = generate_patches_from_file(DATA_DIR / "structures/9xzg_bioemu_0776.pdb", target_chain="C")
print(f"Zero-oracle greedy FPS (R_cover = 17.0 Å) partitioned ALK into {len(patches)} surface patches:")
for p in patches:
    print(f"  FPS{p.patch_index:02d}: {p.center_resn}{p.center_resi}")"""),
]


def main():
    nb_dir = REPO / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    # Execute cells with cwd = notebooks/ so Path("../data") resolves identically to interactive use!
    import os
    orig_cwd = os.getcwd()
    os.chdir(nb_dir)

    ns = {}
    exec_count = 0
    nb_cells = []

    for ctype, src in CELLS:
        lines = [ln + "\n" for ln in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")

        if ctype == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": lines,
            })
            continue

        exec_count += 1
        buf = io.StringIO()
        outputs = []

        # Intercept plt.show() to capture PNG display_data cleanly!
        captured_figs = []
        orig_show = plt.show

        def _capture_show(*args, **kwargs):
            for fnum in plt.get_fignums():
                fig = plt.figure(fnum)
                png_io = io.BytesIO()
                fig.savefig(png_io, format="png", dpi=150, bbox_inches="tight", facecolor="white")
                captured_figs.append(base64.b64encode(png_io.getvalue()).decode("ascii"))
                plt.close(fig)

        plt.show = _capture_show
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<cell-{exec_count}>", "exec"), ns)
        finally:
            plt.show = orig_show

        out_text = buf.getvalue()
        if out_text:
            outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": [ln + "\n" for ln in out_text.splitlines()],
            })
        for b64 in captured_figs:
            outputs.append({
                "output_type": "display_data",
                "data": {
                    "image/png": b64,
                    "text/plain": ["<Figure>"],
                },
                "metadata": {},
            })

        nb_cells.append({
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {},
            "outputs": outputs,
            "source": lines,
        })

    os.chdir(orig_cwd)
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_nb = nb_dir / "reproduce_main_figures.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))
    print(f"Executed & saved {out_nb} ({out_nb.stat().st_size / 1e6:.2f} MB, {exec_count} code cells)")


if __name__ == "__main__":
    main()
