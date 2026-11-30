# GlueEmu

**Generative conformational sampling with physics-based scoring locates non-canonical molecular glue degrons and predicts clinical resistance liabilities**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`glueemu` is a modular Python package, CLI, and reproducible data repository implementing the **GlueEmu** zero-crystal molecular glue pipeline:

1. **Stage 0 — E3-pocket anchoring gate:** Verifies that the molecular glue anchors inside the E3 ligase pocket (`centroid shift < 3.0 Å`, defined across all 10/10 benchmark complexes).
2. **Stage 1 — Zero-oracle farthest-point sampling (FPS):** Partitions exposed $\text{C}\alpha$ atoms of a blind predicted target monomer ($R_{\text{cover}} = 17.0\,\text{\AA}$) and pairs each patch with a single `12.0 Å` restraint in BioEmu-2 (`bioemu2-preview`)—requiring zero experimental coordinates.
3. **Stage 2 — Explicit-solvent MD + bridge free-energy decomposition:** Transfers blind max-glue-burial seeds into OpenMM 8 + OpenFF 2.2 (`NAGL` AM1-BCC) explicit-solvent MD and computes PBC-unwrapped, ligand-inclusive MM/GBSA decomposition ($\Delta G_{\text{ternary}} = \Delta G_{\text{pp}} + \Delta G_{\text{bridge}}$).

---

## Headline Verified Results (Single-Frame & Zero-Oracle Consistent)

- **Stage-1 Oracle Recall Ceiling (`n = 10` post-Boltz-2-cutoff complexes):** Blind-FPS BioEmu-2 achieves **`9/10` Acceptable (`≥ 0.23`), `8/10` Medium (`≥ 0.49`)** vs. Blind Boltz-2 `4/10` (`2/10` Medium) and Steered Boltz-2 `5/10` (`3/10` Medium) — paired target-level Wilcoxon $p = 0.0195$ vs. blind Boltz-2 and $p = 0.0488$ vs. steered Boltz-2. Blind BioEmu-2 fails on `9XZG` (`0.034`), `9NFR` (`0.011`), `9H59` (`0.007`), `9W2F` (`0.159`), and `23SR` (`0.140`), ruling out simple memorization.
- **Restrained Rigid-Body Docking Baseline:** Under the identical single `12.0 Å` restraint (`4,000` clash-filtered $SO(3)$ trials/target), rigid-body docking yields **`0/604` (`0.0%`) CAPRI Medium** and `3.6%` Acceptable even with holo crystal monomers (vs. `71.4%` Acceptable and `15.7%` Medium for BioEmu-2).
- **End-to-End Zero-Oracle Blind Pipeline (`3` multi-patch non-canonical targets):** $\Delta G_{\text{bridge}}$ ranks the true degron patch `#1` across **`3/3` targets** (`9XZG` `1/5`, `10DW` `1/4`, `9NFR` `1/3`; joint random probability `1.7%`), delivering **`3/3` CAPRI Acceptable pre-MD blind seed poses** (`9XZG 0.576`, `10DW 0.389`, `9NFR 0.265`; all `22/22` PoseBusters `v0.6.5` `config="dock"`), and `3/3` Acceptable deep-sampling ensemble medians (`0.248`, `0.385`, `0.290`).
- **Electrostatic Robustness of $\Delta G_{\text{bridge}}$ (`10DW` multi-$\text{Zn}^{2+}$ control):** Deliberate $\text{Zn}^{2+}$ misassignment shifts $\Delta G_{\text{ternary}}$ by `239.1 kcal/mol` (`-291.9 → -52.9`), whereas $\Delta G_{\text{bridge}}$ shifts by only `0.40 kcal/mol` (`-25.74 → -26.14`) and preserves `#1` patch ranking.
- **Two Null Controls:** BioEmu-2 alone is blind to ligand cooperativity (packing `NoGlue` and `Y1385A`) and fails to rank patches via `150 µs` `bioemu2 propagate` (Spearman $r = -0.192, p = 0.18$).
- **Multi-Replicate (`n = 3`) SAR & Prospective Clinical `NCT07491497` Atlas (`66` trajectories, `348 ns`: `17` initial `104 ns` + `49` newly executed `244 ns`):** Recovers `9XZG` mutational SAR (`R1382A` `+15.5 kcal/mol`, Welch $p = 0.0042$) and exposes the complementarity of both layers via a matched-pose forced `(3R)` swap (`SAR03b`, `-49.6 ± 2.1 kcal/mol`, proving BioEmu-2 enforces chirality while MD enforces interfacial cooperativity). Across `15` ALK and CRBN variants (`n = 3 × 4 ns`, cross-checked at physiological `0.15 M` Debye–Hückel salt screening, Pearson $r = 0.960$, $p = 6.4 \times 10^{-12}$; tetrahedral $\text{S}\gamma\text{–Zn–S}\gamma = 109.4^\circ$), `81–94%` of Tier-1 destabilization at `0 M` (`81–96%` at `0.15 M`) arises from the CRBN–ALK protein–protein neo-interface. After Benjamini–Hochberg FDR correction across all 15 variants, `ALK R1382G` (`+17.9`, $p = 0.0012, q = 0.018$, also clearing Bonferroni `0.0033`) and `ALK R1382K` (`+12.0`, $p = 0.0049, q = 0.037$) survive FDR `< 0.05`, while CpG hotspot `ALK R1360Q` (`+9.3`, $p = 0.014, q = 0.057$), symmetric ALK-selective `CRBN D149N` (`+12.7`, $p = 0.015, q = 0.057$), and `ALK Y1385H` (`+9.9`, $p = 0.021, q = 0.063$) are suggestive Tier-1 escape candidates; distal ATP-site TKI-resistant `ALK G1202R` (`-0.5`, $p = 0.78$) and `ALK D1389N` (`-0.6`, $p = 0.87$) remain WT-like (noting that at `n = 3`, Tier 1 is specific rather than sensitive because positive controls `NoGlue` and `Y1385A` sit at $p = 0.14–0.15$).

---

## Repository Structure

```text
glueemu_repo/
├── pyproject.toml                       # PEP 621 package & CLI definition
├── environment.yml                      # Conda environment specification
├── src/glueemu/
│   ├── constants.py                     # Single source of truth for all thresholds
│   ├── structures.py                    # PDB/mmCIF parsers, SO(3) Kabsch, contact PR
│   ├── fps.py                           # Zero-oracle surface FPS + BioEmu-2 YAML builder
│   ├── physics.py                       # SO(3) alignment, multi-Zn assignment, ΔG_bridge
│   ├── clinical.py                      # RefSeq NM_004304 1-nt ALK degron SNV atlas
│   ├── analysis.py                      # Source Data loaders & target-level audit suite
│   ├── plotting.py                      # Publication builders (Figs 1–4, Ext. Data Figs 1–2)
│   └── cli.py                           # `glueemu` command-line interface
├── data/
│   ├── source_data_master.json          # Unified single-source-of-truth master dataset
│   ├── exact_single_frame_audit.json    # Exact single-frame DockQ, lig_RMSD, PoseBusters
│   ├── tables/                          # Machine-compiled CSV tables (Tables 1–4, Blind, S1–S2)
│   └── structures/                      # Aligned UniProt-numbered PDB/mmCIF structures
├── notebooks/
│   └── reproduce_main_figures.ipynb     # Pre-executed notebook reproducing main figures
├── scripts/
│   ├── build_executed_notebook.py       # Programmatic notebook execution builder
│   ├── render_pymol_figures.py          # Optional studio PyMOL raytracing script (Fig. 1)
│   └── md/                              # OpenMM 8 + OpenFF 2.2 (0 M & 0.15 M GBSA) MD runners
└── tests/
    └── test_glueemu.py                  # 13 automated scientific & data-integrity tests
```

---

## Quickstart

```bash
pip install -e .
pytest -v

# Audit all verified headline statistics from Source Data
glueemu audit

# Reproduce Figures 1–4 & Extended Data Fig. 1 (PNG + PDF)
glueemu figures --out figures_out/

# Run zero-oracle surface FPS patch generation on any target monomer
glueemu fps data/structures/9xzg_bioemu_0776.pdb --chain C

# Enumerate the 103 genetically reachable 1-nt ALK degron SNVs
glueemu clinical-atlas
```

See [notebooks/reproduce_main_figures.ipynb](notebooks/reproduce_main_figures.ipynb) for the pre-executed notebook displaying all verified tables and embedded publication figures inline.
