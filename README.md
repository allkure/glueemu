# GlueEmu

**Generative sampling with physics scoring reconstructs non-canonical glue interfaces and predicts degrader resistance**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`glueemu` is a modular Python package, CLI, and reproducible data repository implementing the **GlueEmu** zero-crystal molecular glue pipeline:

1. **Stage 0 — E3-pocket anchoring gate:** Verifies that the molecular glue anchors inside the E3 ligase pocket (`centroid shift < 3.0 Å`, defined across all 10/10 benchmark complexes).
2. **Stage 1 — Zero-oracle farthest-point sampling (FPS):** Partitions exposed $\text{C}\alpha$ atoms of a blind predicted target monomer ($R_{\text{cover}} = 17.0\,\text{\AA}$) and pairs each patch with a single `12.0 Å` restraint in BioEmu-2 (`bioemu2-preview`)—requiring zero experimental coordinates.
3. **Stage 2 — Explicit-solvent MD + bridge free-energy decomposition:** Transfers blind max-glue-burial seeds into OpenMM 8 + OpenFF 2.2 (`NAGL` AM1-BCC) explicit-solvent MD and computes PBC-unwrapped, ligand-inclusive MM/GBSA decomposition ($\Delta G_{\text{ternary}} = \Delta G_{\text{pp}} + \Delta G_{\text{bridge}}$).

---

## Headline Verified Results (Single-Frame & Zero-Oracle Consistent)

- **Stage-1 Oracle Recall Ceiling (`n = 10` post-Boltz-2-cutoff complexes):** Single-contact BioEmu-2 achieves **`9/10` Acceptable (`≥ 0.23`), `8/10` Medium (`≥ 0.49`)** vs. Blind Boltz-2 `4/10` (`2/10` Medium) and Steered Boltz-2 `5/10` (`3/10` Medium) — paired target-level Wilcoxon $p = 0.0195$ vs. blind Boltz-2 ($p = 0.039$ excluding `9XZG`, whose 5 patches were enumerated anatomically while all other multi-patch targets used blind FPS) and $p = 0.0488$ vs. steered Boltz-2. Blind BioEmu-2 fails on `9XZG` (`0.034`), `9NFR` (`0.011`), `9H59` (`0.007`), `9W2F` (`0.159`), and `23SR` (`0.140`), arguing against simple memorization.
- **Restrained Rigid-Body Docking Baseline:** Under the identical single `12.0 Å` restraint (`4,000` clash-filtered $SO(3)$ trials/target), rigid-body docking yields **`0/604` (`0.0%`) CAPRI Medium** and `3.6%` Acceptable even with holo crystal monomers (vs. `71.4%` Acceptable and `15.7%` Medium for BioEmu-2).
- **Blind Patch Localisation & Reconstruction (`10DW`, `9NFR` blind FPS; `9XZG` anatomical reconstruction; `9W2F` prepared, not executed):** Reporting both $\Delta G_{\text{bridge}}$ and total $\Delta G_{\text{ternary}}$, $\Delta G_{\text{bridge}}$ ranks a native degron patch `#1` on **`2/2` blind FPS targets** (`10DW` `1/4` with `2/4` native executed patches, `9NFR` `1/3`; post-burial-filter joint random Top-1 `2/4 × 1/3 = 1/6 = 16.7%`) and `#1/5` in both replicates on `9XZG`, whereas total $\Delta G_{\text{ternary}}$ ranks a native patch `#1` on `1/2` blind targets (`10DW`; `#2/3` on `9NFR`) and `#1/5` on `9XZG`. Because `10DW` and `9NFR` are single-replicate (`n = 1`) proof-of-concept runs with `1.3–2.8 kcal/mol` margins comparable to `9XZG`'s median `ΔG_bridge` spread (`1.95 kcal/mol`), we pre-register $\Delta G_{\text{bridge}}$ (always reported alongside $\Delta G_{\text{ternary}}$) for matched-length `n ≥ 3` replication and genuinely held-out post-August 2026 / `MGTbind` targets. Across all three winning patches, pre-MD blind seed poses achieve **`3/3` CAPRI Acceptable** (`9XZG 0.576`, `10DW 0.389`, `9NFR 0.265`; all `22/22` PoseBusters `v0.6.5` `config="dock"`), as do `3/3` `n = 20` deep-sampling ensemble medians (`0.248`, `0.385`, `0.290`).
- **Electrostatic Robustness of $\Delta G_{\text{bridge}}$ (`10DW` multi-$\text{Zn}^{2+}$ control):** Deliberate $\text{Zn}^{2+}$ misassignment shifts $\Delta G_{\text{ternary}}$ by `239.1 kcal/mol` (`-291.9 → -52.9`), whereas $\Delta G_{\text{bridge}}$ shifts by only `0.40 kcal/mol` (`-25.74 → -26.14`) and preserves `#1` patch ranking.
- **Two Null Controls:** BioEmu-2 alone is blind to ligand cooperativity (packing `NoGlue` and *in silico* `Y1385A`) and fails to rank patches via `150 µs` `bioemu2 propagate` (Spearman $r = -0.192, p = 0.18$).
- **Multi-Replicate (`n = 3`) Interface Ablations & Prospective Clinical `NCT07491497` Atlas (`66` trajectories, `348 ns`: `17` initial `104 ns` + `49` newly executed `244 ns`):** Resolves the *in silico* alanine-scan energetic hierarchy of the `9XZG` interface (`R1382A` `+15.5 kcal/mol`, Welch $p = 0.0042$; note Conery *et al.* assayed only the bulky steric knockout `ALK D1389W` experimentally, reported being unable to engineer `Arg1382` mutants, and did not test `Y1385A`/`R1382A`/`D1389A`). A matched-pose forced `(3R)` swap (`SAR03b`, `-49.6 ± 2.1 kcal/mol`) exposes the division of labor in **enantioselective CRBN-pocket recognition**: while Conery *et al.* synthesized and assayed racemic `TRI-611` (`±`), cryo-EM `9XZG` (`A1CRM`, verified 3D CIP `(3S)`) selectively resolves `(3S)`, and BioEmu-2 enforces this pocket stereoselectivity whereas explicit-solvent MD enforces interfacial cooperativity. Across `15` ALK and CRBN variants (`n = 3 × 4 ns`, cross-checked via a `0.15 M` Debye–Hückel ionic-strength scoring sensitivity check on the identical 30 snapshots/trajectory, Pearson $r = 0.960$, $p = 6.4 \times 10^{-12}$; tetrahedral $\text{S}\gamma\text{–Zn–S}\gamma = 109.4^\circ$), `81–94%` of Tier-1 destabilization at `0 M` (`81–96%` at `0.15 M`) arises from the CRBN–ALK protein–protein neo-interface (complementing bypass pathways such as MET overexpression demonstrated by Conery *et al.*). After Benjamini–Hochberg FDR correction across all 15 variants, `ALK R1382G` (`+17.9`, $p = 0.0012, q = 0.018$, also clearing Bonferroni `0.0033`) and `ALK R1382K` (`+12.0`, $p = 0.0049, q = 0.037$) survive FDR `< 0.05`, while CpG hotspot `ALK R1360Q` (`+9.3`, $p = 0.014, q = 0.057$), symmetric ALK-selective `CRBN D149N` (`+12.7`, $p = 0.015, q = 0.057$), and `ALK Y1385H` (`+9.9`, $p = 0.021, q = 0.063$) are suggestive Tier-1 escape candidates; distal ATP-site TKI-resistant `ALK G1202R` (`-0.5`, $p = 0.78$, directly matching Conery *et al.*'s experimental WT-equivalent degradation and xenograft regression) and `ALK D1389N` (`-0.6`, $p = 0.87$) remain WT-like (noting that at `n = 3`, Tier 1 is specific rather than sensitive because calibration controls `NoGlue` and `Y1385A` sit at $p = 0.14–0.15$).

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
