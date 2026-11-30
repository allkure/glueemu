"""Single source of truth for all geometric, energetic, and statistical thresholds."""

from __future__ import annotations

# CAPRI / DockQ accuracy thresholds (Basu & Wallner 2016)
DOCKQ_ACCEPTABLE: float = 0.23
DOCKQ_MEDIUM: float = 0.49
DOCKQ_HIGH: float = 0.80

# Stage 0: E3-pocket small-molecule anchoring gate (Angstroms)
E3_POCKET_ANCHOR_RMSD_A: float = 3.0

# Stage 1: Zero-oracle greedy Farthest-Point Sampling parameters
FPS_COVER_RADIUS_A: float = 17.0
FPS_EXPOSURE_FRACTION: float = 0.60
FPS_EXPOSURE_NEIGHBOR_CUTOFF_A: float = 10.0
BIOEMU_SINGLE_CONTACT_MAX_DIST_A: float = 12.0

# Stage 2: Blind glue-sandwich pre-filter cutoff (Angstroms)
GLUE_BURIAL_CONTACT_CUTOFF_A: float = 4.5

# Inter-chain heavy-atom contact map cutoff (Angstroms)
CONTACT_MAP_CUTOFF_A: float = 5.0

# Stage 3–4: Explicit-solvent OpenMM + OpenFF 2.2 MD parameters
MD_TEMPERATURE_K: float = 300.0
MD_PRESSURE_BAR: float = 1.0
MD_TIMESTEP_FS: float = 4.0
MD_HMR_AMU: float = 3.0
MD_BOX_PADDING_NM: float = 0.9
MD_IONIC_STRENGTH_M: float = 0.15
MD_PME_CUTOFF_NM: float = 1.0
MD_ZN_CYS_DEPROTONATE_CUTOFF_A: float = 3.2
MD_ZN_CHAIN_ASSIGN_CUTOFF_A: float = 4.5
MD_ZN_SG_R0_NM: float = 0.232
MD_ZN_SG_K_KJ_MOL_NM2: float = 2000.0
MD_CONTACT_OCCUPANCY_CUTOFF_A: float = 4.0
MD_EVAL_TAIL_FRACTION: float = 0.75

# GBSA OBC2 dielectric constants
GBSA_SOLUTE_DIELECTRIC: float = 1.0
GBSA_SOLVENT_DIELECTRIC: float = 78.5

# Selector validation & clinical resistance thresholds
SELECTOR_MIN_SPEARMAN_R: float = 0.40
SELECTOR_MAX_PVALUE: float = 0.05
CLINICAL_ESCAPE_DDG_TERNARY_KCAL: float = 5.0
CLINICAL_WATCH_DDG_BRIDGE_KCAL: float = 2.5

# Standard 20 amino-acid 3-letter residue codes
STANDARD_AA: frozenset[str] = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
