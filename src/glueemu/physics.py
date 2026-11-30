"""Stage 3–4: Explicit-solvent OpenMM + OpenFF 2.2 MD & ligand-inclusive ΔG_bridge decomposition.

Core GPU dependencies (`openmm`, `openff`, `mdtraj`, `pdbfixer`) are imported lazily so the
core analysis, FPS, clinical, and plotting modules install and test cleanly on CPU-only machines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .constants import (
    GBSA_SOLUTE_DIELECTRIC,
    GBSA_SOLVENT_DIELECTRIC,
    MD_BOX_PADDING_NM,
    MD_HMR_AMU,
    MD_IONIC_STRENGTH_M,
    MD_PME_CUTOFF_NM,
    MD_PRESSURE_BAR,
    MD_TEMPERATURE_K,
    MD_TIMESTEP_FS,
    MD_ZN_CHAIN_ASSIGN_CUTOFF_A,
    MD_ZN_CYS_DEPROTONATE_CUTOFF_A,
    MD_ZN_SG_K_KJ_MOL_NM2,
    MD_ZN_SG_R0_NM,
)

# Standard mbondi2 atomic radii (nm) and OBC2 screening scale factors
MBONDI2_PARAMS: Dict[str, Tuple[float, float]] = {
    "H": (0.120, 0.85),
    "C": (0.170, 0.72),
    "N": (0.155, 0.79),
    "O": (0.150, 0.85),
    "F": (0.150, 0.88),
    "P": (0.185, 0.86),
    "S": (0.180, 0.96),
    "Cl": (0.170, 0.80),
    "Br": (0.185, 0.80),
    "Zn": (0.139, 0.80),
}


@dataclass(frozen=True)
class TernaryEnergySummary:
    """Explicit-solvent single-trajectory MM/GBSA decomposition (kcal/mol)."""
    dG_ternary_mean: float
    dG_ternary_sem: float
    dG_pp_mean: float
    dG_bridge_mean: float
    dG_bridge_sem: float
    n_frames: int

    def check_additive_identity(self, tol_kcal: float = 0.05) -> bool:
        return abs((self.dG_pp_mean + self.dG_bridge_mean) - self.dG_ternary_mean) <= tol_kcal


def principal_axis_so3_rotation(coords_nm: np.ndarray) -> np.ndarray:
    """Return a proper SO(3) rotation (det=+1) aligning solute principal axes to Cartesian axes.

    Using a proper rotation guarantees stereochemical chirality (e.g., TRI-611 (3S) vs. (3R))
    is never inverted prior to dodecahedral box solvation.
    """
    pts = np.asarray(coords_nm, dtype=float)
    centered = pts - pts.mean(axis=0)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    rot = eigvecs[:, order].T  # rows are principal axes
    if np.linalg.det(rot) < 0:
        rot[2, :] *= -1.0
    return rot


def assign_zinc_ions_to_chains(
    zn_coords_a: np.ndarray,
    e3_coords_a: np.ndarray,
    target_coords_a: np.ndarray,
    cutoff_a: float = MD_ZN_CHAIN_ASSIGN_CUTOFF_A,
) -> Tuple[List[int], List[int]]:
    """Assign each structural Zn2+ ion to whichever protein chain it coordinates (<4.5 Å).

    Critical for multi-zinc targets such as 10DW (1 CRBN Zn2+ + 2 KAT2A Zn2+) so that
    MM/GBSA splitting never separates a Zn2+ ion from its coordinating protein chain.
    """
    e3_zn: List[int] = []
    target_zn: List[int] = []
    for idx, zc in enumerate(np.asarray(zn_coords_a, dtype=float)):
        d_e3 = float(np.min(np.linalg.norm(e3_coords_a - zc, axis=1)))
        d_tg = float(np.min(np.linalg.norm(target_coords_a - zc, axis=1)))
        if min(d_e3, d_tg) > cutoff_a:
            continue
        if d_e3 <= d_tg:
            e3_zn.append(idx)
        else:
            target_zn.append(idx)
    return e3_zn, target_zn


def decompose_ternary_energies(
    e_complex: np.ndarray,
    e_e3_lig: np.ndarray,
    e_target: np.ndarray,
    e_e3_target_nolig: np.ndarray,
    e_e3_only: np.ndarray,
) -> TernaryEnergySummary:
    """Compute ΔG_ternary = ΔG_pp + ΔG_bridge across trajectory snapshots (kcal/mol).

    Definitions:
      ΔG_ternary = E(E3 + glue + target) - E(E3 + glue) - E(target)
      ΔG_pp      = E(E3 + target)        - E(E3)        - E(target)
      ΔG_bridge  = ΔG_ternary - ΔG_pp
    """
    dg_tern = np.asarray(e_complex) - np.asarray(e_e3_lig) - np.asarray(e_target)
    dg_pp = np.asarray(e_e3_target_nolig) - np.asarray(e_e3_only) - np.asarray(e_target)
    dg_br = dg_tern - dg_pp
    n = len(dg_tern)
    denom = float(np.sqrt(max(1, n)))
    return TernaryEnergySummary(
        dG_ternary_mean=round(float(np.mean(dg_tern)), 2),
        dG_ternary_sem=round(float(np.std(dg_tern, ddof=1) / denom) if n > 1 else 0.0, 2),
        dG_pp_mean=round(float(np.mean(dg_pp)), 2),
        dG_bridge_mean=round(float(np.mean(dg_br)), 2),
        dG_bridge_sem=round(float(np.std(dg_br, ddof=1) / denom) if n > 1 else 0.0, 2),
        n_frames=n,
    )


def default_md_protocol() -> Dict[str, float | str]:
    """Return the exact OpenMM + OpenFF 2.2 explicit-solvent protocol specification."""
    return {
        "protein_forcefield": "AMBER14SB (amber14-all.xml)",
        "ligand_forcefield": "OpenFF 2.2.0 (openff_unconstrained-2.2.0.offxml) + NAGL AM1-BCC",
        "water_model": "TIP3P (amber14/tip3p.xml)",
        "box_shape": "truncated dodecahedron",
        "box_padding_nm": MD_BOX_PADDING_NM,
        "ionic_strength_M": MD_IONIC_STRENGTH_M,
        "temperature_K": MD_TEMPERATURE_K,
        "pressure_bar": MD_PRESSURE_BAR,
        "timestep_fs": MD_TIMESTEP_FS,
        "hmr_amu": MD_HMR_AMU,
        "pme_cutoff_nm": MD_PME_CUTOFF_NM,
        "zn_cys_deprotonate_A": MD_ZN_CYS_DEPROTONATE_CUTOFF_A,
        "zn_sg_r0_nm": MD_ZN_SG_R0_NM,
        "zn_sg_k_kJ_mol_nm2": MD_ZN_SG_K_KJ_MOL_NM2,
        "gbsa_model": "GBSAOBCForce (mbondi2)",
        "gbsa_eps_in": GBSA_SOLUTE_DIELECTRIC,
        "gbsa_eps_out": GBSA_SOLVENT_DIELECTRIC,
    }
