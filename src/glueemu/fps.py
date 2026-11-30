"""Stage 1: Zero-oracle greedy Farthest-Point Sampling (FPS) and BioEmu-2 contact YAML builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence
import numpy as np
import yaml

from .constants import (
    BIOEMU_SINGLE_CONTACT_MAX_DIST_A,
    FPS_COVER_RADIUS_A,
    FPS_EXPOSURE_FRACTION,
    FPS_EXPOSURE_NEIGHBOR_CUTOFF_A,
    STANDARD_AA,
)
from .structures import Atom, parse_cif_atoms, parse_pdb_atoms


@dataclass(frozen=True)
class SurfacePatch:
    patch_index: int
    center_resi: int
    center_resn: str
    center_xyz: np.ndarray
    neighbor_resis: List[int]


def select_exposed_ca(
    atoms: Sequence[Atom],
    chain: str = "C",
    exposure_fraction: float = FPS_EXPOSURE_FRACTION,
    neighbor_cutoff_a: float = FPS_EXPOSURE_NEIGHBOR_CUTOFF_A,
) -> List[Atom]:
    """Select the most solvent-exposed C-alpha atoms using inverse C-alpha neighbor density."""
    cas = [a for a in atoms if a.chain == chain and a.name == "CA" and a.resn in STANDARD_AA]
    if not cas:
        raise ValueError(f"No standard C-alpha atoms found for chain '{chain}'")
    coords = np.vstack([a.xyz for a in cas])
    dmat = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    n_neighbors = np.sum((dmat > 0.0) & (dmat <= neighbor_cutoff_a), axis=1)
    k_keep = max(1, int(np.ceil(len(cas) * exposure_fraction)))
    keep_idx = sorted(np.argsort(n_neighbors)[:k_keep].tolist())
    return [cas[i] for i in keep_idx]


def greedy_fps_patches(
    atoms: Sequence[Atom],
    target_chain: str = "C",
    cover_radius_a: float = FPS_COVER_RADIUS_A,
    exposure_fraction: float = FPS_EXPOSURE_FRACTION,
) -> List[SurfacePatch]:
    """Partition exposed target C-alpha atoms via zero-oracle greedy Farthest-Point Sampling."""
    exposed = select_exposed_ca(atoms, chain=target_chain, exposure_fraction=exposure_fraction)
    coords = np.vstack([a.xyz for a in exposed])
    centroid = coords.mean(axis=0)
    # Deterministic seed: exposed atom farthest from target centroid
    first = int(np.argmax(np.linalg.norm(coords - centroid, axis=1)))
    chosen = [first]
    min_dist = np.linalg.norm(coords - coords[first], axis=1)

    while float(np.max(min_dist)) > cover_radius_a:
        nxt = int(np.argmax(min_dist))
        chosen.append(nxt)
        min_dist = np.minimum(min_dist, np.linalg.norm(coords - coords[nxt], axis=1))

    # Build SurfacePatch objects with 3 nearest exposed neighbors (for optional baseline comparison)
    patches: List[SurfacePatch] = []
    for pidx, ci in enumerate(chosen, start=1):
        dists = np.linalg.norm(coords - coords[ci], axis=1)
        nn = [exposed[j].resi for j in np.argsort(dists)[:4]]
        patches.append(
            SurfacePatch(
                patch_index=pidx,
                center_resi=exposed[ci].resi,
                center_resn=exposed[ci].resn,
                center_xyz=exposed[ci].xyz.copy(),
                neighbor_resis=nn,
            )
        )
    return patches


def build_bioemu_contact_yaml(
    base_system_yaml: str | Path,
    e3_anchor_resi: int,
    target_patch_resi: int,
    output_yaml: str | Path,
    e3_chain: str = "B",
    target_chain: str = "C",
    max_distance_a: float = BIOEMU_SINGLE_CONTACT_MAX_DIST_A,
) -> Path:
    """Write a BioEmu-2 system YAML augmented with a single E3-anchor <-> FPS-center contact."""
    cfg = yaml.safe_load(Path(base_system_yaml).read_text())
    cfg["contacts"] = [
        {
            "token1": {"asym_id": e3_chain, "res_id": int(e3_anchor_resi)},
            "token2": {"asym_id": target_chain, "res_id": int(target_patch_resi)},
            "max_distance": float(max_distance_a),
        }
    ]
    out = Path(output_yaml)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def generate_patches_from_file(
    structure_path: str | Path,
    target_chain: str = "C",
    cover_radius_a: float = FPS_COVER_RADIUS_A,
) -> List[SurfacePatch]:
    """Convenience entrypoint loading a PDB or mmCIF blind target monomer and running FPS."""
    p = Path(structure_path)
    atoms = parse_cif_atoms(p) if p.suffix.lower() == ".cif" else parse_pdb_atoms(p)
    return greedy_fps_patches(atoms, target_chain=target_chain, cover_radius_a=cover_radius_a)
