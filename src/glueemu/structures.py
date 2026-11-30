"""Structural parsing, Kabsch SO(3) superposition, and inter-chain contact analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np

from .constants import CONTACT_MAP_CUTOFF_A, STANDARD_AA


@dataclass(frozen=True)
class Atom:
    chain: str
    resi: int
    resn: str
    name: str
    elem: str
    xyz: np.ndarray


def parse_pdb_atoms(path: str | Path) -> List[Atom]:
    """Parse heavy atoms from a standard PDB file."""
    atoms: List[Atom] = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            elem = line[76:78].strip() or line[12:16].strip()[0]
            if elem == "H":
                continue
            atoms.append(
                Atom(
                    chain=line[21].strip() or "A",
                    resi=int(line[22:26]),
                    resn=line[17:20].strip(),
                    name=line[12:16].strip(),
                    elem=elem,
                    xyz=np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype=float,
                    ),
                )
            )
    return atoms


def parse_cif_atoms(path: str | Path) -> List[Atom]:
    """Parse heavy atoms from an mmCIF `_atom_site` loop (auth or label fields)."""
    headers: List[str] = []
    atoms: List[Atom] = []
    in_atom = False
    with open(path) as fh:
        for raw in fh:
            s = raw.strip()
            if s.startswith("_atom_site."):
                in_atom = True
                headers.append(s)
            elif in_atom and (s.startswith("ATOM") or s.startswith("HETATM")):
                toks = s.split()
                if len(toks) < len(headers):
                    continue
                rec = dict(zip(headers, toks))
                elem = rec.get("_atom_site.type_symbol", "C")
                if elem == "H":
                    continue
                chain = rec.get("_atom_site.auth_asym_id") or rec.get("_atom_site.label_asym_id", "A")
                resi_raw = rec.get("_atom_site.auth_seq_id") or rec.get("_atom_site.label_seq_id", "1")
                resi = int(resi_raw) if resi_raw.lstrip("-").isdigit() else 1
                resn = rec.get("_atom_site.label_comp_id") or rec.get("_atom_site.auth_comp_id", "UNK")
                name = (rec.get("_atom_site.label_atom_id") or rec.get("_atom_site.auth_atom_id", "C")).strip('"')
                atoms.append(
                    Atom(
                        chain=chain,
                        resi=resi,
                        resn=resn,
                        name=name,
                        elem=elem,
                        xyz=np.array(
                            [
                                float(rec["_atom_site.Cartn_x"]),
                                float(rec["_atom_site.Cartn_y"]),
                                float(rec["_atom_site.Cartn_z"]),
                            ],
                            dtype=float,
                        ),
                    )
                )
            elif in_atom and (s.startswith("#") or s.startswith("loop_")):
                in_atom = False
    return atoms


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute proper SO(3) rotation R (det=+1) and translation t minimizing ||mobile @ R.T + t - target||."""
    p = np.asarray(mobile, dtype=float)
    q = np.asarray(target, dtype=float)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {p.shape} and {q.shape}")
    cp, cq = p.mean(axis=0), q.mean(axis=0)
    h_mat = (p - cp).T @ (q - cq)
    u, _, vt = np.linalg.svd(h_mat)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    trans = cq - cp @ rot.T
    aligned = p @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))
    return rot, trans, rmsd


def group_chains_by_residue(
    atoms: Sequence[Atom],
    e3_chain: str = "B",
    target_chain: str = "C",
    ligand_chain: str = "L",
    e3_offset: int = 0,
    target_offset: int = 0,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray]:
    """Group heavy-atom coordinates into E3 residues, target residues, and ligand array."""
    e3: Dict[int, List[np.ndarray]] = {}
    target: Dict[int, List[np.ndarray]] = {}
    lig: List[np.ndarray] = []
    for a in atoms:
        if a.chain == e3_chain and a.resn in STANDARD_AA:
            e3.setdefault(a.resi + e3_offset, []).append(a.xyz)
        elif a.chain == target_chain and a.resn in STANDARD_AA:
            target.setdefault(a.resi + target_offset, []).append(a.xyz)
        elif a.chain == ligand_chain:
            lig.append(a.xyz)
    return (
        {k: np.vstack(v) for k, v in e3.items()},
        {k: np.vstack(v) for k, v in target.items()},
        np.vstack(lig) if lig else np.zeros((0, 3), dtype=float),
    )


def compute_interchain_contacts(
    e3: Dict[int, np.ndarray],
    target: Dict[int, np.ndarray],
    ligand: np.ndarray,
    cutoff_a: float = CONTACT_MAP_CUTOFF_A,
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, float]]]:
    """Compute heavy-atom (target_res, e3_res, min_dist_A) and (target_res, lig_dist_A) contacts."""
    e3_keys = sorted(e3.keys())
    t_keys = sorted(target.keys())
    e3_cent = {r: e3[r].mean(axis=0) for r in e3_keys}
    t_cent = {r: target[r].mean(axis=0) for r in t_keys}

    ppi: List[Tuple[int, int, float]] = []
    for tr in t_keys:
        tc = target[tr]
        t0 = t_cent[tr]
        for er in e3_keys:
            if np.linalg.norm(t0 - e3_cent[er]) > 16.0:
                continue
            d = float(np.sqrt(np.min(np.sum((tc[:, None, :] - e3[er][None, :, :]) ** 2, axis=2))))
            if d <= cutoff_a:
                ppi.append((tr, er, d))

    glue: List[Tuple[int, float]] = []
    if len(ligand) > 0:
        l0 = ligand.mean(axis=0)
        for tr in t_keys:
            if np.linalg.norm(t_cent[tr] - l0) > 18.0:
                continue
            d = float(np.sqrt(np.min(np.sum((target[tr][:, None, :] - ligand[None, :, :]) ** 2, axis=2))))
            if d <= cutoff_a:
                glue.append((tr, d))
    return ppi, glue


def contact_precision_recall(
    pred_pairs: Iterable[Tuple[int, int]],
    ref_pairs: Iterable[Tuple[int, int]],
) -> Dict[str, float]:
    """Compute native contact recall, precision, and F1 between predicted and reference interfaces."""
    pred_set = set(pred_pairs)
    ref_set = set(ref_pairs)
    tp = len(pred_set & ref_set)
    recall = tp / len(ref_set) if ref_set else 0.0
    precision = tp / len(pred_set) if pred_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "n_ref": len(ref_set),
        "n_pred": len(pred_set),
        "n_tp": tp,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
    }
