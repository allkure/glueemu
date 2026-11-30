#!/usr/bin/env python3
"""
4xA100 Production OpenMM 8 + OpenFF 2.2 Explicit-Solvent MD Sprint:
  - Phase 1 (Priority):
      * Act 1 close: SAR03b_WT_TRI611_3R_from_0776 (n=3 x 8 ns, glutarimide-anchored
        (3R) conformer swap directly onto BioEmu-2 C01 fr4 DockQ=0.776 pose!)
      * Act 1 close: SAR01_WT_TRI611_3S_rep3 (8 ns, completing n=3 WT reference)
      * Act 2 ALK clinical panel: +2 reps x 4 ns (seeds 242, 342) on ALL 8 existing
        clinical variants (completing n=3 across every Table 5 row!)
      * Act 2 ALK missing anchor: CLIN09_R1382G (charge-loss) & CLIN10_R1382K
        (conservative control), n=3 x 4 ns each (seeds 142, 242, 342)
      * Act 2 CRBN-side E3 interface panel (n=3 x 4 ns each):
          - CRBN01_D149N (ALK-selective Lon-domain salt-bridge mutant)
          - CRBN02_F102S (ALK-selective Lon-domain hydrophobic mutant opposite R1360)
          - CRBN03_E377K (pan-CRBN TBD rim mutant opposite Y1385 OH)
  - Phase 2 (Full SAR n=3 completion):
      * +2 reps x 8 ns on SAR04_Y1385A, SAR05_R1382A, SAR06_D1389A, SAR02_NoGlue

Upgrades over earlier runner:
  - Supports mutations on BOTH ALK (chain C, UniProt offset 1093) and CRBN (chain B,
    UniProt offset 47) using syntax "C:Y1385H" or "B:D149N".
  - Exact glutarimide-anchored ETKDGv3 (3R) stereoisomer placement on the 0.776 pose
    with 3D CIP stereochemistry verification.
  - Saves full per-snapshot ΔG_ternary, ΔG_pp, ΔG_bridge time series + 3-block SEMs
    + H1/H2 half-trajectory means + tetrahedral Sγ-Zn-Sγ angle distributions.
  - Evaluates BOTH standard zero-salt GBSAOBCForce (100% consistent with existing rep1)
    AND 0.15 M ionic-strength Debye-Hückel screened OBC2 GBSA (kappa = 1.275 nm^-1)
    on the exact same 30 snapshots!
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import mdtraj as md

import openmm as mm
from openmm import app, unit
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openff.toolkit import Molecule
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS, rdMolAlign
from pdbfixer import PDBFixer

sys.path.insert(0, "/workspace/alk_glue/scripts")
import layer_a_dissect_9xzg as L
import score_module1 as S

TRI611_3S = "c1ccc(cc1)c2nc(on2)Cc3ccc4c(c3)N(C(=O)O4)[C@H]5CCC(=O)NC5=O"
TRI611_3R = "c1ccc(cc1)c2nc(on2)Cc3ccc4c(c3)N(C(=O)O4)[C@@H]5CCC(=O)NC5=O"
GLUTARIMIDE_SMARTS = "O=C1CCC(N)C(=O)N1"  # matches the 6-membered glutarimide + exocyclic N

AA1TO3 = {v: k for k, v in L.AA3TO1.items() if k not in ("MSE", "PTR", "TPO", "SEP")}

RADII_MBONDI2 = {"H": 0.120, "C": 0.170, "N": 0.155, "O": 0.150, "F": 0.150, "P": 0.185, "S": 0.180, "CL": 0.170, "ZN": 0.139}
SCALE_MBONDI2 = {"H": 0.85,  "C": 0.72,  "N": 0.79,  "O": 0.85,  "F": 0.88,  "P": 0.86,  "S": 0.96,  "CL": 0.80,  "ZN": 0.80}


def build_offmol_from_coords(lig_atoms, smiles, swap_enantiomer_on_glutarimide=False, prot_heavy_xyz=None):
    """Build charged OpenFF Molecule from BioEmu-2 heavy-atom coords, or cleanly anchor inverted (3R) on glutarimide."""
    ref_mol = Chem.MolFromSmiles(smiles)
    assert ref_mol is not None, f"Invalid SMILES: {smiles}"

    COV = {"C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05, "CL": 1.02, "P": 1.07}
    rw = Chem.RWMol()
    for a in lig_atoms:
        rw.AddAtom(Chem.Atom(a["elem"].capitalize()))
    coords = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=float)
    for i in range(len(lig_atoms)):
        for j in range(i + 1, len(lig_atoms)):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            rsum = COV.get(lig_atoms[i]["elem"].upper(), 0.75) + COV.get(lig_atoms[j]["elem"].upper(), 0.75)
            if 0.6 < d < rsum + 0.42:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    gm = rw.GetMol()
    gm.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(gm)

    if not swap_enantiomer_on_glutarimide:
        mcs = rdFMCS.FindMCS(
            [ref_mol, gm],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=10,
        )
        assert mcs.numAtoms == ref_mol.GetNumAtoms(), f"Ligand MCS mismatch {mcs.numAtoms}/{ref_mol.GetNumAtoms()}"
        patt = Chem.MolFromSmarts(mcs.smartsString)
        m_ref = ref_mol.GetSubstructMatch(patt)
        m_geo = gm.GetSubstructMatch(patt)
        conf = Chem.Conformer(ref_mol.GetNumAtoms())
        for ri, gi in zip(m_ref, m_geo):
            conf.SetAtomPosition(ri, (float(coords[gi, 0]), float(coords[gi, 1]), float(coords[gi, 2])))
        ref_mol.AddConformer(conf, assignId=True)
        ref_mol_h = Chem.AddHs(ref_mol, addCoords=True)
    else:
        # Exact (3R) stereoisomer anchored on the (3S) glutarimide ring in the CRBN tri-Trp pocket!
        # First map (3S) template to get glutarimide coordinates cleanly
        s_mol = Chem.MolFromSmiles(TRI611_3S)
        mcs = rdFMCS.FindMCS(
            [s_mol, gm],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            timeout=10,
        )
        patt_mcs = Chem.MolFromSmarts(mcs.smartsString)
        m_s = s_mol.GetSubstructMatch(patt_mcs)
        m_g = gm.GetSubstructMatch(patt_mcs)
        s_conf = Chem.Conformer(s_mol.GetNumAtoms())
        for si, gi in zip(m_s, m_g):
            s_conf.SetAtomPosition(si, (float(coords[gi, 0]), float(coords[gi, 1]), float(coords[gi, 2])))
        s_mol.AddConformer(s_conf, assignId=True)

        # Match the 6-membered glutarimide ring (8 heavy atoms: O=C1CCC(N)C(=O)N1)
        glut_patt = Chem.MolFromSmarts("O=C1CCC([#6,#7])C(=O)N1")
        # Use exact glutarimide 8-atom ring + carbonyl O's
        glut_patt = Chem.MolFromSmarts("[#8]=[#6]1-[#6]-[#6]-[#6](-[#7])-[#6](=[#8])-[#7]-1")
        s_match = s_mol.GetSubstructMatch(glut_patt)
        r_mol_h = Chem.AddHs(ref_mol)
        r_match = r_mol_h.GetSubstructMatch(glut_patt)
        assert len(s_match) == len(r_match) >= 8, f"Glutarimide match failed: {len(s_match)} vs {len(r_match)}"

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.numThreads = 0
        cids = list(AllChem.EmbedMultipleConfs(r_mol_h, numConfs=60, params=params))
        assert len(cids) > 0, "ETKDGv3 conformer generation failed for (3R)"
        for cid in cids:
            AllChem.MMFFOptimizeMolecule(r_mol_h, confId=cid, maxIters=200)

        # Align each (3R) conformer onto the (3S) glutarimide ring in CRBN pocket and pick minimal clash
        atom_map = list(zip(r_match, s_match))
        best_cid, best_score = cids[0], 1e18
        heavy_r = [a.GetIdx() for a in r_mol_h.GetAtoms() if a.GetAtomicNum() > 1]
        for cid in cids:
            rdMolAlign.AlignMol(r_mol_h, s_mol, prbCid=cid, refCid=0, atomMap=atom_map)
            c = r_mol_h.GetConformer(cid)
            r_xyz = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z] for i in heavy_r])
            if prot_heavy_xyz is not None and len(prot_heavy_xyz) > 0:
                d2 = np.sum((r_xyz[:, None, :] - prot_heavy_xyz[None, :, :]) ** 2, axis=-1)
                dmin = np.sqrt(np.min(d2, axis=1))
                # Penalize clashes < 2.2 A strongly + prefer proximity to original (3S) ligand centroid
                clash_pen = float(np.sum(np.maximum(0.0, 2.3 - dmin) ** 2))
                cent_pen = 0.05 * float(np.linalg.norm(r_xyz.mean(0) - coords.mean(0)))
                score = clash_pen + cent_pen
            else:
                score = float(np.linalg.norm(r_xyz.mean(0) - coords.mean(0)))
            if score < best_score:
                best_score, best_cid = score, cid

        # Keep only best_cid conformer and verify exact (R) CIP stereocenter!
        ref_mol_h = Chem.Mol(r_mol_h)
        best_conf = Chem.Conformer(r_mol_h.GetConformer(best_cid))
        ref_mol_h.RemoveAllConformers()
        ref_mol_h.AddConformer(best_conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(ref_mol_h)
        chiral = Chem.FindMolChiralCenters(ref_mol_h, includeUnassigned=True)
        print(f"  [(3R) Swap] Aligned best of {len(cids)} ETKDGv3 conformers on glutarimide (score={best_score:.3f}, chiral={chiral})", flush=True)
        assert any(cfg == "R" for _, cfg in chiral), f"Expected (R) stereocenter, got {chiral}"

    off_mol = Molecule.from_rdkit(ref_mol_h, allow_undefined_stereo=False)
    charged = False
    for method in ("openff-gnn-am1bcc-0.1.0-rc.3.pt", "am1bcc"):
        try:
            off_mol.assign_partial_charges(partial_charge_method=method)
            charged = True
            print(f"  [Charges] Assigned ligand partial charges via {method}", flush=True)
            break
        except Exception as ex:
            print(f"  [Charges] {method} unavailable ({ex}), trying next...", flush=True)
    assert charged, "Failed to assign ligand partial charges!"
    return off_mol


def extract_bioemu_frame(xtc_path, top_path, frame_idx, out_pdb, smiles=None, swap_3r=False):
    top_atoms = L.parse_cif_atoms(str(top_path))
    traj = md.load(str(xtc_path), top=str(top_path))
    heavy_idx = [a.index for a in traj.topology.atoms if a.element.symbol != "H"]
    xyz_A = traj.xyz[frame_idx, heavy_idx, :] * 10.0

    zn_pts = [xyz_A[i] for i, a in enumerate(top_atoms) if a["resn"] == "ZN"]
    cym_res = set()
    for zpt in zn_pts:
        for i, a in enumerate(top_atoms):
            if a["resn"] == "CYS" and a["atom"] == "SG":
                if float(np.linalg.norm(xyz_A[i] - zpt)) <= 3.2:
                    cym_res.add((a["chain"], a["resi"]))

    lig_atoms, prot_xyz = [], []
    by_chain = {"B": [], "C": []}
    ion_chains = []
    for i, a in enumerate(top_atoms):
        x, y, z = float(xyz_A[i, 0]), float(xyz_A[i, 1]), float(xyz_A[i, 2])
        if a["chain"] == "L":
            lig_atoms.append(dict(a, x=x, y=y, z=z))
        elif a["chain"] in ("B", "C"):
            by_chain[a["chain"]].append(dict(a, x=x, y=y, z=z))
            prot_xyz.append([x, y, z])
        elif a["resn"] == "ZN":
            if a["chain"] not in by_chain:
                by_chain[a["chain"]] = []
                ion_chains.append(a["chain"])
            by_chain[a["chain"]].append(dict(a, x=x, y=y, z=z))

    with open(out_pdb, "w") as f:
        serial = 1
        for ch in ["B", "C"] + ion_chains:
            for a in by_chain[ch]:
                rec = "HETATM" if a["resn"] == "ZN" else "ATOM  "
                aname = a["atom"].ljust(4) if len(a["atom"]) == 4 else (" " + a["atom"]).ljust(4)
                f.write(
                    f"{rec}{serial:5d} {aname} {a['resn']:>3s} {ch:1s}{a['resi']:4d}    "
                    f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}  1.00  0.00          {a['elem']:>2s}\n"
                )
                serial += 1
            if by_chain[ch]:
                f.write("TER\n")
        f.write("END\n")

    off_mol = None
    if smiles and lig_atoms:
        off_mol = build_offmol_from_coords(
            lig_atoms, smiles,
            swap_enantiomer_on_glutarimide=swap_3r,
            prot_heavy_xyz=np.asarray(prot_xyz, dtype=float),
        )
    return cym_res, off_mol


def add_zn_tetrahedral_restraints(system, topology, cym_res, k_kj=2000.0, r0_nm=0.232):
    zn_idxs = [a.index for a in topology.atoms() if a.residue.name == "ZN"]
    sg_idxs = [a.index for a in topology.atoms() if (a.residue.chain.id, int(a.residue.id)) in cym_res and a.name == "SG"]
    if zn_idxs and sg_idxs:
        bf = mm.HarmonicBondForce()
        for zi in zn_idxs:
            for sgi in sg_idxs:
                bf.addBond(zi, sgi, r0_nm * unit.nanometer, k_kj * unit.kilojoule_per_mole / unit.nanometer ** 2)
        system.addForce(bf)


def add_mbondi2_gbsa_force(system, topology, salt_kappa_nm_inv: float = 0.0):
    """Attach OBC2 GBSA with mbondi2 radii/scales (salt_kappa_nm_inv=0.0 matches legacy; 1.275 = 0.15 M NaCl @ 300 K)."""
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    if salt_kappa_nm_inv == 0.0:
        gbsa = mm.GBSAOBCForce()
        gbsa.setSoluteDielectric(1.0)
        gbsa.setSolventDielectric(78.5)
        gbsa.setSurfaceAreaEnergy(2.25936 * unit.kilojoule_per_mole / unit.nanometer ** 2)
        for a in topology.atoms():
            q, _, _ = nb.getParticleParameters(a.index)
            el = a.element.symbol.upper() if a.element is not None else "C"
            gbsa.addParticle(q, RADII_MBONDI2.get(el, 0.170) * unit.nanometer, SCALE_MBONDI2.get(el, 0.72))
        system.addForce(gbsa)
    else:
        # Exact OBC2 GBSA with Debye-Hückel salt screening kappa via CustomGBForce
        gb = mm.CustomGBForce()
        gb.addPerParticleParameter("q")
        gb.addPerParticleParameter("or")
        gb.addPerParticleParameter("sr")
        gb.addGlobalParameter("eps_in", 1.0)
        gb.addGlobalParameter("eps_out", 78.5)
        gb.addGlobalParameter("kappa", salt_kappa_nm_inv)
        gb.addGlobalParameter("sa_coeff", 2.25936)  # kJ/mol/nm^2
        gb.addGlobalParameter("dielec_pref", -0.5 * 138.935456)
        gb.addComputedValue(
            "I",
            "step(r+sr2-or1)*0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r);"
            "U=r+sr2; L=max(or1, abs(r-sr2))",
            mm.CustomGBForce.ParticlePairNoExclusions,
        )
        gb.addComputedValue(
            "B",
            "1/(1/or-tanh(psi-0.8*psi^2+4.85*psi^3)/(or+0.009)); psi=I*or",
            mm.CustomGBForce.SingleParticle,
        )
        gb.addEnergyTerm(
            "sa_coeff*4*3.141592653589793*((or+0.009+0.14)^2)*((or+0.009)/B)^6 + dielec_pref*(1/eps_in - exp(-kappa*B)/eps_out)*q^2/B",
            mm.CustomGBForce.SingleParticle,
        )
        gb.addEnergyTerm(
            "2*dielec_pref*(1/eps_in - exp(-kappa*f)/eps_out)*q1*q2/f; f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))",
            mm.CustomGBForce.ParticlePairNoExclusions,
        )
        for a in topology.atoms():
            q, _, _ = nb.getParticleParameters(a.index)
            el = a.element.symbol.upper() if a.element is not None else "C"
            rad = RADII_MBONDI2.get(el, 0.170)
            sc = SCALE_MBONDI2.get(el, 0.72)
            orad = rad - 0.009
            gb.addParticle([q.value_in_unit(unit.elementary_charge), orad, orad * sc])
        system.addForce(gb)


def block_stats(vals, n_blocks=3):
    arr = np.asarray(vals, dtype=float)
    mid = max(1, len(arr) // 2)
    blocks = np.array_split(arr, n_blocks)
    bmeans = [float(np.mean(b)) for b in blocks if len(b) > 0]
    bsem = float(np.std(bmeans, ddof=1) / math.sqrt(len(bmeans))) if len(bmeans) > 1 else 0.0
    return {
        "mean": round(float(np.mean(arr)), 2),
        "h1": round(float(np.mean(arr[:mid])), 2),
        "h2": round(float(np.mean(arr[mid:])), 2),
        "block_means": [round(x, 2) for x in bmeans],
        "block_sem": round(bsem, 2),
    }


def zn_tetrahedral_angles_deg(traj, zn_index, sg_indices):
    xyz = traj.xyz * 10.0
    angles = []
    for fi in range(xyz.shape[0]):
        zpos = xyz[fi, zn_index]
        vecs = [xyz[fi, si] - zpos for si in sg_indices]
        vecs = [v / np.linalg.norm(v) for v in vecs]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                angles.append(math.degrees(math.acos(float(np.clip(np.dot(vecs[i], vecs[j]), -1.0, 1.0)))))
    arr = np.asarray(angles, dtype=float)
    return {
        "mean_deg": round(float(np.mean(arr)), 1),
        "std_deg": round(float(np.std(arr)), 1),
        "min_deg": round(float(np.min(arr)), 1),
        "max_deg": round(float(np.max(arr)), 1),
    }


def run_single_arm(arm_name, xtc_path, top_path, frame_idx, smiles, mutations, out_dir: Path,
                   prod_ns: float, seed: int, ref_9xzg, swap_3r: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        print(f"[Skip] {arm_name} already completed -> {summary_path}", flush=True)
        return json.load(open(summary_path))

    t0 = time.time()
    print(f"\n================ [OpenMM 4-GPU] {arm_name} | prod={prod_ns} ns | seed={seed} ================", flush=True)
    raw_pdb = out_dir / "input_prot.pdb"
    cym_res, off_mol = extract_bioemu_frame(xtc_path, top_path, frame_idx, raw_pdb, smiles=smiles, swap_3r=swap_3r)

    prot_pdb = out_dir / "input_prot_fixed.pdb"
    fixer = PDBFixer(filename=str(raw_pdb))
    if mutations:
        # Support both chain B (CRBN, UniProt offset 47) and chain C (ALK, UniProt offset 1093)
        by_ch = {"B": [], "C": []}
        for m in mutations:
            if ":" in m:
                ch, mstr = m.split(":", 1)
            else:
                ch, mstr = "C", m
            wt1, mut1 = mstr[0], mstr[-1]
            u_res = int(mstr[1:-1])
            offset = 47 if ch == "B" else 1093
            c_res = u_res - offset + 1
            by_ch[ch].append(f"{AA1TO3[wt1]}-{c_res}-{AA1TO3[mut1]}")
        for ch, mlist in by_ch.items():
            if mlist:
                print(f"  [Mutate] Chain {ch}: {mlist}", flush=True)
                fixer.applyMutations(mlist, ch)
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    with open(prot_pdb, "w") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)

    ff_exp = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    ff_vac = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    if off_mol is not None:
        smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_mol], forcefield="openff-2.2.0.offxml")
        ff_exp.registerTemplateGenerator(smirnoff.generator)
        ff_vac.registerTemplateGenerator(smirnoff.generator)

    pdb = app.PDBFile(str(prot_pdb))
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.addHydrogens(ff_exp, pH=7.4)
    hg_to_del = [a for a in mod.topology.atoms() if (a.residue.chain.id, int(a.residue.id)) in cym_res and a.name == "HG"]
    if hg_to_del:
        mod.delete(hg_to_del)
    if off_mol is not None:
        mod.add(off_mol.to_topology().to_openmm(), off_mol.conformers[0].to_openmm())

    # Proper SO(3) principal-axis alignment (det=+1)
    p_nm = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=float).copy()
    p_nm -= p_nm.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(p_nm, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1.0
    p_rot = p_nm @ vt.T
    mod.positions = [mm.Vec3(float(x), float(y), float(z)) for x, y, z in p_rot] * unit.nanometer

    dry_top = mod.topology
    dry_n_atoms = dry_top.getNumAtoms()
    dry_pdb = out_dir / "dry_complex.pdb"
    with open(dry_pdb, "w") as f:
        app.PDBFile.writeFile(dry_top, mod.positions, f, keepIds=True)

    dcd_path = out_dir / "prod_dry.dcd"
    mod.addSolvent(ff_exp, model="tip3p", boxShape="dodecahedron", padding=0.9 * unit.nanometer, ionicStrength=0.15 * unit.molar, neutralize=True)
    print(f"  [System] Solvated: {mod.topology.getNumAtoms()} total atoms ({dry_n_atoms} solute)", flush=True)

    system = ff_exp.createSystem(
        mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds, hydrogenMass=3.0 * unit.amu,
    )
    add_zn_tetrahedral_restraints(system, mod.topology, cym_res)

    restraint = mm.CustomExternalForce("k * periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addGlobalParameter("k", 500.0 * unit.kilojoule_per_mole / unit.nanometer ** 2)
    restraint.addPerParticleParameter("x0"); restraint.addPerParticleParameter("y0"); restraint.addPerParticleParameter("z0")
    pos_nm = mod.positions.value_in_unit(unit.nanometer)
    for a in mod.topology.atoms():
        if a.index < dry_n_atoms and a.element.symbol != "H":
            restraint.addParticle(a.index, [pos_nm[a.index][0], pos_nm[a.index][1], pos_nm[a.index][2]])
    system.addForce(restraint)

    integrator = mm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    integrator.setRandomNumberSeed(seed)
    plat = mm.Platform.getPlatformByName("CUDA")
    sim = app.Simulation(mod.topology, system, integrator, plat, {"Precision": "mixed"})
    sim.context.setPositions(mod.positions)

    sim.minimizeEnergy(maxIterations=2000)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, seed)
    sim.step(50000)   # 100 ps NVT
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    sim.context.reinitialize(preserveState=True)
    sim.context.setParameter("k", 100.0); sim.step(125000)  # 250 ps NPT
    sim.context.setParameter("k", 10.0);  sim.step(125000)  # 250 ps NPT

    sim.context.setParameter("k", 0.0)
    integrator.setStepSize(0.004 * unit.picosecond)
    total_steps = int(prod_ns * 1e6 / 4.0)
    save_interval = int(100.0 * 1000.0 / 4.0)  # every 100 ps
    sim.reporters.append(md.reporters.DCDReporter(str(dcd_path), save_interval, atomSubset=list(range(dry_n_atoms))))
    t_prod = time.time()
    sim.step(total_steps)
    dt_prod = time.time() - t_prod
    ns_per_day = prod_ns / (dt_prod / 86400.0)
    print(f"  [MD] Finished {prod_ns} ns in {dt_prod:.1f}s ({ns_per_day:.0f} ns/day)", flush=True)
    del sim, integrator, system

    # PBC unwrap anchored on CRBN
    traj_raw = md.load(str(dcd_path), top=str(dry_pdb))
    crbn_at = [a.index for a in traj_raw.topology.atoms if a.residue.chain.index == 0]
    ch_lists = [[a.index for a in ch.atoms] for ch in traj_raw.topology.chains]
    traj = traj_raw.image_molecules(
        inplace=False,
        anchor_molecules=[{traj_raw.topology.atom(i) for i in crbn_at}],
        other_molecules=[{traj_raw.topology.atom(i) for i in cl} for cl in ch_lists[1:]],
        make_whole=True,
    )
    chains = list(dry_top.chains())
    crbn_idx = [a.index for a in chains[0].atoms()]
    alk_idx = [a.index for a in chains[1].atoms()]
    zn_idx = [a.index for a in chains[2].atoms()] if len(chains) > 2 else []
    lig_idx = [a.index for a in chains[3].atoms()] if (off_mol is not None and len(chains) > 3) else []
    e3_glue_idx = sorted(crbn_idx + zn_idx + lig_idx)
    e3_only_idx = sorted(crbn_idx + zn_idx)
    pp_only_idx = sorted(crbn_idx + zn_idx + alk_idx)

    start_f = max(0, traj.n_frames // 4)
    stride = max(1, (traj.n_frames - start_f) // 30)
    eval_frames = list(range(start_f, traj.n_frames, stride))

    def eval_gbsa(salt_kappa):
        def make_gb_ctx(keep_idx):
            m = app.Modeller(dry_top, mod.positions[:dry_n_atoms])
            if keep_idx is not None:
                ks = set(keep_idx)
                m.delete([a for a in m.topology.atoms() if a.index not in ks])
            s = ff_vac.createSystem(m.topology, nonbondedMethod=app.NoCutoff, constraints=None)
            add_mbondi2_gbsa_force(s, m.topology, salt_kappa_nm_inv=salt_kappa)
            integ = mm.VerletIntegrator(0.001 * unit.picoseconds)
            return mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA")), integ

        c_all, i1 = make_gb_ctx(None)
        c_e3g, i2 = make_gb_ctx(e3_glue_idx)
        c_alk, i3 = make_gb_ctx(alk_idx)
        c_pp, i4 = make_gb_ctx(pp_only_idx) if lig_idx else (None, None)
        c_e3o, i5 = make_gb_ctx(e3_only_idx) if lig_idx else (None, None)

        dgt_s, dgp_s, dgb_s = [], [], []
        for fi in eval_frames:
            xyz = traj.xyz[fi]
            c_all.setPositions(xyz)
            e_all = c_all.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
            c_e3g.setPositions(xyz[e3_glue_idx])
            e_e3g = c_e3g.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
            c_alk.setPositions(xyz[alk_idx])
            e_alk = c_alk.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
            dgt = e_all - e_e3g - e_alk
            dgt_s.append(round(dgt, 3))
            if lig_idx:
                c_pp.setPositions(xyz[pp_only_idx])
                e_pp = c_pp.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
                c_e3o.setPositions(xyz[e3_only_idx])
                e_e3o = c_e3o.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
                dgp = e_pp - e_e3o - e_alk
                dgp_s.append(round(dgp, 3))
                dgb_s.append(round(dgt - dgp, 3))
            else:
                dgp_s.append(round(dgt, 3))
                dgb_s.append(0.0)
        del c_all, c_e3g, c_alk, c_pp, c_e3o, i1, i2, i3, i4, i5
        return dgt_s, dgp_s, dgb_s

    dg_tern, dg_pp, dg_bridge = eval_gbsa(0.0)
    dg_tern_salt, dg_pp_salt, dg_bridge_salt = eval_gbsa(1.275)  # 0.15 M NaCl @ 300 K!

    # Drift, Zn QC (distance + tetrahedral angles), DockQ(end)
    crbn_ca = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and a.name == "CA"]
    alk_ca = [a.index for a in traj.topology.atoms if a.residue.chain.index == 1 and a.name == "CA" and a.residue.resSeq >= 113]
    t_al = traj.superpose(traj, frame=0, atom_indices=crbn_ca)
    drifts_A = np.sqrt(np.mean(np.sum((t_al.xyz[:, alk_ca, :] - t_al.xyz[0:1, alk_ca, :]) ** 2, axis=-1), axis=-1)) * 10.0

    zn_atoms = [a.index for a in traj.topology.atoms if a.residue.name == "ZN"]
    sg_atoms = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and ("B", a.residue.resSeq) in cym_res and a.name == "SG"]
    zn_max_A = round(float(np.max(md.compute_distances(traj, [(zn_atoms[0], s) for s in sg_atoms])) * 10.0), 2) if (zn_atoms and sg_atoms) else None
    zn_angles = zn_tetrahedral_angles_deg(traj, zn_atoms[0], sg_atoms) if (zn_atoms and len(sg_atoms) == 4) else None

    dry_heavy = [a for a in traj.topology.atoms if a.element.symbol != "H"]
    end_dqs = []
    for fi in range(max(0, traj.n_frames - 5), traj.n_frames):
        f_atoms = []
        for a in dry_heavy:
            ch = ["B", "C", "Z", "L"][a.residue.chain.index]
            pt = traj.xyz[fi, a.index] * 10.0
            f_atoms.append({
                "rec": "HETATM" if ch in ("Z", "L") else "ATOM",
                "chain": ch, "resn": a.residue.name, "resi": a.residue.resSeq,
                "atom": a.name, "elem": a.element.symbol.upper(),
                "x": float(pt[0]), "y": float(pt[1]), "z": float(pt[2]),
            })
        m9 = S.score_single_structure(f_atoms, ref_9xzg, crbn_start=47, kinase_start=1093, is_alk=("Y1385" not in "".join(mutations)))
        end_dqs.append(m9["DockQ"])

    def pair_occupancy(sel1, sel2, cutoff_nm=0.40):
        if not sel1 or not sel2:
            return None
        d = md.compute_distances(traj[start_f:], [(i, j) for i in sel1 for j in sel2])
        return round(float(np.mean(np.min(d, axis=1) <= cutoff_nm)), 3)

    idx_D149 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and a.residue.resSeq == 103 and a.name in ("OD1", "OD2")]
    idx_H353 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and a.residue.resSeq == 307 and a.name in ("ND1", "NE2")]
    idx_E377 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and a.residue.resSeq == 331 and a.name in ("OE1", "OE2")]
    idx_R1382 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 1 and a.residue.resSeq == 290 and a.name in ("NH1", "NH2", "NE")]
    idx_Y1385 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 1 and a.residue.resSeq == 293 and a.name in ("OH", "CZ", "CE1", "CE2")]
    idx_D1389 = [a.index for a in traj.topology.atoms if a.residue.chain.index == 1 and a.residue.resSeq == 297 and a.name in ("OD1", "OD2")]
    idx_lig_h = [a.index for a in traj.topology.atoms if a.residue.chain.index == 3 and a.element.symbol != "H"]

    bs_t = block_stats(dg_tern)
    bs_ts = block_stats(dg_tern_salt)
    bs_b = block_stats(dg_bridge)
    bs_bs = block_stats(dg_bridge_salt)

    res = {
        "arm_name": arm_name, "mutations": mutations, "swap_3r": swap_3r,
        "prod_ns": prod_ns, "seed": seed, "ns_per_day": round(ns_per_day, 1),
        "n_eval_frames": len(eval_frames),
        "dG_ternary_kcal_mean": bs_t["mean"],
        "dG_ternary_block_sem": bs_t["block_sem"],
        "dG_first_half_kcal": bs_t["h1"],
        "dG_second_half_kcal": bs_t["h2"],
        "dG_pp_kcal_mean": round(float(np.mean(dg_pp)), 2),
        "dG_glue_bridge_kcal_mean": bs_b["mean"],
        "dG_glue_bridge_block_sem": bs_b["block_sem"],
        # 0.15 M salt-screened GBSA (Debye-Hückel kappa=1.275 nm^-1)
        "dG_ternary_015M_mean": bs_ts["mean"],
        "dG_ternary_015M_block_sem": bs_ts["block_sem"],
        "dG_pp_015M_mean": round(float(np.mean(dg_pp_salt)), 2),
        "dG_bridge_015M_mean": bs_bs["mean"],
        # Full time series for convergence figures
        "dG_ternary_series": dg_tern,
        "dG_ternary_015M_series": dg_tern_salt,
        "dG_bridge_series": dg_bridge,
        # Contacts & geometry
        "occ_R1382_D149_4A": pair_occupancy(idx_R1382, idx_D149, 0.40),
        "occ_D1389_H353_4A": pair_occupancy(idx_D1389, idx_H353, 0.40),
        "occ_Y1385_E377_4A": pair_occupancy(idx_Y1385, idx_E377, 0.40),
        "occ_Y1385_TRI611_4A": pair_occupancy(idx_Y1385, idx_lig_h, 0.40),
        "drift_last25pct_A": round(float(np.mean(drifts_A[start_f:])), 2),
        "drift_max_A": round(float(np.max(drifts_A)), 2),
        "zn_sg_max_A": zn_max_A,
        "zn_tetrahedral_angles": zn_angles,
        "end_9XZG_DockQ_mean": round(float(np.mean(end_dqs)), 3),
        "wall_s": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(res, indent=2))
    print(
        f"  [DONE] {arm_name:34s} | dG0={res['dG_ternary_kcal_mean']:+6.1f} (br={res['dG_glue_bridge_kcal_mean']:+5.1f}) | "
        f"dG0.15M={res['dG_ternary_015M_mean']:+6.1f} (br={res['dG_bridge_015M_mean']:+5.1f}) | "
        f"DockQ={res['end_9XZG_DockQ_mean']:.3f} | ZnAng={zn_angles['mean_deg'] if zn_angles else 'NA'}deg",
        flush=True,
    )
    return res


def build_jobs(phase: str):
    inp = Path("/workspace/alk_glue/inputs")
    wt_xtc = str(inp / "C01_WT_TRI611_3S_deep/samples.xtc")
    wt_top = str(inp / "C01_WT_TRI611_3S_deep/topology.cif")

    jobs = []
    if phase in ("p1", "all"):
        # 1. Act 1 close: WT rep3 + apples-to-apples (3R) directly from 0.776 frame (n=3 x 8 ns)
        jobs.append(("SAR01_WT_TRI611_3S_rep3", wt_xtc, wt_top, 4, TRI611_3S, [], 8.0, 342, False))
        for ri, sd in enumerate([142, 242, 342], 1):
            jobs.append((f"SAR03b_WT_TRI611_3R_from0776_rep{ri}", wt_xtc, wt_top, 4, TRI611_3R, [], 8.0, sd, True))

        # 2. Act 2 ALK Clinical: +2 reps x 4 ns (seeds 242, 342) on ALL 8 existing variants -> n=3 across ALL Table 5!
        for tag, mut in [
            ("CLIN05_Y1385H", "C:Y1385H"), ("CLIN01_R1360Q", "C:R1360Q"),
            ("CLIN08_P1390L", "C:P1390L"), ("CLIN03_Y1385C", "C:Y1385C"),
            ("CLIN06_Y1385S", "C:Y1385S"), ("CLIN04_Y1385F", "C:Y1385F"),
            ("CLIN02_R1360W", "C:R1360W"), ("CLIN07_D1389N", "C:D1389N"),
        ]:
            for ri, sd in [(2, 242), (3, 342)]:
                jobs.append((f"{tag}_rep{ri}", wt_xtc, wt_top, 4, TRI611_3S, [mut], 4.0, sd, False))

        # 3. Act 2 ALK Missing Anchor: R1382G (charge-loss) & R1382K (conservative), n=3 x 4 ns each!
        for tag, mut in [("CLIN09_R1382G", "C:R1382G"), ("CLIN10_R1382K", "C:R1382K")]:
            for ri, sd in enumerate([142, 242, 342], 1):
                jobs.append((f"{tag}_rep{ri}", wt_xtc, wt_top, 4, TRI611_3S, [mut], 4.0, sd, False))

        # 4. Act 2 CRBN-Side E3 Interface Escape Panel (n=3 x 4 ns each): Lon D149N, Lon F102S, TBD E377K!
        for tag, mut in [("CRBN01_D149N", "B:D149N"), ("CRBN02_F102S", "B:F102S"), ("CRBN03_E377K", "B:E377K")]:
            for ri, sd in enumerate([142, 242, 342], 1):
                jobs.append((f"{tag}_rep{ri}", wt_xtc, wt_top, 4, TRI611_3S, [mut], 4.0, sd, False))

    if phase in ("p2", "all"):
        # Complete n=3 x 8 ns for remaining Act 1 SAR controls (NoGlue, Y1385A, R1382A, D1389A)
        for tag, smi, muts in [
            ("SAR02_WT_NoGlue",  None,      []),
            ("SAR04_ALK_Y1385A", TRI611_3S, ["C:Y1385A"]),
            ("SAR05_ALK_R1382A", TRI611_3S, ["C:R1382A"]),
            ("SAR06_ALK_D1389A", TRI611_3S, ["C:D1389A"]),
        ]:
            for ri, sd in [(2, 242), (3, 342)]:
                jobs.append((f"{tag}_rep{ri}", wt_xtc, wt_top, 4, smi, muts, 8.0, sd, False))

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["p1", "p2", "all"], default="all")
    ap.add_argument("--shard", default="0/4")
    ap.add_argument("--out-dir", default="/workspace/alk_glue/physics/sprint_4gpu")
    args = ap.parse_args()

    s_idx, s_tot = (int(x) for x in args.shard.split("/"))
    all_jobs = build_jobs(args.phase)
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    tot_ns = sum(j[6] for j in my_jobs)
    print(f"[4-GPU Sprint] phase={args.phase} shard={s_idx}/{s_tot} -> {len(my_jobs)}/{len(all_jobs)} jobs ({tot_ns:.0f} ns)", flush=True)

    ref_9xzg = S.load_reference("/workspace/alk_glue/structures/9XZG.cif", "/workspace/alk_glue/structures/4cli.cif")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    for arm, xtc, top, fi, smi, muts, pns, sd, sw3r in my_jobs:
        r = run_single_arm(arm, xtc, top, fi, smi, muts, out_root / arm, pns, sd, ref_9xzg, swap_3r=sw3r)
        results.append(r)
        (out_root / f"results_{args.phase}_shard{s_idx}of{s_tot}.json").write_text(json.dumps(results, indent=2))
    print(f"[4-GPU Sprint] Shard {s_idx}/{s_tot} FINISHED ({len(results)} jobs)!", flush=True)


if __name__ == "__main__":
    main()
