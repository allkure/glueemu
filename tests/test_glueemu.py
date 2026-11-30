"""Comprehensive invariant and reproducibility test suite for the `glueemu` package."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from glueemu import constants
from glueemu.analysis import default_data_dir, load_master_data, load_tables, verify_headline_statistics
from glueemu.clinical import (
    ALK_ATP_TKI_RESISTANCE_RESIS,
    classify_clinical_variant,
    enumerate_1nt_missense,
)
from glueemu.fps import generate_patches_from_file
from glueemu.physics import (
    assign_zinc_ions_to_chains,
    decompose_ternary_energies,
    principal_axis_so3_rotation,
)
from glueemu.plotting import export_all_figures
from glueemu.structures import (
    compute_interchain_contacts,
    contact_precision_recall,
    group_chains_by_residue,
    kabsch_align,
    parse_cif_atoms,
    parse_pdb_atoms,
)

DATA_DIR = default_data_dir()


def test_headline_statistics_invariants():
    stats = verify_headline_statistics(DATA_DIR)
    assert stats["n_complexes"] == 10
    assert stats["bioemu_fps_acceptable"] == 9
    assert stats["bioemu_fps_medium"] == 8
    assert stats["boltz2_blind_medium"] == 2
    assert stats["boltz2_steered_medium"] == 3
    assert stats["wilcoxon_p_targets_vs_blind_boltz"] < 0.025
    assert stats["wilcoxon_p_targets_vs_steered_boltz"] < 0.05
    assert stats["nc4_bioemu_hits_descriptive"] == "52/95"
    assert stats["nc4_boltz2_steered_hits_descriptive"] == "2/40"
    assert stats["blind_patch_rank1_by_dG_bridge"] == "3/3"
    assert stats["blind_pre_md_seeds_acceptable"] == "3/3"
    assert stats["zn_sensitivity_10dw_dG_tern_shift_kcal"] > 200.0
    assert stats["zn_sensitivity_10dw_dG_bridge_shift_kcal"] < 1.0
    assert stats["gate_b_selector_status"] == "FAILED_NULL_CONTROL"


def test_tables_load_and_zero_autocorrelated_md_pvalues():
    tables = load_tables(DATA_DIR)
    assert len(tables["Table1_pillar1"]) == 10
    assert len(tables["Table_end_to_end_blind"]) == 3
    assert len(tables["Table2_pillar2a"]) == 12
    assert len(tables["Table3_pillar2b"]) == 8
    assert len(tables["Table4_pillar3"]) == 15
    assert len(tables["TableS1_gate_b"]) == 5
    assert len(tables["TableS2_kinome_3d"]) == 11

    # Single-trajectory autocorrelated MD z-test p-value columns must not exist;
    # replicate-level Welch t-tests and 0.15 M salt columns must be present!
    for tbl_key in ("Table3_pillar2b", "Table4_pillar3"):
        cols = set(tables[tbl_key].columns)
        assert not any(c.startswith("p_vs_") or "_p_vs_" in c or c.endswith("_z") for c in cols), f"Stale z-test column in {tbl_key}: {cols}"
        assert {"dG_tern_sem", "welch_t", "welch_p", "dG_015M_kcal", "pct_pp_neo_interface"}.issubset(cols)


def test_n3_replicates_neo_interface_and_salt_invariants():
    master = load_master_data(DATA_DIR)
    st = master["summary_stats"]
    assert st["sprint_4gpu_n_trajectories"] == 49
    assert st["salt_0M_vs_015M_pearson_r"] > 0.95
    assert st["salt_0M_vs_015M_spearman_rho"] > 0.90
    assert 108.5 <= st["zn_tetrahedral_49traj_mean_deg"] <= 110.5

    by_mut = {r["mutation"]: r for r in master["table4_pillar3"]}
    # All 5 Tier-1 escape liabilities: n=3, Welch p < 0.025, >80% neo-interface PP!
    for m in ("ALK R1382G", "CRBN D149N", "ALK R1382K", "ALK Y1385H", "ALK R1360Q"):
        r = by_mut[m]
        assert r["n_reps"] == 3
        assert r["ddG_vs_WT3S_mean"] >= 9.0
        assert r["welch_p"] < 0.025
        assert r["pct_pp_neo_interface"] >= 80.0

    # Orthogonal ATP-site TKI control ALK G1202R and ALK D1389N remain WT-like / sensitive
    for m in ("ALK G1202R", "ALK D1389N"):
        r = by_mut[m]
        assert r["n_reps"] == 3
        assert abs(r["ddG_vs_WT3S_mean"]) < 1.5
        assert r["welch_p"] > 0.50


def test_table1_single_frame_and_posebusters_consistency():
    master = load_master_data(DATA_DIR)
    audit = json.loads((DATA_DIR / "exact_single_frame_audit.json").read_text())
    t1_by_pdb = {r["pdb"]: r for r in master["table1_pillar1"]}

    # Every row in Table 1 must match the exact single-frame audit JSON (zero composite frames)
    for pdb, rec in audit["pillar1_exact_best_frame"].items():
        row = t1_by_pdb[pdb]
        assert row["fps_bioemu2_max_DockQ"] == rec["DockQ"]
        assert row["fps_bioemu2_lig_rmsd_A"] == rec["lig_rmsd_A"]
        assert row["fps_bioemu2_lig_centroid_A"] == rec["lig_centroid_A"]
        expected_pb = f"{rec['posebusters']['n_pass']}/{rec['posebusters']['n_total']}"
        assert row["posebusters"].startswith(expected_pb)
        # Blind BioEmu-2 column must be present for all 10 complexes (anti-memorization audit)
        assert row["blind_bioemu2_max_DockQ"] is not None

    # 9XZG exact frame C01 fr4: lig_RMSD = 2.15 A (NOT ensemble lig_min 0.58 A), PoseBusters 22/22
    assert t1_by_pdb["9XZG"]["fps_bioemu2_lig_rmsd_A"] == 2.15
    assert t1_by_pdb["9XZG"]["posebusters"] == "22/22"
    # 9GGN passes chemical geometry (22/22) but fails pocket anchoring (centroid > 16 A)
    assert t1_by_pdb["9GGN"]["fps_bioemu2_lig_centroid_A"] > 15.0
    assert t1_by_pdb["9GGN"]["posebusters"].startswith("22/22")


def test_end_to_end_blind_pipeline_and_rigid_baseline():
    master = load_master_data(DATA_DIR)
    blind = master["table_end_to_end_blind"]
    assert len(blind) == 3
    for r in blind:
        assert r["pre_md_seed_DockQ"] >= constants.DOCKQ_ACCEPTABLE
        assert r["pre_md_seed_posebusters"] == "22/22"
        assert r["blind_patch_deep20_med_DockQ"] >= constants.DOCKQ_ACCEPTABLE

    # Restrained rigid-body docking baseline must achieve 0% CAPRI Medium across all tested arms
    rb = master["rigid_body_baseline"]
    assert len(rb) == 4
    for arm, stats_rb in rb.items():
        assert stats_rb["n_ge_0.49_in_clash_free"] == 0, f"Unexpected Medium hit in rigid baseline {arm}"


def test_kinome_3d_audit_distinguishes_open_vs_clash():
    master = load_master_data(DATA_DIR)
    by_k = {r["kinase"]: r for r in master["kinome_3d"]}
    assert by_k["LTK"]["verdict"] == "3D_OPEN_COMPATIBLE"
    # Four zero-clash kinases must NOT be mislabeled as clashes
    for k in ("EGFR", "ERBB4", "NTRK1", "RET"):
        assert by_k[k]["n_bb_clashes_2.5A"] == 0
        assert by_k[k]["verdict"] == "STERICALLY_OPEN_MOTIF_INCOMPATIBLE"
    for k in ("IGF1R", "INSR", "KIT", "MAP3K7", "PDGFRB", "ROS1"):
        assert by_k[k]["n_bb_clashes_2.5A"] > 0
        assert by_k[k]["verdict"] == "STERIC_CLASH"


def test_apo_y1385_equilibrium_and_tki_controls():
    master = load_master_data(DATA_DIR)
    eq = master["binary_equilibrium_y1385"]
    assert eq["B01_ALK_WT_apo"]["n_frames"] == 100
    assert eq["B01_ALK_WT_apo"]["y1385_flipped_k"] == 2
    for arm in ("B02_ALK_WT_lorlatinib", "B03_ALK_WT_neladalkib", "B04_ALK_WT_alectinib"):
        assert eq[arm]["n_frames"] == 100
        assert eq[arm]["y1385_flipped_rate"] <= 0.02


def test_zero_oracle_fps_on_alk_monomer():
    pdb = DATA_DIR / "structures/9xzg_bioemu_0776.pdb"
    patches = generate_patches_from_file(pdb, target_chain="C", cover_radius_a=constants.FPS_COVER_RADIUS_A)
    assert 4 <= len(patches) <= 20
    assert any(1375 <= p.center_resi <= 1395 for p in patches)
    coords = np.vstack([p.center_xyz for p in patches])
    dmat = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    np.fill_diagonal(dmat, np.inf)
    assert float(np.min(dmat)) > constants.FPS_COVER_RADIUS_A * 0.99


def test_9xzg_interchain_contact_recovery_vs_boltz2():
    sdir = DATA_DIR / "structures"
    cryo = group_chains_by_residue(parse_pdb_atoms(sdir / "9xzg_cryoem.pdb"))
    bio = group_chains_by_residue(parse_pdb_atoms(sdir / "9xzg_bioemu_0776.pdb"))
    boltz_blind = group_chains_by_residue(
        parse_cif_atoms(sdir / "9xzg_boltz2_blind.cif"), e3_offset=46, target_offset=1092
    )
    ppi_cryo, gl_cryo = compute_interchain_contacts(*cryo, cutoff_a=constants.CONTACT_MAP_CUTOFF_A)
    ppi_bio, gl_bio = compute_interchain_contacts(*bio, cutoff_a=constants.CONTACT_MAP_CUTOFF_A)
    ppi_b2, _ = compute_interchain_contacts(*boltz_blind, cutoff_a=constants.CONTACT_MAP_CUTOFF_A)

    ref_pairs = [(a, c) for a, c, _ in ppi_cryo]
    bio_pr = contact_precision_recall([(a, c) for a, c, _ in ppi_bio], ref_pairs)
    b2_pr = contact_precision_recall([(a, c) for a, c, _ in ppi_b2], ref_pairs)

    assert bio_pr["n_ref"] == 37
    assert bio_pr["n_tp"] == 25
    assert bio_pr["precision"] > 0.95
    assert b2_pr["n_tp"] == 0
    assert {a for a, _ in gl_bio}.issubset({a for a, _ in gl_cryo})


def test_kabsch_and_so3_preserve_chirality():
    rng = np.random.default_rng(42)
    pts = rng.normal(size=(50, 3)) * 5.0
    rot = principal_axis_so3_rotation(pts)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6)
    target = pts @ rot.T + np.array([10.0, -3.0, 2.5])
    r_est, t_est, rmsd = kabsch_align(pts, target)
    assert np.isclose(np.linalg.det(r_est), 1.0, atol=1e-6)
    assert rmsd < 1e-6


def test_physics_zinc_assignment_and_bridge_decomposition():
    e3_xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tg_xyz = np.array([[20.0, 0.0, 0.0], [21.0, 0.0, 0.0]])
    zn_xyz = np.array([[0.5, 1.8, 0.0], [20.5, 1.9, 0.0], [21.2, -1.5, 0.0]])
    e3_zn, tg_zn = assign_zinc_ions_to_chains(zn_xyz, e3_xyz, tg_xyz)
    assert e3_zn == [0]
    assert tg_zn == [1, 2]

    summary = decompose_ternary_energies(
        e_complex=np.array([-140.0, -142.0, -138.0]),
        e_e3_lig=np.array([-60.0, -61.0, -59.0]),
        e_target=np.array([-40.0, -40.0, -40.0]),
        e_e3_target_nolig=np.array([-116.0, -118.0, -114.0]),
        e_e3_only=np.array([-50.0, -51.0, -49.0]),
    )
    assert summary.check_additive_identity()
    assert summary.dG_ternary_mean == -40.0
    assert summary.dG_pp_mean == -26.0
    assert summary.dG_bridge_mean == -14.0


def test_clinical_alk_1nt_atlas_invariants():
    variants = enumerate_1nt_missense()
    mut_names = {v.mutation for v in variants}
    assert len(variants) == 103
    assert all(v.resi not in ALK_ATP_TKI_RESISTANCE_RESIS for v in variants)
    for unreachable in ("Y1385A", "R1382A", "R1360A"):
        assert unreachable not in mut_names
    by_mut = {v.mutation for v in variants}
    by_map = {v.mutation: v for v in variants}
    assert by_map["R1360Q"].is_cpg_hotspot
    assert by_map["R1360W"].is_cpg_hotspot
    assert by_map["P1390L"].is_cpg_hotspot
    assert classify_clinical_variant(9.43, 1.26) == "Tier-1 Escape"
    assert classify_clinical_variant(-3.07, 3.33) == "Bridge-Loss Watch"
    assert classify_clinical_variant(0.65, 0.71) == "Predicted Tolerated"


def test_figure_generation_end_to_end(tmp_path: Path):
    written = export_all_figures(tmp_path, data_dir=DATA_DIR, formats=("png",))
    assert len(written) == 6
    for p in written:
        assert p.exists() and p.stat().st_size > 10_000
