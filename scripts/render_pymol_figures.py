#!/usr/bin/env python3
"""
Studio-grade PyMOL raytracer for GlueEmu ternary complexes:
  1. render1_9xzg_adaptyv_clay.png  — Pure white Adaptyv/Lacuna ambient-occlusion clay CRBN + ALK + vivid coral TRI-611
  2. render2_9xzg_dark_editorial.png — Matte dark-mode editorial close-up (ibrutinib·BTK style) of ALK Y1385 / R1382–D149 / clinical hotspots
  3. render3a_10dw_pythia_navy.png  — Deep studio slate-navy frosted-surface 10DW (CRBN–KAT2A, DockQ=0.541)
  4. render3b_9nfr_pythia_navy.png  — Deep studio slate-navy frosted-surface 9NFR (CRBN–VAV1 SH3, DockQ=0.501)
"""
import os
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PDB_DIR = ROOT / "data/structures"
OUT_DIR = ROOT / "output_figures/renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PYMOL = os.environ.get("PYMOL_BIN", "pymol")


def fix_9nfr_tbd_align():
    """Re-align 9nfr_bioemu_0501.pdb onto 9nfr_xray.pdb strictly on CRBN TBD (318-425)."""
    def read_ca(path, ch, lo, hi):
        d = {}
        for line in open(path):
            if line.startswith("ATOM") and line[21] == ch and line[12:16].strip() == "CA":
                ri = int(line[22:26])
                if lo <= ri <= hi:
                    d[ri] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        return d

    ref_ca = read_ca(PDB_DIR / "9nfr_xray.pdb", "B", 318, 425)
    prd_ca = read_ca(PDB_DIR / "9nfr_bioemu_0501.pdb", "B", 318, 425)
    common = sorted(set(ref_ca) & set(prd_ca))
    P = np.array([prd_ca[r] for r in common])
    Q = np.array([ref_ca[r] for r in common])
    cp, cq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cq - cp @ R.T
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    out_lines = []
    for line in open(PDB_DIR / "9nfr_bioemu_0501.pdb"):
        if line.startswith(("ATOM", "HETATM")):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) @ R.T + t
            out_lines.append(f"{line[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}")
        else:
            out_lines.append(line)
    (PDB_DIR / "9nfr_bioemu_0501_tbd.pdb").write_text("".join(out_lines))
    print(f"9NFR TBD-aligned RMSD = {rmsd:.2f} A ({len(common)} residues)")


def run_pml(script_name, pml_text):
    pml_path = OUT_DIR / script_name
    pml_path.write_text(pml_text)
    print(f"Running PyMOL raytrace: {script_name}...", flush=True)
    res = subprocess.run([PYMOL, "-cq", str(pml_path)], capture_output=True, text=True)
    if res.returncode != 0:
        print("STDERR:", res.stderr[-1000:])
        raise RuntimeError(f"PyMOL failed on {script_name}")
    print(f"  Done: {script_name}", flush=True)


def main():
    fix_9nfr_tbd_align()

    # =========================================================================
    # RENDER 1: Adaptyv / Lacuna Porcelain Clay-AO Hero Trimer (9XZG 0.776)
    # =========================================================================
    pml1 = f"""
reinitialize
load {PDB_DIR}/9xzg_cryoem.pdb, cryoem
load {PDB_DIR}/9xzg_bioemu_0776.pdb, bioemu

# Studio pure-white lighting & smooth ambient-occlusion clay look
bg_color white
set ray_opaque_background, on
set antialias, 2
set ray_trace_mode, 0
set ray_shadows, 1
set ray_shadow_decay_factor, 0.25
set ray_shadow_decay_range, 4.0
set ambient, 0.36
set direct, 0.55
set reflect, 0.30
set spec_reflect, 0.10
set spec_power, 60
set ambient_occlusion_mode, 1
set ambient_occlusion_scale, 26.0
set ambient_occlusion_smooth, 10
set surface_quality, 2
set surface_solvent, 0
set solvent_radius, 1.4
set cartoon_smooth_loops, 1
set cartoon_fancy_helices, 1
set cartoon_highlight_color, white
set depth_cue, 0
set orthoscopic, on

# Custom palette
set_color clay_white,  [0.93, 0.94, 0.96]
set_color ice_blue,    [0.78, 0.88, 0.96]
set_color cobalt_alk,  [0.05, 0.43, 0.72]
set_color degron_teal, [0.00, 0.62, 0.45]
set_color cryoem_gray, [0.35, 0.40, 0.46]
set_color lacuna_red,  [0.86, 0.20, 0.14]
set_color glue_o,      [0.98, 0.45, 0.25]
set_color glue_n,      [0.95, 0.82, 0.25]
set_color zn_gold,     [0.85, 0.68, 0.22]

hide everything

# 1. CRBN as sculpted Adaptyv/Lacuna porcelain-clay molecular surface
create crbn_surf, bioemu and chain B
show surface, crbn_surf
color clay_white, crbn_surf

# 2. BioEmu-2 ALK kinase domain: crisp cobalt cartoon + frosted glacier-ice surface
create alk_bio, bioemu and chain C
show cartoon, alk_bio
color cobalt_alk, alk_bio
color degron_teal, alk_bio and resi 1376-1392
create alk_shell, bioemu and chain C
show surface, alk_shell
color ice_blue, alk_shell
set transparency, 0.72, alk_shell

# 3. Experimental Cryo-EM 9XZG ALK overlaid as sleek ghost-slate ribbon
create alk_exp, cryoem and chain C
show cartoon, alk_exp
color cryoem_gray, alk_exp
set cartoon_transparency, 0.48, alk_exp
set cartoon_tube_radius, 0.22, alk_exp

# 4. TRI-611 molecular glue glowing in Lacuna vermilion-coral spheres+sticks
create glue_bio, bioemu and chain L
show spheres, glue_bio
set sphere_scale, 0.48, glue_bio
show sticks, glue_bio
set stick_radius, 0.24, glue_bio
color lacuna_red, glue_bio
color glue_o, glue_bio and elem O
color glue_n, glue_bio and elem N

# Highlight flipped Y1385 sidechain in emerald sticking right onto TRI-611!
show sticks, alk_bio and resi 1385 and not name N+C+O
color degron_teal, alk_bio and resi 1385
set stick_radius, 0.20, alk_bio and resi 1385

# Frame cleanly centered on ternary complex, rotated to showcase the glue sandwich cavity
orient (crbn_surf or alk_bio)
turn y, 38
turn x, -14
turn z, -8
zoom (crbn_surf or alk_bio), 2.5

ray 2000, 1600
png {OUT_DIR}/render1_9xzg_adaptyv_clay.png, dpi=300
"""
    run_pml("render1_9xzg_adaptyv_clay.pml", pml1)

    # =========================================================================
    # RENDER 2: Dark-Mode Editorial Interface Close-Up (ibrutinib·BTK style!)
    # =========================================================================
    pml2 = f"""
reinitialize
load {PDB_DIR}/9xzg_cryoem.pdb, cryoem
load {PDB_DIR}/9xzg_bioemu_0776.pdb, bioemu

# Matte charcoal-black editorial look with smooth depth fog
set_color bg_dark, [0.063, 0.071, 0.086]
bg_color bg_dark
set ray_opaque_background, on
set antialias, 2
set ray_trace_mode, 0
set ray_shadows, 1
set ray_shadow_decay_factor, 0.2
set ambient, 0.34
set direct, 0.62
set reflect, 0.35
set spec_reflect, 0.28
set spec_power, 80
set depth_cue, 1
set fog, 1.0
set fog_start, 0.32
set orthoscopic, off
set field_of_view, 32

set cartoon_smooth_loops, 1
set cartoon_tube_radius, 0.24
set cartoon_loop_radius, 0.24
set cartoon_oval_width, 0.24
set cartoon_oval_length, 0.65
set stick_ball, on
set stick_ball_ratio, 1.55
set stick_radius, 0.14

# Editorial luminous dark-mode palette (inspired by ibrutinib·BTK ref)
set_color tube_crbn,   [0.52, 0.56, 0.62]
set_color pocket_cyan, [0.30, 0.66, 0.78]
set_color tube_alk,    [0.36, 0.39, 0.45]
set_color helix_rose,  [0.78, 0.52, 0.72]
set_color mint_glow,   [0.42, 0.90, 0.80]
set_color mint_n,      [0.44, 0.68, 0.98]
set_color mint_o,      [0.98, 0.48, 0.55]
set_color y1385_em,    [0.24, 0.88, 0.64]
set_color salt_sky,    [0.58, 0.78, 0.98]
set_color hot_amber,   [0.96, 0.58, 0.24]
set_color ghost_cryo,  [0.82, 0.86, 0.90]
set_color dash_gold,   [0.95, 0.82, 0.45]

hide everything

# Sleek thin ribbons for CRBN & ALK
create crbn_b, bioemu and chain B
create alk_b,  bioemu and chain C
cartoon tube, crbn_b
cartoon tube, alk_b
show cartoon, crbn_b
show cartoon, alk_b
color tube_crbn, crbn_b
color pocket_cyan, crbn_b and (resi 350-388 or resi 145-156)
color tube_alk, alk_b
color helix_rose, alk_b and resi 1358-1393

# Translucent ghost overlay of Cryo-EM 9XZG TRI-611 + Y1385 to prove atomic match!
create cryo_ref, cryoem and ((chain L) or (chain C and resi 1385 and not name N+C+O))
show sticks, cryo_ref
color ghost_cryo, cryo_ref
set stick_transparency, 0.58, cryo_ref
set stick_radius, 0.11, cryo_ref

# BioEmu-2 TRI-611 in luminous mint-cyan ball-and-stick
create glue_b, bioemu and chain L
show sticks, glue_b
color mint_glow, glue_b
color mint_n, glue_b and elem N
color mint_o, glue_b and elem O
set stick_radius, 0.16, glue_b

# Key BioEmu-2 interface residues (ball-and-stick)
# 1. Flipped Y1385 + CRBN E377
select key_y, alk_b and resi 1385 and not name N+C+O
show sticks, key_y
color y1385_em, key_y
color mint_o, key_y and elem O

select key_e377, crbn_b and resi 377 and not name N+C+O
show sticks, key_e377
color pocket_cyan, key_e377
color mint_o, key_e377 and elem O

# 2. Lon-domain salt bridge R1382 - D149 (100% occupancy)
select key_r1382, alk_b and resi 1382 and not name N+C+O
select key_d149,  crbn_b and resi 149 and not name N+C+O
show sticks, key_r1382 or key_d149
color salt_sky, key_r1382 or key_d149
color mint_n, (key_r1382) and elem N
color mint_o, (key_d149) and elem O

# 3. H353 - D1389 anchor
select key_h353,  crbn_b and resi 353 and not name N+C+O
select key_d1389, alk_b and resi 1389 and not name N+C+O
show sticks, key_h353 or key_d1389
color helix_rose, key_d1389
color pocket_cyan, key_h353
color mint_n, key_h353 and elem N
color mint_o, key_d1389 and elem O

# 4. Clinical NCT07491497 CpG escape hotspots R1360 & P1390 in luminous warm amber!
select key_clin, alk_b and (resi 1360 or resi 1390) and not name N+C+O
show sticks, key_clin
color hot_amber, key_clin
color mint_n, key_clin and elem N
# Subtle glowing CA accent spheres on the clinical hotspots
show spheres, alk_b and (resi 1360 or resi 1385 or resi 1390) and name CA
set sphere_scale, 0.38, alk_b and (resi 1360 or resi 1385 or resi 1390) and name CA
color hot_amber, alk_b and (resi 1360 or resi 1390) and name CA
color y1385_em, alk_b and resi 1385 and name CA

# Dashed atomic interaction lines
distance d_salt, alk_b and resi 1382 and name NH1+NH2, crbn_b and resi 149 and name OD1+OD2, 4.2, 2
distance d_y_e,  alk_b and resi 1385 and name OH,      crbn_b and resi 377 and name OE1+OE2, 4.2, 2
distance d_d_h,  alk_b and resi 1389 and name OD1+OD2, crbn_b and resi 353 and name NE2+ND1, 4.5, 2
hide labels
set dash_color, dash_gold
set dash_radius, 0.06
set dash_gap, 0.25
set dash_length, 0.22

# Tight cinematic framing on the entire glue sandwich + clinical hotspots
select focal, glue_b or key_y or key_r1382 or key_d149 or key_h353 or key_d1389 or key_e377 or key_clin
orient focal
turn y, 22
turn x, -12
zoom focal, 5.5

ray 2000, 1600
png {OUT_DIR}/render2_9xzg_dark_editorial.png, dpi=300
"""
    run_pml("render2_9xzg_dark_editorial.pml", pml2)

    # =========================================================================
    # RENDER 3A & 3B: Pythia Studio Slate-Navy Showcase (10DW 0.541 & 9NFR 0.501)
    # =========================================================================
    for tag, ref_pdb, prd_pdb, turn_y, turn_x in [
        ("render3a_10dw_pythia_navy", "10dw_cryoem.pdb", "10dw_bioemu_0541.pdb", 30, -15),
        ("render3b_9nfr_pythia_navy", "9nfr_xray.pdb",   "9nfr_bioemu_0501_tbd.pdb", 45, -18),
    ]:
        pml3 = f"""
reinitialize
load {PDB_DIR}/{ref_pdb}, exp_ref
load {PDB_DIR}/{prd_pdb}, bioemu

# Deep Pythia Labs studio slate-navy aesthetic
set_color pythia_navy, [0.105, 0.165, 0.255]
bg_color pythia_navy
set ray_opaque_background, on
set antialias, 2
set ray_trace_mode, 0
set ray_shadows, 1
set ray_shadow_decay_factor, 0.25
set ambient, 0.35
set direct, 0.60
set reflect, 0.38
set spec_reflect, 0.32
set spec_power, 70
set ambient_occlusion_mode, 1
set ambient_occlusion_scale, 20.0
set ambient_occlusion_smooth, 8
set surface_quality, 2
set cartoon_smooth_loops, 1
set cartoon_fancy_helices, 1
set depth_cue, 0
set orthoscopic, on

set_color frost_glass, [0.82, 0.88, 0.95]
set_color pythia_sage, [0.82, 0.87, 0.68]
set_color bio_cyan,    [0.18, 0.72, 0.96]
set_color glue_coral,  [0.95, 0.26, 0.34]

hide everything

# CRBN frosted glassy surface (from BioEmu-2)
create crbn_s, bioemu and chain B
show surface, crbn_s
color frost_glass, crbn_s
set transparency, 0.26, crbn_s

# Experimental target cartoon in Pythia sage-cream
create targ_exp, exp_ref and chain C
show cartoon, targ_exp
color pythia_sage, targ_exp
set cartoon_transparency, 0.28, targ_exp

# Zero-crystal BioEmu-2 target cartoon in luminous cyan-blue
create targ_bio, bioemu and chain C
show cartoon, targ_bio
color bio_cyan, targ_bio

# Molecular glue in vivid coral spheres+sticks
create glue_bio, bioemu and chain L
show spheres, glue_bio
set sphere_scale, 0.45, glue_bio
show sticks, glue_bio
set stick_radius, 0.22, glue_bio
color glue_coral, glue_bio

orient (crbn_s or targ_bio or targ_exp)
turn y, {turn_y}
turn x, {turn_x}
zoom (crbn_s or targ_bio or targ_exp), 2.5

ray 1600, 1400
png {OUT_DIR}/{tag}.png, dpi=300
"""
        run_pml(f"{tag}.pml", pml3)

    print("ALL 4 PYMOL STUDIO RENDERS COMPLETE!")


if __name__ == "__main__":
    main()
