"""Publication-grade figure generators shared by the CLI and Jupyter notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .analysis import default_data_dir, load_master_data
from .constants import (
    CLINICAL_ESCAPE_DDG_TERNARY_KCAL,
    CLINICAL_WATCH_DDG_BRIDGE_KCAL,
    CONTACT_MAP_CUTOFF_A,
    DOCKQ_ACCEPTABLE,
    DOCKQ_MEDIUM,
    E3_POCKET_ANCHOR_RMSD_A,
)
from .structures import (
    compute_interchain_contacts,
    group_chains_by_residue,
    parse_cif_atoms,
    parse_pdb_atoms,
)

# Colorblind-safe Nature / Okabe-Ito palette
C_BOLTZ_BLIND = "#94A3B8"
C_BOLTZ_STEER = "#E69F00"
C_BIOEMU_FPS  = "#0072B2"
C_NATIVE      = "#009E73"
C_ALERT       = "#D55E00"
C_PURPLE      = "#CC79A7"
C_DARK        = "#1F2937"
C_CRYO        = "#CBD5E1"


def apply_nature_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _panel_label(ax, letter: str, x: float = -0.16, y: float = 1.10) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=15, fontweight="bold",
            va="top", ha="left", color="#111111")


def plot_figure1(data_dir: str | Path | None = None):
    """Figure 1: Post-cutoff multi-E3 benchmark, ipTM hallucination, and log pocket gate."""
    apply_nature_style()
    master = load_master_data(data_dir)
    rows = master["table1_pillar1"]

    fig = plt.figure(figsize=(10.6, 6.3))
    gs = GridSpec(2, 2, width_ratios=[1.42, 1.0], height_ratios=[1.0, 1.0], wspace=0.34, hspace=0.46)

    # Panel a: Connected dumbbell benchmark
    ax_a = fig.add_subplot(gs[:, 0])
    _panel_label(ax_a, "a", x=-0.24, y=1.05)

    short_targ = {
        "WIZ ZF7": "WIZ", "HBS1L": "HBS1L", "CDO1": "CDO1 (VHL)",
        "NEK7": "NEK7", "HuR RRM1": "HuR", "ALK KD": "ALK",
        "KAT2A": "KAT2A", "VAV1 SH3": "VAV1", "CDK2": "CDK2", "HDAC2": "HDAC2 (KBTBD4)",
    }
    labels = [f"{r['pdb']}  {short_targ[r['target']]}" for r in rows]
    y = np.arange(len(rows))[::-1]

    ax_a.axhspan(6.5, 9.5, color="#F3F6FA", zorder=0)
    ax_a.axhspan(4.5, 6.5, color="#FFFBF0", zorder=0)
    ax_a.axhspan(0.5, 4.5, color="#FEF2F2", zorder=0)
    ax_a.axhspan(-0.55, 0.5, color="#F4F4F5", zorder=0)
    for yi in y:
        ax_a.axhline(yi, color="#E2E8F0", lw=0.7, zorder=1)

    ax_a.axvline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=1.0, zorder=1)
    ax_a.axvline(DOCKQ_MEDIUM, color=C_NATIVE, ls="--", lw=1.1, zorder=1)
    ax_a.text(DOCKQ_ACCEPTABLE + 0.01, 9.58, f"{DOCKQ_ACCEPTABLE:.2f}", fontsize=9.2, color="#4B5563", va="bottom")
    ax_a.text(DOCKQ_MEDIUM + 0.01, 9.58, f"{DOCKQ_MEDIUM:.2f}", fontsize=9.2, color=C_NATIVE, fontweight="bold", va="bottom")

    for yi, r in zip(y, rows):
        v_bb = r["blind_boltz2_max_DockQ"]
        v_be0 = r["blind_bioemu2_max_DockQ"]
        v_sb = r["steered_boltz2_max_DockQ"]
        v_be = r["fps_bioemu2_max_DockQ"]
        is_nc = r["pdb"] in ("9XZG", "10DW", "9NFR", "23SR")
        ax_a.plot([min(v_bb, v_be0, v_sb, v_be), max(v_bb, v_be0, v_sb, v_be)], [yi, yi], color="#CBD5E1", lw=1.8, zorder=2)
        if v_be - v_sb > 0.12:
            ax_a.annotate("", xy=(v_be - 0.015, yi), xytext=(v_sb + 0.012, yi),
                          arrowprops=dict(arrowstyle="-|>", color=C_BIOEMU_FPS,
                                          lw=2.1 if is_nc else 1.5, mutation_scale=11), zorder=3)
        ax_a.scatter(v_bb, yi, s=60, facecolor="white", edgecolor=C_BOLTZ_BLIND, lw=1.7, marker="o", zorder=4,
                     label="Blind Boltz-2" if yi == 9 else None)
        ax_a.scatter(v_be0, yi, s=54, facecolor="white", edgecolor=C_BIOEMU_FPS, lw=1.5, marker="s", zorder=4,
                     label="Blind BioEmu-2" if yi == 9 else None)
        ax_a.scatter(v_sb, yi, s=66, facecolor=C_BOLTZ_STEER, edgecolor="white", lw=0.8, marker="D", zorder=5,
                     label="Steered Boltz-2" if yi == 9 else None)
        ax_a.scatter(v_be, yi, s=86, facecolor=C_BIOEMU_FPS, edgecolor="white", lw=0.9, marker="o", zorder=6,
                     label="FPS BioEmu-2" if yi == 9 else None)

    ax_a.set_yticks(y); ax_a.set_yticklabels(labels, fontsize=9.8)
    ax_a.set_xlim(-0.02, 0.88); ax_a.set_ylim(-0.6, 10.1)
    ax_a.set_xlabel("Best Ternary DockQ (Stage-1 Recall)"); ax_a.set_title("Post-Cutoff Glue Benchmark (n = 10)", pad=12)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#D1D5DB", fontsize=8.6)

    # Panel b: Boltz-2 ipTM hallucination & KO inversion
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.20, y=1.14)
    ymin_b, ymax_b = 0.44, 1.05
    ax_b.axvspan(-0.03, DOCKQ_ACCEPTABLE, ymin=(0.75 - ymin_b) / (ymax_b - ymin_b), ymax=1.0,
                 color="#FEE2E2", alpha=0.68, zorder=0)

    pts_b = []
    for r in rows:
        pts_b.append((r["blind_boltz2_max_DockQ"], r["blind_boltz2_ipTM"], r["pdb"], "blind"))
        if r["pdb"] in ("9XZG", "9NFR", "10DW", "23SR", "9H59", "9W2F"):
            pts_b.append((r["steered_boltz2_max_DockQ"], r["steered_boltz2_ipTM"], r["pdb"] + "*", "steered"))
    pts_b.append((0.039, 0.939, "9XZG-P3*", "steered"))
    for dq, iptm, _, mode in pts_b:
        col = C_ALERT if (dq < DOCKQ_ACCEPTABLE and iptm > 0.75) else (C_NATIVE if dq >= DOCKQ_MEDIUM else C_BOLTZ_STEER)
        ax_b.scatter(dq, iptm, s=50, color=col, marker="^" if mode == "steered" else "o", edgecolor="white", lw=0.6, zorder=3)
    ax_b.scatter(0.039, 0.931, s=110, facecolor=C_PURPLE, edgecolor="#111111", lw=0.8, marker="*", zorder=6)

    for lab, xy, xytext in [
        ("Y1385A", (0.039, 0.931), (0.31, 0.99)),
        ("9XZG WT", (0.039, 0.917), (0.31, 0.90)),
        ("9NFR*", (0.142, 0.908), (0.36, 0.81)),
        ("23SR*", (0.029, 0.822), (0.31, 0.72)),
        ("8TZX", (0.775, 0.973), (0.58, 0.98)),
    ]:
        ax_b.annotate(lab, xy=xy, xytext=xytext, fontsize=8.8,
                      fontweight="bold" if "Y1385A" in lab else "normal",
                      color=C_PURPLE if "Y1385A" in lab else "#1F2937", va="center",
                      arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.65))
    ax_b.axvline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=0.9)
    ax_b.axhline(0.75, color="#9CA3AF", ls=":", lw=0.9)
    ax_b.set_xlim(-0.03, 0.86); ax_b.set_ylim(ymin_b, ymax_b)
    ax_b.set_xlabel("Boltz-2 DockQ"); ax_b.set_ylabel("Boltz-2 ipTM"); ax_b.set_title("Boltz-2 ipTM vs. DockQ Accuracy", pad=10)

    # Panel c: Log-scale single-frame E3 pocket anchoring gate (all 10/10 complexes!)
    ax_c = fig.add_subplot(gs[1, 1])
    _panel_label(ax_c, "c", x=-0.20, y=1.14)
    ax_c.set_xscale("log")
    ax_c.axvspan(0.35, E3_POCKET_ANCHOR_RMSD_A, color="#ECFDF5", alpha=0.82, zorder=0)
    ax_c.axvline(E3_POCKET_ANCHOR_RMSD_A, color=C_NATIVE, ls="--", lw=1.0)
    ax_c.axhline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=0.9)
    ax_c.axhline(DOCKQ_MEDIUM, color=C_NATIVE, ls=":", lw=0.9)

    for r in rows:
        lcent = r["fps_bioemu2_lig_centroid_A"]
        if lcent is None:
            continue
        dq = r["fps_bioemu2_max_DockQ"]
        col = C_ALERT if r["pdb"] == "9GGN" else (C_BIOEMU_FPS if "Non-canonical" in r["category"] else C_NATIVE)
        ax_c.scatter(lcent, dq, s=64, color=col, edgecolor="white", lw=0.7, zorder=4)
        if r["pdb"] == "9XZG":
            ax_c.annotate("9XZG", xy=(lcent, dq), xytext=(2.4, 0.78), fontsize=9.2, fontweight="bold",
                          color="#1F2937", va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
        elif r["pdb"] == "8VL9":
            ax_c.annotate("8VL9", xy=(lcent, dq), xytext=(0.56, 0.34), fontsize=8.8, color="#1F2937",
                          ha="center", va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
        elif r["pdb"] == "9NFR":
            ax_c.annotate("9NFR", xy=(lcent, dq), xytext=(4.4, 0.50), fontsize=8.8, color="#1F2937",
                          va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
        elif r["pdb"] == "23SR":
            ax_c.annotate("23SR", xy=(lcent, dq), xytext=(4.5, 0.27), fontsize=8.8, color="#1F2937",
                          va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
        elif r["pdb"] == "9GGN":
            ax_c.annotate("9GGN", xy=(lcent, dq), xytext=(6.6, 0.16), fontsize=9.2, fontweight="bold",
                          color=C_ALERT, va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))

    ax_c.text(1.05, 0.05, f"9/9 < {E3_POCKET_ANCHOR_RMSD_A:.0f} Å", fontsize=9.2, color=C_NATIVE, fontweight="bold", ha="center")
    ax_c.set_xlim(0.35, 24.0)
    ax_c.set_xticks([0.5, 1, 2, 3, 5, 10, 20]); ax_c.set_xticklabels(["0.5", "1", "2", "3", "5", "10", "20"])
    ax_c.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_c.set_ylim(-0.02, 0.87)
    ax_c.set_xlabel("Single-Frame Glue Centroid Shift (Å, log)"); ax_c.set_ylabel("BioEmu-2 DockQ")
    ax_c.set_title("Pocket-Anchoring Gate (10/10)", pad=10)
    return fig, (ax_a, ax_b, ax_c)


def plot_figure2(data_dir: str | Path | None = None):
    """Figure 2: 9XZG 5-patch flip strip, 6-arm specificity controls, and Gate B null control."""
    apply_nature_style()
    d = Path(data_dir) if data_dir is not None else default_data_dir()
    master = load_master_data(d)
    gate_b = json.loads((d / "gate_b_all50_frames.json").read_text())
    c2 = json.loads((d / "check2_stage1_both_scores.json").read_text())["check2"]
    part_a = master["part_a_9xzg_controls"]

    fig = plt.figure(figsize=(11.2, 4.45))
    gs = GridSpec(1, 3, width_ratios=[1.04, 1.18, 1.05], wspace=0.38)
    p_keys = ["S01_P1_Nlobe_Gloop", "S02_P2_alphaC", "S03_P3_Aloop_P1", "S04_P4_Clobe_alphaI", "S05_P5_Clobe_alphaEG"]

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", x=-0.22, y=1.12)
    x = np.arange(len(p_keys))
    rng = np.random.default_rng(11)
    b_max = [c2["stage1_boltz2"][k]["DockQ_max"] for k in p_keys]
    e_max = [c2["stage1_bioemu2"][k]["DockQ_max"] for k in p_keys]
    e_deep = part_a["C01_WT_TRI611_3S_deep"]["DockQ_max"]

    for i, pid in enumerate(p_keys):
        pts = [f for f in gate_b["all_50_frames"] if f["patch_id"] == pid]
        ys = np.array([f["x0_DockQ"] for f in pts])
        flips = np.array([bool(f["x0_y1385_flipped"]) for f in pts])
        jit = rng.uniform(-0.15, 0.15, size=len(ys))
        if np.any(~flips):
            ax_a.scatter(x[i] + jit[~flips], ys[~flips], s=34, facecolor="white",
                         edgecolor=C_BIOEMU_FPS, lw=1.1, zorder=3, label="Unflipped" if i == 0 else None)
        if np.any(flips):
            ax_a.scatter(x[i] + jit[flips], ys[flips], s=74, facecolor=C_NATIVE,
                         edgecolor="white", lw=0.5, marker="*", zorder=5, label="Y1385 flip" if i == 3 else None)

    ax_a.plot([x[3], x[3]], [e_max[3], e_deep], color=C_BIOEMU_FPS, ls=":", lw=1.5, zorder=4)
    ax_a.scatter(x[3], e_deep, s=115, facecolor=C_NATIVE, edgecolor="#111111", lw=0.8, marker="*", zorder=6)
    ax_a.scatter(x, b_max, s=60, facecolor=C_BOLTZ_STEER, edgecolor="white", lw=0.7, marker="D", zorder=5, label="Boltz-2")
    ax_a.axhline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=0.9)
    ax_a.axhline(DOCKQ_MEDIUM, color=C_NATIVE, ls="--", lw=0.9)
    ax_a.set_xticks(x); ax_a.set_xticklabels(["P1\nG-loop", "P2\nαC", "P3\nA-loop", "P4 ★\nturn-α", "P5\nαE/G"], fontsize=8.6)
    ax_a.set_xlim(-0.55, 4.55); ax_a.set_ylim(-0.03, 0.98)
    ax_a.set_ylabel("Ternary DockQ"); ax_a.set_title("9XZG 5-Patch Scan", pad=12)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.19, y=1.12)
    ctrl_order = [
        ("C01_WT_TRI611_3S_deep", "WT (3S)", C_BIOEMU_FPS),
        ("C02_WT_NoGlue", "NoGlue", "#64748B"),
        ("C03_WT_TRI611_3R", "(3R)", C_BOLTZ_STEER),
        ("C04_ALK_Y1385A", "Y1385A", C_PURPLE),
        ("C05_ALK_R1382A", "R1382A", C_ALERT),
        ("C06_ALK_D1389A", "D1389A", "#0D9488"),
    ]
    rng2 = np.random.default_rng(7)
    for i, (ckey, _, col) in enumerate(ctrl_order):
        vals = np.array(part_a[ckey]["per_frame_DockQ"])
        ax_b.boxplot([vals], positions=[i], widths=0.46, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#111111", lw=1.6),
                     boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, lw=1.0),
                     whiskerprops=dict(color=col, lw=1.0), capprops=dict(color=col, lw=1.0))
        ax_b.scatter(np.full(len(vals), i) + rng2.uniform(-0.14, 0.14, size=len(vals)), vals,
                     s=28, color=col, edgecolor="white", lw=0.4, zorder=4)
        ge23 = int(np.sum(vals >= DOCKQ_ACCEPTABLE))
        ax_b.text(i, 0.92, f"{ge23}/{len(vals)}", ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=C_ALERT if ckey == "C05_ALK_R1382A" else "#374151")
    ax_b.axhline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=0.9)
    ax_b.axhline(DOCKQ_MEDIUM, color=C_NATIVE, ls="--", lw=0.9)
    ax_b.set_xticks(np.arange(len(ctrl_order)))
    ax_b.set_xticklabels([c[1] for c in ctrl_order], fontsize=9.2, rotation=28, ha="right")
    ax_b.set_ylim(-0.02, 1.04); ax_b.set_ylabel("Per-Frame DockQ"); ax_b.set_title("BioEmu-2 Specificity Controls", pad=12)

    ax_c = fig.add_subplot(gs[0, 2])
    _panel_label(ax_c, "c", x=-0.22, y=1.12)
    pcols = {"S01_P1_Nlobe_Gloop": C_ALERT, "S02_P2_alphaC": "#F59E0B", "S03_P3_Aloop_P1": "#8B5CF6",
             "S04_P4_Clobe_alphaI": C_NATIVE, "S05_P5_Clobe_alphaEG": "#64748B"}
    for pid, plab in zip(p_keys, ["P1", "P2", "P3", "P4 ★", "P5"]):
        pts = [f for f in gate_b["all_50_frames"] if f["patch_id"] == pid]
        ax_c.scatter([f["drift_1us_mean"] for f in pts], [f["x0_DockQ"] for f in pts],
                     s=68 if pid == "S04_P4_Clobe_alphaI" else 34,
                     marker="*" if pid == "S04_P4_Clobe_alphaI" else "o",
                     color=pcols[pid], edgecolor="white", lw=0.4, label=plab,
                     zorder=4 if pid == "S04_P4_Clobe_alphaI" else 3)
    ax_c.axhline(DOCKQ_ACCEPTABLE, color="#6B7280", ls="--", lw=0.9)
    ax_c.text(0.96, 0.95, f"r = {gate_b['verdict']['spearman_neg_drift']['r']:.2f}\np = {gate_b['verdict']['spearman_neg_drift']['p']:.2f}",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=9.4, fontweight="bold", color=C_ALERT)
    ax_c.set_xlabel("1 µs Propagate Drift (Å)"); ax_c.set_ylabel("Starting Pose DockQ")
    ax_c.set_title("Neural Propagate Ranking", pad=12); ax_c.set_xlim(2.8, 11.4); ax_c.set_ylim(-0.02, 0.64)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    return fig, (ax_a, ax_b, ax_c)


def plot_figure3(data_dir: str | Path | None = None):
    """Figure 3: Additive stacked bar (9XZG) + 2D thermodynamic phase-space maps (10DW, 9NFR)."""
    apply_nature_style()
    rows = load_master_data(data_dir)["table2_pillar2a"]
    r_9xzg = [r for r in rows if r["complex"].startswith("9XZG")]
    r_10dw = [r for r in rows if r["complex"].startswith("10DW")]
    r_9nfr = [r for r in rows if r["complex"].startswith("9NFR")]

    fig = plt.figure(figsize=(11.6, 4.45))
    gs = GridSpec(1, 3, width_ratios=[1.16, 1.0, 1.0], wspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", x=-0.26, y=1.12)
    r_ord = sorted(r_9xzg, key=lambda r: r["mean_dG_tern_kcal"])
    y = np.arange(len(r_ord))[::-1]
    labs = []
    for yi, r in zip(y, r_ord):
        pid = r["patch_id"]
        lab = "P1 G-loop" if "P1:" in pid else ("P2 αC" if "P2:" in pid else ("P3 A-loop" if "P3:" in pid else ("P4 turn-α ★" if "P4:" in pid else "P5 αE/G")))
        labs.append(lab)
        br, pp, is_nat = r["mean_dG_bridge_kcal"], r["mean_dG_pp_kcal"], r["is_native"]
        ax_a.barh(yi, br, height=0.56, color=C_BIOEMU_FPS if is_nat else "#64748B", edgecolor="white", lw=0.6,
                  label=r"$\Delta G_{\mathrm{bridge}}$" if yi == 4 else None)
        if pp <= 0:
            ax_a.barh(yi, pp, left=br, height=0.56, color=C_NATIVE if is_nat else "#CBD5E1", edgecolor="white", lw=0.6,
                      label=r"$\Delta G_{\mathrm{pp}}$" if yi == 4 else None)
        else:
            ax_a.barh(yi, pp, left=0.0, height=0.56, color="#FCA5A5", edgecolor="white", lw=0.6)
        ax_a.scatter([r["rep1_3ns_dG_tern"], r["rep2_dG_tern"]], [yi - 0.14, yi + 0.14], s=24, color="#111111", zorder=5, alpha=0.82)

    ax_a.axvline(0, color="#111111", lw=0.9)
    ax_a.set_yticks(y); ax_a.set_yticklabels(labs, fontsize=9.8)
    for tl, r in zip(ax_a.get_yticklabels(), r_ord):
        if r["is_native"]:
            tl.set_fontweight("bold"); tl.set_color(C_NATIVE)
    ax_a.set_xlim(-66, 7); ax_a.set_xlabel(r"$\Delta G$ (kcal/mol)"); ax_a.set_title("9XZG ALK (2 reps)", pad=12)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8)

    def _phase(ax, subset, title, letter, xlim, ylim, contours, offsets):
        _panel_label(ax, letter, x=-0.22, y=1.12)
        xs_c = np.linspace(xlim[0] - 10, xlim[1] + 10, 200)
        for cval in contours:
            ax.plot(xs_c, cval - xs_c, color="#E2E8F0", ls="--", lw=0.9, zorder=0)
            xl = xlim[0] + 0.14 * (xlim[1] - xlim[0])
            yl = cval - xl
            if ylim[0] + 0.08 * (ylim[1] - ylim[0]) < yl < ylim[1] - 0.06 * (ylim[1] - ylim[0]):
                ax.text(xl, yl + 0.35, f"{cval}", fontsize=7.8, color="#94A3B8", rotation=-36)
        ax.axhline(min(r["mean_dG_bridge_kcal"] for r in subset), color=C_BIOEMU_FPS, ls=":", lw=0.95, alpha=0.7, zorder=1)
        for r in subset:
            px, py, is_nat = r["mean_dG_pp_kcal"], r["mean_dG_bridge_kcal"], r["is_native"]
            short = r["patch_id"].split("_")[0]
            if is_nat:
                ax.scatter(px, py, s=215, marker="*", facecolor=C_NATIVE, edgecolor="#064E3B", lw=0.9, zorder=6)
            else:
                ax.scatter(px, py, s=70, marker="o", facecolor="#94A3B8", edgecolor="white", lw=0.8, zorder=4)
            ox, oy, ha = offsets[short]
            ax.annotate(short, (px, py), xytext=(ox, oy), textcoords="offset points", fontsize=9.4,
                        fontweight="bold" if is_nat else "normal", color=C_NATIVE if is_nat else "#374151", ha=ha, va="center")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\Delta G_{\mathrm{pp}}$ (kcal/mol)"); ax.set_ylabel(r"$\Delta G_{\mathrm{bridge}}$ (kcal/mol)")
        ax.set_title(title, pad=12)

    ax_b = fig.add_subplot(gs[0, 1])
    _phase(ax_b, r_10dw, "10DW KAT2A (5 ns)", "b", (-44, -4), (-29.0, -12.5), [-60, -50, -40, -30],
           {"FPS09": (-11, 10, "right"), "FPS01": (-11, -9, "right"), "FPS03": (11, -7, "left"), "FPS04": (-11, 8, "right")})
    ax_c = fig.add_subplot(gs[0, 2])
    _phase(ax_c, r_9nfr, "9NFR VAV1 (5 ns)", "c", (-31, -14), (-13.2, -8.8), [-40, -35, -30],
           {"FPS02": (11, -4, "left"), "FPS01": (11, 4, "left"), "FPS03": (-11, 4, "right")})
    return fig, (ax_a, ax_b, ax_c)


def plot_figure4(data_dir: str | Path | None = None):
    """Figure 4: n=3 Replicate SAR, Neo-Interface vs Glue Decomposition, and 2D Clinical Atlas."""
    apply_nature_style()
    master = load_master_data(data_dir)
    t3, t4 = master["table3_pillar2b"], master["table4_pillar3"]
    wt_mean = master["summary_stats"]["wt3s_bioemu_3rep_dG_tern_mean"]
    wt_sem = master["summary_stats"]["wt3s_bioemu_3rep_dG_tern_sem"]

    fig = plt.figure(figsize=(14.4, 5.7))
    gs = GridSpec(1, 3, width_ratios=[1.08, 1.32, 1.24], wspace=0.52)

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", x=-0.38, y=1.08)
    by_arm = {r["arm"]: r for r in t3}
    sar_order = [
        ("Cryo-EM WT (n=2)",      "SAR00_CRYOEM_9XZG_WT"),
        ("BioEmu WT (n=3)",       "SAR01_WT_TRI611_3S"),
        ("D1389A (n=3)",          "SAR06_ALK_D1389A"),
        ("Y1385A (n=3)",          "SAR04_ALK_Y1385A"),
        ("NoGlue (n=3)",          "SAR02_WT_NoGlue"),
        ("R1382A (n=3)**",        "SAR05_ALK_R1382A"),
        ("BioEmu (3R) C03",       "SAR03_WT_TRI611_3R"),
        ("Forced (3R) on 0.776*", "SAR03b_WT_TRI611_3R_from0776"),
    ]
    y = np.arange(len(sar_order))[::-1]
    ax_a.axvspan(wt_mean - wt_sem, wt_mean + wt_sem, color="#DBEAFE", alpha=0.65, zorder=0)
    ax_a.axvline(wt_mean, color=C_BIOEMU_FPS, ls="--", lw=1.0, alpha=0.85, zorder=1)
    for idx_i, (yi, (lab, key)) in enumerate(zip(y, sar_order)):
        r = by_arm[key]
        m_tot, s_tot = r["dG_tern_kcal"], r["dG_tern_sem"]
        m_br, m_pp, reps = r["dG_bridge_kcal"], r["dG_pp_kcal"], r["rep_vals_0M"]
        is_wt = key in ("SAR00_CRYOEM_9XZG_WT", "SAR01_WT_TRI611_3S")
        is_forced = key == "SAR03b_WT_TRI611_3R_from0776"
        br_col = "#7C3AED" if is_forced else (C_BIOEMU_FPS if is_wt else "#3B82F6")
        pp_col = "#DDD6FE" if is_forced else ("#64748B" if "Cryo-EM" in lab else ("#93C5FD" if is_wt else "#CBD5E1"))
        edge_col = "#5B21B6" if is_forced else "white"
        ls_bar = "--" if is_forced else "-"
        ax_a.barh(yi, m_br, height=0.58, color=br_col, alpha=0.90 if (is_wt or is_forced) else 0.72,
                  edgecolor=edge_col, lw=0.9 if is_forced else 0.6, linestyle=ls_bar,
                  label=r"$\Delta G_{\mathrm{bridge}}$" if idx_i == 1 else None)
        ax_a.barh(yi, m_pp, left=m_br, height=0.58, color=pp_col,
                  edgecolor=edge_col, lw=0.9 if is_forced else 0.6, linestyle=ls_bar,
                  label=r"$\Delta G_{\mathrm{pp}}$" if idx_i == 1 else None)
        if len(reps) > 1:
            ax_a.errorbar(m_tot, yi, xerr=s_tot, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3, zorder=5)
            ax_a.scatter(reps, yi + np.linspace(-0.15, 0.15, len(reps)), s=18, facecolor="#111111", edgecolor="white", lw=0.4, zorder=6)
        else:
            ax_a.plot([min(r["dG_H1_kcal"], r["dG_H2_kcal"]), max(r["dG_H1_kcal"], r["dG_H2_kcal"])], [yi, yi], color="#111111", lw=1.2, zorder=5)
    ax_a.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax_a.axvline(0, color="#111111", lw=0.8)
    ax_a.set_yticks(y); ax_a.set_yticklabels([g[0] for g in sar_order], fontsize=8.8)
    ax_a.set_xlim(-58, 2); ax_a.set_xlabel(r"$\Delta G_{\mathrm{ternary}}$ (kcal/mol, mean $\pm$ SEM)")
    ax_a.set_title("Act 1: Cryo-EM & in silico Ablations (8 ns)", pad=10)
    ax_a.legend(loc="center left", bbox_to_anchor=(0.01, 0.24), frameon=True, facecolor="white", fontsize=8.0)

    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.34, y=1.08)
    y_b = np.arange(len(t4))[::-1]
    ax_b.axvspan(-wt_sem, wt_sem, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_b.axvline(0.0, color="#111111", lw=0.8, zorder=1)
    ax_b.axvline(8.0, color=C_ALERT, ls="--", lw=0.9, alpha=0.8, zorder=1)
    for idx_i, (yi, r) in enumerate(zip(y_b, t4)):
        ddg, dd_pp, dd_br, sem_v, wp = r["ddG_vs_WT3S_mean"], r["ddG_pp_vs_WT3S"], r["ddG_bridge_vs_WT3S"], r["dG_tern_sem"], r["welch_p"]
        is_tier1 = "Tier 1" in r["prospective_classification"]
        is_tki = "G1202R" in r["mutation"]
        pp_c = "#DC2626" if is_tier1 else ("#059669" if is_tki else "#64748B")
        ax_b.barh(yi, dd_pp, height=0.64, color=pp_c, alpha=0.86 if is_tier1 else 0.72, edgecolor="white", lw=0.5,
                  label=r"$\Delta\Delta G_{\mathrm{pp}}$ (neo-interface)" if idx_i == 0 else None)
        left_br = dd_pp if (dd_pp * dd_br >= 0) else 0.0
        ax_b.barh(yi, dd_br, left=left_br, height=0.64, color="#F59E0B", alpha=0.92, edgecolor="white", lw=0.5,
                  label=r"$\Delta\Delta G_{\mathrm{bridge}}$ (direct glue)" if idx_i == 0 else None)
        ax_b.errorbar(ddg, yi, xerr=sem_v, fmt="o", ms=3.0, color="#111111", ecolor="#111111", elinewidth=1.0, capsize=2.2, zorder=5)
        if is_tier1 and r.get("pct_pp_neo_interface") is not None:
            stars = "**" if (wp is not None and wp < 0.01) else "*"
            ax_b.text(ddg + sem_v + 0.45, yi, f"{int(round(r['pct_pp_neo_interface']))}% PP{stars}",
                      va="center", ha="left", fontsize=7.6, fontweight="bold", color="#991B1B")
        elif is_tki:
            ax_b.text(ddg + sem_v + 0.5, yi, "TKI ctrl", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#047857")
    ax_b.axhline(len(t4) - 5.5, color="#FCA5A5", ls=":", lw=1.0)
    ax_b.axhline(len(t4) - 12.5, color="#86EFAC", ls=":", lw=1.0)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([r["mutation"] + (" (CpG)" if r["is_cpg_hotspot"] else "") for r in t4], fontsize=8.3)
    ax_b.set_xlim(-5.5, 25.5); ax_b.set_xlabel(r"$\Delta\Delta G$ vs. WT (kcal/mol, $n=3$)")
    ax_b.set_title("Act 2: Neo-Interface vs. Glue Escape", pad=10)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    ax_c = fig.add_subplot(gs[0, 2])
    _panel_label(ax_c, "c", x=-0.26, y=1.08)
    ax_c.axvspan(-wt_sem, wt_sem, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_c.axvspan(8.0, 21.0, color="#FEE2E2", alpha=0.55, zorder=0)
    ax_c.axvline(0.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax_c.axhline(0.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax_c.axvline(8.0, color=C_ALERT, ls="--", lw=1.0, zorder=1)
    ax_c.scatter(0.0, 0.0, s=42, facecolor="white", edgecolor="#111111", lw=1.2, zorder=4)
    c_off = {
        "ALK R1382G": (-2, 14, "center"), "CRBN D149N": (10, -14, "left"), "ALK R1382K": (10, 4, "left"),
        "ALK Y1385H": (6, 14, "left"), "ALK R1360Q": (-10, -24, "right"), "CRBN H353Y": (-10, 14, "right"),
        "ALK P1390L": (-6, -15, "center"), "ALK R1360W": (10, -16, "left"), "ALK Y1385F": (-10, 6, "right"),
        "ALK Y1385S": (0, 13, "center"), "CRBN F102S": (2, -17, "center"), "ALK Y1385C": (-10, -4, "right"),
        "CRBN E377K": (-10, 28, "right"), "ALK G1202R": (-10, 2, "right"), "ALK D1389N": (10, -4, "left"),
    }
    for r in t4:
        mut, xv, yv, xerr = r["mutation"], r["ddG_vs_WT3S_mean"], r["ddG_bridge_vs_WT3S"], r["dG_tern_sem"]
        is_cpg, is_crbn, is_tki = r["is_cpg_hotspot"], "CRBN" in mut, "G1202R" in mut
        is_tier1 = "Tier 1" in r["prospective_classification"]
        col = C_ALERT if is_tier1 else ("#059669" if (is_tki or "Tier 3" in r["prospective_classification"]) else "#D97706")
        mk, sz = ("s", 78) if is_tki else (("D", 68) if is_crbn else (("*", 135) if is_cpg else ("o", 68)))
        ax_c.errorbar(xv, yv, xerr=xerr, fmt="none", ecolor=col, elinewidth=1.0, alpha=0.55, zorder=3)
        ax_c.scatter(xv, yv, s=sz, marker=mk, facecolor=col, edgecolor="white", lw=0.7, zorder=5)
        ox, oy, ha = c_off[mut]
        short = mut.replace("ALK ", "")
        use_arr = abs(oy) >= 16 or (mut in ("CRBN D149N", "CRBN H353Y"))
        ax_c.annotate(f"{short}*" if is_cpg else short, (xv, yv), xytext=(ox, oy), textcoords="offset points",
                      fontsize=7.9, fontweight="bold" if (is_tier1 or is_tki) else "normal",
                      color="#991B1B" if is_tier1 else ("#047857" if is_tki else ("#1D4ED8" if is_crbn else "#1F2937")),
                      ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.55) if use_arr else None)
    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748B", ms=6, label="ALK degron"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#64748B", ms=9, label="ALK CpG"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#64748B", ms=6, label="CRBN E3"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#059669", ms=6, label="TKI G1202R"),
    ]
    ax_c.legend(handles=leg_h, loc="lower right", frameon=True, facecolor="white", fontsize=7.5, ncol=2)
    ax_c.set_xlim(-5.2, 21.0); ax_c.set_ylim(-1.3, 2.9)
    ax_c.set_xlabel(r"$\Delta\Delta G_{\mathrm{ternary}}$ vs. WT (kcal/mol)")
    ax_c.set_ylabel(r"$\Delta\Delta G_{\mathrm{bridge}}$ (kcal/mol)")
    ax_c.set_title("NCT07491497 Escape Map (n = 3)", pad=10)
    return fig, (ax_a, ax_b, ax_c)


def plot_extended_data_fig2(data_dir: str | Path | None = None):
    """Extended Data Figure 2: MD convergence, 0.15 M salt cross-check, and Zn2+ geometry."""
    apply_nature_style()
    master = load_master_data(data_dir)
    fig = plt.figure(figsize=(13.2, 4.4))
    gs = GridSpec(1, 3, width_ratios=[1.20, 1.12, 1.00], wspace=0.35)

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", x=-0.20, y=1.09)
    conv = master["convergence_series"]
    for lbl, col, ls, lw in [
        ("WT TRI-611 (3S)", "#1D4ED8", "-", 2.2), ("ALK G1202R (TKI ctrl)", "#059669", "--", 2.0),
        ("ALK R1360Q (CpG)", "#D97706", "-", 1.8), ("ALK Y1385H", "#EA580C", "-", 1.8),
        ("CRBN D149N (E3)", "#7C3AED", "-", 2.0), ("ALK R1382G", "#DC2626", "-", 2.2),
    ]:
        arr = np.asarray(conv[lbl], dtype=float)
        cums = np.cumsum(arr, axis=1) / np.arange(1, arr.shape[1] + 1)[None, :]
        x_frac = np.linspace(25.0, 100.0, arr.shape[1])
        m = cums.mean(axis=0)
        ax_a.plot(x_frac, m, color=col, ls=ls, lw=lw, label=lbl, zorder=4)
        if arr.shape[0] > 1:
            sem = cums.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax_a.fill_between(x_frac, m - sem, m + sem, color=col, alpha=0.14, zorder=2)
    ax_a.set_xlim(25, 100); ax_a.set_ylim(-50, -18)
    ax_a.set_xlabel("Production window (% of trajectory)")
    ax_a.set_ylabel(r"Cumulative $\langle\Delta G_{\mathrm{ternary}}\rangle$ (kcal/mol)")
    ax_a.set_title("MD Convergence (Running Mean ± SEM)", pad=10)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.9)

    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.22, y=1.09)
    pairs = master["salt_0M_vs_015M_pairs"]
    xs, ys = np.array([p["dG_0M"] for p in pairs]), np.array([p["dG_015M"] for p in pairs])
    st = master["summary_stats"]
    lo, hi = -54, -21
    ax_b.plot([lo, hi], [lo, hi], ls=":", color="#94A3B8", lw=1.1, label="y = x")
    slope, intercept = np.polyfit(xs, ys, 1)
    xx = np.linspace(lo, hi, 50)
    ax_b.plot(xx, slope * xx + intercept, ls="--", color="#1D4ED8", lw=1.3, label=f"OLS (r = {st['salt_0M_vs_015M_pearson_r']:.3f})")
    ax_b.scatter(xs, ys, s=44, facecolor="#1D4ED8", edgecolor="white", lw=0.6, alpha=0.85, zorder=4)
    ax_b.set_xlim(lo, hi); ax_b.set_ylim(lo, hi)
    ax_b.set_xlabel(r"$\Delta G_{\mathrm{ternary}}$ (0 M OBC2, kcal/mol)")
    ax_b.set_ylabel(r"$\Delta G_{\mathrm{ternary}}$ (0.15 M NaCl OBC2, kcal/mol)")
    ax_b.set_title("Physiological 0.15 M Salt Cross-Check", pad=10)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    ax_c = fig.add_subplot(gs[0, 2])
    _panel_label(ax_c, "c", x=-0.24, y=1.09)
    zn_rows = master["zn_angles_49traj"]
    means, stds = np.array([r["mean_deg"] for r in zn_rows]), np.array([r["std_deg"] for r in zn_rows])
    ax_c.axhspan(109.47 - 6.0, 109.47 + 6.0, color="#ECFDF5", alpha=0.9, zorder=0)
    ax_c.axhline(109.47, color="#059669", ls="--", lw=1.2, zorder=1)
    ax_c.errorbar(np.arange(1, len(means) + 1), means, yerr=stds, fmt="o", ms=3.2, color="#1D4ED8", ecolor="#93C5FD", elinewidth=0.9)
    ax_c.set_xlim(0, 50); ax_c.set_ylim(92, 123)
    ax_c.set_xlabel("Production trajectory index (1–49)")
    ax_c.set_ylabel(r"$\mathrm{S}\gamma\text{–Zn–S}\gamma$ angle (deg)")
    ax_c.set_title(r"CRBN $\mathrm{Zn}^{2+}$ Tetrahedral Geometry", pad=10)
    return fig, (ax_a, ax_b, ax_c)


def plot_extended_data_fig1(data_dir: str | Path | None = None):
    """Extended Data Figure 1: Inter-chain + TRI-611 contact map of 9XZG."""
    apply_nature_style()
    d = Path(data_dir) if data_dir is not None else default_data_dir()
    sdir = d / "structures"

    cryo = group_chains_by_residue(parse_pdb_atoms(sdir / "9xzg_cryoem.pdb"))
    bio = group_chains_by_residue(parse_pdb_atoms(sdir / "9xzg_bioemu_0776.pdb"))
    b_blind = group_chains_by_residue(parse_cif_atoms(sdir / "9xzg_boltz2_blind.cif"), e3_offset=46, target_offset=1092)
    b_steer = group_chains_by_residue(parse_cif_atoms(sdir / "9xzg_boltz2_steered.cif"), e3_offset=46, target_offset=1092)

    ppi_cryo, gl_cryo = compute_interchain_contacts(*cryo, cutoff_a=CONTACT_MAP_CUTOFF_A)
    ppi_bio, gl_bio = compute_interchain_contacts(*bio, cutoff_a=CONTACT_MAP_CUTOFF_A)
    ppi_blind, gl_blind = compute_interchain_contacts(*b_blind, cutoff_a=CONTACT_MAP_CUTOFF_A)
    ppi_steer, gl_steer = compute_interchain_contacts(*b_steer, cutoff_a=CONTACT_MAP_CUTOFF_A)

    fig = plt.figure(figsize=(11.4, 5.5), facecolor="white")
    outer = GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)
    gs_a = outer[0].subgridspec(3, 2, height_ratios=[0.045, 0.095, 1.0], width_ratios=[0.04, 1.0], hspace=0.04, wspace=0.03)
    ax_rb_top, ax_gl_a = fig.add_subplot(gs_a[0, 1]), fig.add_subplot(gs_a[1, 1])
    ax_rb_lft, ax_a = fig.add_subplot(gs_a[2, 0]), fig.add_subplot(gs_a[2, 1])

    grad = np.linspace(0.05, 0.95, 256)
    ax_rb_top.imshow(grad[None, :], aspect="auto", cmap="turbo", extent=[1093, 1400, 0, 1])
    ax_rb_top.set_xticks([]); ax_rb_top.set_yticks([])
    for sp in ax_rb_top.spines.values(): sp.set_visible(False)
    ax_rb_top.set_title("9XZG Inter-Chain Contact Map (≤5 Å)", pad=12)
    ax_rb_top.text(-0.08, 1.8, "a", transform=ax_rb_top.transAxes, fontsize=15, fontweight="bold", va="bottom")
    ax_rb_top.text(-0.01, 0.5, "N", transform=ax_rb_top.transAxes, fontsize=8.5, fontweight="bold", color="#1D4ED8", ha="right", va="center")
    ax_rb_top.text(1.01, 0.5, "C", transform=ax_rb_top.transAxes, fontsize=8.5, fontweight="bold", color="#DC2626", ha="left", va="center")

    ax_rb_lft.imshow(grad[:, None], aspect="auto", cmap="turbo", extent=[0, 1, 426, 47])
    ax_rb_lft.set_xticks([]); ax_rb_lft.set_yticks([])
    for sp in ax_rb_lft.spines.values(): sp.set_visible(False)

    ax_gl_a.set_xlim(1093, 1400); ax_gl_a.set_ylim(-0.6, 0.6); ax_gl_a.set_xticks([])
    ax_gl_a.set_yticks([0]); ax_gl_a.set_yticklabels(["TRI-611"], fontsize=8.8, fontweight="bold", color=C_NATIVE)
    ax_gl_a.axhspan(-0.6, 0.6, color="#F8FAFC", zorder=0)
    ax_gl_a.scatter([a for a, _ in gl_cryo], [0]*len(gl_cryo), s=95, color=C_CRYO, edgecolor="#94A3B8", lw=0.6, zorder=2)
    ax_gl_a.scatter([a for a, _ in gl_blind], [0]*len(gl_blind), s=44, color=C_BOLTZ_STEER, marker="D", edgecolor="white", lw=0.4, zorder=3)
    ax_gl_a.scatter([a for a, _ in gl_bio], [0]*len(gl_bio), s=34, color=C_BIOEMU_FPS, marker="o", edgecolor="white", lw=0.4, zorder=4)

    ax_a.grid(True, color="#F1F5F9", lw=0.7, zorder=0)
    ax_a.axvspan(1355, 1396, color="#ECFDF5", alpha=0.65, zorder=0)
    ax_a.scatter([a for a, c, _ in ppi_cryo], [c for a, c, _ in ppi_cryo], s=82, color=C_CRYO, edgecolor="#94A3B8", lw=0.5, zorder=2, label="Cryo-EM 9XZG")
    ax_a.scatter([a for a, c, _ in ppi_blind], [c for a, c, _ in ppi_blind], s=42, color=C_BOLTZ_STEER, marker="D", edgecolor="white", lw=0.4, zorder=3, label="Blind Boltz-2")
    ax_a.scatter([a for a, c, _ in ppi_bio], [c for a, c, _ in ppi_bio], s=32, color=C_BIOEMU_FPS, marker="o", edgecolor="white", lw=0.4, zorder=4, label="BioEmu-2 (0.78)")
    ax_a.text(1292, 108, "P+1 / A-loop\n(0% native)", fontsize=8.8, color="#B45309", fontweight="bold", ha="center")
    ax_a.text(1346, 152, "Lon", fontsize=8.8, color="#047857", fontweight="bold", ha="right")
    ax_a.text(1346, 368, "TBD", fontsize=8.8, color="#047857", fontweight="bold", ha="right")
    ax_a.add_patch(Rectangle((1355, 92), 41, 316, fill=False, edgecolor="#047857", ls="--", lw=1.0, zorder=5))
    ax_a.set_xlim(1093, 1400); ax_a.set_ylim(426, 47)
    ax_a.set_xlabel("ALK Residue Index"); ax_a.set_ylabel("CRBN Residue Index", labelpad=14)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D1D5DB")

    gs_b = outer[1].subgridspec(2, 1, height_ratios=[0.095, 1.0], hspace=0.05)
    ax_gl_b, ax_b = fig.add_subplot(gs_b[0, 0]), fig.add_subplot(gs_b[1, 0])
    ax_gl_b.set_title("Native Degron Interface Zoom", pad=12)
    ax_gl_b.text(-0.20, 1.48, "b", transform=ax_gl_b.transAxes, fontsize=15, fontweight="bold", va="bottom")
    ax_gl_b.set_xlim(1355, 1396); ax_gl_b.set_ylim(-0.6, 0.6); ax_gl_b.set_xticks([])
    ax_gl_b.set_yticks([0]); ax_gl_b.set_yticklabels(["TRI-611"], fontsize=8.8, fontweight="bold", color=C_NATIVE)
    ax_gl_b.axhspan(-0.6, 0.6, color="#F8FAFC", zorder=0)
    ax_gl_b.scatter([a for a, _ in gl_cryo if 1355 <= a <= 1396], [0]*sum(1 for a, _ in gl_cryo if 1355 <= a <= 1396), s=115, color=C_CRYO, edgecolor="#94A3B8", lw=0.6, zorder=2)
    ax_gl_b.scatter([a for a, _ in gl_steer if 1355 <= a <= 1396], [0]*sum(1 for a, _ in gl_steer if 1355 <= a <= 1396), s=52, color=C_BOLTZ_STEER, marker="D", edgecolor="white", lw=0.4, zorder=3)
    ax_gl_b.scatter([a for a, _ in gl_bio if 1355 <= a <= 1396], [0]*sum(1 for a, _ in gl_bio if 1355 <= a <= 1396), s=44, color=C_BIOEMU_FPS, marker="o", edgecolor="white", lw=0.4, zorder=4)

    ax_b.grid(True, color="#F1F5F9", lw=0.7, zorder=0)
    ax_b.scatter([a for a, c, _ in ppi_cryo if 1355 <= a <= 1396], [c for a, c, _ in ppi_cryo if 1355 <= a <= 1396], s=110, color=C_CRYO, edgecolor="#94A3B8", lw=0.6, zorder=2, label="Cryo-EM 9XZG")
    ax_b.scatter([a for a, c, _ in ppi_steer if 1355 <= a <= 1396], [c for a, c, _ in ppi_steer if 1355 <= a <= 1396], s=50, color=C_BOLTZ_STEER, marker="D", edgecolor="white", lw=0.4, zorder=3, label="Steered Boltz-2")
    ax_b.scatter([a for a, c, _ in ppi_bio if 1355 <= a <= 1396], [c for a, c, _ in ppi_bio if 1355 <= a <= 1396], s=42, color=C_BIOEMU_FPS, marker="o", edgecolor="white", lw=0.4, zorder=4, label="BioEmu-2 (0.78)")
    for lab, xy, xytext, ha in [
        ("R1360–F102/I152", (1360, 152), (1365, 118), "left"),
        ("R1382–D149", (1382, 149), (1380, 195), "center"),
        ("D1389–H353", (1389, 353), (1374, 336), "right"),
        ("Y1385–E377", (1385, 377), (1374, 392), "right"),
    ]:
        ax_b.annotate(lab, xy=xy, xytext=xytext, fontsize=8.6, fontweight="bold", color="#1E293B",
                      ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65))
    ax_b.set_xlim(1355, 1396); ax_b.set_ylim(408, 92)
    ax_b.set_xlabel("ALK C-Lobe Turn-Helix Residue Index"); ax_b.set_ylabel("CRBN Residue Index")
    ax_b.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D1D5DB")
    return fig, (ax_a, ax_b)


def plot_figure5_clinical(data_dir: str | Path | None = None):
    """Figure 5: Dedicated Part II Prospective Clinical Discovery Figure (NCT07491497)."""
    apply_nature_style()
    master = load_master_data(data_dir)
    t4 = master["table4_pillar3"]
    wt_sem = master["summary_stats"]["wt3s_bioemu_3rep_dG_tern_sem"]

    fig = plt.figure(figsize=(13.4, 6.2))
    gs = GridSpec(1, 2, width_ratios=[1.18, 1.08], wspace=0.34)

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", x=-0.27, y=1.07)
    y_a = np.arange(len(t4))[::-1]
    ax_a.axvspan(-wt_sem, wt_sem, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_a.axvline(0.0, color="#111111", lw=0.85, zorder=1)
    ax_a.axvline(8.0, color=C_ALERT, ls="--", lw=1.0, alpha=0.85, zorder=1)
    for idx_i, (yi, r) in enumerate(zip(y_a, t4)):
        ddg, dd_pp, dd_br, sem_v, wp = r["ddG_vs_WT3S_mean"], r["ddG_pp_vs_WT3S"], r["ddG_bridge_vs_WT3S"], r["dG_tern_sem"], r["welch_p"]
        is_tier1 = "Tier 1" in r["prospective_classification"]
        is_tki = "G1202R" in r["mutation"]
        pp_c = "#DC2626" if is_tier1 else ("#059669" if is_tki else "#64748B")
        ax_a.barh(yi, dd_pp, height=0.64, color=pp_c, alpha=0.88 if is_tier1 else 0.74, edgecolor="white", lw=0.5,
                  label=r"$\Delta\Delta G_{\mathrm{pp}}$ (CRBN–ALK neo-interface)" if idx_i == 0 else None)
        left_br = dd_pp if (dd_pp * dd_br >= 0) else 0.0
        ax_a.barh(yi, dd_br, left=left_br, height=0.64, color="#F59E0B", alpha=0.92, edgecolor="white", lw=0.5,
                  label=r"$\Delta\Delta G_{\mathrm{bridge}}$ (direct TRI-611 contact)" if idx_i == 0 else None)
        ax_a.errorbar(ddg, yi, xerr=sem_v, fmt="o", ms=3.4, color="#111111", ecolor="#111111", elinewidth=1.05, capsize=2.4, zorder=5)
        if is_tier1 and r.get("pct_pp_neo_interface") is not None:
            stars = "**" if (wp is not None and wp < 0.01) else "*"
            ax_a.text(ddg + sem_v + 0.45, yi, f"{int(round(r['pct_pp_neo_interface']))}% PP{stars}", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#991B1B")
        elif is_tki:
            ax_a.text(ddg + sem_v + 0.55, yi, "Orthogonal TKI ctrl (p = 0.78)", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#047857")
    ax_a.axhline(len(t4) - 5.5, color="#FCA5A5", ls=":", lw=1.1)
    ax_a.axhline(len(t4) - 12.5, color="#86EFAC", ls=":", lw=1.1)
    ax_a.text(24.8, 11.4, "Tier 1: Escape\n(Welch p < 0.025)", ha="right", va="center", fontsize=8.2, fontweight="bold", color="#991B1B")
    ax_a.text(24.8, 2.85, "Tier 2: Moderate / Watch", ha="right", va="bottom", fontsize=8.0, color="#6B7280")
    ax_a.text(24.8, 0.20, "Tier 3: Sensitive", ha="right", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")
    ax_a.set_yticks(y_a); ax_a.set_yticklabels([r["mutation"] + (" (CpG)" if r["is_cpg_hotspot"] else "") for r in t4], fontsize=9.1)
    ax_a.set_xlim(-5.5, 25.5); ax_a.set_xlabel(r"$\Delta\Delta G$ vs. WT (kcal/mol, $n=3 \times 4$ ns, mean $\pm$ SEM)")
    ax_a.set_title("Neo-Interface vs. Direct-Glue Resistance Decomposition", pad=12)
    ax_a.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), frameon=True, facecolor="white", fontsize=8.3)

    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", x=-0.18, y=1.07)
    ax_b.axvspan(-wt_sem, wt_sem, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_b.axvspan(8.0, 21.8, color="#FEE2E2", alpha=0.52, zorder=0)
    ax_b.axvline(0.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax_b.axhline(0.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax_b.axvline(8.0, color=C_ALERT, ls="--", lw=1.0, zorder=1)
    ax_b.scatter(0.0, 0.0, s=48, facecolor="white", edgecolor="#111111", lw=1.3, zorder=4)
    c_off = {
        "ALK R1382G": (0, 16, "center"), "CRBN D149N": (12, -16, "left"), "ALK R1382K": (12, 6, "left"),
        "ALK Y1385H": (8, 15, "left"), "ALK R1360Q": (12, -26, "left"), "CRBN H353Y": (-14, 18, "right"),
        "ALK P1390L": (2, -17, "center"), "ALK R1360W": (8, -22, "left"), "ALK Y1385F": (-12, 9, "right"),
        "ALK Y1385S": (0, 14, "center"), "CRBN F102S": (-8, -20, "right"), "ALK Y1385C": (-12, -4, "right"),
        "CRBN E377K": (2, 30, "center"), "ALK G1202R": (-12, 10, "right"), "ALK D1389N": (12, -5, "left"),
    }
    for r in t4:
        mut, xv, yv, xerr = r["mutation"], r["ddG_vs_WT3S_mean"], r["ddG_bridge_vs_WT3S"], r["dG_tern_sem"]
        is_cpg, is_crbn, is_tki = r["is_cpg_hotspot"], "CRBN" in mut, "G1202R" in mut
        is_tier1 = "Tier 1" in r["prospective_classification"]
        col = C_ALERT if is_tier1 else ("#059669" if (is_tki or "Tier 3" in r["prospective_classification"]) else "#D97706")
        mk, sz = ("s", 86) if is_tki else (("D", 74) if is_crbn else (("*", 150) if is_cpg else ("o", 74)))
        ax_b.errorbar(xv, yv, xerr=xerr, fmt="none", ecolor=col, elinewidth=1.1, alpha=0.55, zorder=3)
        ax_b.scatter(xv, yv, s=sz, marker=mk, facecolor=col, edgecolor="white", lw=0.75, zorder=5)
        ox, oy, ha = c_off[mut]
        short = mut.replace("ALK ", "")
        use_arr = abs(oy) >= 16 or (mut in ("CRBN D149N", "CRBN H353Y", "ALK G1202R"))
        ax_b.annotate(f"{short}*" if is_cpg else short, (xv, yv), xytext=(ox, oy), textcoords="offset points",
                      fontsize=8.6, fontweight="bold" if (is_tier1 or is_tki) else "normal",
                      color="#991B1B" if is_tier1 else ("#047857" if is_tki else ("#1D4ED8" if is_crbn else "#1F2937")),
                      ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6) if use_arr else None)
    ax_b.set_xlim(-5.8, 21.8); ax_b.set_ylim(-1.25, 2.85)
    ax_b.set_xlabel(r"$\Delta\Delta G_{\mathrm{ternary}}$ vs. WT (kcal/mol)")
    ax_b.set_ylabel(r"$\Delta\Delta G_{\mathrm{bridge}}$ (kcal/mol)")
    ax_b.set_title("Prospective NCT07491497 Resistance Map (n = 3)", pad=12)
    return fig, (ax_a, ax_b)


def export_all_figures(
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    formats: Tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    """Generate and save Figures 2–5 and Extended Data Figures 1–2 (Fig 1 is studio PyMOL)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    specs = [
        ("Fig2_benchmark_and_anchoring", plot_figure1),
        ("Fig3_generative_null_controls", plot_figure2),
        ("Fig4_physics_validation_and_sar", plot_figure3),
        ("Fig5_clinical_resistance_atlas", plot_figure5_clinical),
        ("ExtendedData_Fig1_contact_map", plot_extended_data_fig1),
        ("ExtendedData_Fig2_md_convergence_and_salt", plot_extended_data_fig2),
    ]
    for stem, fn in specs:
        fig, _ = fn(data_dir)
        for ext in formats:
            dest = out / f"{stem}.{ext}"
            fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
            written.append(dest)
        plt.close(fig)
    return written
