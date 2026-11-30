"""Unified Source Data loaders and statistical verification suite for GlueEmu."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import pandas as pd
from scipy import stats

from .constants import (
    DOCKQ_ACCEPTABLE,
    DOCKQ_MEDIUM,
    SELECTOR_MAX_PVALUE,
    SELECTOR_MIN_SPEARMAN_R,
)


def default_data_dir() -> Path:
    """Resolve the repository `data/` directory relative to the installed package."""
    here = Path(__file__).resolve()
    for parent in (here.parents[2], Path.cwd()):
        cand = parent / "data"
        if (cand / "source_data_master.json").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate `data/source_data_master.json`. Pass `data_dir` explicitly."
    )


def load_master_data(data_dir: str | Path | None = None) -> Dict[str, Any]:
    d = Path(data_dir) if data_dir is not None else default_data_dir()
    return json.loads((d / "source_data_master.json").read_text())


def load_tables(data_dir: str | Path | None = None) -> Dict[str, pd.DataFrame]:
    """Load Tables 1–4, End-to-End Blind Pipeline Table, and Tables S1–S2 as DataFrames."""
    master = load_master_data(data_dir)
    return {
        "Table1_pillar1": pd.DataFrame(master["table1_pillar1"]),
        "Table_end_to_end_blind": pd.DataFrame(master["table_end_to_end_blind"]),
        "Table2_pillar2a": pd.DataFrame(master["table2_pillar2a"]),
        "Table3_pillar2b": pd.DataFrame(master["table3_pillar2b"]),
        "Table4_pillar3": pd.DataFrame(master["table4_pillar3"]),
        "TableS1_gate_b": pd.DataFrame(master["gate_b_patches"]),
        "TableS2_kinome_3d": pd.DataFrame(master["kinome_3d"]),
    }


def verify_headline_statistics(data_dir: str | Path | None = None) -> Dict[str, Any]:
    """Recompute and audit every headline statistical claim directly from Source Data."""
    master = load_master_data(data_dir)
    t1 = master["table1_pillar1"]
    t_blind = master["table_end_to_end_blind"]
    t2 = master["table2_pillar2a"]
    gb = master["gate_b_verdict"]
    zn = master["zn_sensitivity_10dw"]

    b_blind = [r["blind_boltz2_max_DockQ"] for r in t1]
    b_steer = [r["steered_boltz2_max_DockQ"] for r in t1]
    be_fps = [r["fps_bioemu2_max_DockQ"] for r in t1]

    n_bioemu_23 = sum(1 for v in be_fps if v >= DOCKQ_ACCEPTABLE)
    n_bioemu_49 = sum(1 for v in be_fps if v >= DOCKQ_MEDIUM)
    n_boltz_blind_49 = sum(1 for v in b_blind if v >= DOCKQ_MEDIUM)
    n_boltz_steer_49 = sum(1 for v in b_steer if v >= DOCKQ_MEDIUM)

    # Primary target-level paired Wilcoxon signed-rank tests (n = 10 targets)
    w_vs_blind = stats.wilcoxon(be_fps, b_blind)
    w_vs_steer = stats.wilcoxon(be_fps, b_steer)
    _, fisher_targets_49_vs_blind = stats.fisher_exact([[n_bioemu_49, 10 - n_bioemu_49], [n_boltz_blind_49, 10 - n_boltz_blind_49]])
    _, fisher_targets_49_vs_steer = stats.fisher_exact([[n_bioemu_49, 10 - n_bioemu_49], [n_boltz_steer_49, 10 - n_boltz_steer_49]])

    # Descriptive per-sample hit yields on the 4 non-canonical targets (NO pseudoreplicated p-value)
    nc_rows = [r for r in t1 if "Non-canonical" in r["category"]]
    be_hits = sum(int(r["fps_bioemu2_hits_ge23"].split("/")[0]) for r in nc_rows)
    be_tot = sum(int(r["fps_bioemu2_hits_ge23"].split("/")[1]) for r in nc_rows)
    b2_hits = sum(int(r["steered_boltz2_hits_ge23"].split("/")[0]) for r in nc_rows)
    b2_tot = sum(int(r["steered_boltz2_hits_ge23"].split("/")[1]) for r in nc_rows)

    # End-to-end zero-oracle blind seed recovery
    blind_seeds_acceptable = sum(1 for r in t_blind if r["pre_md_seed_DockQ"] >= DOCKQ_ACCEPTABLE)

    # Blind patch ranking by ΔG_bridge across 3/3 non-canonical targets
    complexes = sorted({r["complex"] for r in t2})
    bridge_rank1_native = 0
    for cx in complexes:
        sub = [r for r in t2 if r["complex"] == cx]
        top_br = min(sub, key=lambda x: x["mean_dG_bridge_kcal"])
        if top_br["is_native"]:
            bridge_rank1_native += 1

    # Gate B selector validation check
    sp_r = float(gb["spearman_neg_drift"]["r"])
    sp_p = float(gb["spearman_neg_drift"]["p"])
    gate_b_valid = (sp_r >= SELECTOR_MIN_SPEARMAN_R) and (sp_p < SELECTOR_MAX_PVALUE)

    return {
        "n_complexes": len(t1),
        "bioemu_fps_acceptable": n_bioemu_23,
        "bioemu_fps_medium": n_bioemu_49,
        "boltz2_blind_medium": n_boltz_blind_49,
        "boltz2_steered_medium": n_boltz_steer_49,
        "wilcoxon_p_targets_vs_blind_boltz": round(float(w_vs_blind.pvalue), 5),
        "wilcoxon_p_targets_vs_steered_boltz": round(float(w_vs_steer.pvalue), 5),
        "fisher_p_targets_ge49_vs_blind_boltz": round(float(fisher_targets_49_vs_blind), 5),
        "fisher_p_targets_ge49_vs_steered_boltz": round(float(fisher_targets_49_vs_steer), 5),
        "nc4_bioemu_hits_descriptive": f"{be_hits}/{be_tot}",
        "nc4_boltz2_steered_hits_descriptive": f"{b2_hits}/{b2_tot}",
        "blind_patch_rank1_by_dG_bridge": f"{bridge_rank1_native}/{len(complexes)}",
        "blind_pre_md_seeds_acceptable": f"{blind_seeds_acceptable}/{len(t_blind)}",
        "zn_sensitivity_10dw_dG_tern_shift_kcal": zn["FPS03_dG_tern_shift_kcal"],
        "zn_sensitivity_10dw_dG_bridge_shift_kcal": zn["FPS09_dG_bridge_shift_kcal"],
        "gate_b_spearman_r": sp_r,
        "gate_b_spearman_p": sp_p,
        "gate_b_selector_status": "VALIDATED" if gate_b_valid else "FAILED_NULL_CONTROL",
    }
