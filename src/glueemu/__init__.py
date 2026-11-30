"""GlueEmu: Zero-crystal generative geometry + explicit-solvent physics for molecular glues."""

from . import constants
from .analysis import load_master_data, load_tables, verify_headline_statistics
from .clinical import classify_clinical_variant, enumerate_1nt_missense
from .fps import SurfacePatch, build_bioemu_contact_yaml, generate_patches_from_file, greedy_fps_patches
from .physics import assign_zinc_ions_to_chains, decompose_ternary_energies, default_md_protocol, principal_axis_so3_rotation
from .plotting import (
    export_all_figures,
    plot_extended_data_fig1,
    plot_figure1,
    plot_figure2,
    plot_figure3,
    plot_figure4,
)
from .structures import compute_interchain_contacts, contact_precision_recall, kabsch_align, parse_cif_atoms, parse_pdb_atoms

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "constants",
    "SurfacePatch",
    "assign_zinc_ions_to_chains",
    "build_bioemu_contact_yaml",
    "classify_clinical_variant",
    "compute_interchain_contacts",
    "contact_precision_recall",
    "decompose_ternary_energies",
    "default_md_protocol",
    "enumerate_1nt_missense",
    "export_all_figures",
    "generate_patches_from_file",
    "greedy_fps_patches",
    "kabsch_align",
    "load_master_data",
    "load_tables",
    "parse_cif_atoms",
    "parse_pdb_atoms",
    "plot_extended_data_fig1",
    "plot_figure1",
    "plot_figure2",
    "plot_figure3",
    "plot_figure4",
    "verify_headline_statistics",
]
