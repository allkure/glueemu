"""Command-line interface for the GlueEmu package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import verify_headline_statistics
from .clinical import ALK_ATP_TKI_RESISTANCE_RESIS, enumerate_1nt_missense
from .constants import FPS_COVER_RADIUS_A
from .fps import generate_patches_from_file
from .plotting import export_all_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glueemu",
        description="GlueEmu: Zero-crystal generative geometry + explicit-solvent physics for molecular glues.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Verify headline statistics & invariants from Source Data.")
    p_audit.add_argument("--data-dir", type=Path, default=None)

    p_figs = sub.add_parser("figures", help="Reproduce Figures 1–4 and Extended Data Figure 1.")
    p_figs.add_argument("--out-dir", type=Path, default=Path("output_figures"))
    p_figs.add_argument("--data-dir", type=Path, default=None)

    p_fps = sub.add_parser("fps", help="Run zero-oracle greedy FPS on a blind target monomer PDB/mmCIF.")
    p_fps.add_argument("structure", type=Path)
    p_fps.add_argument("--chain", default="C")
    p_fps.add_argument("--radius", type=float, default=FPS_COVER_RADIUS_A)

    sub.add_parser("clinical-atlas", help="Enumerate genetically reachable 1-nt ALK degron SNVs & CpG hotspots.")

    args = parser.parse_args(argv)
    if args.command == "audit":
        stats = verify_headline_statistics(args.data_dir)
        print(json.dumps(stats, indent=2))
        return 0
    if args.command == "figures":
        written = export_all_figures(args.out_dir, args.data_dir)
        for p in written:
            print(f"Wrote {p}")
        return 0
    if args.command == "fps":
        patches = generate_patches_from_file(args.structure, target_chain=args.chain, cover_radius_a=args.radius)
        for patch in patches:
            print(f"FPS{patch.patch_index:02d}: {patch.center_resn}{patch.center_resi} (neighbors={patch.neighbor_resis})")
        return 0
    if args.command == "clinical-atlas":
        variants = enumerate_1nt_missense()
        cpg = [v for v in variants if v.is_cpg_hotspot]
        atp_overlap = [v for v in variants if v.resi in ALK_ATP_TKI_RESISTANCE_RESIS]
        print(f"Total 1-nt ALK degron missense variants: {len(variants)}")
        print(f"Methyl-CpG hotspot variants: {len(cpg)} ({', '.join(v.mutation for v in cpg)})")
        print(f"Overlap with ATP-pocket TKI mutations: {len(atp_overlap)}/{len(variants)}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
