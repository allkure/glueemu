#!/usr/bin/env python3
"""
Phase 3 (35 min on 4xA100): Orthogonal TKI-resistance control + 4th CRBN bridge partner.
  - CLIN11_G1202R (n=3 x 4 ns): Iconic clinical ALK TKI solvent-front resistance mutation
    (~25 A from 1382-1392 C-lobe degron) proving orthogonal resistance axes!
  - CRBN04_H353Y (n=3 x 4 ns): 1-nt somatic CRBN mutation directly opposite ALK D1389.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/alk_glue/scripts")
import score_module1 as S
from run_4gpu_sprint import run_single_arm, TRI611_3S


def build_p3_jobs():
    inp = Path("/workspace/alk_glue/inputs")
    wt_xtc = str(inp / "C01_WT_TRI611_3S_deep/samples.xtc")
    wt_top = str(inp / "C01_WT_TRI611_3S_deep/topology.cif")
    jobs = []
    for tag, mut in [("CLIN11_G1202R", "C:G1202R"), ("CRBN04_H353Y", "B:H353Y")]:
        for ri, sd in enumerate([142, 242, 342], 1):
            jobs.append((f"{tag}_rep{ri}", wt_xtc, wt_top, 4, TRI611_3S, [mut], 4.0, sd, False))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/4")
    ap.add_argument("--out-dir", default="/workspace/alk_glue/physics/sprint_4gpu")
    args = ap.parse_args()

    s_idx, s_tot = (int(x) for x in args.shard.split("/"))
    all_jobs = build_p3_jobs()
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    tot_ns = sum(j[6] for j in my_jobs)
    print(f"[4-GPU Sprint P3] shard={s_idx}/{s_tot} -> {len(my_jobs)}/{len(all_jobs)} jobs ({tot_ns:.0f} ns)", flush=True)

    ref_9xzg = S.load_reference("/workspace/alk_glue/structures/9XZG.cif", "/workspace/alk_glue/structures/4cli.cif")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    for arm, xtc, top, fi, smi, muts, pns, sd, sw3r in my_jobs:
        r = run_single_arm(arm, xtc, top, fi, smi, muts, out_root / arm, pns, sd, ref_9xzg, swap_3r=sw3r)
        results.append(r)
        (out_root / f"results_p3_shard{s_idx}of{s_tot}.json").write_text(json.dumps(results, indent=2))
    print(f"[4-GPU Sprint P3] Shard {s_idx}/{s_tot} FINISHED ({len(results)} jobs)!", flush=True)


if __name__ == "__main__":
    main()
