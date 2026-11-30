"""Pillar 3: Human ALK degron 1-nucleotide SNV enumeration & clinical tier stratification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from .constants import CLINICAL_ESCAPE_DDG_TERNARY_KCAL, CLINICAL_WATCH_DDG_BRIDGE_KCAL

# Exact RefSeq NM_004304 coding codons for the 17 unified 9XZG ternary-interface ALK degron residues (1357–1392)
ALK_INTERFACE_DEGRON_CODONS: Dict[int, str] = {
    1357: "CCT",  # P1357
    1360: "CGG",  # R1360 (methyl-CpG hotspot)
    1363: "ACT",  # T1363
    1364: "CAG",  # Q1364
    1367: "CAA",  # Q1367
    1372: "GAC",  # D1372
    1373: "AGG",  # R1373
    1374: "CCC",  # P1374
    1378: "ATC",  # I1378
    1382: "AGG",  # R1382
    1385: "TAC",  # Y1385
    1386: "TGC",  # C1386
    1388: "CAG",  # Q1388
    1389: "GAC",  # D1389
    1390: "CCG",  # P1390 (methyl-CpG hotspot)
    1391: "GAT",  # D1391
    1392: "GTA",  # V1392
}

# Canonical clinical ATP-pocket ALK TKI resistance positions (crizotinib/alectinib/lorlatinib)
ALK_ATP_TKI_RESISTANCE_RESIS: frozenset[int] = frozenset({
    1123, 1151, 1152, 1156, 1171, 1174, 1196, 1198, 1202, 1203, 1206, 1210, 1245, 1256, 1269,
})

CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


@dataclass(frozen=True)
class SingleNucleotideVariant:
    mutation: str
    resi: int
    wt_aa: str
    mut_aa: str
    wt_codon: str
    mut_codons: List[str]
    is_cpg_hotspot: bool


def enumerate_1nt_missense(
    residue_codons: Mapping[int, str] = ALK_INTERFACE_DEGRON_CODONS,
) -> List[SingleNucleotideVariant]:
    """Enumerate all unique genetically reachable 1-nt missense variants & intra-codon CpG hotspots."""
    variants: List[SingleNucleotideVariant] = []
    for resi in sorted(residue_codons.keys()):
        codon = residue_codons[resi]
        wt_aa = CODON_TABLE[codon]
        by_mut_aa: Dict[str, List[str]] = {}
        cpg_flags: Dict[str, bool] = {}
        for pos in range(3):
            orig_b = codon[pos]
            for alt_b in "ACGT":
                if alt_b == orig_b:
                    continue
                alt_codon = codon[:pos] + alt_b + codon[pos + 1 :]
                mut_aa = CODON_TABLE[alt_codon]
                if mut_aa == "*" or mut_aa == wt_aa:
                    continue
                # Methyl-CpG deamination transition (CG->TG or CG->CA within codon)
                is_cpg = (
                    (orig_b == "C" and alt_b == "T" and pos + 1 < 3 and codon[pos + 1] == "G")
                    or (orig_b == "G" and alt_b == "A" and pos - 1 >= 0 and codon[pos - 1] == "C")
                )
                by_mut_aa.setdefault(mut_aa, []).append(alt_codon)
                cpg_flags[mut_aa] = cpg_flags.get(mut_aa, False) or is_cpg

        for mut_aa, alt_codons in sorted(by_mut_aa.items()):
            variants.append(
                SingleNucleotideVariant(
                    mutation=f"{wt_aa}{resi}{mut_aa}",
                    resi=resi,
                    wt_aa=wt_aa,
                    mut_aa=mut_aa,
                    wt_codon=codon,
                    mut_codons=alt_codons,
                    is_cpg_hotspot=cpg_flags[mut_aa],
                )
            )
    return variants


def classify_clinical_variant(ddg_ternary_kcal: float, ddg_bridge_kcal: float) -> str:
    """Stratify a prospective 1-nt degron variant by ternary and bridge destabilization."""
    if ddg_ternary_kcal >= CLINICAL_ESCAPE_DDG_TERNARY_KCAL:
        return "Tier-1 Escape"
    if ddg_bridge_kcal >= CLINICAL_WATCH_DDG_BRIDGE_KCAL:
        return "Bridge-Loss Watch"
    return "Predicted Tolerated"
