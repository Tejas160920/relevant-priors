"""Rule-based relevance classifier.

Operates only on study description text + dates. Designed as a strong baseline
and to short-circuit the obvious cases before the LLM sees them.
"""
from __future__ import annotations
from datetime import date
import re
from typing import Optional, Set, Tuple


_MODALITY_PATTERNS: list[Tuple[str, re.Pattern]] = [
    ("MAMMO", re.compile(r"\bMAMMO|\bMAM\b|\bMG\b|\bBREAST\s+TOMO\b|\bTOMO\b")),
    ("PET",   re.compile(r"\bPET\b")),
    ("ECHO",  re.compile(r"\bECHO\b|\bECHOCARD|\bTTE\b|\bTEE\b|\bM[\s-]?MODE\b")),
    ("CT",    re.compile(r"\bCT\b|\bCAT\b")),
    ("MRI",   re.compile(r"\bMRI\b|\bMR\b|\bMRA\b|\bMRCP\b")),
    ("NM",    re.compile(r"\bNM\b|\bSPECT\b|\bNUCLEAR\b|\bSCINTIGRAPH|\bBONE\s+SCAN\b")),
    ("US",    re.compile(r"\bUS\b|\bULTRASOUND\b|\bSONOGRAM\b|\bSONO\b|\bDOPPLER\b")),
    ("XR",    re.compile(r"\bXR\b|\bX-?RAY\b|\bRADIOGRAPH|\bAP/LAT\b|\bAP\s+LAT\b|\b\d\s+VIEW")),
    ("FLUORO",re.compile(r"\bFLUORO\b|\bFLUOROSCOP")),
    ("ANGIO", re.compile(r"\bANGIO|\bARTERIOGRAM\b")),
    ("DEXA",  re.compile(r"\bDEXA\b|\bBONE\s+DENSIT")),
]


_REGION_PATTERNS: list[Tuple[str, re.Pattern]] = [
    ("brain",     re.compile(r"\bBRAIN\b|\bHEAD\b|\bSKULL\b|\bCRANI|\bIAC\b|\bORBIT")),
    ("face",      re.compile(r"\bFACE\b|\bFACIAL\b|\bSINUS\b|\bMAXILLOFAC|\bMANDIBLE\b|\bTMJ\b")),
    ("neck",      re.compile(r"\bNECK\b|\bSOFT\s+TISSUE\s+NECK\b|\bTHYROID\b|\bPAROTID\b")),
    ("c_spine",   re.compile(r"CERVICAL\s+SPINE|\bC\s*SPINE\b|\bCSPINE\b|\bC-?SPINE\b")),
    ("t_spine",   re.compile(r"THORACIC\s+SPINE|\bT\s*SPINE\b|\bTSPINE\b|\bT-?SPINE\b")),
    ("l_spine",   re.compile(r"LUMBAR\s+SPINE|\bL\s*SPINE\b|\bLSPINE\b|\bL-?SPINE\b|\bLUMBOSAC")),
    ("spine_other", re.compile(r"\bSPINE\b|\bSACRUM\b|\bCOCCYX\b|\bSI\s+JOINT")),
    ("chest",     re.compile(r"\bCHEST\b|\bTHORAX\b|\bLUNG\b|\bRIBS?\b|\bSTERNUM\b")),
    ("cardiac",   re.compile(r"\bCARDIAC\b|\bHEART\b|\bCORONARY\b|\bMYO\b|\bMYOCARD|\bAORTA\b|\bAORTIC\b")),
    ("abdomen",   re.compile(r"\bABD\b|\bABDOMEN\b|\bABDOMINAL\b|\bLIVER\b|\bHEPAT|\bPANCREAS|\bSPLEEN\b|\bKIDNEY|\bRENAL\b|\bADRENAL\b|\bGALLBLADDER\b|\bGB\b|\bMRCP\b")),
    ("pelvis",    re.compile(r"\bPELVIS\b|\bPELV\b|\bBLADDER\b|\bUTERUS\b|\bUTERINE\b|\bOVAR|\bPROSTATE\b|\bRECTUM\b|\bRECTAL\b")),
    ("breast",    re.compile(r"\bBREAST\b|\bMAMMO|\bMG\b")),
    ("upper_ext", re.compile(r"\bSHOULDER\b|\bELBOW\b|\bWRIST\b|\bHAND\b|\bFINGER\b|\bHUMERUS\b|\bRADIUS\b|\bULNA\b|\bCLAVICLE\b|\bSCAPULA\b|\bAC\s+JOINT\b|\bUPPER\s+EXTREMITY\b|\bUPPER\s+EXT\b")),
    ("lower_ext", re.compile(r"\bKNEE\b|\bHIP\b|\bANKLE\b|\bFOOT\b|\bTOE\b|\bFEMUR\b|\bTIBIA\b|\bFIBULA\b|\bCALCAN|\bPATELLA\b|\bLOWER\s+EXTREMITY\b|\bLOWER\s+EXT\b")),
    ("vascular",  re.compile(r"\bANGIO|\bVASCULAR\b|\bVENOUS\b|\bARTERIAL\b|\bCAROTID\b|\bAORTOGRAM\b")),
]

# Whole-body or quasi-whole-body imaging: relevant to almost any current study.
_WHOLE_BODY = re.compile(
    r"PET[/\s-]*CT|\bWHOLE\s*BODY\b|SKULL\s*[-\s]*THIGH|SKULLTHIGH|EYE\s*TO\s*THIGH|BASE\s*OF\s*SKULL"
)

# Adjacent / commonly co-read regions. Conservative: only pairs labels confirm.
# Note: chest <-> cardiac is asymmetric in this dataset's labels and is handled via the LLM.
_ADJACENT_REGIONS: Set[frozenset] = {
    frozenset({"abdomen", "pelvis"}),  # nearly always read together
    frozenset({"c_spine", "neck"}),    # cervical spine and soft tissue neck overlap
    frozenset({"brain", "face"}),      # facial bones share window with brain
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.upper().strip())


def detect_modality(desc: str) -> Optional[str]:
    norm = _normalize(desc)
    for label, pat in _MODALITY_PATTERNS:
        if pat.search(norm):
            return label
    return None


def detect_regions(desc: str) -> Set[str]:
    norm = _normalize(desc)
    regions: Set[str] = set()
    for label, pat in _REGION_PATTERNS:
        if pat.search(norm):
            regions.add(label)
    # Collapse generic "spine_other" if a specific spine region already matched.
    if regions & {"c_spine", "t_spine", "l_spine"}:
        regions.discard("spine_other")
    # Mammography always implies breast.
    mod = detect_modality(desc)
    if mod == "MAMMO":
        regions.add("breast")
    if mod == "ECHO":
        regions.add("cardiac")
    return regions


def is_whole_body(desc: str) -> bool:
    norm = _normalize(desc)
    if _WHOLE_BODY.search(norm):
        return True
    # Bone scans cover the entire skeleton — effectively whole-body for prior comparison.
    if re.search(r"\bBONE\s+SCAN\b", norm):
        return True
    return False


def _date_gap_years(a: Optional[str], b: Optional[str]) -> Optional[float]:
    if not a or not b:
        return None
    try:
        da = date.fromisoformat(a[:10])
        db = date.fromisoformat(b[:10])
    except ValueError:
        return None
    return abs((da - db).days) / 365.25


def _regions_overlap(curr: Set[str], prior: Set[str]) -> bool:
    if not curr or not prior:
        return False
    if curr & prior:
        return True
    for c in curr:
        for p in prior:
            if frozenset({c, p}) in _ADJACENT_REGIONS:
                return True
    return False


def heuristic_score(
    current_desc: str,
    prior_desc: str,
    current_date: Optional[str] = None,
    prior_date: Optional[str] = None,
) -> Tuple[float, str]:
    """Return (probability_relevant, reason). Probability in [0, 1]."""
    if not current_desc or not prior_desc:
        return 0.5, "missing description"

    if _normalize(current_desc) == _normalize(prior_desc):
        return 0.95, "identical description"

    curr_mod = detect_modality(current_desc)
    prior_mod = detect_modality(prior_desc)
    curr_regions = detect_regions(current_desc)
    prior_regions = detect_regions(prior_desc)

    # Whole-body imaging is suggestive but not automatic — public labels are stricter
    # than "could possibly be useful," so leave the score moderate and let regions/LLM decide.
    whole_body = is_whole_body(prior_desc) or is_whole_body(current_desc)

    overlap = _regions_overlap(curr_regions, prior_regions)
    same_mod = curr_mod == prior_mod and curr_mod is not None

    gap = _date_gap_years(current_date, prior_date)
    recency_boost = 0.0
    if gap is not None:
        if gap <= 1.0:
            recency_boost = 0.10
        elif gap <= 3.0:
            recency_boost = 0.05
        elif gap > 10.0:
            recency_boost = -0.05

    if overlap and same_mod:
        return min(1.0, 0.88 + recency_boost), "same region + same modality"
    if overlap:
        return min(1.0, 0.72 + recency_boost), "same/adjacent region, different modality"
    if same_mod and not curr_regions and not prior_regions:
        return 0.5, "same modality, regions unknown"  # ambiguous → LLM in hybrid
    if not curr_regions or not prior_regions:
        return 0.4, "regions unknown on one side"     # ambiguous → LLM in hybrid
    return max(0.0, 0.10 + recency_boost), "different region"


def heuristic_predict(
    current_desc: str,
    prior_desc: str,
    current_date: Optional[str] = None,
    prior_date: Optional[str] = None,
    threshold: float = 0.5,
) -> bool:
    score, _ = heuristic_score(current_desc, prior_desc, current_date, prior_date)
    return score >= threshold
