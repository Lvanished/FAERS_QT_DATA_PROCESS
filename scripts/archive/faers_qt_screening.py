#!/usr/bin/env python3
"""
=============================================================================
FAERS QT/QTc Prolongation & Torsade de Pointes (TdP) Screening Pipeline
=============================================================================
Pharmacovigilance signal detection for drug-induced QT prolongation,
Torsade de Pointes, and related ventricular arrhythmias.

This script:
  1. Reads FAERS ASCII tables (DEMO, DRUG, REAC, OUTC, INDI)
  2. Screens REAC.pt for QT/TdP-related adverse events using 4-layered rules
  3. Links REAC → DRUG → DEMO via primaryid / caseid
  4. Deduplicates reports (by caseid, latest fda_dt)
  5. Outputs clean analysis datasets + summary statistics

IMPORTANT DISCLAIMER:
  FAERS is a spontaneous reporting database. Results represent REPORTED
  ASSOCIATIONS / PHARMACOVIGILANCE SIGNALS only — NOT confirmed causality
  and NOT true incidence rates.

Author: Pharmacovigilance Data Analysis Pipeline
Date:   2026-07-03
=============================================================================
"""

import pandas as pd
import numpy as np
import re
import os
import sys
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_DIR    = PROJECT_ROOT
OUTPUT_DIR  = os.path.join(PROJECT_ROOT, "output")

# Process all available quarters (auto-detected)
from faers_utils import get_quarter_dirs
QUARTER_DIRS = get_quarter_dirs()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Column subsets ─────────────────────────────────────────────────────────
DEMO_USECOLS = [
    "primaryid", "caseid", "event_dt", "fda_dt",
    "sex", "age", "age_cod", "age_grp",
    "reporter_country", "occr_country",
]

DRUG_USECOLS = [
    "primaryid", "caseid", "drug_seq", "role_cod",
    "drugname", "prod_ai",
]

REAC_USECOLS = ["primaryid", "caseid", "pt"]
OUTC_USECOLS = ["primaryid", "caseid", "outc_cod"]
INDI_USECOLS = ["primaryid", "caseid", "indi_drug_seq", "indi_pt"]

# ============================================================================
# LAYERED SCREENING LEXICON
# ============================================================================

# ── Layer 1: Strict QT/QTc prolongation ────────────────────────────────────
LAYER1_HIGH_QT = {
    "ELECTROCARDIOGRAM QT PROLONGED",
    "ECG QT PROLONGED",
    "ELECTROCARDIOGRAM QT INTERVAL PROLONGED",
    "QT INTERVAL PROLONGED",
    "QT PROLONGATION",
    "CORRECTED QT INTERVAL PROLONGED",
    "QTC PROLONGED",
    "LONG QT SYNDROME",
    "ACQUIRED LONG QT SYNDROME",
    "DRUG-INDUCED LONG QT SYNDROME",
    "LONG QT SYNDROME ACQUIRED",
}

# ── Layer 2: TdP / definite QT-related severe arrhythmia ───────────────────
LAYER2_HIGH_TDP = {
    "TORSADE DE POINTES",
    "TORSADES DE POINTES",
    "TORSADE DE POINTES/QT PROLONGATION",
    "VENTRICULAR TACHYCARDIA TORSADE DE POINTES",
    "POLYMORPHIC VENTRICULAR TACHYCARDIA",
}

# ── Layer 3: MedDRA narrow SMQ "Torsade de pointes/QT prolongation" ────────
LAYER3_SMQ_NARROW = {
    "ELECTROCARDIOGRAM QT PROLONGED",
    "VENTRICULAR TACHYCARDIA",
    "TORSADE DE POINTES",
    "LONG QT SYNDROME",
    "ELECTROCARDIOGRAM QT INTERVAL ABNORMAL",
    "LONG QT SYNDROME CONGENITAL",
}

# ── Congenital LQT — flagged separately for sensitivity / exclusion ────────
CONGENITAL_LQT_TERMS = {
    "LONG QT SYNDROME CONGENITAL",
    "CONGENITAL LONG QT SYNDROME",
    "FAMILIAL LONG QT SYNDROME",
    "HEREDITARY LONG QT SYNDROME",
}

# ── Layer 4: Broad ECG / ventricular arrhythmia — low-confidence candidate ─
LAYER4_BROAD_CANDIDATE = {
    "ELECTROCARDIOGRAM ABNORMAL",
    "ELECTROCARDIOGRAM REPOLARISATION ABNORMALITY",
    "ELECTROCARDIOGRAM ST SEGMENT ABNORMAL",
    "ELECTROCARDIOGRAM ST SEGMENT ELEVATION",
    "ELECTROCARDIOGRAM ST SEGMENT DEPRESSION",
    "ELECTROCARDIOGRAM T WAVE ABNORMAL",
    "ELECTROCARDIOGRAM T WAVE INVERSION",
    "ELECTROCARDIOGRAM T WAVE PEAKED",
    "ELECTROCARDIOGRAM U WAVE ABNORMAL",
    "ELECTROCARDIOGRAM U WAVES",
    "VENTRICULAR ARRHYTHMIA",
    "VENTRICULAR TACHYCARDIA",
    "VENTRICULAR FIBRILLATION",
    "CARDIAC ARREST",
    "SUDDEN CARDIAC DEATH",
    "SUDDEN DEATH",
    "SYNCOPE",
    "PALPITATIONS",
    "ARRHYTHMIA",
    "HEART RATE IRREGULAR",
    "CARDIO-RESPIRATORY ARREST",
}

# ============================================================================
# FUZZY / REGEX PATTERNS — catch variants not in exact dictionaries
# ============================================================================
# Applied only to PTs NOT matched by exact classification.
# Ordered from highest to lowest specificity to assign the best label.

FUZZY_PATTERNS = [
    # ── QT prolongation ──────────────────────────────────────────────────
    (r"\bQT\s*C?\s*(INTERVAL\s*)?PROLONG",                                   "high_qt"),
    (r"\bQT\s*C?\s*PROLONGATION\b",                                          "high_qt"),
    (r"\bQTC?\s*(INTERVAL\s*)?INCREASED\b",                                  "high_qt"),
    (r"\bQTC?\s*(INTERVAL\s*)?ABNORMAL\b",                                   "high_qt"),
    (r"\bPROLONG(ED|ATION)\s*QT",                                            "high_qt"),
    (r"\bLONG\s*QT\b(?!\s*SYNDROME)",                                        "high_qt"),
    (r"\bQT\s*INTERVAL\s*(ABNORMAL|INCREASED)\b",                            "high_qt"),
    (r"\bCORRECTED\s*QT\b",                                                  "high_qt"),

    # ── TdP ──────────────────────────────────────────────────────────────
    (r"\bTORSAD(E|ES)\s*(DE\s*)?POINTES?\b",                                 "high_tdp"),
    (r"\bTORSAD(E|ES)\b",                                                    "high_tdp"),
    (r"\bTDP\b",                                                             "high_tdp"),
    (r"\bPOLYMORPHIC\s*VENTRICULAR\s*TACHYCARDIA\b",                         "high_tdp"),

    # ── Acquired / drug-induced long QT ──────────────────────────────────
    (r"\b(ACQUIRED|DRUG.INDUCED)\s*LONG\s*QT\s*SYNDROME\b",                  "high_qt"),

    # ── Congenital long QT (flag for exclusion) ──────────────────────────
    (r"\bCONGENITAL\s*LONG\s*QT\b",                                          "smq_narrow"),
    (r"\bFAMILIAL\s*LONG\s*QT\b",                                            "smq_narrow"),

    # ── Ventricular arrhythmias ──────────────────────────────────────────
    (r"\bVENTRICULAR\s*TACHYCARDIA\b",                                       "broad_candidate"),
    (r"\bVENTRICULAR\s*FIBRILLATION\b",                                      "broad_candidate"),
    (r"\bVENTRICULAR\s*ARRHYTHMIA\b",                                        "broad_candidate"),
    (r"\bSUDDEN\s*(CARDIAC|UNEXPLAINED)?\s*DEATH\b",                         "broad_candidate"),
    (r"\bCARDIAC\s*ARREST\b",                                                "broad_candidate"),
    (r"\bCARDIO.?RESPIRATORY\s*ARREST\b",                                    "broad_candidate"),

    # ── ECG repolarisation / wave abnormalities ──────────────────────────
    (r"\bECG\s*QT\s*(INTERVAL\s*)?(ABNORMAL|PROLONG)",                       "broad_candidate"),
    (r"\bELECTROCARDIOGRAM\s*QT\s*(INTERVAL\s*)?(ABNORMAL|PROLONG)",         "broad_candidate"),
    (r"\bREPOLARISATION\s*ABNORMAL",                                         "broad_candidate"),
    (r"\bT\s*WAVE\s*(ABNORMAL|INVERSION|INVERTED|NEGATIVE|PROMINENT)\b",     "broad_candidate"),
    (r"\bU\s*WAVE\s*(ABNORMAL|PROMINENT|VISIBLE)\b",                         "broad_candidate"),
    (r"\bST\s*SEGMENT\s*(ABNORMAL|ELEVAT|DEPRESS)\b",                        "broad_candidate"),
    (r"\bELECTROCARDIOGRAM\s*(ABNORMAL|REPOLAR)\b",                          "broad_candidate"),

    # ── Arrhythmia / syncope ─────────────────────────────────────────────
    (r"\bARRHYTHMIA\b",                                                      "broad_candidate"),
    (r"\b(IRREGULAR|ABNORMAL)\s*HEART\s*(RATE|RHYTHM|BEAT)\b",               "broad_candidate"),
    (r"\bSYNCOPE\b",                                                         "broad_candidate"),
    (r"\bPALPITATIONS?\b",                                                   "broad_candidate"),
]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def strip_trailing_dollar(line: str) -> str:
    """Strip trailing '$' from a line (FAERS ASCII line terminator)."""
    return line.rstrip("$")


def read_single_faers_file(filepath: str, usecols: list = None) -> pd.DataFrame:
    """
    Read a single FAERS ASCII file with '$' delimiter.

    Handles the FAERS quirk where '$' acts as both field separator and
    (sometimes) line terminator.  Trailing empty columns are dropped.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()

    # Replace '$' + newline with just newline (the trailing field sep)
    cleaned = re.sub(r"\$\r?\n", "\n", raw)
    # Also handle isolated trailing '$' before EOF
    cleaned = re.sub(r"\$$", "", cleaned, count=1)

    from io import StringIO
    df = pd.read_csv(
        StringIO(cleaned),
        sep="$",
        dtype=str,
        engine="python",
        encoding="utf-8",
        na_filter=False,
        usecols=usecols,
        on_bad_lines="warn",
    )

    # Strip whitespace from all string columns
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()

    df = df.dropna(how="all").reset_index(drop=True)

    for col in ["primaryid", "caseid"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.replace('"', "")

    return df


def read_faers_ascii(table_prefix: str, quarter_dirs: list, usecols: list = None) -> pd.DataFrame:
    """
    Find and concatenate a FAERS table across all quarter directories.

    table_prefix: e.g. "DEMO", "DRUG", "REAC", "OUTC", "INDI"
    Returns a single concatenated DataFrame.
    """
    import glob
    frames = []
    for qdir in quarter_dirs:
        pattern = os.path.join(qdir, f"{table_prefix}*.txt")
        matches = glob.glob(pattern)
        for fp in matches:
            qname = os.path.basename(qdir)
            try:
                df = read_single_faers_file(fp, usecols=usecols)
                df["_quarter"] = qname
                frames.append(df)
            except Exception as e:
                print(f"    [WARN] Could not read {fp}: {e}")

    if not frames:
        print(f"    [WARN] No files found for {table_prefix}")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    print(f"  {table_prefix:<6s} → {len(combined):>10,} rows × {len(combined.columns)} cols  "
          f"(from {len(frames)} file(s) across {len(quarter_dirs)} quarter(s))")
    return combined


def normalize_pt(pt_str) -> str:
    """
    Normalize a MedDRA PT for matching.
    - Uppercase
    - Strip leading/trailing whitespace
    - Collapse multiple spaces / tabs
    - Remove stray non-word characters (preserve / and -)
    """
    if pd.isna(pt_str) or str(pt_str).strip() == "":
        return ""
    s = str(pt_str).upper().strip()
    s = re.sub(r"\s+", " ", s)                    # collapse whitespace
    s = re.sub(r"[^\w\s/\-]", "", s)               # remove punctuation except / -
    s = s.strip()
    return s


def classify_pt_exact(normalized: str) -> tuple:
    """
    Classify a normalized PT with exact-match against layered dictionaries.

    Returns
    -------
    (evidence_level, qt_flag, tdp_flag, broad_flag, is_congenital)

    Priority: L1 (high_qt) > L2 (high_tdp) > L3 (smq_narrow) > L4 (broad).
    """
    is_congenital = normalized in CONGENITAL_LQT_TERMS

    if normalized in LAYER1_HIGH_QT:
        return ("high_qt",          True,  False, False, is_congenital)
    if normalized in LAYER2_HIGH_TDP:
        return ("high_tdp",         False, True,  False, is_congenital)
    if normalized in LAYER3_SMQ_NARROW:
        return ("smq_narrow",       True,  False, False, is_congenital)
    if normalized in LAYER4_BROAD_CANDIDATE:
        return ("broad_candidate",  False, False, True,  is_congenital)

    return (None, False, False, False, is_congenital)


def classify_pt_fuzzy(normalized: str) -> tuple | None:
    """
    Apply regex / fuzzy matching to catch PT variants not in the exact lists.

    Returns
    -------
    (evidence_level, qt_flag, tdp_flag, broad_flag) or None
    """
    for pattern, level in FUZZY_PATTERNS:
        if re.search(pattern, normalized, re.IGNORECASE):
            if level == "high_qt":
                return ("high_qt",          True,  False, False)
            elif level == "high_tdp":
                return ("high_tdp",         False, True,  False)
            elif level == "smq_narrow":
                return ("smq_narrow",       True,  False, False)
            elif level == "broad_candidate":
                return ("broad_candidate",  False, False, True)
    return None


def deduplicate_demo(demo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Deduplicate the DEMO table.

    Rule:
      - Group by caseid
      - Keep the record with the **latest** fda_dt
      - Tie-break: largest primaryid (numeric)

    Returns
    -------
    (dedup_demo, report_dict)
    """
    n_before = len(demo)
    n_cases_before = demo["caseid"].nunique()

    df = demo.copy()

    # Parse dates
    df["_fda_dt_parsed"] = pd.to_datetime(df["fda_dt"], errors="coerce")
    df["_primaryid_num"]  = pd.to_numeric(df["primaryid"], errors="coerce").fillna(0)

    # Sort: caseid ASC, fda_dt DESC, primaryid DESC
    df = df.sort_values(
        ["caseid", "_fda_dt_parsed", "_primaryid_num"],
        ascending=[True, False, False],
    )

    # Keep first per caseid
    df = df.drop_duplicates(subset="caseid", keep="first")

    # Drop helpers
    df = df.drop(columns=["_fda_dt_parsed", "_primaryid_num"], errors="ignore")

    n_after = len(df)
    n_cases_after = df["caseid"].nunique()

    report = {
        "demo_rows_before": n_before,
        "demo_rows_after":  n_after,
        "cases_before":     n_cases_before,
        "cases_after":      n_cases_after,
        "rows_dropped":     n_before - n_after,
    }
    return df, report


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    banner = "=" * 72
    print(banner)
    print("  FAERS QT/QTc Prolongation & Torsade de Pointes Screening")
    print(banner)
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Data:  {BASE_DIR}")
    print(f"  Out:   {OUTPUT_DIR}")
    print(f"  Quarters found: {len(QUARTER_DIRS)} — {[os.path.basename(d) for d in QUARTER_DIRS]}")
    print()

    # ==================================================================
    # STEP 1 — Read FAERS tables (all quarters)
    # ==================================================================
    print("[Step 1] Loading FAERS ASCII tables (all quarters) …")
    print("-" * 40)

    demo = read_faers_ascii("DEMO", QUARTER_DIRS, usecols=DEMO_USECOLS)
    drug = read_faers_ascii("DRUG", QUARTER_DIRS, usecols=DRUG_USECOLS)
    reac = read_faers_ascii("REAC", QUARTER_DIRS, usecols=REAC_USECOLS)
    outc = read_faers_ascii("OUTC", QUARTER_DIRS, usecols=OUTC_USECOLS)
    indi = read_faers_ascii("INDI", QUARTER_DIRS, usecols=INDI_USECOLS)

    print(f"\n  Totals → DEMO={len(demo):,}  DRUG={len(drug):,}  "
          f"REAC={len(reac):,}  OUTC={len(outc):,}  INDI={len(indi):,}")

    # ==================================================================
    # STEP 2 — Normalize REAC.pt & classify
    # ==================================================================
    print(f"\n[Step 2] Screening REAC terms for QT/TdP events …")
    print("-" * 40)

    reac["original_pt"]    = reac["pt"].str.strip()
    reac["normalized_pt"]  = reac["pt"].apply(normalize_pt)

    n_total_reac  = len(reac)
    n_unique_pt   = reac["normalized_pt"].nunique()
    print(f"  Total REAC records : {n_total_reac:>10,}")
    print(f"  Unique PT terms    : {n_unique_pt:>10,}")

    # --- Exact-match classification ---
    exact = reac["normalized_pt"].apply(classify_pt_exact)
    reac["evidence_level"]      = exact.apply(lambda x: x[0])
    reac["qt_event_flag"]       = exact.apply(lambda x: x[1])
    reac["tdp_event_flag"]      = exact.apply(lambda x: x[2])
    reac["broad_candidate_flag"] = exact.apply(lambda x: x[3])
    reac["is_congenital_lqt"]   = exact.apply(lambda x: x[4])

    n_exact = (reac["evidence_level"].notna()).sum()
    print(f"  Exact matched       : {n_exact:>10,}")

    # --- Fuzzy match for still-unmatched rows ---
    unmatched = reac["evidence_level"].isna()
    fuzzy_res = reac.loc[unmatched, "normalized_pt"].apply(classify_pt_fuzzy)

    for idx, result in fuzzy_res.items():
        if result is not None:
            reac.at[idx, "evidence_level"]       = result[0]
            reac.at[idx, "qt_event_flag"]        = result[1]
            reac.at[idx, "tdp_event_flag"]       = result[2]
            reac.at[idx, "broad_candidate_flag"] = result[3]

    n_fuzzy = ((reac["evidence_level"].notna()) & unmatched).sum()
    print(f"  Fuzzy matched (add) : {n_fuzzy:>10,}")

    # --- Keep matched only ---
    reac_matched = reac[reac["evidence_level"].notna()].copy()
    print(f"  TOTAL matched REAC  : {len(reac_matched):>10,}")

    # --- Print evidence-level breakdown ---
    print("\n  Evidence-level breakdown:")
    for lvl in ["high_qt", "high_tdp", "smq_narrow", "broad_candidate"]:
        cnt = (reac_matched["evidence_level"] == lvl).sum()
        print(f"    {lvl:<22s} {cnt:>8,}")

    # --- List unique PTs per evidence level ---
    print("\n  Unique PTs by evidence level:")
    for lvl in ["high_qt", "high_tdp", "smq_narrow", "broad_candidate"]:
        pts = sorted(reac_matched.loc[
            reac_matched["evidence_level"] == lvl, "original_pt"
        ].unique())
        print(f"\n    [{lvl}]  ({len(pts)} unique PTs)")
        for pt in pts[:60]:
            print(f"      • {pt}")
        if len(pts) > 60:
            print(f"      … and {len(pts) - 60} more")

    # ==================================================================
    # STEP 3 — Deduplicate DEMO
    # ==================================================================
    print(f"\n[Step 3] Deduplicating DEMO (by caseid, latest fda_dt) …")
    print("-" * 40)

    demo_dedup, dedup_rpt = deduplicate_demo(demo)

    print(f"  DEMO rows — before dedup : {dedup_rpt['demo_rows_before']:>10,}")
    print(f"  DEMO rows — after  dedup : {dedup_rpt['demo_rows_after']:>10,}")
    print(f"  Unique cases — before    : {dedup_rpt['cases_before']:>10,}")
    print(f"  Unique cases — after     : {dedup_rpt['cases_after']:>10,}")
    print(f"  Rows dropped             : {dedup_rpt['rows_dropped']:>10,}")

    # ==================================================================
    # STEP 4 — Join REAC → DRUG → DEMO
    # ==================================================================
    print(f"\n[Step 4] Joining REAC → DRUG → DEMO …")
    print("-" * 40)

    # REAC + DRUG
    rd = reac_matched.merge(drug, on=["primaryid", "caseid"], how="inner")
    print(f"  After REAC ⋈ DRUG  : {len(rd):>10,} rows")

    # + DEMO (dedup'ed)
    rdd = rd.merge(demo_dedup, on=["primaryid", "caseid"], how="inner")
    print(f"  After + DEMO       : {len(rdd):>10,} rows")

    # + OUTC (pivot to wide: one column per outcome code)
    outc_pivot = (
        outc.groupby(["primaryid", "caseid"])["outc_cod"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    # Standardise outcome columns
    for std in ["DE", "LT", "HO", "DS", "OT"]:
        if std not in outc_pivot.columns:
            outc_pivot[std] = 0
    outc_pivot.columns = ["primaryid", "caseid"] + [
        f"outc_{c}" for c in outc_pivot.columns[2:]
    ]

    rdd = rdd.merge(outc_pivot, on=["primaryid", "caseid"], how="left")
    for oc in ["outc_DE", "outc_LT", "outc_HO", "outc_DS", "outc_OT"]:
        if oc not in rdd.columns:
            rdd[oc] = 0
        rdd[oc] = rdd[oc].fillna(0).astype(int)

    print(f"  After + OUTC       : {len(rdd):>10,} rows")

    # ==================================================================
    # STEP 5 — Build final labels & clean columns
    # ==================================================================
    print(f"\n[Step 5] Building final labels …")
    print("-" * 40)

    df = rdd.copy()

    # --- Composite labels ---
    df["label_qt_strict"] = (
        (df["evidence_level"].isin(["high_qt", "high_tdp", "smq_narrow"]))
        & (~df["is_congenital_lqt"])
    ).astype(int)

    df["label_tdp"] = (
        (df["evidence_level"] == "high_tdp") | (df["tdp_event_flag"] == True)
    ).astype(int)

    df["label_broad"] = df["broad_candidate_flag"].astype(int)
    df["label_congenital_lqt"] = df["is_congenital_lqt"].astype(int)

    # --- Drug-role category (human-readable) ---
    role_map = {
        "PS": "Primary Suspect",
        "SS": "Secondary Suspect",
        "C":  "Concomitant",
        "I":  "Interacting",
    }
    df["drug_role_category"] = df["role_cod"].map(role_map).fillna("Unknown")

    # --- Output column ordering ---
    out_cols = [
        "primaryid", "caseid", "fda_dt", "event_dt",
        "sex", "age", "age_cod", "age_grp",
        "drugname", "prod_ai", "role_cod", "drug_role_category", "drug_seq",
        "original_pt", "normalized_pt", "evidence_level",
        "qt_event_flag", "tdp_event_flag", "broad_candidate_flag",
        "label_qt_strict", "label_tdp", "label_broad", "label_congenital_lqt",
        "outc_DE", "outc_LT", "outc_HO", "outc_DS", "outc_OT",
        "is_congenital_lqt",
        "reporter_country", "occr_country",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    df_out = df[out_cols].sort_values(["caseid", "drug_seq"]).reset_index(drop=True)

    print(f"  Final output  : {len(df_out):,} rows × {len(df_out.columns)} cols")

    # ==================================================================
    # STEP 6 — Summary statistics
    # ==================================================================
    print(f"\n[Step 6] Summary statistics …")
    print("-" * 40)

    n_rows         = len(df_out)
    n_pid          = df_out["primaryid"].nunique()
    n_cid          = df_out["caseid"].nunique()
    n_drugs        = df_out["drugname"].nunique()
    n_prod_ai      = df_out["prod_ai"].nunique()
    n_qt_strict    = df_out["label_qt_strict"].sum()
    n_tdp          = df_out["label_tdp"].sum()
    n_broad        = df_out["label_broad"].sum()
    n_cong         = df_out["label_congenital_lqt"].sum()
    n_qt_cases     = df_out.loc[df_out["label_qt_strict"] == 1, "caseid"].nunique()
    n_tdp_cases    = df_out.loc[df_out["label_tdp"] == 1, "caseid"].nunique()
    n_broad_cases  = df_out.loc[df_out["label_broad"] == 1, "caseid"].nunique()

    evidence_stats = df_out["evidence_level"].value_counts().to_dict()
    role_stats     = df_out["role_cod"].value_counts().to_dict()

    ps_only   = df_out[df_out["role_cod"] == "PS"]
    n_ps_rows = len(ps_only)

    print(f"  Total rows                : {n_rows:>10,}")
    print(f"  Unique primaryid          : {n_pid:>10,}")
    print(f"  Unique caseid             : {n_cid:>10,}")
    print(f"  Unique drug names         : {n_drugs:>10,}")
    print(f"  Unique active ingredients : {n_prod_ai:>10,}")
    print(f"  QT strict pairs           : {n_qt_strict:>10,}")
    print(f"  QT strict cases           : {n_qt_cases:>10,}")
    print(f"  TdP pairs                 : {n_tdp:>10,}")
    print(f"  TdP cases                 : {n_tdp_cases:>10,}")
    print(f"  Broad candidate pairs     : {n_broad:>10,}")
    print(f"  Broad candidate cases     : {n_broad_cases:>10,}")
    print(f"  Congenital LQT pairs      : {n_cong:>10,}")
    print(f"  PS-only rows              : {n_ps_rows:>10,}")

    # ==================================================================
    # STEP 7 — Drug-QT count table
    # ==================================================================
    print(f"\n[Step 7] Building drug-QT count table (PS only) …")
    print("-" * 40)

    ps_qt = ps_only[ps_only["label_qt_strict"] == 1]

    drug_qt = (
        ps_qt.groupby("prod_ai")
        .agg(
            qt_reports =("primaryid", "nunique"),
            qt_cases   =("caseid",    "nunique"),
            tdp_reports=("label_tdp", "sum"),
            broad_reports=("label_broad", "sum"),
        )
        .reset_index()
    )

    # Total PS reports per drug (all FAERS, not just QT)
    drug_ps_all = drug[drug["role_cod"] == "PS"].merge(
        demo_dedup[["primaryid", "caseid"]],
        on=["primaryid", "caseid"],
        how="inner",
    )
    drug_tot = (
        drug_ps_all.groupby("prod_ai")
        .agg(
            total_reports=("primaryid", "nunique"),
            total_cases=("caseid", "nunique"),
        )
        .reset_index()
    )

    drug_qt = drug_qt.merge(drug_tot, on="prod_ai", how="left")
    drug_qt["qt_report_pct"] = (
        drug_qt["qt_reports"] / drug_qt["total_reports"] * 100
    ).round(2)
    drug_qt = drug_qt.sort_values("qt_cases", ascending=False).reset_index(drop=True)

    print(f"  Drug-QT table : {len(drug_qt):,} drugs")

    # Top-30 preview
    print("\n  Top 30 drugs by QT case count:")
    print(drug_qt.head(30)[["prod_ai", "qt_cases", "qt_reports",
                             "tdp_reports", "total_reports", "qt_report_pct"]]
          .to_string(index=False))

    # ==================================================================
    # STEP 8 — Save outputs
    # ==================================================================
    print(f"\n[Step 8] Saving output files …")
    print("-" * 40)

    def save_csv(df, fname, **kw):
        path = os.path.join(OUTPUT_DIR, fname)
        df.to_csv(path, index=False, encoding="utf-8-sig", **kw)
        print(f"  ✓ {fname:<40s} {len(df):>10,} rows × {len(df.columns):>3} cols")
        return path

    save_csv(df_out,   "clean_qt_faers.csv")
    save_csv(ps_only,  "clean_qt_faers_PS_only.csv")
    save_csv(drug_qt,  "drug_qt_counts.csv")

    # Matched PT reference
    pt_ref = (
        reac_matched[["original_pt", "normalized_pt", "evidence_level"]]
        .drop_duplicates()
        .sort_values(["evidence_level", "original_pt"])
    )
    save_csv(pt_ref, "matched_pt_reference.csv")

    # ==================================================================
    # STEP 9 — README summary
    # ==================================================================
    print(f"\n[Step 9] Writing README_summary.txt …")
    print("-" * 40)

    # Top drugs (PS + QT strict)
    top_drugs_str = (
        drug_qt.head(30)[
            ["prod_ai", "qt_cases", "qt_reports", "tdp_reports",
             "total_reports", "qt_report_pct"]
        ].to_string(index=False)
    )

    # Top PTs
    top_pts = (
        df_out.loc[df_out["label_qt_strict"] == 1, "original_pt"]
        .value_counts()
        .head(20)
    )
    top_pts_str = "\n".join(
        f"    {pt:<55s} {cnt:>6,}" for pt, cnt in top_pts.items()
    )

    # Sex distribution (QT-strict, unique cases)
    qt_case_demo = df_out.loc[
        df_out["label_qt_strict"] == 1,
        ["caseid", "sex"]
    ].drop_duplicates("caseid")
    sex_dist = qt_case_demo["sex"].value_counts()
    sex_str = "\n".join(f"    {s:<10s} {c:>6,}" for s, c in sex_dist.items())

    # Pre-compute quarter descriptions for README
    quarter_labels = [os.path.basename(d).replace("ASCII-", "") for d in QUARTER_DIRS]
    quarters_str = " + ".join(quarter_labels)
    data_source_str = f"FAERS ASCII — {len(QUARTER_DIRS)} quarters ({', '.join([os.path.basename(d) for d in QUARTER_DIRS])})"

    readme = f"""\
{'='*72}
FAERS QT/QTc Prolongation & Torsade de Pointes Screening Report
{'='*72}
Generated       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Data source     : {data_source_str}
Data directory  : {BASE_DIR}
Quarters        : {len(QUARTER_DIRS)} — {[os.path.basename(d) for d in QUARTER_DIRS]}
Output directory: {OUTPUT_DIR}

{'='*72}
IMPORTANT DISCLAIMER
{'='*72}
FAERS is a spontaneous (voluntary) adverse-event reporting database.
All results herein represent REPORTED ASSOCIATIONS / PHARMACOVIGILANCE
SIGNALS only.  They do NOT establish confirmed causality, and they
CANNOT be used to calculate true incidence rates or risk differences.

A positive signal must be further evaluated through:
  • Clinical / medical review
  • Literature assessment
  • Mechanistic plausibility
  • Potentially confirmatory pharmacoepidemiological studies

{'='*72}
METHODS
{'='*72}

1. DATA SOURCE
   FAERS ASCII quarterly data — {quarters_str}
   ({len(QUARTER_DIRS)} quarters combined)
   Tables used: DEMO, DRUG, REAC, OUTC, INDI
   File format: $ delimited, UTF-8 encoding

2. SCREENING RULES — Four-Layer Approach
   ┌──────────────┬──────────────────────────────────────────────────┐
   │ Layer        │ Description                                      │
   ├──────────────┼──────────────────────────────────────────────────┤
   │ L1  high_qt  │ Strict QT/QTc prolongation ({len(LAYER1_HIGH_QT):>2} terms)        │
   │ L2  high_tdp │ TdP / polymorphic VT ({len(LAYER2_HIGH_TDP):>2} terms)                │
   │ L3  smq_nar  │ MedDRA narrow SMQ ({len(LAYER3_SMQ_NARROW):>2} terms)               │
   │ L4  broad    │ Broad ECG/arrhythmia ({len(LAYER4_BROAD_CANDIDATE):>2} terms)        │
   └──────────────┴──────────────────────────────────────────────────┘
   Fuzzy/regex patterns: {len(FUZZY_PATTERNS)} patterns for variant catching

3. MATCHING METHOD
   • REAC.pt → normalized (uppercase, stripped, whitespace collapsed)
   • Exact match first (L1 > L2 > L3 > L4 priority)
   • Fuzzy/regex match for unmatched PTs
   • Original PT preserved for manual review

4. DEDUPLICATION
   • Grouped by caseid
   • Kept latest fda_dt; tie → largest primaryid
   • Before: {dedup_rpt['demo_rows_before']:>10,} rows, {dedup_rpt['cases_before']:>10,} cases
   • After : {dedup_rpt['demo_rows_after']:>10,} rows, {dedup_rpt['cases_after']:>10,} cases
   • Dropped: {dedup_rpt['rows_dropped']:>10,} rows

5. DRUG-ROLE FILTER
   • Primary analysis   : PS (Primary Suspect) only
   • Sensitivity analysis: PS + SS
   • Concomitant (C) drugs included in output but excluded from
     primary signal counts

6. LABEL DEFINITIONS
   label_qt_strict    = 1  → high_qt | high_tdp | smq_narrow
                             (EXCLUDING congenital long QT)
   label_tdp          = 1  → explicit Torsade de Pointes report
   label_broad        = 1  → broad candidate (sensitivity only)
   label_congenital_lqt = 1 → congenital long QT (exclusion flag)

{'='*72}
RESULTS SUMMARY
{'='*72}

REAC RECORDS SCREENED : {n_total_reac:>10,}
UNIQUE PT TERMS       : {n_unique_pt:>10,}
TOTAL MATCHED         : {len(reac_matched):>10,}

BY EVIDENCE LEVEL:
  high_qt          {evidence_stats.get('high_qt', 0):>12,}
  high_tdp         {evidence_stats.get('high_tdp', 0):>12,}
  smq_narrow       {evidence_stats.get('smq_narrow', 0):>12,}
  broad_candidate  {evidence_stats.get('broad_candidate', 0):>12,}

FINAL ANALYSIS DATASET (REAC-DRUG-DEMO):
  Total rows                {n_rows:>12,}
  Unique primaryid          {n_pid:>12,}
  Unique caseid             {n_cid:>12,}
  Unique drugs (drugname)   {n_drugs:>12,}
  Unique active ingredients {n_prod_ai:>12,}

QT STRICT (label_qt_strict=1):
  Report-drug pairs         {n_qt_strict:>12,}
  Unique cases              {n_qt_cases:>12,}

TdP (label_tdp=1):
  Report-drug pairs         {n_tdp:>12,}
  Unique cases              {n_tdp_cases:>12,}

BROAD CANDIDATE (label_broad=1):
  Report-drug pairs         {n_broad:>12,}
  Unique cases              {n_broad_cases:>12,}

CONGENITAL LQT (label_congenital_lqt=1):
  Report-drug pairs         {n_cong:>12,}

DRUG-ROLE DISTRIBUTION:
{chr(10).join(f'  {r:<10s} {c:>12,}' for r, c in sorted(role_stats.items()))}

PS-ONLY SUBSET:
  Total rows                {n_ps_rows:>12,}

SEX DISTRIBUTION (QT strict, unique cases):
{sex_str}

{'='*72}
TOP 30 DRUGS (PS only, QT-strict label)
{'='*72}
{top_drugs_str}

{'='*72}
TOP 20 REPORTED PTs (QT-strict label)
{'='*72}
{top_pts_str}

{'='*72}
OUTPUT FILES
{'='*72}
  1. clean_qt_faers.csv          — Full case-drug-event table (all roles)
  2. clean_qt_faers_PS_only.csv  — Primary Suspect subset
  3. drug_qt_counts.csv          — Drug-level QT signal counts
  4. matched_pt_reference.csv    — All matched PT terms + evidence levels

{'='*72}
NEXT STEPS — DISPROPORTIONALITY ANALYSIS
{'='*72}
Use drug_qt_counts.csv (columns: qt_reports, total_reports) to compute:

  2×2 Contingency Table per drug:
    a = QT reports for drug (PS)
    b = All other reports for drug (PS, non-QT) = total_reports − a
    c = QT reports for all other drugs (PS)
    d = All other reports for all other drugs (PS, non-QT)

  Reporting Odds Ratio:      ROR = ad / bc
  Proportional Reporting Ratio: PRR = [a/(a+b)] / [c/(c+d)]
  Information Component:     IC ≈ log₂[(a+0.5) / (E+0.5)]
                             where E = (a+b)(a+c) / (a+b+c+d)

  Typical signal thresholds:
    ROR > 2, 95% CI lower bound > 1, a ≥ 3
    PRR > 2, χ² > 4, a ≥ 3
    IC₀₂₅ > 0 (BCPNN)

{'='*72}
END OF REPORT
{'='*72}
"""

    readme_path = os.path.join(OUTPUT_DIR, "README_summary.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"  ✓ README_summary.txt")

    # ==================================================================
    # DONE
    # ==================================================================
    print(f"\n{banner}")
    print(f"  PIPELINE COMPLETE")
    print(f"  End  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Files: {OUTPUT_DIR}")
    print(banner)

    return df_out, drug_qt


if __name__ == "__main__":
    main()
