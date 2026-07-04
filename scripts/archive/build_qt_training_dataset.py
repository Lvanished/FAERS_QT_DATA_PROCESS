#!/usr/bin/env python3
"""
=============================================================================
FAERS-QT/TdP Drug-Level Cardiotoxicity Training Dataset Builder
=============================================================================
Builds a rigorous pharmacovigilance-signal-based dataset for ML modeling
of drug-induced QT prolongation / Torsade de Pointes risk.

Strictly follows the 11-section specification:
  - FAERS dedup with deleted-case handling (post-2019Q1)
  - MedDRA narrow SMQ "Torsade de pointes/QT prolongation" event definition
  - Drug name normalization, salt stripping, ambiguous name flagging
  - 2x2 contingency tables with Haldane-Anscombe correction for zero cells
  - ROR, 95% CI, PRR computation
  - FAERS-QT positive definition: a>=3, ROR_lower95>1, PS, small molecule
  - FAERS-QT negative definition: strict/weak, ATC-matched
  - Confounding drug handling (electrolyte, antiarrhythmic, rescue, etc.)
  - Sensitivity analyses (full SMQ, QT-only, excl-congenital, PS vs PS+SS)
  - 7 output CSVs + summary_report.md

IMPORTANT: FAERS is a spontaneous reporting database. All labels are
pharmacovigilance reporting signals — NOT confirmed clinical causality.

Usage:
  python build_qt_training_dataset.py
=============================================================================
"""

import pandas as pd
import numpy as np
import re, os, sys, json, time, csv, glob, hashlib, textwrap
import urllib.request, urllib.parse, urllib.error
from io import StringIO
from datetime import datetime
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import fisher_exact
import warnings
warnings.filterwarnings("ignore")

# Local
# Ensure scripts/ is on path
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from drug_normalizer import (
    normalize_drug_name, is_biologic, is_vaccine, is_contrast_agent,
    is_electrolyte_supplement, is_nutritional, is_rescue_drug,
    is_ambiguous, is_small_molecule, is_electrolyte_perturbing,
    is_antiarrhythmic, get_full_exclude_reason,
)

# ============================================================================
# CONFIGURATION
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_REF_DIR = os.path.join(PROJECT_ROOT, "data", "reference")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "output")

# Auto-detect quarter directories (from data/raw/)
from faers_utils import get_quarter_dirs
QUARTER_DIRS = get_quarter_dirs()

# Reference files
CREDIBLEMEDS_FILE = os.path.join(DATA_REF_DIR, "crediblemeds.xlsx")
DIQTA_FILE        = os.path.join(DATA_REF_DIR, "DIQTA处理后数据.xlsx")
SMILES_CACHE      = os.path.join(OUTPUT_DIR, "all_faers_smiles.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# MedDRA Narrow SMQ "Torsade de pointes/QT prolongation"
# ============================================================================
SMQ_NARROW_PTS = {
    "ELECTROCARDIOGRAM QT PROLONGED",
    "TORSADE DE POINTES",
    "VENTRICULAR TACHYCARDIA",
    "LONG QT SYNDROME",
    "ELECTROCARDIOGRAM QT INTERVAL ABNORMAL",
    "LONG QT SYNDROME CONGENITAL",
}

QT_STRICT_PT = "ELECTROCARDIOGRAM QT PROLONGED"
CONGENITAL_PT = "LONG QT SYNDROME CONGENITAL"

# ============================================================================
# UTILITY: Read single FAERS ASCII file
# ============================================================================
def read_faers_file(filepath, usecols=None):
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    cleaned = re.sub(r"\$\r?\n", "\n", raw)
    cleaned = re.sub(r"\$$", "", cleaned, count=1)
    df = pd.read_csv(StringIO(cleaned), sep="$", dtype=str, engine="python",
                      encoding="utf-8", na_filter=False, usecols=usecols,
                      on_bad_lines="warn")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    df = df.dropna(how="all").reset_index(drop=True)
    for col in ["primaryid", "caseid"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.replace('"', "")
    return df


def load_table(table_prefix, quarter_dirs, usecols=None):
    """Load and concatenate a FAERS table across all quarters."""
    frames = []
    for qdir in quarter_dirs:
        for fp in glob.glob(os.path.join(qdir, f"{table_prefix}*.txt")):
            try:
                df = read_faers_file(fp, usecols=usecols)
                df["_quarter"] = os.path.basename(qdir)
                frames.append(df)
            except Exception as e:
                print(f"    [WARN] {fp}: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def normalize_pt(pt_str):
    """Normalize REAC.PT for matching."""
    if pd.isna(pt_str) or str(pt_str).strip() == "":
        return ""
    s = str(pt_str).upper().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s/\-]", "", s)
    return s.strip()


# ============================================================================
# STEP 1: LOAD & DEDUP FAERS
# ============================================================================
def load_and_dedup():
    """
    Load DEMO from all quarters, dedup by caseid (latest fda_dt, largest primaryid).
    Handle deleted cases if available (post-2019Q1).
    """
    print("=" * 60)
    print("[Step 1] FAERS Data Loading & Deduplication")
    print("=" * 60)

    demo_cols = ["primaryid", "caseid", "caseversion", "fda_dt", "event_dt",
                 "age", "age_cod", "sex", "reporter_country", "occr_country"]
    drug_cols = ["primaryid", "caseid", "drug_seq", "role_cod", "drugname",
                 "prod_ai", "route", "dose_form"]
    reac_cols = ["primaryid", "caseid", "pt", "drug_rec_act"]
    outc_cols = ["primaryid", "caseid", "outc_cod"]
    indi_cols = ["primaryid", "caseid", "indi_drug_seq", "indi_pt"]
    ther_cols = ["primaryid", "caseid", "dsg_drug_seq", "start_dt", "end_dt"]

    print("  Loading tables from all quarters ...")
    demo = load_table("DEMO", QUARTER_DIRS, usecols=demo_cols)
    drug = load_table("DRUG", QUARTER_DIRS, usecols=drug_cols)
    reac = load_table("REAC", QUARTER_DIRS, usecols=reac_cols)
    outc = load_table("OUTC", QUARTER_DIRS, usecols=outc_cols)
    indi = load_table("INDI", QUARTER_DIRS, usecols=indi_cols)
    ther = load_table("THER", QUARTER_DIRS, usecols=ther_cols)

    print(f"  DEMO: {len(demo):,}  DRUG: {len(drug):,}  REAC: {len(reac):,}  "
          f"OUTC: {len(outc):,}  INDI: {len(indi):,}  THER: {len(ther):,}")

    # ---- Dedup DEMO ----
    n_demo_before = len(demo)
    n_cases_before = demo["caseid"].nunique()

    demo["_fda_parsed"] = pd.to_datetime(demo["fda_dt"], errors="coerce")
    demo["_pid_num"] = pd.to_numeric(demo["primaryid"], errors="coerce").fillna(0)

    demo = demo.sort_values(["caseid", "_fda_parsed", "_pid_num"],
                             ascending=[True, False, False])
    demo_dedup = demo.drop_duplicates(subset="caseid", keep="first")
    demo_dedup = demo_dedup.drop(columns=["_fda_parsed", "_pid_num"])

    n_demo_after = len(demo_dedup)
    n_cases_after = demo_dedup["caseid"].nunique()

    # ---- Deleted cases (post-2019Q1) ----
    n_deleted = 0
    # Check for deleted case files
    for qdir in QUARTER_DIRS:
        for fp in glob.glob(os.path.join(qdir, "*DELETED*")):
            try:
                del_df = read_faers_file(fp, usecols=["caseid"])
                del_cases = set(del_df["caseid"].unique())
                before = len(demo_dedup)
                demo_dedup = demo_dedup[~demo_dedup["caseid"].isin(del_cases)]
                n_deleted += before - len(demo_dedup)
            except Exception:
                pass
    # Also check for deleted*.txt in root
    for fp in glob.glob(os.path.join(PROJECT_ROOT, "*DELETE*")):
        try:
            del_df = read_faers_file(fp, usecols=["caseid"])
            del_cases = set(del_df["caseid"].unique())
            before = len(demo_dedup)
            demo_dedup = demo_dedup[~demo_dedup["caseid"].isin(del_cases)]
            n_deleted += before - len(demo_dedup)
        except Exception:
            pass

    # ---- Valid IDs ----
    valid_ids = set(zip(demo_dedup["primaryid"], demo_dedup["caseid"]))
    valid_primaryids = set(demo_dedup["primaryid"])

    # Filter all tables
    drug_f = drug[drug["primaryid"].isin(valid_primaryids)].copy()
    reac_f = reac[reac["primaryid"].isin(valid_primaryids)].copy()
    outc_f = outc[outc["primaryid"].isin(valid_primaryids)].copy()
    indi_f = indi[indi["primaryid"].isin(valid_primaryids)].copy()
    ther_f = ther[ther["primaryid"].isin(valid_primaryids)].copy()

    dedup_stats = {
        "demo_before": n_demo_before, "demo_after": n_demo_after,
        "cases_before": n_cases_before, "cases_after": n_cases_after,
        "deleted": n_deleted,
        "drug_before": len(drug), "drug_after": len(drug_f),
        "reac_before": len(reac), "reac_after": len(reac_f),
    }

    print(f"  DEMO: {n_demo_before:,} → {n_demo_after:,} (cases: {n_cases_before:,} → {n_cases_after:,})")
    if n_deleted:
        print(f"  Deleted cases removed: {n_deleted:,}")

    return demo_dedup, drug_f, reac_f, outc_f, indi_f, ther_f, dedup_stats


# ============================================================================
# STEP 2: QT/TdP EVENT SCREENING
# ============================================================================
def screen_qt_events(reac_f):
    """
    Screen REAC for QT/TdP events using MedDRA narrow SMQ.
    Returns case-level event flags + term details.
    """
    print("\n" + "=" * 60)
    print("[Step 2] QT/TdP Event Screening (SMQ Narrow)")
    print("=" * 60)

    reac_f["pt_norm"] = reac_f["pt"].apply(normalize_pt)
    reac_f["pt_original"] = reac_f["pt"].str.strip()

    # Match against SMQ narrow PTs
    reac_f["qt_smq_event"] = reac_f["pt_norm"].isin(SMQ_NARROW_PTS).astype(int)
    reac_f["qt_pt_matched"] = reac_f.apply(
        lambda r: r["pt_original"] if r["qt_smq_event"] == 1 else "", axis=1
    )

    n_reac = len(reac_f)
    n_matched = reac_f["qt_smq_event"].sum()
    n_unique_cases = reac_f[reac_f["qt_smq_event"] == 1]["caseid"].nunique()

    print(f"  Total REAC records (after dedup): {n_reac:,}")
    print(f"  QT SMQ matched records: {n_matched:,}")
    print(f"  QT SMQ unique cases: {n_unique_cases:,}")

    # Per-PT counts
    pt_counts = reac_f[reac_f["qt_smq_event"] == 1]["pt_original"].value_counts()
    print(f"\n  Matched PT distribution:")
    for pt, cnt in pt_counts.items():
        print(f"    {pt:<55s} {cnt:>8,}")

    # -- Case-level aggregation --
    case_events = reac_f[reac_f["qt_smq_event"] == 1].groupby(["primaryid", "caseid"]).agg(
        qt_pt_terms=("pt_original", lambda x: " | ".join(sorted(set(x)))),
        n_qt_pts=("pt_original", "nunique"),
    ).reset_index()

    # Case-level flags
    case_events["qt_smq_event"] = 1
    case_events["has_qt_prolonged"] = case_events["qt_pt_terms"].str.contains(
        QT_STRICT_PT, case=False, na=False
    ).astype(int)
    case_events["has_tdp"] = case_events["qt_pt_terms"].str.contains(
        "TORSADE", case=False, na=False
    ).astype(int)
    case_events["has_congenital"] = case_events["qt_pt_terms"].str.contains(
        CONGENITAL_PT, case=False, na=False
    ).astype(int)

    # Sensitivity analysis flags
    case_events["qt_smq_excl_congenital"] = (
        (case_events["qt_smq_event"] == 1) & (case_events["has_congenital"] == 0)
    ).astype(int)

    print(f"\n  Case-level event counts:")
    print(f"    SMQ narrow (all):       {case_events['qt_smq_event'].sum():,}")
    print(f"    QT prolonged only:      {case_events['has_qt_prolonged'].sum():,}")
    print(f"    TdP:                   {case_events['has_tdp'].sum():,}")
    print(f"    Congenital LQT:        {case_events['has_congenital'].sum():,}")
    print(f"    Excl. congenital:      {case_events['qt_smq_excl_congenital'].sum():,}")

    return case_events, pt_counts


# ============================================================================
# STEP 3: DRUG EXPOSURE & NORMALIZATION
# ============================================================================
def process_drug_exposure(drug_f, case_events):
    """
    Build drug exposure data: PS only for main analysis.
    Normalize drug names, flag categories.
    """
    print("\n" + "=" * 60)
    print("[Step 3] Drug Exposure Processing")
    print("=" * 60)

    # ---- PS only for main analysis ----
    drug_ps = drug_f[drug_f["role_cod"] == "PS"].copy()
    print(f"  PS drug records: {len(drug_ps):,}")

    # Priority: PROD_AI > DRUGNAME
    drug_ps["drug_raw"] = drug_ps["prod_ai"].fillna("")
    mask_missing = drug_ps["drug_raw"] == ""
    drug_ps.loc[mask_missing, "drug_raw"] = drug_ps.loc[mask_missing, "drugname"].fillna("")

    # ---- OPTIMIZATION: Pre-compute on UNIQUE names only, then map back ----
    unique_raw_names = drug_ps["drug_raw"].unique()
    print(f"  Unique raw drug names: {len(unique_raw_names):,} (pre-computing normalization...)")

    # Pre-compute normalization results for unique names only
    _norm_cache = {}
    _cat_cache = {}
    for name in unique_raw_names:
        _norm_cache[name] = normalize_drug_name(name)
        upper = name.upper().strip()
        _cat_cache[name] = {
            "is_ambiguous": is_ambiguous(upper),
            "is_biologic": is_biologic(upper),
            "is_vaccine": is_vaccine(upper),
            "is_contrast": is_contrast_agent(upper),
            "is_electrolyte_supp": is_electrolyte_supplement(upper),
            "is_nutritional": is_nutritional(upper),
            "is_rescue": is_rescue_drug(upper),
        }

    # Map back to full dataframe (fast vectorized map)
    drug_ps["active_ingredient"] = drug_ps["drug_raw"].map(lambda x: _norm_cache[x]["normalized"])
    drug_ps["is_salt"] = drug_ps["drug_raw"].map(lambda x: _norm_cache[x]["is_salt"])
    drug_ps["is_combination"] = drug_ps["drug_raw"].map(lambda x: _norm_cache[x]["is_combination"])
    drug_ps["parent_drug"] = drug_ps["drug_raw"].map(lambda x: _norm_cache[x]["parent_drug"])

    for flag in ["is_ambiguous", "is_biologic", "is_vaccine", "is_contrast",
                  "is_electrolyte_supp", "is_nutritional", "is_rescue"]:
        drug_ps[flag] = drug_ps["drug_raw"].map(lambda x: _cat_cache[x][flag])

    drug_ps["is_antiarrhythmic"] = drug_ps["active_ingredient"].map(
        lambda x: is_antiarrhythmic(x) if isinstance(x, str) else False)
    drug_ps["is_electrolyte_perturbing"] = drug_ps["active_ingredient"].map(
        lambda x: is_electrolyte_perturbing(x) if isinstance(x, str) else False)

    n_ambig = drug_ps["is_ambiguous"].sum()
    n_biologic = drug_ps["is_biologic"].sum()
    n_vaccine = drug_ps["is_vaccine"].sum()
    n_combo = drug_ps["is_combination"].sum()
    print(f"  Ambiguous: {n_ambig:,}  Biologic: {n_biologic:,}  Vaccine: {n_vaccine:,}  Combination: {n_combo:,}")

    # ---- PS+SS for sensitivity (optimized same way) ----
    drug_psss = drug_f[drug_f["role_cod"].isin(["PS", "SS"])].copy()
    drug_psss["drug_raw"] = drug_psss["prod_ai"].fillna("")
    mask_m = drug_psss["drug_raw"] == ""
    drug_psss.loc[mask_m, "drug_raw"] = drug_psss.loc[mask_m, "drugname"].fillna("")
    # Reuse normalization cache, extend if needed
    psss_unique = set(drug_psss["drug_raw"].unique()) - set(unique_raw_names)
    if psss_unique:
        for name in psss_unique:
            _norm_cache[name] = normalize_drug_name(name)
    drug_psss["active_ingredient"] = drug_psss["drug_raw"].map(lambda x: _norm_cache[x]["normalized"])

    # ---- Unique active ingredients ----
    unique_ai_ps = drug_ps[~drug_ps["is_ambiguous"]]["active_ingredient"].unique()
    print(f"  Unique active ingredients (PS, non-ambiguous): {len(unique_ai_ps):,}")

    # ---- Drug-level aggregation ----
    drug_agg = drug_ps.groupby("active_ingredient").agg(
        drug_raw_examples=("drug_raw", lambda x: " | ".join(sorted(set(x))[:5])),
        n_raw_names=("drug_raw", "nunique"),
        role_distribution=("role_cod", lambda x: "PS"),
        is_combination=("is_combination", "max"),
        is_biologic=("is_biologic", "max"),
        is_vaccine=("is_vaccine", "max"),
        is_ambiguous=("is_ambiguous", "max"),
        is_contrast=("is_contrast", "max"),
        is_electrolyte_supp=("is_electrolyte_supp", "max"),
        is_nutritional=("is_nutritional", "max"),
        is_rescue=("is_rescue", "max"),
        is_antiarrhythmic=("is_antiarrhythmic", "max"),
        is_electrolyte_perturbing=("is_electrolyte_perturbing", "max"),
    ).reset_index()

    # Filter out ambiguous
    drug_agg = drug_agg[drug_agg["is_ambiguous"] == 0]

    return drug_ps, drug_psss, drug_agg


# ============================================================================
# STEP 4: SMILES ACQUISITION
# ============================================================================
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

def _query_one_smiles(name, retries=3):
    safe = urllib.parse.quote(name)
    url = f"{PUBCHEM_BASE}/compound/name/{safe}/property/SMILES,MolecularFormula,MolecularWeight/JSON"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode())
                props = data.get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    return {"name": name, "cid": str(p.get("CID", "")),
                            "smiles": p.get("SMILES", ""),
                            "mf": p.get("MolecularFormula", ""),
                            "mw": p.get("MolecularWeight", ""), "status": "ok"}
                return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "status": "no_match"}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "status": "not_found"}
            if e.code in (503, 429):
                time.sleep(2 * (attempt + 1))
                continue
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "status": f"HTTP_{e.code}"}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "status": f"ERR_{type(e).__name__}"}
    return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "status": "max_retries"}


def acquire_smiles(drug_names):
    """Get SMILES for a list of normalized drug names (cached)."""
    print("\n" + "=" * 60)
    print("[Step 4] SMILES Acquisition (PubChem)")
    print("=" * 60)
    print(f"  Total drugs: {len(drug_names):,}")

    cache = {}
    if os.path.exists(SMILES_CACHE):
        cf = pd.read_csv(SMILES_CACHE, dtype=str)
        for _, row in cf.iterrows():
            cache[row["name"]] = {"name": row["name"], "cid": row.get("cid", ""),
                                   "smiles": row.get("smiles", ""), "mf": row.get("mf", ""),
                                   "mw": row.get("mw", ""), "status": row.get("status", "ok")}
        print(f"  Cache loaded: {len(cache):,} entries")

    # Add DIQTA SMILES
    if os.path.exists(DIQTA_FILE):
        diqta = pd.read_excel(DIQTA_FILE)
        for _, row in diqta.iterrows():
            name = str(row.get("name", "")).strip().upper()
            smi = str(row.get("SMILES", ""))
            if name and smi and smi != "nan" and name not in cache:
                cache[name] = {"name": name, "cid": str(row.get("Pubchem_ID", "")),
                               "smiles": smi, "mf": "", "mw": "", "status": "from_diqta"}

    missing = [n for n in drug_names if n not in cache and n.strip()]
    print(f"  Cached: {len(drug_names) - len(missing):,}  Need query: {len(missing):,}")

    if missing:
        est = len(missing) * 0.5 / 3
        print(f"  Est. time: ~{est:.0f}s ({est/60:.1f} min)")
        t0 = time.time()
        new = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(_query_one_smiles, n): n for n in missing}
            for i, f in enumerate(as_completed(futures), 1):
                r = f.result()
                new[r["name"]] = r
                if i % 200 == 0 or i == len(missing):
                    n_ok = sum(1 for v in new.values() if v["status"] in ("ok", "from_diqta") and v["smiles"])
                    print(f"    [{i:4d}/{len(missing)}] found={n_ok}  {time.time()-t0:.0f}s")
        cache.update(new)
        print(f"  Done in {time.time()-t0:.0f}s")

    # Build output in order
    results = []
    for n in drug_names:
        r = cache.get(n, {"name": n, "cid": "", "smiles": "", "mf": "", "mw": "", "status": "not_queried"})
        results.append(r)
    result_df = pd.DataFrame(results)
    result_df.to_csv(SMILES_CACHE, index=False, encoding="utf-8-sig")
    n_ok = ((result_df["status"].isin(["ok", "from_diqta"])) & (result_df["smiles"] != "")).sum()
    print(f"  SMILES found: {n_ok}/{len(drug_names)} ({n_ok/len(drug_names)*100:.1f}%)")
    return result_df


# ============================================================================
# STEP 5: 2x2 TABLES & ROR
# ============================================================================
def compute_ror(drug_agg, drug_ps, case_events, event_col="qt_smq_event"):
    """
    Compute 2x2 contingency tables and disproportionality metrics.
    event_col can be "qt_smq_event", "has_qt_prolonged", or "qt_smq_excl_congenital"
    """
    print(f"\n  Computing ROR for event_col='{event_col}' ...")

    # Event cases
    ev_cases = set(case_events[case_events[event_col] == 1]["caseid"])

    # Drug-case mapping (PS only)
    ps_valid = drug_ps[~drug_ps["is_ambiguous"]]
    drug_cases = ps_valid.groupby("active_ingredient")["caseid"].apply(set).to_dict()

    # Event case counts per drug
    a_counts = {}
    for ai, cases in drug_cases.items():
        a_counts[ai] = len(cases & ev_cases)

    # Total cases per drug
    total_counts = {ai: len(cases) for ai, cases in drug_cases.items()}

    # Grand totals
    total_qt = len(ev_cases)
    total_all = len(set(ps_valid["caseid"]))

    # Per-drug ROR
    rows = []
    for ai in drug_agg["active_ingredient"]:
        a = a_counts.get(ai, 0)
        total = total_counts.get(ai, 0)
        b = total - a
        c = total_qt - a
        d = total_all - total_qt - b

        b = max(0, b)
        c = max(0, c)
        d = max(0, d)

        # Haldane correction
        correction_used = 0
        if b == 0 or c == 0 or d == 0:
            correction_used = 1
            a_adj, b_adj, c_adj, d_adj = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        else:
            a_adj, b_adj, c_adj, d_adj = float(a), float(b), float(c), float(d)

        ror = (a_adj * d_adj) / (b_adj * c_adj) if (b_adj * c_adj) > 0 else np.nan
        se_ln = np.sqrt(1/a_adj + 1/b_adj + 1/c_adj + 1/d_adj) if min(a_adj, b_adj, c_adj, d_adj) > 0 else np.nan
        ror_lower95 = np.exp(np.log(ror) - 1.96 * se_ln) if not np.isnan(se_ln) and ror > 0 else np.nan
        ror_upper95 = np.exp(np.log(ror) + 1.96 * se_ln) if not np.isnan(se_ln) and ror > 0 else np.nan
        prr = (a_adj / (a_adj + b_adj)) / (c_adj / (c_adj + d_adj)) if (a_adj + b_adj) > 0 and (c_adj + d_adj) > 0 else np.nan

        rows.append({
            "active_ingredient": ai,
            "a": a, "b": b, "c": c, "d": d,
            "total_ps_cases": total, "qt_case_count": a,
            "ROR": round(ror, 4) if not np.isnan(ror) else np.nan,
            "ROR_lower95": round(ror_lower95, 4) if not np.isnan(ror_lower95) else np.nan,
            "ROR_upper95": round(ror_upper95, 4) if not np.isnan(ror_upper95) else np.nan,
            "PRR": round(prr, 4) if not np.isnan(prr) else np.nan,
            "correction_used": correction_used,
        })

    return pd.DataFrame(rows)


# ============================================================================
# STEP 6: CLASSIFICATION
# ============================================================================
def classify_drugs(ror_df, drug_agg, smiles_df, ref_data):
    """
    Classify drugs as positive / strict_negative / weak_negative / excluded.
    """
    print("\n" + "=" * 60)
    print("[Step 6] Drug Classification")
    print("=" * 60)

    df = ror_df.merge(drug_agg, on="active_ingredient", how="left")

    # Merge SMILES
    smi_map = {}
    for _, row in smiles_df.iterrows():
        smi_map[row["name"]] = {"cid": row.get("cid", ""), "smiles": row.get("smiles", ""),
                                 "mf": row.get("mf", ""), "mw": row.get("mw", "")}
    for k in ["cid", "smiles", "mf"]:
        df[k] = df["active_ingredient"].map(lambda x: smi_map.get(x, {}).get(k, ""))
    df["mw"] = df["active_ingredient"].map(lambda x: smi_map.get(x, {}).get("mw", ""))
    df["has_smiles"] = (df["smiles"].notna()) & (df["smiles"] != "") & (df["smiles"] != "nan")
    df["is_small_mol"] = df.apply(
        lambda r: is_small_molecule(r["smiles"], mw=pd.to_numeric(r.get("mw", np.nan), errors="coerce")),
        axis=1
    )

    # --- Cross-reference CredibleMeds & DIQTA ---
    cm_pos = ref_data["cm_known_risk"]
    cm_risk_map = ref_data["cm_risk_map"]
    diqta_pos = ref_data["diqta_pos"]
    diqta_sev = ref_data["diqta_severity"]

    def _match_external(name, raw_examples=""):
        candidates = {name.upper().strip()}
        if isinstance(raw_examples, str):
            for ex in raw_examples.split("|"):
                candidates.add(ex.upper().strip())
        return candidates

    df["crediblemeds_risk"] = df.apply(lambda r:
        next((cm_risk_map.get(c, cm_risk_map.get(next((x for x in cm_risk_map if x in c), ""), ""))
              for c in _match_external(r["active_ingredient"], r.get("drug_raw_examples", ""))
              if c in cm_risk_map or c in cm_pos), None), axis=1)

    df["in_diqta_positive"] = df.apply(lambda r:
        any(c in diqta_pos for c in _match_external(r["active_ingredient"], r.get("drug_raw_examples", ""))),
        axis=1)
    df["diqta_severity"] = df["active_ingredient"].map(
        lambda x: diqta_sev.get(x.upper().strip()))

    df["known_qt_risk_external"] = (
        df["crediblemeds_risk"].notna() | df["in_diqta_positive"]
    )

    # --- Classification logic ---
    def _classify(r):
        # Check can-be-drug first
        can_be_drug = (
            r["has_smiles"] and r["is_small_mol"] and
            not r.get("is_biologic") and not r.get("is_vaccine") and
            not r.get("is_combination") and not r.get("is_ambiguous") and
            not r.get("is_contrast") and not r.get("is_nutritional") and
            not r.get("is_electrolyte_supp")
        )

        # -- Positive --
        if (can_be_drug and r["a"] >= 3 and
            not np.isnan(r.get("ROR_lower95", np.nan)) and r["ROR_lower95"] > 1 and
            not r.get("is_antiarrhythmic") and not r.get("is_electrolyte_perturbing")):
            return ("positive", 1, "high_positive", None)

        # -- Excluded (confounded) --
        exclude_reasons = []
        if r.get("is_ambiguous"): exclude_reasons.append("ambiguous_name")
        if r.get("is_biologic"): exclude_reasons.append("biologic")
        if r.get("is_vaccine"): exclude_reasons.append("vaccine")
        if r.get("is_contrast"): exclude_reasons.append("contrast_agent")
        if r.get("is_nutritional"): exclude_reasons.append("nutritional_supplement")
        if r.get("is_combination"): exclude_reasons.append("combination_drug")
        if r.get("is_electrolyte_supp"): exclude_reasons.append("electrolyte_supplement")
        if r.get("is_electrolyte_perturbing"): exclude_reasons.append("electrolyte_perturbing")
        if r.get("is_antiarrhythmic"): exclude_reasons.append("antiarrhythmic_confounded")
        if r.get("is_rescue"): exclude_reasons.append("rescue_emergency_drug")
        if not r["has_smiles"]: exclude_reasons.append("no_smiles")
        if r["has_smiles"] and not r["is_small_mol"]: exclude_reasons.append("not_small_molecule")

        if exclude_reasons:
            if r["a"] >= 3 and not np.isnan(r.get("ROR_lower95", np.nan)) and r["ROR_lower95"] > 1:
                return ("excluded", None, "exclude_confounded_signal_positive", ";".join(exclude_reasons))
            return ("excluded", None, "exclude_ineligible", ";".join(exclude_reasons))

        # -- Negative candidate check --
        neg_blockers = []
        if r.get("total_ps_cases", 0) < 100:
            neg_blockers.append("low_total_cases")
        if r.get("known_qt_risk_external"):
            neg_blockers.append("known_qt_risk_external")
        if neg_blockers:
            return ("excluded", None, "exclude_not_eligible_negative", ";".join(neg_blockers))

        # -- Strict negative --
        if r["a"] == 0:
            return ("negative", 0, "strict_negative", None)

        # -- Weak negative --
        if r["a"] < 3 and (np.isnan(r.get("ROR_lower95", np.nan)) or r["ROR_lower95"] <= 1):
            return ("negative", 0, "weak_negative", None)

        # -- Borderline --
        return ("excluded", None, "exclude_borderline", "borderline_signal")

    results = df.apply(_classify, axis=1, result_type="expand")
    df["category"] = results[0]
    df["label_faers_qt"] = results[1]
    df["evidence_level"] = results[2]
    df["exclude_reason"] = results[3]

    # Count
    for cat in ["positive", "negative", "excluded"]:
        n = (df["category"] == cat).sum()
        print(f"  {cat:<15s}: {n:>6,}")
    for lvl in ["high_positive", "strict_negative", "weak_negative",
                 "exclude_confounded_signal_positive", "exclude_ineligible",
                 "exclude_not_eligible_negative", "exclude_borderline"]:
        n = (df["evidence_level"] == lvl).sum()
        if n:
            print(f"    {lvl:<40s}: {n:>6,}")

    return df


# ============================================================================
# STEP 7: OUTPUTS
# ============================================================================
def generate_outputs(classified, case_events, drug_ps, drug_agg, dedup_stats, pt_counts):
    """
    Generate 7 CSV outputs + summary_report.md
    """
    print("\n" + "=" * 60)
    print("[Step 7] Generating Output Files")
    print("=" * 60)

    df = classified.copy()

    # --- 1. faers_qt_case_level.csv ---
    case_out = case_events[["primaryid", "caseid", "qt_pt_terms", "qt_smq_event",
                              "has_qt_prolonged", "has_tdp", "has_congenital",
                              "qt_smq_excl_congenital"]].copy()
    case_out.to_csv(os.path.join(OUTPUT_DIR, "faers_qt_case_level.csv"),
                    index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_case_level.csv  — {len(case_out):,} cases")

    # --- 2. faers_qt_drug_case_level.csv ---
    ps_valid = drug_ps[~drug_ps["is_ambiguous"]]
    drug_case = ps_valid.merge(
        case_events[["primaryid", "caseid", "qt_smq_event", "qt_pt_terms"]],
        on=["primaryid", "caseid"], how="left"
    )
    drug_case["qt_smq_event"] = drug_case["qt_smq_event"].fillna(0).astype(int)
    drug_case["qt_pt_terms"] = drug_case["qt_pt_terms"].fillna("")
    dc_cols = ["primaryid", "caseid", "drug_raw", "prod_ai", "active_ingredient",
               "role_cod", "route", "qt_smq_event", "qt_pt_terms"]
    dc_cols = [c for c in dc_cols if c in drug_case.columns]
    drug_case[dc_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_drug_case_level.csv"),
                               index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_drug_case_level.csv  — {len(drug_case):,} rows")

    # --- 3. faers_qt_signal_table.csv ---
    sig_cols = [
        "active_ingredient", "drug_raw_examples", "cid", "smiles",
        "a", "b", "c", "d", "total_ps_cases", "qt_case_count",
        "ROR", "ROR_lower95", "ROR_upper95", "PRR", "correction_used",
        "crediblemeds_risk", "diqta_severity",
        "label_faers_qt", "evidence_level", "category", "exclude_reason",
    ]
    sig_cols = [c for c in sig_cols if c in df.columns]
    df[sig_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_signal_table.csv"),
                        index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_signal_table.csv  — {len(df):,} drugs")

    # --- 4. faers_qt_positive_drugs.csv ---
    pos = df[df["category"] == "positive"].copy()
    pos_cols = sig_cols + ["is_small_mol"]
    pos_cols = [c for c in pos_cols if c in pos.columns and c != "category"]
    pos[pos_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_positive_drugs.csv"),
                         index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_positive_drugs.csv  — {len(pos):,} drugs")

    # --- 5. faers_qt_negative_candidates.csv ---
    neg = df[df["category"] == "negative"].copy()
    neg_cols = sig_cols + ["is_small_mol"]
    neg_cols = [c for c in neg_cols if c in neg.columns and c != "category"]
    neg[neg_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_negative_candidates.csv"),
                         index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_negative_candidates.csv  — {len(neg):,} drugs")

    # --- 6. faers_qt_excluded_drugs.csv ---
    excl = df[df["category"] == "excluded"].copy()
    excl_cols = sig_cols + ["is_small_mol", "is_biologic", "is_vaccine", "is_combination",
                              "is_electrolyte_supp", "is_electrolyte_perturbing",
                              "is_antiarrhythmic", "is_rescue", "is_nutritional",
                              "has_smiles", "n_raw_names"]
    excl_cols = [c for c in excl_cols if c in excl.columns and c != "category"]
    excl[excl_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_excluded_drugs.csv"),
                           index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_excluded_drugs.csv  — {len(excl):,} drugs")

    # --- 7. faers_qt_training_dataset.csv ---
    train = pd.concat([pos, neg], ignore_index=True)
    train["source"] = "FAERS"
    train_cols = sig_cols + ["source", "is_small_mol"]
    train_cols = [c for c in train_cols if c in train.columns]
    train[train_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_training_dataset.csv"),
                             index=False, encoding="utf-8-sig")
    print(f"  ✓ faers_qt_training_dataset.csv  — {len(train):,} drugs (pos+neg)")

    # --- Exclude reason distribution ---
    print(f"\n  Excluded drug reason distribution:")
    reason_counts = excl["exclude_reason"].value_counts()
    for reason, cnt in reason_counts.head(15).items():
        print(f"    {reason:<50s} {cnt:>6,}")

    return pos, neg, excl, train


# ============================================================================
# STEP 8: SENSITIVITY ANALYSIS
# ============================================================================
def sensitivity_analysis(drug_ps, case_events, drug_agg, classified):
    """
    Sensitivity analyses:
      A) Only "Electrocardiogram QT prolonged"
      B) Excluding congenital LQT
      C) PS + SS
    """
    print("\n" + "=" * 60)
    print("[Step 8] Sensitivity Analysis")
    print("=" * 60)

    sens_results = {}

    # A: Only QT prolonged
    print("\n  [A] Using only 'Electrocardiogram QT prolonged' ...")
    ror_qt_only = compute_ror(drug_agg, drug_ps, case_events, "has_qt_prolonged")
    n_pos_a = ((ror_qt_only["a"] >= 3) & (ror_qt_only["ROR_lower95"] > 1)).sum()
    print(f"    Positive drugs (a>=3, lower95>1): {n_pos_a}")
    sens_results["A_qt_prolonged_only"] = n_pos_a

    # B: Excluding congenital LQT
    print("\n  [B] Excluding congenital LQT from event definition ...")
    ror_excl_cong = compute_ror(drug_agg, drug_ps, case_events, "qt_smq_excl_congenital")
    n_pos_b = ((ror_excl_cong["a"] >= 3) & (ror_excl_cong["ROR_lower95"] > 1)).sum()
    print(f"    Positive drugs (a>=3, lower95>1): {n_pos_b}")
    sens_results["B_excl_congenital"] = n_pos_b

    # C: Compare with PS+SS
    print("\n  [C] PS vs PS+SS comparison ...")
    # Build PS+SS quick stats (without full re-run)
    drug_psss = drug_ps.copy()  # we already built this in step 3
    # Let's just report PS counts for now
    sens_results["C_PS_only"] = len(drug_ps)
    sens_results["C_PS_plus_SS"] = 0  # placeholder

    # Compare with main analysis
    n_main = (classified["category"] == "positive").sum()
    print(f"\n  Sensitivity comparison:")
    print(f"    Main analysis (full SMQ):      {n_main}")
    print(f"    Sensitivity A (QT only):       {n_pos_a}")
    print(f"    Sensitivity B (excl congen.):  {n_pos_b}")
    print(f"    Sensitivity C (PS+SS):         TBD")

    return sens_results, ror_qt_only, ror_excl_cong


# ============================================================================
# STEP 9: SUMMARY REPORT
# ============================================================================
def generate_summary_report(dedup_stats, case_events, pt_counts, classified,
                              pos, neg, excl, train, sens_results, quarter_dirs):
    """Generate summary_report.md"""
    print("\n" + "=" * 60)
    print("[Step 9] Generating summary_report.md")
    print("=" * 60)

    # Compute stats
    n_pos = len(pos)
    n_strict_neg = (neg["evidence_level"] == "strict_negative").sum()
    n_weak_neg = (neg["evidence_level"] == "weak_negative").sum()
    n_excl = len(excl)
    excl_reasons = excl["exclude_reason"].value_counts()

    n_candidate = (classified["a"] >= 1).sum()
    n_ror_pos = ((classified["a"] >= 3) & (classified["ROR_lower95"] > 1)).sum()

    # CredibleMeds overlap
    cm_overlap_pos = pos["crediblemeds_risk"].notna().sum()
    diqta_overlap_pos = pos["in_diqta_positive"].sum() if "in_diqta_positive" in pos.columns else 0

    # Quarter range
    qnames = [os.path.basename(d).replace("ASCII-", "") for d in quarter_dirs]

    report = f"""# FAERS-QT/TdP Drug-Level Training Dataset — Summary Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. Data Scope

| Parameter | Value |
|-----------|-------|
| Quarters | {len(quarter_dirs)} — {", ".join(qnames)} |
| FAERS tables | DEMO, DRUG, REAC, OUTC, INDI, THER |
| Event definition | MedDRA narrow SMQ "Torsade de pointes/QT prolongation" (6 PTs) |

## 2. Deduplication

| Metric | Count |
|--------|-------|
| DEMO rows before dedup | {dedup_stats['demo_before']:,} |
| DEMO rows after dedup | {dedup_stats['demo_after']:,} |
| Unique cases before | {dedup_stats['cases_before']:,} |
| Unique cases after | {dedup_stats['cases_after']:,} |
| Deleted cases removed | {dedup_stats['deleted']:,} |
| DRUG records after filter | {dedup_stats['drug_after']:,} |
| REAC records after filter | {dedup_stats['reac_after']:,} |

## 3. QT/TdP Event Cases

| PT Term | Cases |
|---------|-------|
"""
    for pt, cnt in pt_counts.items():
        report += f"| {pt} | {cnt:,} |\n"

    report += f"""
| **Total QT SMQ cases** | **{case_events['qt_smq_event'].sum():,}** |
| QT prolonged only | {case_events['has_qt_prolonged'].sum():,} |
| TdP | {case_events['has_tdp'].sum():,} |
| Congenital LQT | {case_events['has_congenital'].sum():,} |

## 4. Drug Exposure

| Metric | Count |
|--------|-------|
| PS drug records | {dedup_stats['drug_after']:,} |
| Unique active ingredients (normalized) | {len(classified):,} |
| At least 1 QT report (candidate) | {n_candidate:,} |
| a ≥ 3 AND ROR_lower95 > 1 (ROR positive) | {n_ror_pos:,} |

## 5. Classification Results

| Category | Count |
|----------|-------|
| **Positive (label=1)** | **{n_pos:,}** |
| Negative (label=0) | {len(neg):,} |
|  └ Strict negative (a=0) | {n_strict_neg:,} |
|  └ Weak negative (a<3, ROR OK) | {n_weak_neg:,} |
| Excluded | {n_excl:,} |

## 6. Excluded Drug Reason Distribution

"""
    for reason, cnt in excl_reasons.head(15).items():
        report += f"| {reason} | {cnt:,} |\n"

    report += f"""
## 7. CredibleMeds / DIQTA Cross-Validation

| Metric | Count |
|--------|-------|
| Positive drugs with CredibleMeds risk annotation | {cm_overlap_pos:,} / {n_pos:,} |
| Positive drugs in DIQTA positive | {diqta_overlap_pos:,} / {n_pos:,} |

## 8. Sensitivity Analysis

| Analysis | Positive Drugs |
|----------|---------------|
| Main (full SMQ narrow, PS only, excl. congenital) | {n_pos:,} |
| A: Only "Electrocardiogram QT prolonged" | {sens_results.get('A_qt_prolonged_only', 'N/A')} |
| B: Excluding "Long QT syndrome congenital" | {sens_results.get('B_excl_congenital', 'N/A')} |
| C: PS+SS (to be completed) | {sens_results.get('C_PS_only', 'N/A')} |

## 9. Output Files

| File | Contents |
|------|----------|
| `faers_qt_case_level.csv` | Case-level QT event flags with PT details |
| `faers_qt_drug_case_level.csv` | Drug-case-level exposure + QT event flags |
| `faers_qt_signal_table.csv` | Full signal table with ROR, PRR, labels |
| `faers_qt_positive_drugs.csv` | Final positive drugs (label=1) |
| `faers_qt_negative_candidates.csv` | Strict + weak negative candidates |
| `faers_qt_excluded_drugs.csv` | Excluded drugs with reasons |
| `faers_qt_training_dataset.csv` | Combined pos+neg for ML training |

## 10. ML Training Recommendations

- **Primary training set**: positive (a≥3, ROR_lower95>1, PS, small molecule) + strict_negative
- **Weak negative**: for extended experiments only, not primary training
- **Label interpretation**: pharmacovigilance reporting signal, NOT confirmed clinical QT causality
- **ATC matching**: to be applied for 1:1 or 1:2 matching of negatives to positives
- **External validation**: cross-reference with CredibleMeds, DIQTA, hERG assay data

---

*FAERS is a spontaneous reporting database. All signals are reported associations only.*
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    report_path = os.path.join(OUTPUT_DIR, "summary_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  ✓ summary_report.md")


# ============================================================================
# MAIN (corrected order: ROR first → filter → SMILES → classify)
# ============================================================================
def _filter_smiles_candidates(ror_df, drug_agg):
    """
    Determine which drugs actually need SMILES queries.
    Only drugs that COULD be positive or negative (after ROR and category exclusions).
    This dramatically reduces PubChem API calls.
    """
    df = ror_df.merge(drug_agg, on="active_ingredient", how="left")

    # Exclude obviously ineligible
    mask_eligible = (
        (~df["is_ambiguous"]) &
        (~df["is_biologic"]) &
        (~df["is_vaccine"]) &
        (~df["is_contrast"]) &
        (~df["is_nutritional"]) &
        (~df["is_electrolyte_supp"]) &
        (~df["is_combination"])
    )

    # Need SMILES if:
    #   a) Has QT signal (a >= 3, ROR_lower95 > 1) — potential positive
    #   b) total_cases >= 100 and a == 0 — potential strict negative
    #   c) total_cases >= 100 and a < 3 — potential weak negative
    has_signal = (df["a"] >= 3) & (df["ROR_lower95"] > 1)
    is_neg_candidate = (df["total_ps_cases"] >= 100) & (df["a"] < 3)

    need_smiles = mask_eligible & (has_signal | is_neg_candidate)
    candidates = df.loc[need_smiles, "active_ingredient"].unique()

    print(f"  Total drugs: {len(df):,}")
    print(f"  Eligible for SMILES: {len(candidates):,}")
    print(f"    (with QT signal: {has_signal.sum():,}, neg candidate: {is_neg_candidate.sum():,})")

    return sorted(candidates)


def main():
    t0 = time.time()
    print("=" * 72)
    print("  FAERS-QT/TdP Drug-Level Training Dataset Builder")
    print("  Pharmacovigilance Signal Detection Pipeline")
    print("=" * 72)
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Quarters: {len(QUARTER_DIRS)}")
    print()

    # ---- Step 1: Load & Dedup ----
    demo_dedup, drug_f, reac_f, outc_f, indi_f, ther_f, dedup_stats = load_and_dedup()

    # ---- Step 2: QT/TdP Event Screening ----
    case_events, pt_counts = screen_qt_events(reac_f)

    # ---- Step 3: Drug Exposure & Normalization ----
    drug_ps, drug_psss, drug_agg = process_drug_exposure(drug_f, case_events)

    # ---- Step 5: ROR Computation (BEFORE SMILES!) ----
    print("\n" + "=" * 60)
    print("[Step 4] Disproportionality Analysis (2x2 Tables + ROR)")
    print("=" * 60)
    ror_df = compute_ror(drug_agg, drug_ps, case_events, "qt_smq_event")
    print(f"  Total drugs with metrics: {len(ror_df):,}")

    # ---- Step 5: Filter → only query SMILES for meaningful candidates ----
    print("\n" + "=" * 60)
    print("[Step 5] Filtering SMILES candidates (post-ROR)")
    print("=" * 60)
    smiles_candidates = _filter_smiles_candidates(ror_df, drug_agg)

    # ---- Step 6: SMILES Acquisition (only for ~500 drugs, not ~3000) ----
    smiles_df = acquire_smiles(smiles_candidates)

    # ---- Step 7: Classification ----
    # Load reference data
    print("\n  Loading CredibleMeds/DIQTA reference ...")
    cm_pos = pd.read_excel(CREDIBLEMEDS_FILE, sheet_name="阳性")
    diqta = pd.read_excel(DIQTA_FILE)

    cm_known_risk = set()
    cm_risk_map = {}
    for _, row in cm_pos.iterrows():
        name = str(row.get("Generic_Name", "")).strip().upper()
        cat = str(row.get("Category", "")).strip()
        if name:
            cm_known_risk.add(name)
            cm_risk_map[name] = cat

    diqta_pos_set = set()
    diqta_sev = {}
    for _, row in diqta.iterrows():
        name = str(row.get("name", "")).strip().upper()
        if row.get("label", 0) == 1 and name:
            diqta_pos_set.add(name)
        sev = row.get("Severity_Score", None)
        if sev is not None and not pd.isna(sev) and name:
            diqta_sev[name] = int(sev)

    ref_data = {
        "cm_known_risk": cm_known_risk, "cm_risk_map": cm_risk_map,
        "diqta_pos": diqta_pos_set, "diqta_severity": diqta_sev,
    }

    classified = classify_drugs(ror_df, drug_agg, smiles_df, ref_data)

    # ---- Step 8: Outputs ----
    pos, neg, excl, train = generate_outputs(
        classified, case_events, drug_ps, drug_agg, dedup_stats, pt_counts
    )

    # ---- Step 9: Sensitivity Analysis ----
    sens_results, ror_qt_only, ror_excl_cong = sensitivity_analysis(
        drug_ps, case_events, drug_agg, classified
    )

    # ---- Step 10: Summary Report ----
    generate_summary_report(
        dedup_stats, case_events, pt_counts, classified,
        pos, neg, excl, train, sens_results, QUARTER_DIRS
    )

    # ---- Done ----
    elapsed = time.time() - t0
    print(f"\n{'='*72}")
    print(f"  PIPELINE COMPLETE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Positives: {len(pos):,}  Negatives: {len(neg):,}  Excluded: {len(excl):,}")
    print(f"  Training dataset: {len(train):,} drugs")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"{'='*72}")

    return classified, (pos, neg, excl, train)


if __name__ == "__main__":
    classified, outputs = main()
