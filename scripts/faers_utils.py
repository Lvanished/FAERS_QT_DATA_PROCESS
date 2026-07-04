"""
Shared utilities for FAERS QT pipeline steps.
- FAERS ASCII file reading
- PT normalization
- Drug name normalization (re-exported from drug_normalizer)
"""
import sys
import pandas as pd
import re, os, glob
from io import StringIO

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ---- Paths (relative to project root) ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "intermediate")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# Ensure scripts/ is on path for sibling imports
_scripts_dir = os.path.dirname(__file__)
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from drug_normalizer import (
    normalize_drug_name, is_biologic, is_vaccine, is_contrast_agent,
    is_electrolyte_supplement, is_nutritional, is_rescue_drug,
    is_ambiguous, is_small_molecule, is_electrolyte_perturbing,
    is_antiarrhythmic, get_full_exclude_reason,
)

os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Column mapping for old FAERS format (2004-Q1 ~ 2012-Q3)
# Old format uses ISR instead of primaryid, CASE instead of caseid, etc.
# Global mapping: applies to all tables
OLD_TO_NEW_COLUMNS = {
    "ISR": "primaryid",
    "CASE": "caseid",
    "GNDR_COD": "sex",
    "REPORTER_COUNTRY": "reporter_country",
    "FDA_DT": "fda_dt",
    "EVENT_DT": "event_dt",
    "PT": "pt",
    "OUTC_COD": "outc_cod",
    "INDI_PT": "indi_pt",
    "ROLE_COD": "role_cod",
    "DRUGNAME": "drugname",
    "ROUTE": "route",
}

# Per-table overrides: some old column names map differently depending on table
TABLE_SPECIFIC_MAPPING = {
    "DRUG": {"DRUG_SEQ": "drug_seq"},
    "INDI": {"DRUG_SEQ": "indi_drug_seq"},
}

# Combined: table-specific takes priority over global
def _get_mapping_for_table(filepath):
    """Return column rename mapping appropriate for this file's table type."""
    fname = os.path.basename(filepath).upper()
    mapping = dict(OLD_TO_NEW_COLUMNS)  # Start with global mapping
    for prefix, extra in TABLE_SPECIFIC_MAPPING.items():
        if fname.startswith(prefix):
            mapping.update(extra)
            break
    return mapping


def _detect_table_type(filepath):
    """Guess table type from filename."""
    fname = os.path.basename(filepath).upper()
    for t in ["DEMO", "DRUG", "REAC", "OUTC", "INDI", "THER", "RPSR"]:
        if fname.startswith(t):
            return t
    return None


def _normalize_columns(df, filepath):
    """Detect old FAERS format and rename columns to new standard names.
    Uses table-specific mapping so DRUG_SEQ → drug_seq in DRUG, → indi_drug_seq in INDI."""
    cols = set(df.columns)
    is_old = "ISR" in cols and "primaryid" not in cols
    if is_old:
        rename_map = _get_mapping_for_table(filepath)
        rename_map = {k: v for k, v in rename_map.items() if k in cols}
        df = df.rename(columns=rename_map)
    return df, is_old


def _map_usecols_to_actual(usecols, actual_cols_in_file, filepath):
    """Map desired new-format column names to what actually exists in the file.
    Returns list of column names as they appear in the file (or None to read all)."""
    actual_set = set(actual_cols_in_file)
    # Build reverse mapping for this specific table
    mapping = _get_mapping_for_table(filepath)
    new_to_old = {v: k for k, v in mapping.items()}
    effective = []
    for col in usecols:
        if col in actual_set:
            effective.append(col)  # Column exists as-is (new format)
        elif col in new_to_old and new_to_old[col] in actual_set:
            effective.append(new_to_old[col])  # Use old-format name
        # else: column doesn't exist in this file, skip it
    if len(effective) == 0:
        return None  # Read all columns as fallback
    return effective


def read_single_faers(filepath, usecols=None):
    """Read one FAERS ASCII file with $ delimiter.
    Auto-detects old vs new format and normalizes column names."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    # Strip BOM if present
    if raw.startswith("﻿"):
        raw = raw[1:]
    cleaned = re.sub(r"\$\r?\n", "\n", raw)
    cleaned = re.sub(r"\$$", "", cleaned, count=1)

    # Parse header to check what columns actually exist
    header_line = cleaned.split("\n")[0] if cleaned else ""
    actual_cols = [c.strip() for c in header_line.split("$") if c.strip()]

    # Map usecols to actual column names in the file (handle old format)
    if usecols is not None:
        effective_usecols = _map_usecols_to_actual(usecols, actual_cols, filepath)
    else:
        effective_usecols = None

    df = pd.read_csv(StringIO(cleaned), sep="$", dtype=str, engine="python",
                      na_filter=False, usecols=effective_usecols, on_bad_lines="warn")

    # Normalize old → new column names
    df, is_old = _normalize_columns(df, filepath)

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    df = df.dropna(how="all").reset_index(drop=True)
    for col in ["primaryid", "caseid"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.replace('"', "")
    return df


def load_faers_table(table_prefix, quarter_dirs, usecols=None):
    """Concatenate a FAERS table across all quarter directories."""
    frames = []
    qdirs_iter = tqdm(quarter_dirs, desc=f"  Loading {table_prefix}", unit="qtr",
                      ncols=90, leave=False) if HAS_TQDM else quarter_dirs
    for qdir in qdirs_iter:
        pattern = os.path.join(qdir, f"{table_prefix}*.TXT")
        matches = glob.glob(pattern)
        # Also try lowercase .txt
        if not matches:
            matches = glob.glob(os.path.join(qdir, f"{table_prefix}*.txt"))
        for fp in matches:
            try:
                df = read_single_faers(fp, usecols=usecols)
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


def save_parquet(df, name):
    """Save DataFrame to intermediate parquet."""
    path = os.path.join(INTERMEDIATE_DIR, f"{name}.parquet")
    df.to_parquet(path, index=False)
    print(f"  Saved: {path} ({len(df):,} rows)")
    return path


def load_parquet(name):
    """Load DataFrame from intermediate parquet."""
    path = os.path.join(INTERMEDIATE_DIR, f"{name}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Intermediate file not found: {path}")
    return pd.read_parquet(path)


def save_json(data, name):
    """Save dict to intermediate JSON."""
    import json
    path = os.path.join(INTERMEDIATE_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return path


def load_json(name):
    """Load dict from intermediate JSON."""
    import json
    path = os.path.join(INTERMEDIATE_DIR, f"{name}.json")
    with open(path, "r") as f:
        return json.load(f)


def get_quarter_dirs():
    """Auto-detect quarter directories under data/raw/."""
    if not os.path.isdir(DATA_RAW_DIR):
        return []
    return sorted([
        os.path.join(DATA_RAW_DIR, d) for d in os.listdir(DATA_RAW_DIR)
        if d.startswith("ASCII-") and os.path.isdir(os.path.join(DATA_RAW_DIR, d))
    ])
