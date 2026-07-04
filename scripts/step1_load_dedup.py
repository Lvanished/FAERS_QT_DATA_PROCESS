"""
Step 1: Load FAERS ASCII data, deduplicate DEMO, apply deleted-case
filtering, and filter downstream tables to the retained PRIMARYID set.

Outputs:
  intermediate/demo_dedup.parquet
  intermediate/drug_f.parquet
  intermediate/reac_f.parquet
  intermediate/outc_f.parquet
  intermediate/indi_f.parquet
  intermediate/dedup_stats.json
"""
import gc
import glob
import os
import re
import sys

import pandas as pd
from tqdm import tqdm

from faers_utils import (
    DATA_RAW_DIR,
    get_quarter_dirs,
    read_single_faers,
    save_json,
    save_parquet,
)


QUARTER_DIRS = get_quarter_dirs()
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _table_files(qdir, table_prefix):
    files = []
    for pattern in [f"{table_prefix}*.TXT", f"{table_prefix}*.txt"]:
        files.extend(glob.glob(os.path.join(qdir, pattern)))
    return sorted(set(files))


def load_table_batched(table_prefix, quarter_dirs, usecols, pbar_desc=None):
    """
    Load a FAERS table across quarter directories with tqdm progress bar.

    Returns a concatenated DataFrame of all quarters.
    """
    frames = []
    desc = pbar_desc or f"Loading {table_prefix}"
    pbar = tqdm(quarter_dirs, desc=desc, unit="qtr", ncols=100,
                file=sys.stderr)

    for qdir in pbar:
        qname = os.path.basename(qdir)
        q_frames = []
        for fp in _table_files(qdir, table_prefix):
            try:
                df = read_single_faers(fp, usecols=usecols)
                df["_quarter"] = qname
                q_frames.append(df)
            except Exception as exc:
                tqdm.write(f"    [WARN] {fp}: {exc}", file=sys.stderr)

        if q_frames:
            q_df = pd.concat(q_frames, ignore_index=True)
            frames.append(q_df)
            pbar.set_postfix_str(f"{qname}: {len(q_df):,} rows")
        else:
            pbar.set_postfix_str(f"{qname}: empty")

        del q_frames
        gc.collect()

    pbar.close()

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    return result


def _ensure_columns(df, required_cols):
    """Add missing columns as empty strings for old-format compatibility."""
    for col in required_cols:
        if col not in df.columns:
            df[col] = ""
    return df


def _deleted_case_files(quarter_dirs):
    """Return unique FDA deleted-case file paths under raw quarters and root."""
    files = []
    patterns = ["*DELETED*", "*deleted*", "*DELETE*", "*delete*"]

    for qdir in quarter_dirs:
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(qdir, pattern)))

    for base in [PROJECT_ROOT, DATA_RAW_DIR]:
        if os.path.isdir(base):
            for pattern in patterns:
                files.extend(glob.glob(os.path.join(base, pattern)))

    return sorted({
        os.path.abspath(fp)
        for fp in files
        if os.path.isfile(fp)
    })


def _read_deleted_caseids(file_paths):
    caseids = set()
    used_files = []

    for fp in file_paths:
        try:
            df = read_single_faers(fp, usecols=["caseid"])
            vals = pd.Series(dtype=str)
            if "caseid" in df.columns:
                vals = df["caseid"].dropna().astype(str).str.strip()
        except Exception as exc:
            print(f"    [WARN] Standard deleted-case read failed for {fp}: {exc}")
            vals = pd.Series(dtype=str)

        vals = vals[vals != ""]
        if len(vals) == 0:
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                raw_ids = []
                for line in fh:
                    token = line.strip().strip('"').strip()
                    if re.fullmatch(r"\d+", token):
                        raw_ids.append(token)
                vals = pd.Series(raw_ids, dtype=str)

        if len(vals):
            caseids.update(vals.tolist())
            used_files.append(fp)
            print(f"    Deleted-case file: {os.path.basename(fp)} ({len(vals):,} rows)")
        else:
            print(f"    [WARN] Deleted-case file yielded no case IDs: {fp}")

    return caseids, used_files


def main():
    print("=" * 60)
    print("Step 1: FAERS Data Loading & Deduplication")
    print("=" * 60)
    print(f"Quarters: {len(QUARTER_DIRS)}")
    if len(QUARTER_DIRS) > 20:
        print(f"  ⚠ {len(QUARTER_DIRS)} quarters detected — this may take a long time.")
        print(f"  ⚠ Consider using only recent quarters if you don't need the full history.")

    demo_cols = ["primaryid", "caseid", "caseversion", "fda_dt", "event_dt",
                 "age", "age_cod", "sex", "reporter_country", "occr_country"]
    drug_cols = ["primaryid", "caseid", "drug_seq", "role_cod", "drugname",
                 "prod_ai", "route", "dose_form"]
    reac_cols = ["primaryid", "caseid", "pt", "drug_rec_act"]
    outc_cols = ["primaryid", "caseid", "outc_cod"]
    indi_cols = ["primaryid", "caseid", "indi_drug_seq", "indi_pt"]

    # ── Phase 1: Load DEMO ──
    print("\n--- Loading DEMO ---")
    demo = load_table_batched("DEMO", QUARTER_DIRS, usecols=demo_cols,
                              pbar_desc="[1/5] Loading DEMO  ")
    n_demo_before = len(demo)
    n_cases_before = demo["caseid"].nunique()
    print(f"  DEMO: {n_demo_before:,} rows, {n_cases_before:,} unique cases")

    # ── Phase 2: Dedup DEMO ──
    print("\n--- Deduplicating DEMO ---")
    tqdm.write("  Parsing dates & sorting by (caseid, fda_dt DESC, primaryid DESC)...",
               file=sys.stderr)
    demo["_fda_parsed"] = pd.to_datetime(demo["fda_dt"], errors="coerce")
    demo["_pid_num"] = pd.to_numeric(demo["primaryid"], errors="coerce").fillna(0)
    demo = demo.sort_values(["caseid", "_fda_parsed", "_pid_num"],
                             ascending=[True, False, False])
    tqdm.write("  Dropping duplicates (keep=first)...", file=sys.stderr)
    demo_dedup = demo.drop_duplicates(subset="caseid", keep="first")
    demo_dedup = demo_dedup.drop(columns=["_fda_parsed", "_pid_num"])
    n_demo_after_dedup = len(demo_dedup)
    n_cases_after_dedup = demo_dedup["caseid"].nunique()
    print(f"  Dedup rows: {n_demo_before:,} -> {n_demo_after_dedup:,}")
    print(f"  Dedup cases: {n_cases_before:,} -> {n_cases_after_dedup:,}")
    del demo
    gc.collect()

    # ── Phase 3: Deleted-case filter ──
    print("\n--- Applying deleted-case filter ---")
    deleted_files = _deleted_case_files(QUARTER_DIRS)
    deleted_caseids, deleted_used_files = _read_deleted_caseids(deleted_files)
    before_deleted = len(demo_dedup)
    if deleted_caseids:
        demo_dedup = demo_dedup[~demo_dedup["caseid"].isin(deleted_caseids)].copy()
    n_deleted_removed = before_deleted - len(demo_dedup)
    n_demo_after = len(demo_dedup)
    n_cases_after = demo_dedup["caseid"].nunique()
    print(f"  Deleted-case files found: {len(deleted_files):,}")
    print(f"  Deleted-case files used: {len(deleted_used_files):,}")
    print(f"  Deleted cases removed: {n_deleted_removed:,}")

    valid_pids = set(demo_dedup["primaryid"])
    pid_to_caseid = dict(zip(demo_dedup["primaryid"], demo_dedup["caseid"]))
    save_parquet(demo_dedup, "demo_dedup")

    # ── Phase 4: Load & filter DRUG ──
    print("\n--- Loading DRUG ---")
    drug_f = load_table_batched("DRUG", QUARTER_DIRS, usecols=drug_cols,
                                pbar_desc="[2/5] Loading DRUG  ")
    n_drug_before = len(drug_f)
    tqdm.write("  Filtering DRUG to retained PRIMARYIDs...", file=sys.stderr)
    drug_f = drug_f[drug_f["primaryid"].isin(valid_pids)].copy()
    if "caseid" not in drug_f.columns or drug_f["caseid"].eq("").all():
        tqdm.write("  [FIX] Adding missing caseid to old-format DRUG records...",
                   file=sys.stderr)
        drug_f["caseid"] = drug_f["primaryid"].map(pid_to_caseid).fillna("")
    drug_f = _ensure_columns(drug_f, drug_cols)
    n_drug_after = len(drug_f)
    print(f"  DRUG: {n_drug_before:,} -> {n_drug_after:,} (filtered)")
    save_parquet(drug_f, "drug_f")
    del drug_f
    gc.collect()

    # ── Phase 5: Load & filter REAC ──
    print("\n--- Loading REAC ---")
    reac_f = load_table_batched("REAC", QUARTER_DIRS, usecols=reac_cols,
                                pbar_desc="[3/5] Loading REAC  ")
    n_reac_before = len(reac_f)
    tqdm.write("  Filtering REAC to retained PRIMARYIDs...", file=sys.stderr)
    reac_f = reac_f[reac_f["primaryid"].isin(valid_pids)].copy()
    if "caseid" not in reac_f.columns or reac_f["caseid"].eq("").all():
        tqdm.write("  [FIX] Adding missing caseid to old-format REAC records...",
                   file=sys.stderr)
        reac_f["caseid"] = reac_f["primaryid"].map(pid_to_caseid).fillna("")
    reac_f = _ensure_columns(reac_f, reac_cols)
    n_reac_after = len(reac_f)
    print(f"  REAC: {n_reac_before:,} -> {n_reac_after:,} (filtered)")
    save_parquet(reac_f, "reac_f")
    del reac_f
    gc.collect()

    # ── Phase 6: Load & filter OUTC ──
    print("\n--- Loading OUTC ---")
    outc_f = load_table_batched("OUTC", QUARTER_DIRS, usecols=outc_cols,
                                pbar_desc="[4/5] Loading OUTC  ")
    n_outc_before = len(outc_f)
    tqdm.write("  Filtering OUTC to retained PRIMARYIDs...", file=sys.stderr)
    outc_f = outc_f[outc_f["primaryid"].isin(valid_pids)].copy()
    if "caseid" not in outc_f.columns or outc_f["caseid"].eq("").all():
        tqdm.write("  [FIX] Adding missing caseid to old-format OUTC records...",
                   file=sys.stderr)
        outc_f["caseid"] = outc_f["primaryid"].map(pid_to_caseid).fillna("")
    outc_f = _ensure_columns(outc_f, outc_cols)
    n_outc_after = len(outc_f)
    print(f"  OUTC: {n_outc_before:,} -> {n_outc_after:,} (filtered)")
    save_parquet(outc_f, "outc_f")
    del outc_f
    gc.collect()

    # ── Phase 7: Load & filter INDI ──
    print("\n--- Loading INDI ---")
    indi_f = load_table_batched("INDI", QUARTER_DIRS, usecols=indi_cols,
                                pbar_desc="[5/5] Loading INDI  ")
    n_indi_before = len(indi_f)
    tqdm.write("  Filtering INDI to retained PRIMARYIDs...", file=sys.stderr)
    indi_f = indi_f[indi_f["primaryid"].isin(valid_pids)].copy()
    if "caseid" not in indi_f.columns or indi_f["caseid"].eq("").all():
        tqdm.write("  [FIX] Adding missing caseid to old-format INDI records...",
                   file=sys.stderr)
        indi_f["caseid"] = indi_f["primaryid"].map(pid_to_caseid).fillna("")
    indi_f = _ensure_columns(indi_f, indi_cols)
    n_indi_after = len(indi_f)
    print(f"  INDI: {n_indi_before:,} -> {n_indi_after:,} (filtered)")
    save_parquet(indi_f, "indi_f")
    del indi_f
    gc.collect()

    # ── Stats ──
    dedup_stats = {
        "demo_before": n_demo_before,
        "demo_after_dedup_before_deleted": n_demo_after_dedup,
        "demo_after": n_demo_after,
        "cases_before": n_cases_before,
        "cases_after_dedup_before_deleted": n_cases_after_dedup,
        "cases_after": n_cases_after,
        "deleted_cases_removed": n_deleted_removed,
        "deleted_file_count": len(deleted_used_files),
        "deleted_case_file_names": [os.path.basename(fp) for fp in deleted_used_files],
        "drug_before": n_drug_before,
        "drug_after": n_drug_after,
        "reac_before": n_reac_before,
        "reac_after": n_reac_after,
        "outc_before": n_outc_before,
        "outc_after": n_outc_after,
        "indi_before": n_indi_before,
        "indi_after": n_indi_after,
        "n_quarters": len(QUARTER_DIRS),
        "quarter_names": [os.path.basename(d) for d in QUARTER_DIRS],
    }
    save_json(dedup_stats, "dedup_stats")

    print(f"\n{'=' * 60}")
    print("Step 1 Summary:")
    print(f"  Quarters: {len(QUARTER_DIRS):,}")
    print(f"  DEMO: {n_demo_before:,} -> {n_demo_after:,}")
    print(f"  Cases: {n_cases_before:,} -> {n_cases_after:,}")
    print(f"  Deleted cases removed: {n_deleted_removed:,}")
    print(f"  DRUG: {n_drug_before:,} -> {n_drug_after:,}")
    print(f"  REAC: {n_reac_before:,} -> {n_reac_after:,}")
    print("Done.")


if __name__ == "__main__":
    main()
