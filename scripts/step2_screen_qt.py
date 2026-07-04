"""
Step 2: QT/TdP Event Screening (MedDRA narrow SMQ).
Input:  intermediate/reac_f.parquet
Output: intermediate/case_events.parquet + pt_counts.json
"""
import sys

import pandas as pd
from tqdm import tqdm

from faers_utils import load_parquet, save_parquet, save_json, normalize_pt

tqdm.pandas()

SMQ_NARROW_PTS = {
    "ELECTROCARDIOGRAM QT PROLONGED",
    "TORSADE DE POINTES",
    "VENTRICULAR TACHYCARDIA",
    "LONG QT SYNDROME",
    "ELECTROCARDIOGRAM QT INTERVAL ABNORMAL",
    "LONG QT SYNDROME CONGENITAL",
}


def main():
    print("=" * 60)
    print("Step 2: QT/TdP Event Screening")
    print("=" * 60)

    reac_f = load_parquet("reac_f")
    print(f"  REAC records: {len(reac_f):,}")

    # Normalize PT with progress bar
    tqdm.write("  Normalizing PT terms...", file=sys.stderr)
    reac_f["pt_norm"] = reac_f["pt"].progress_apply(normalize_pt)
    reac_f["pt_original"] = reac_f["pt"].str.strip()
    reac_f["qt_smq_event"] = reac_f["pt_norm"].isin(SMQ_NARROW_PTS).astype(int)

    n_matched = reac_f["qt_smq_event"].sum()
    n_cases = reac_f[reac_f["qt_smq_event"] == 1]["caseid"].nunique()
    print(f"  QT SMQ matched: {n_matched:,} records, {n_cases:,} cases")

    # PT counts
    pt_counts = reac_f[reac_f["qt_smq_event"] == 1]["pt_original"].value_counts().to_dict()
    for pt, cnt in sorted(pt_counts.items(), key=lambda x: -x[1]):
        print(f"    {pt:<55s} {cnt:>8,}")

    # Case-level aggregation
    tqdm.write("  Aggregating case-level events...", file=sys.stderr)
    qt_records = reac_f[reac_f["qt_smq_event"] == 1]

    case_events = qt_records.groupby(["primaryid", "caseid"], observed=True).agg(
        qt_pt_terms=("pt_original", lambda x: " | ".join(sorted(set(x)))),
        n_qt_pts=("pt_original", "nunique"),
    ).reset_index()

    case_events["qt_smq_event"] = 1
    case_events["has_qt_prolonged"] = case_events["qt_pt_terms"].str.contains(
        "Electrocardiogram QT prolonged", case=False, na=False
    ).astype(int)
    case_events["has_tdp"] = case_events["qt_pt_terms"].str.contains(
        "TORSADE", case=False, na=False
    ).astype(int)
    case_events["has_congenital"] = case_events["qt_pt_terms"].str.contains(
        "CONGENITAL", case=False, na=False
    ).astype(int)
    case_events["qt_smq_excl_congenital"] = (
        (case_events["qt_smq_event"] == 1) & (case_events["has_congenital"] == 0)
    ).astype(int)

    save_parquet(case_events, "case_events")
    save_json({"pt_counts": pt_counts,
               "n_matched_records": int(n_matched),
               "n_unique_cases": int(n_cases)}, "pt_counts")

    print(f"\n  Case-level:")
    print(f"    All SMQ narrow:     {case_events['qt_smq_event'].sum():,}")
    print(f"    QT prolonged only:  {case_events['has_qt_prolonged'].sum():,}")
    print(f"    TdP:               {case_events['has_tdp'].sum():,}")
    print(f"    Congenital:        {case_events['has_congenital'].sum():,}")
    print(f"    Excl. congenital:  {case_events['qt_smq_excl_congenital'].sum():,}")
    print("Done.")


if __name__ == "__main__":
    main()
