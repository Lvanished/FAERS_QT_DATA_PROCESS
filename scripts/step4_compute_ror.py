"""
Step 4: 2x2 Contingency Tables + ROR/PRR Computation.
Memory-efficient: uses series groupby instead of full case-set dictionaries.
Input:  intermediate/drug_agg.parquet, drug_ps.parquet, case_events.parquet
Output: intermediate/ror_results.parquet + sensitivity variants
"""
import sys

import pandas as pd
import numpy as np
from tqdm import tqdm

from faers_utils import load_parquet, save_parquet
import gc


def compute_ror_for_event(drug_agg, drug_ps, case_events, event_col="qt_smq_event"):
    """
    Compute disproportionality metrics.
    Memory-efficient: uses nunique groupby instead of building full case sets.
    """
    ps_valid = drug_ps[~drug_ps["is_ambiguous"]]

    # Get event case IDs
    ev_cases = set(case_events.loc[case_events[event_col] == 1, "caseid"])
    total_qt = len(ev_cases)
    total_all = ps_valid["caseid"].nunique()

    print(f"    Event cases: {total_qt:,}  Total cases: {total_all:,}")

    # Total unique cases per drug (series: ai → case count)
    total_counts = ps_valid.groupby("active_ingredient")["caseid"].nunique()

    # QT event cases per drug: filter drug_ps to event cases, then count
    ps_event = ps_valid[ps_valid["caseid"].isin(ev_cases)]
    a_counts = ps_event.groupby("active_ingredient")["caseid"].nunique()
    del ps_event, ev_cases; gc.collect()

    rows = []
    for _, r in tqdm(drug_agg.iterrows(), total=len(drug_agg),
                     desc=f"  Computing {event_col}", unit="drug", ncols=100,
                     file=sys.stderr):
        ai = r["active_ingredient"]
        a = int(a_counts.get(ai, 0))
        total = int(total_counts.get(ai, 0))
        b = max(0, total - a)
        c = max(0, total_qt - a)
        d = max(0, total_all - total_qt - b)

        correction = 0
        if b == 0 or c == 0 or d == 0:
            correction = 1
            a_adj, b_adj, c_adj, d_adj = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        else:
            a_adj, b_adj, c_adj, d_adj = float(a), float(b), float(c), float(d)

        denom = b_adj * c_adj
        ror = (a_adj * d_adj) / denom if denom > 0 else np.nan
        if min(a_adj, b_adj, c_adj, d_adj) <= 0:
            se_ln = np.nan
        else:
            se_ln = np.sqrt(1/a_adj + 1/b_adj + 1/c_adj + 1/d_adj)
        ror_lower = np.exp(np.log(ror) - 1.96 * se_ln) if (not np.isnan(ror) and ror > 0 and not np.isnan(se_ln)) else np.nan
        ror_upper = np.exp(np.log(ror) + 1.96 * se_ln) if (not np.isnan(ror) and ror > 0 and not np.isnan(se_ln)) else np.nan

        prr_denom = (c_adj / (c_adj + d_adj)) if (c_adj + d_adj) > 0 else np.nan
        prr = ((a_adj / (a_adj + b_adj)) / prr_denom) if prr_denom and prr_denom > 0 else np.nan

        rows.append({
            "active_ingredient": ai,
            "a": a, "b": b, "c": c, "d": d,
            "total_ps_cases": total, "qt_case_count": a,
            "ROR": round(ror, 4) if not np.isnan(ror) else np.nan,
            "ROR_lower95": round(ror_lower, 4) if not np.isnan(ror_lower) else np.nan,
            "ROR_upper95": round(ror_upper, 4) if not np.isnan(ror_upper) else np.nan,
            "PRR": round(prr, 4) if not np.isnan(prr) else np.nan,
            "correction_used": correction,
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 60)
    print("Step 4: Disproportionality Analysis (ROR/PRR)")
    print("=" * 60)

    drug_agg = load_parquet("drug_agg")
    drug_ps = load_parquet("drug_ps")
    case_events = load_parquet("case_events")
    print(f"  Drug PS: {len(drug_ps):,}  Drug agg: {len(drug_agg):,}  Cases: {len(case_events):,}")

    # Main analysis
    print("\n  --- Main: Full SMQ narrow ---")
    ror = compute_ror_for_event(drug_agg, drug_ps, case_events, "qt_smq_event")
    print(f"  Drugs with metrics: {len(ror):,}")

    # Sensitivity A: QT prolonged only
    print("\n  --- Sensitivity A: QT prolonged only ---")
    ror_qt = compute_ror_for_event(drug_agg, drug_ps, case_events, "has_qt_prolonged")

    # Sensitivity B: Excl congenital LQT
    print("\n  --- Sensitivity B: Excl congenital ---")
    ror_excl = compute_ror_for_event(drug_agg, drug_ps, case_events, "qt_smq_excl_congenital")

    save_parquet(ror, "ror_results")
    save_parquet(ror_qt, "ror_qt_sensitivity")
    save_parquet(ror_excl, "ror_excl_congenital_sensitivity")

    n_sig = ((ror["a"] >= 3) & (ror["ROR_lower95"] > 1)).sum()
    n_qt = ((ror_qt["a"] >= 3) & (ror_qt["ROR_lower95"] > 1)).sum()
    n_ex = ((ror_excl["a"] >= 3) & (ror_excl["ROR_lower95"] > 1)).sum()
    print(f"\n  ROR signal (a>=3, lower95>1):")
    print(f"    Full SMQ:    {n_sig:,}")
    print(f"    QT only:     {n_qt:,}")
    print(f"    Excl cong:   {n_ex:,}")
    print("Done.")


if __name__ == "__main__":
    main()
