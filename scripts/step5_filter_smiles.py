"""
Step 5: Filter drugs down to SMILES-worthy candidates only.
Input:  intermediate/ror_results.parquet + drug_agg.parquet
Output: intermediate/smiles_candidates.parquet (drug list to query)
"""
import sys

import pandas as pd
import numpy as np
from tqdm import tqdm

from faers_utils import load_parquet, save_parquet

def main():
    print("=" * 60)
    print("Step 5: Filter SMILES Candidates (post-ROR)")
    print("=" * 60)

    tqdm.write("  Loading ROR results & drug aggregation...", file=sys.stderr)
    ror = load_parquet("ror_results")
    drug_agg = load_parquet("drug_agg")

    df = ror.merge(drug_agg, on="active_ingredient", how="left")
    print(f"  Total drugs: {len(df):,}")

    # ---- Eligible for small-molecule consideration ----
    eligible = (
        (~df["is_ambiguous"].fillna(False)) &
        (~df["is_biologic"].fillna(False)) &
        (~df["is_vaccine"].fillna(False)) &
        (~df["is_contrast"].fillna(False)) &
        (~df["is_nutritional"].fillna(False)) &
        (~df["is_electrolyte_supp"].fillna(False)) &
        (~df["is_combination"].fillna(False))
    )
    print(f"  Eligible (not combo/bio/vax/etc): {eligible.sum():,}")

    # Has QT signal (potential positive)
    has_signal = (df["a"] >= 3) & (df["ROR_lower95"] > 1)

    # Could be negative candidate (enough reports, few QT events)
    neg_candidate = (df["total_ps_cases"] >= 100) & (df["a"] < 3)

    need_smiles = eligible & (has_signal | neg_candidate)
    candidates = df.loc[need_smiles, ["active_ingredient"]].drop_duplicates()

    print(f"  QT signal (a>=3, lower95>1): {has_signal.sum():,}")
    print(f"  Negative candidate (cases>=100, a<3): {neg_candidate.sum():,}")
    print(f"  → Need SMILES for: {len(candidates):,}")

    # Merge back flags for later use
    cand_df = df.loc[need_smiles, [
        "active_ingredient", "a", "total_ps_cases", "ROR", "ROR_lower95",
        "is_antiarrhythmic", "is_electrolyte_perturbing", "is_rescue",
    ]].drop_duplicates("active_ingredient")

    save_parquet(cand_df, "smiles_candidates")
    print("Done.")

if __name__ == "__main__":
    main()
