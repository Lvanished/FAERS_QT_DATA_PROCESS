"""
Step 3: Drug Exposure Processing & Normalization.
Memory-efficient: processes drug_f in batches, only keeps PS records.
Input:  intermediate/drug_f.parquet
Output: intermediate/drug_ps.parquet + drug_agg.parquet
"""
import sys
import os
import gc

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from faers_utils import save_parquet, INTERMEDIATE_DIR
from drug_normalizer import (
    normalize_drug_name, is_ambiguous, is_biologic, is_vaccine,
    is_contrast_agent, is_electrolyte_supplement, is_nutritional,
    is_rescue_drug, is_antiarrhythmic, is_electrolyte_perturbing,
)


def main():
    print("=" * 60)
    print("Step 3: Drug Exposure Processing (Memory-Efficient)")
    print("=" * 60)

    drug_f_path = os.path.join(INTERMEDIATE_DIR, "drug_f.parquet")
    pf = pq.ParquetFile(drug_f_path)
    n_total = pf.metadata.num_rows
    n_batches = (n_total + 2_000_000 - 1) // 2_000_000
    print(f"  DRUG records (total): {n_total:,}  ({n_batches} batches of 2M)")
    print(f"  Processing in batches, filtering to PS only...")

    batch_size = 2_000_000
    ps_batches = []
    all_unique_raw = set()

    # First pass: collect unique drug names from PS records only
    print("  Pass 1/2: Scanning unique drug names...")
    pbar1 = tqdm(total=n_total, desc="  Scan drug names", unit="rows", ncols=100,
                 unit_scale=True, file=sys.stderr)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["role_cod", "prod_ai", "drugname"]):
        df_batch = batch.to_pandas()
        ps_mask = df_batch["role_cod"] == "PS"
        ps_df = df_batch[ps_mask]
        if len(ps_df) > 0:
            ps_df["drug_raw"] = ps_df["prod_ai"].fillna("")
            mask_missing = ps_df["drug_raw"] == ""
            ps_df.loc[mask_missing, "drug_raw"] = ps_df.loc[mask_missing, "drugname"].fillna("")
            for name in ps_df["drug_raw"].unique():
                all_unique_raw.add(name)
        pbar1.update(len(df_batch))
        del df_batch, ps_df
    pbar1.close()
    print(f"    Unique raw drug names (PS): {len(all_unique_raw):,}")

    # Pre-compute normalization for all unique names
    tqdm.write("    Pre-computing normalization...", file=sys.stderr)
    norm_cache = {}
    cat_cache = {}
    for name in tqdm(all_unique_raw, desc="  Normalizing names", unit="drug", ncols=100,
                     file=sys.stderr):
        norm_cache[name] = normalize_drug_name(name)
        upper = name.upper().strip()
        cat_cache[name] = {
            "is_ambiguous": is_ambiguous(upper),
            "is_biologic": is_biologic(upper),
            "is_vaccine": is_vaccine(upper),
            "is_contrast": is_contrast_agent(upper),
            "is_electrolyte_supp": is_electrolyte_supplement(upper),
            "is_nutritional": is_nutritional(upper),
            "is_rescue": is_rescue_drug(upper),
        }
    del all_unique_raw; gc.collect()

    # Second pass: read all columns, filter to PS, apply normalization
    print("  Pass 2/2: Loading & normalizing PS records...")
    all_columns = ["primaryid", "caseid", "drug_seq", "role_cod", "drugname",
                   "prod_ai", "route", "dose_form"]
    pbar2 = tqdm(total=n_total, desc="  Process PS records", unit="rows", ncols=100,
                 unit_scale=True, file=sys.stderr)
    for batch in pf.iter_batches(batch_size=batch_size, columns=all_columns):
        df_batch = batch.to_pandas()
        ps_mask = df_batch["role_cod"] == "PS"
        ps_df = df_batch[ps_mask].copy()
        del df_batch
        pbar2.update(batch_size)

        if len(ps_df) == 0:
            gc.collect()
            continue

        # Build drug_raw
        ps_df["drug_raw"] = ps_df["prod_ai"].fillna("")
        mask_missing = ps_df["drug_raw"] == ""
        ps_df.loc[mask_missing, "drug_raw"] = ps_df.loc[mask_missing, "drugname"].fillna("")

        # Apply normalization from cache (with safe fallback)
        ps_df["active_ingredient"] = ps_df["drug_raw"].map(
            lambda x: norm_cache.get(x, {}).get("normalized", str(x).upper().strip()))
        ps_df["is_salt"] = ps_df["drug_raw"].map(
            lambda x: norm_cache.get(x, {}).get("is_salt", False))
        ps_df["is_combination"] = ps_df["drug_raw"].map(
            lambda x: norm_cache.get(x, {}).get("is_combination", False))
        ps_df["parent_drug"] = ps_df["drug_raw"].map(
            lambda x: norm_cache.get(x, {}).get("parent_drug", str(x).upper().strip()))

        for flag in ["is_ambiguous", "is_biologic", "is_vaccine", "is_contrast",
                      "is_electrolyte_supp", "is_nutritional", "is_rescue"]:
            ps_df[flag] = ps_df["drug_raw"].map(lambda x, f=flag: cat_cache.get(x, {}).get(f, False))

        ps_df["is_antiarrhythmic"] = ps_df["active_ingredient"].map(
            lambda x: is_antiarrhythmic(str(x)) if x else False)
        ps_df["is_electrolyte_perturbing"] = ps_df["active_ingredient"].map(
            lambda x: is_electrolyte_perturbing(str(x)) if x else False)

        ps_batches.append(ps_df)
        gc.collect()

    pbar2.close()

    # Concat all PS batches
    print("  Concatenating...")
    drug_ps = pd.concat(ps_batches, ignore_index=True)
    del ps_batches; gc.collect()
    print(f"  PS records: {len(drug_ps):,}")

    n_ambig = drug_ps["is_ambiguous"].sum()
    n_bio = drug_ps["is_biologic"].sum()
    n_combo = drug_ps["is_combination"].sum()
    print(f"  Ambiguous: {n_ambig:,}  Biologic: {n_bio:,}  Combination: {n_combo:,}")

    # Drug-level aggregation
    print("  Building drug-level aggregation...")
    drug_agg = drug_ps.groupby("active_ingredient").agg(
        drug_raw_examples=("drug_raw", lambda x: " | ".join(sorted(set(x))[:5])),
        n_raw_names=("drug_raw", "nunique"),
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
    drug_agg = drug_agg[drug_agg["is_ambiguous"] == 0]
    print(f"  Active ingredients (non-ambiguous): {len(drug_agg):,}")

    save_parquet(drug_ps, "drug_ps")
    save_parquet(drug_agg, "drug_agg")
    print("Done.")


if __name__ == "__main__":
    main()
