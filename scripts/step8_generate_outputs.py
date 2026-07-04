"""
Step 8: Generate final output CSVs + summary_report.md
Memory-efficient: processes drug_ps in chunks for large merge.
Input:  intermediate/classified.parquet, case_events.parquet, drug_ps.parquet,
        dedup_stats.json, pt_counts.json
Output: output/*.csv + output/summary_report.md
"""
import sys
import pandas as pd
import numpy as np
import os, json, gc
from datetime import datetime
from tqdm import tqdm

from faers_utils import load_parquet, load_json, INTERMEDIATE_DIR

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("Step 8: Generate Output Files + Summary Report")
    print("=" * 60)

    classified = load_parquet("classified")
    case_events = load_parquet("case_events")
    dedup_stats = load_json("dedup_stats")
    pt_counts_data = load_json("pt_counts")

    # ---- 1. Case-level events (small) ----
    case_out = case_events[["primaryid", "caseid", "qt_pt_terms", "qt_smq_event",
                              "has_qt_prolonged", "has_tdp", "has_congenital",
                              "qt_smq_excl_congenital"]].copy()
    case_out.to_csv(os.path.join(OUTPUT_DIR, "faers_qt_case_level.csv"),
                    index=False, encoding="utf-8-sig")
    print(f"  ✓ Case-level CSV: {len(case_out):,} cases")

    # ---- 2. Drug-case level — load in chunks, merge, write incrementally ----
    print("  Building drug-case-level CSV (chunked)...")
    drug_ps_path = os.path.join(INTERMEDIATE_DIR, "drug_ps.parquet")
    dc_out_path = os.path.join(OUTPUT_DIR, "faers_qt_drug_case_level.csv")

    # Read drug_ps in chunks, merge with case_events
    chunk_size = 500_000
    first_chunk = True
    total_rows = 0
    ce_slim = case_events[["primaryid", "caseid", "qt_smq_event", "qt_pt_terms"]]

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(drug_ps_path)
    n_drug_ps = pf.metadata.num_rows
    pbar_chunk = tqdm(total=n_drug_ps, desc="  Building drug-case CSV", unit="rows",
                      unit_scale=True, ncols=100, file=sys.stderr)

    for batch in pf.iter_batches(batch_size=chunk_size):
        chunk = batch.to_pandas()
        # Filter to non-ambiguous
        chunk = chunk[~chunk["is_ambiguous"]]

        # Merge
        dc = chunk.merge(ce_slim, on=["primaryid", "caseid"], how="left")
        dc["qt_smq_event"] = dc["qt_smq_event"].fillna(0).astype(int)
        dc["qt_pt_terms"] = dc["qt_pt_terms"].fillna("")

        keep_cols = [c for c in ["primaryid", "caseid", "drug_raw", "prod_ai",
                                  "active_ingredient", "role_cod", "route",
                                  "qt_smq_event", "qt_pt_terms"] if c in dc.columns]
        dc_out = dc[keep_cols]

        # Write (first chunk with header, rest append)
        dc_out.to_csv(dc_out_path, mode='w' if first_chunk else 'a',
                      header=first_chunk, index=False, encoding="utf-8-sig")
        first_chunk = False
        total_rows += len(dc_out)
        pbar_chunk.update(len(chunk))
        del chunk, dc, dc_out; gc.collect()

    pbar_chunk.close()
    print(f"  ✓ Drug-case CSV: {total_rows:,} rows")

    # ---- 3-7. Signal table, positive, negative, excluded, training (small) ----
    sig_cols = [
        "active_ingredient", "drug_raw_examples", "cid", "smiles",
        "a", "b", "c", "d", "total_ps_cases", "qt_case_count",
        "ROR", "ROR_lower95", "ROR_upper95", "PRR", "correction_used",
        "crediblemeds_risk", "diqta_severity",
        "label_faers_qt", "evidence_level", "category", "exclude_reason",
    ]
    sig_cols = [c for c in sig_cols if c in classified.columns]
    classified[sig_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_signal_table.csv"),
                                 index=False, encoding="utf-8-sig")
    print(f"  ✓ Signal table: {len(classified):,} drugs")

    pos = classified[classified["category"] == "positive"]
    neg = classified[classified["category"] == "negative"]
    excl = classified[classified["category"] == "excluded"]

    pos_cols = sig_cols + ["is_small_mol"]
    pos_cols = [c for c in pos_cols if c in pos.columns]
    pos[pos_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_positive_drugs.csv"),
                         index=False, encoding="utf-8-sig")
    neg[[c for c in pos_cols if c in neg.columns]].to_csv(
        os.path.join(OUTPUT_DIR, "faers_qt_negative_candidates.csv"),
        index=False, encoding="utf-8-sig")
    excl_cols = [c for c in pos_cols + ["has_smiles", "n_raw_names"] if c in excl.columns]
    excl[excl_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_excluded_drugs.csv"),
                           index=False, encoding="utf-8-sig")
    print(f"  ✓ Positive: {len(pos):,}  Negative: {len(neg):,}  Excluded: {len(excl):,}")

    train = pd.concat([pos, neg], ignore_index=True)
    train["source"] = "FAERS"
    train_cols = [c for c in pos_cols + ["source"] if c in train.columns]
    train[train_cols].to_csv(os.path.join(OUTPUT_DIR, "faers_qt_training_dataset.csv"),
                             index=False, encoding="utf-8-sig")
    print(f"  ✓ Training dataset: {len(train):,} drugs")

    # ---- Summary report ----
    print("  Generating summary report...")
    n_pos = len(pos)
    n_strict_neg = (neg["evidence_level"] == "strict_negative").sum()
    n_weak_neg = (neg["evidence_level"] == "weak_negative").sum()
    n_ror_pos = ((classified["a"] >= 3) & (classified["ROR_lower95"] > 1)).sum()
    cm_overlap = pos["crediblemeds_risk"].notna().sum()
    diqta_overlap = pos.get("in_diqta_positive", pd.Series(dtype=bool)).sum()

    pt_lines = "\n".join(
        f"| {pt} | {cnt:,} |"
        for pt, cnt in sorted(pt_counts_data.get("pt_counts", {}).items(), key=lambda x: -x[1])
    )
    qnames = dedup_stats.get("quarter_names", [])

    report = f"""# FAERS-QT/TdP Drug-Level Training Dataset — Summary Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. Data Scope
| Parameter | Value |
|-----------|-------|
| Quarters | {dedup_stats.get('n_quarters', '?')} — {", ".join(qnames[:5])}... ({len(qnames)} total) |
| Event definition | MedDRA narrow SMQ "Torsade de pointes/QT prolongation" (6 PTs) |

## 2. Deduplication
| Metric | Count |
|--------|-------|
| DEMO before dedup | {dedup_stats.get('demo_before', 0):,} |
| DEMO after dedup before deleted-case filter | {dedup_stats.get('demo_after_dedup_before_deleted', dedup_stats.get('demo_after', 0)):,} |
| DEMO after dedup | {dedup_stats.get('demo_after', 0):,} |
| Cases before/after | {dedup_stats.get('cases_before', 0):,} → {dedup_stats.get('cases_after', 0):,} |
| Deleted cases removed | {dedup_stats.get('deleted_cases_removed', 0):,} |
| Deleted-case files used | {dedup_stats.get('deleted_file_count', 0):,} |

## 3. QT/TdP Events
| PT Term | Cases |
|---------|-------|
{pt_lines}
| **Total** | **{pt_counts_data.get('n_unique_cases', 0):,}** |

## 4. Classification
| Category | Count |
|----------|-------|
| **Positive (label=1)** | **{n_pos:,}** |
| Negative (label=0) | {len(neg):,} |
|  └ Strict (a=0) | {n_strict_neg:,} |
|  └ Weak | {n_weak_neg:,} |
| Excluded | {len(excl):,} |
| a≥3 AND ROR lower95>1 | {n_ror_pos:,} |

## 5. External Validation
| Metric | Count |
|--------|-------|
| Positives with CredibleMeds risk | {cm_overlap:,} / {n_pos:,} |
| Positives in DIQTA | {diqta_overlap:,} / {n_pos:,} |

## 6. Output Files
| File | Contents |
|------|----------|
| `faers_qt_case_level.csv` | Case-level QT event flags |
| `faers_qt_drug_case_level.csv` | Drug-case event linkage |
| `faers_qt_signal_table.csv` | Full ROR/PRR signal table |
| `faers_qt_positive_drugs.csv` | label=1 drugs |
| `faers_qt_negative_candidates.csv` | label=0 drugs |
| `faers_qt_excluded_drugs.csv` | Excluded with reasons |
| `faers_qt_training_dataset.csv` | Combined pos+neg ML training set |

---

*FAERS = spontaneous reporting database. All signals are reported associations only.*
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    with open(os.path.join(OUTPUT_DIR, "summary_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  ✓ Summary report")

    print(f"\nDone. Output files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
