"""
Step 7: Classify drugs as positive / negative / excluded.
Input:  intermediate/ror_results.parquet, drug_agg.parquet, smiles_lookup.parquet
        + crediblemeds.xlsx + DIQTA处理后数据.xlsx (external references)
Output: intermediate/classified.parquet
"""
import sys
import os

import pandas as pd
import numpy as np
from tqdm import tqdm

from faers_utils import load_parquet, save_parquet
from drug_normalizer import is_small_molecule

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_REF_DIR = os.path.join(PROJECT_ROOT, "data", "reference")
CRED_FILE = os.path.join(DATA_REF_DIR, "crediblemeds.xlsx")
DIQTA_FILE = os.path.join(DATA_REF_DIR, "DIQTA处理后数据.xlsx")


def main():
    print("=" * 60)
    print("Step 7: Drug Classification")
    print("=" * 60)

    ror = load_parquet("ror_results")
    drug_agg = load_parquet("drug_agg")
    smiles = load_parquet("smiles_lookup")

    # Merge
    df = ror.merge(drug_agg, on="active_ingredient", how="left")
    smi_map = {}
    for _, row in smiles.iterrows():
        smi_map[row["name"]] = {"cid": row.get("cid", ""), "smiles": row.get("smiles", ""),
                                 "mf": row.get("mf", ""), "mw": row.get("mw", "")}
    for k in ["cid", "smiles", "mf"]:
        df[k] = df["active_ingredient"].map(lambda x: smi_map.get(x, {}).get(k, ""))
    df["mw"] = df["active_ingredient"].map(lambda x: smi_map.get(x, {}).get("mw", ""))
    df["has_smiles"] = df["smiles"].notna() & (df["smiles"] != "") & (df["smiles"] != "nan")
    df["is_small_mol"] = df.apply(
        lambda r: is_small_molecule(r["smiles"], mw=pd.to_numeric(r.get("mw", np.nan), errors="coerce")),
        axis=1
    )

    # ---- Load external references ----
    cm_pos = pd.read_excel(CRED_FILE, sheet_name="阳性")
    diqta = pd.read_excel(DIQTA_FILE)

    cm_risk_map = {}
    cm_known = set()
    for _, row in cm_pos.iterrows():
        name = str(row.get("Generic_Name", "")).strip().upper()
        cat = str(row.get("Category", "")).strip()
        if name:
            cm_known.add(name)
            cm_risk_map[name] = cat

    diqta_pos = set()
    diqta_sev = {}
    for _, row in diqta.iterrows():
        name = str(row.get("name", "")).strip().upper()
        if row.get("label", 0) == 1 and name:
            diqta_pos.add(name)
        sev = row.get("Severity_Score", None)
        if sev is not None and not pd.isna(sev) and name:
            diqta_sev[name] = int(sev)

    def _match_ext(ai, raw_examples=""):
        cands = {ai.upper().strip()}
        if isinstance(raw_examples, str):
            for ex in raw_examples.split("|"):
                cands.add(ex.upper().strip())
        return cands

    tqdm.write("  Matching against CredibleMeds...", file=sys.stderr)
    df["crediblemeds_risk"] = df.apply(lambda r:
        next((cm_risk_map.get(c) or next((v for k, v in cm_risk_map.items() if k in c), None)
              for c in _match_ext(r["active_ingredient"], r.get("drug_raw_examples", ""))
              if c in cm_known), None), axis=1)

    tqdm.write("  Matching against DIQTA...", file=sys.stderr)
    df["in_diqta_positive"] = df.apply(lambda r:
        any(c in diqta_pos for c in _match_ext(r["active_ingredient"], r.get("drug_raw_examples", ""))),
        axis=1)
    df["diqta_severity"] = df["active_ingredient"].map(lambda x: diqta_sev.get(x.upper().strip()))
    df["known_qt_external"] = df["crediblemeds_risk"].notna() | df["in_diqta_positive"]

    # ---- Classification ----
    tqdm.write("  Classifying drugs...", file=sys.stderr)
    def _classify(r):
        can_be_drug = (
            r["has_smiles"] and r["is_small_mol"] and
            not r.get("is_biologic") and not r.get("is_vaccine") and
            not r.get("is_combination") and not r.get("is_ambiguous") and
            not r.get("is_contrast") and not r.get("is_nutritional") and
            not r.get("is_electrolyte_supp")
        )

        # Positive
        if (can_be_drug and r["a"] >= 3 and
            not np.isnan(r.get("ROR_lower95", np.nan)) and r["ROR_lower95"] > 1 and
            not r.get("is_antiarrhythmic") and not r.get("is_electrolyte_perturbing")):
            return ("positive", 1, "high_positive", None)

        # Exclusion reasons
        reasons = []
        if r.get("is_ambiguous"): reasons.append("ambiguous_name")
        if r.get("is_biologic"): reasons.append("biologic")
        if r.get("is_vaccine"): reasons.append("vaccine")
        if r.get("is_contrast"): reasons.append("contrast_agent")
        if r.get("is_nutritional"): reasons.append("nutritional_supplement")
        if r.get("is_combination"): reasons.append("combination_drug")
        if r.get("is_electrolyte_supp"): reasons.append("electrolyte_supplement")
        if r.get("is_electrolyte_perturbing"): reasons.append("electrolyte_perturbing")
        if r.get("is_antiarrhythmic"): reasons.append("antiarrhythmic_confounded")
        if r.get("is_rescue"): reasons.append("rescue_emergency_drug")
        if not r["has_smiles"]: reasons.append("no_smiles")
        if r["has_smiles"] and not r["is_small_mol"]: reasons.append("not_small_molecule")
        if reasons:
            if r["a"] >= 3 and not np.isnan(r.get("ROR_lower95", np.nan)) and r["ROR_lower95"] > 1:
                return ("excluded", None, "exclude_confounded_signal", ";".join(reasons))
            return ("excluded", None, "exclude_ineligible", ";".join(reasons))

        # Negative blockers
        nb = []
        if r.get("total_ps_cases", 0) < 100: nb.append("low_total_cases")
        if r.get("known_qt_external"): nb.append("known_qt_risk_external")
        if nb:
            return ("excluded", None, "exclude_not_eligible_negative", ";".join(nb))

        if r["a"] == 0:
            return ("negative", 0, "strict_negative", None)
        if r["a"] < 3 and (np.isnan(r.get("ROR_lower95", np.nan)) or r["ROR_lower95"] <= 1):
            return ("negative", 0, "weak_negative", None)

        return ("excluded", None, "exclude_borderline", "borderline_signal")

    tqdm.pandas(desc="  Classifying", ncols=100, file=sys.stderr)
    results = df.progress_apply(_classify, axis=1, result_type="expand")
    df["category"] = results[0]
    df["label_faers_qt"] = results[1]
    df["evidence_level"] = results[2]
    df["exclude_reason"] = results[3]

    for cat in ["positive", "negative", "excluded"]:
        print(f"  {cat}: {(df['category']==cat).sum():,}")

    for lvl in ["high_positive", "strict_negative", "weak_negative",
                 "exclude_confounded_signal", "exclude_ineligible",
                 "exclude_not_eligible_negative", "exclude_borderline"]:
        n = (df["evidence_level"] == lvl).sum()
        if n: print(f"    {lvl}: {n:,}")

    save_parquet(df, "classified")
    print("Done.")

if __name__ == "__main__":
    main()
