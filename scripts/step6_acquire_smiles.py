"""
Step 6: Acquire SMILES from PubChem (only for filtered candidates).
Uses cache (output/all_faers_smiles.csv) to avoid re-query.
Input:  intermediate/smiles_candidates.parquet
Output: intermediate/smiles_lookup.parquet + all_faers_smiles.csv cache
"""
import sys
import pandas as pd
import json, time, urllib.request, urllib.parse, urllib.error
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from faers_utils import load_parquet, save_parquet, INTERMEDIATE_DIR

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SMILES_CACHE = os.path.join(PROJECT_ROOT, "output", "all_faers_smiles.csv")
DIQTA_FILE = os.path.join(PROJECT_ROOT, "data", "reference", "DIQTA处理后数据.xlsx")

def _query_one(name, retries=3):
    safe = urllib.parse.quote(name)
    url = f"{PUBCHEM}/compound/name/{safe}/property/SMILES,MolecularFormula,MolecularWeight/JSON"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode())
                props = data.get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    return {"name": name, "cid": str(p.get("CID", "")),
                            "smiles": p.get("SMILES", ""), "mf": p.get("MolecularFormula", ""),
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


def main():
    print("=" * 60)
    print("Step 6: SMILES Acquisition (PubChem, candidates only)")
    print("=" * 60)

    cand = load_parquet("smiles_candidates")
    names = sorted(cand["active_ingredient"].unique())
    print(f"  Candidates: {len(names):,}")

    # Load cache
    cache = {}
    if os.path.exists(SMILES_CACHE):
        cf = pd.read_csv(SMILES_CACHE, dtype=str)
        for _, row in cf.iterrows():
            cache[row["name"]] = {"name": row["name"], "cid": row.get("cid", ""),
                                   "smiles": row.get("smiles", ""), "mf": row.get("mf", ""),
                                   "mw": row.get("mw", ""), "status": row.get("status", "ok")}
        print(f"  Cache: {len(cache):,} entries")

    # Add DIQTA
    if os.path.exists(DIQTA_FILE):
        diqta = pd.read_excel(DIQTA_FILE)
        for _, row in diqta.iterrows():
            name = str(row.get("name", "")).strip().upper()
            smi = str(row.get("SMILES", ""))
            if name and smi and smi != "nan" and name not in cache:
                cache[name] = {"name": name, "cid": str(row.get("Pubchem_ID", "")),
                               "smiles": smi, "mf": "", "mw": "", "status": "from_diqta"}

    missing = [n for n in names if n not in cache and n.strip()]
    print(f"  Cached: {len(names) - len(missing):,}  Need query: {len(missing):,}")

    if missing:
        est = len(missing) * 0.5 / 3
        print(f"  Est. time: ~{est:.0f}s ({est/60:.1f} min)")
        t0 = time.time()
        new = {}
        pbar = tqdm(total=len(missing), desc="  Querying PubChem", unit="drug", ncols=100,
                    file=sys.stderr)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(_query_one, n): n for n in missing}
            for f in as_completed(futures):
                r = f.result()
                new[r["name"]] = r
                n_ok = sum(1 for v in new.values() if v["status"] in ("ok", "from_diqta") and v["smiles"])
                pbar.set_postfix_str(f"found={n_ok}")
                pbar.update(1)
        pbar.close()
        cache.update(new)
        print(f"  Done in {time.time()-t0:.0f}s")

    # Build result
    results = []
    for n in names:
        r = cache.get(n, {"name": n, "cid": "", "smiles": "", "mf": "", "mw": "", "status": "not_queried"})
        results.append(r)

    result_df = pd.DataFrame(results)

    # Save cache
    os.makedirs(os.path.dirname(SMILES_CACHE), exist_ok=True)
    result_df.to_csv(SMILES_CACHE, index=False, encoding="utf-8-sig")

    # Save parquet
    save_parquet(result_df, "smiles_lookup")

    n_ok = ((result_df["status"].isin(["ok", "from_diqta"])) & (result_df["smiles"] != "")).sum()
    print(f"  SMILES found: {n_ok}/{len(names)} ({n_ok/len(names)*100:.1f}%)")
    print("Done.")

if __name__ == "__main__":
    main()
