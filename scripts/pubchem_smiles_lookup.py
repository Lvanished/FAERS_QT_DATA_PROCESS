"""
Concurrent PubChem SMILES lookup for Layer 1 high_qt drugs.
Uses name→property single-step query, 3 workers, retry on 503.
"""
import json, time, csv, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

def load_drugs(path):
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

def query_smiles(name: str, retries: int = 3) -> dict:
    """Single-step: name → SMILES + metadata."""
    safe = urllib.parse.quote(name)
    url = f"{BASE}/compound/name/{safe}/property/SMILES,MolecularFormula,MolecularWeight,IUPACName/JSON"

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode())
                props = data.get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    return {
                        "name": name,
                        "cid": str(p.get("CID", "")),
                        "smiles": p.get("SMILES", ""),
                        "mf": p.get("MolecularFormula", ""),
                        "mw": p.get("MolecularWeight", ""),
                        "iupac": p.get("IUPACName", ""),
                        "status": "ok",
                    }
                return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "iupac": "", "status": "no_match"}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "iupac": "", "status": "not_found"}
            if e.code in (503, 429):  # rate limit or service unavailable
                time.sleep(2 * (attempt + 1))
                continue
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "iupac": "", "status": f"HTTP_{e.code}"}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "iupac": "", "status": f"ERR_{type(e).__name__}"}

    return {"name": name, "cid": "", "smiles": "", "mf": "", "mw": "", "iupac": "", "status": "max_retries"}

def main():
    import os
    _output_dir = os.path.join(os.path.dirname(__file__), "..", "output")
    drugs = load_drugs(os.path.join(_output_dir, "layer1_drugs.txt"))
    print(f"Drugs to query: {len(drugs)}")
    print(f"Workers: 3 concurrent\n")

    results = {}
    n_ok, n_no = 0, 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(query_smiles, d): d for d in drugs}
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            results[r["name"]] = r
            if r["status"] == "ok" and r["smiles"]:
                n_ok += 1
            else:
                n_no += 1
            if i % 50 == 0 or i == len(drugs):
                e = time.time() - t0
                print(f"  [{i:4d}/{len(drugs)}]  SMILES={n_ok}  miss={n_no}  {e:.0f}s elapsed")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s.")
    print(f"SMILES found: {n_ok}/{len(drugs)} ({n_ok/len(drugs)*100:.1f}%)")

    # Ordered output
    ordered = [results.get(d, {"name": d, "smiles": "", "status": "missing"}) for d in drugs]

    with open(os.path.join(_output_dir, "layer1_smiles.json"), "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2, ensure_ascii=False)

    with open(os.path.join(_output_dir, "layer1_smiles.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prod_ai", "cid", "smiles", "molecular_formula", "molecular_weight", "iupac_name", "status"])
        for r in ordered:
            w.writerow([r["name"], r.get("cid",""), r.get("smiles",""),
                        r.get("mf",""), r.get("mw",""), r.get("iupac",""), r["status"]])

    print(f"Saved: {os.path.join(_output_dir, 'layer1_smiles.json')}, {os.path.join(_output_dir, 'layer1_smiles.csv')}\n")

    # Stats
    ok = [r for r in ordered if r["status"] == "ok" and r["smiles"]]
    not_found = [r for r in ordered if r["status"] == "not_found"]
    no_match = [r for r in ordered if r["status"] == "no_match"]
    errors = [r for r in ordered if r["status"] not in ("ok", "not_found", "no_match")]
    print(f"Breakdown:")
    print(f"  With SMILES   : {len(ok)}")
    print(f"  No PubChem hit: {len(not_found)}")
    print(f"  CID but no SMI: {len(no_match)}")
    print(f"  Errors        : {len(errors)}")
    if errors:
        for e in errors[:10]:
            print(f"    {e['name']}: {e['status']}")

if __name__ == "__main__":
    main()
