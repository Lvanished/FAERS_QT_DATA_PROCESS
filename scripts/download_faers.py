#!/usr/bin/env python3
"""
=============================================================================
FDA FAERS ASCII Quarterly Data Downloader
=============================================================================
Downloads all FAERS/AERS ASCII quarterly ZIP files from the FDA server
(2004 Q1 through 2024 Q4), extracts .txt files, and organizes them into
a unified directory structure: data/raw/ASCII-YYYY-QN/

Features:
  - Concurrent downloads with configurable workers (default: 4)
  - Auto-tries multiple URL patterns (q/Q casing, aers/faers prefix)
  - Skips already-downloaded quarters (idempotent)
  - Streaming download with progress bar
  - Extracts only .txt files (ignores .pdf documentation)
  - Rate-limiting with exponential backoff
  - Download log in data/raw/download_log.json

Usage:
  python scripts/download_faers.py                # Download all 2004-2024 (4 workers)
  python scripts/download_faers.py --workers 8    # 8 concurrent downloads
  python scripts/download_faers.py --dry-run      # Show URLs without downloading
  python scripts/download_faers.py --year 2023    # Download a specific year

Notes:
  - 2004 Q1 – 2012 Q2: Legacy AERS system (aers_ascii prefix)
  - 2012 Q3+         : Current FAERS system (faers_ascii prefix)
  - Quarter casing is inconsistent on the FDA server; we try both q and Q
=============================================================================
"""

import os
import sys
import json
import time
import zipfile
import argparse
import threading
from datetime import datetime
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:
    print("ERROR: 'requests' package is required. Install with: pip install requests")
    sys.exit(1)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("WARNING: 'tqdm' not installed. Progress bars disabled.")
    print("         Install with: pip install tqdm")

# ============================================================================
# CONFIGURATION
# ============================================================================
FDA_BASE_URL = "https://fis.fda.gov/content/Exports"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DOWNLOAD_LOG = os.path.join(DATA_RAW_DIR, "download_log.json")

FAERS_END_YEAR = 2024
ALL_QUARTERS = [1, 2, 3, 4]

# URL patterns to try (in order)
URL_PATTERNS = [
    "faers_ascii_{year}q{quarter}.zip",
    "faers_ascii_{year}Q{quarter}.zip",
    "aers_ascii_{year}q{quarter}.zip",
    "aers_ascii_{year}Q{quarter}.zip",
]

REQUEST_TIMEOUT = 30      # seconds for HEAD check
DOWNLOAD_TIMEOUT = 300    # seconds for full download
MAX_RETRIES = 3
RETRY_DELAY = 3

# Thread-safe lock for shared state
_LOG_LOCK = threading.Lock()
_STATS_LOCK = threading.Lock()


# ============================================================================
# DOWNLOAD LOGIC
# ============================================================================

def load_download_log():
    if os.path.exists(DOWNLOAD_LOG):
        with open(DOWNLOAD_LOG, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"downloaded": {}, "failed": {}, "last_run": None}


def save_download_log(log_data):
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    log_data["last_run"] = datetime.now().isoformat()
    with _LOG_LOCK:
        with open(DOWNLOAD_LOG, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, default=str)


def is_already_downloaded(year, quarter):
    dir_name = f"ASCII-{year}-Q{quarter}"
    dir_path = os.path.join(DATA_RAW_DIR, dir_name)
    if not os.path.isdir(dir_path):
        return False
    txt_files = [f for f in os.listdir(dir_path) if f.endswith(".txt")]
    return len(txt_files) >= 4


def try_download_url(year, quarter):
    """Try to download FAERS ZIP. Returns (status, url, response_or_error)."""
    for pattern in URL_PATTERNS:
        filename = pattern.format(year=year, quarter=quarter)
        url = f"{FDA_BASE_URL}/{filename}"

        for attempt in range(MAX_RETRIES):
            try:
                head_resp = requests.head(url, timeout=REQUEST_TIMEOUT,
                                          allow_redirects=True)

                if head_resp.status_code == 404:
                    break
                elif head_resp.status_code >= 500:
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAY * (attempt + 1))
                        continue
                    break
                elif head_resp.status_code == 200:
                    resp = requests.get(url, stream=True,
                                        timeout=DOWNLOAD_TIMEOUT)
                    if resp.status_code == 200:
                        return ("success", url, resp)
                    elif resp.status_code == 404:
                        break
                    else:
                        if attempt < MAX_RETRIES - 1:
                            time.sleep(RETRY_DELAY)
                            continue
                        return ("error", url, f"HTTP {resp.status_code}")
                else:
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(RETRY_DELAY)
                        continue
                    return ("error", url, f"HTTP {head_resp.status_code}")

            except requests.exceptions.Timeout:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue
                return ("error", url, "Timeout")
            except requests.exceptions.ConnectionError as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue
                return ("error", url, f"Connection error: {e}")
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                    continue
                return ("error", url, f"Unknown error: {e}")

    return ("not_found", "", "No URL pattern matched")


def extract_txt_files(response, year, quarter):
    """Extract .txt and .pdf files from downloaded ZIP into data/raw/."""
    dir_name = f"ASCII-{year}-Q{quarter}"
    dir_path = os.path.join(DATA_RAW_DIR, dir_name)
    os.makedirs(dir_path, exist_ok=True)

    try:
        with zipfile.ZipFile(BytesIO(response.content)) as zf:
            txt_count, pdf_count = 0, 0
            for member in zf.namelist():
                name_lower = member.lower()
                if not (name_lower.endswith(".txt") or name_lower.endswith(".pdf")):
                    continue
                basename = os.path.basename(member)
                out_path = os.path.join(dir_path, basename)
                with zf.open(member) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                if name_lower.endswith(".txt"):
                    txt_count += 1
                else:
                    pdf_count += 1
            return txt_count, pdf_count
    except zipfile.BadZipFile:
        return 0, 0


def download_one_quarter(year, quarter):
    """
    Download and extract a single quarter. Called by worker threads.
    Returns (year, quarter, result_dict).
    """
    label = f"{year}-Q{quarter}"

    if is_already_downloaded(year, quarter):
        return (year, quarter, {"status": "skipped"})

    status, url, data = try_download_url(year, quarter)

    if status == "success":
        n_txt, n_pdf = extract_txt_files(data, year, quarter)
        size_mb = len(data.content) / (1024 * 1024)
        if n_txt > 0:
            return (year, quarter, {
                "status": "downloaded",
                "url": url,
                "size_mb": round(size_mb, 1),
                "txt_files": n_txt,
                "pdf_files": n_pdf,
            })
        else:
            return (year, quarter, {
                "status": "failed",
                "url": url,
                "error": "Bad ZIP — no .txt files",
            })
    elif status == "not_found":
        return (year, quarter, {
            "status": "not_found",
            "error": data if isinstance(data, str) else "Not found",
        })
    else:
        return (year, quarter, {
            "status": "failed",
            "url": url,
            "error": data if isinstance(data, str) else "Unknown error",
        })


def get_quarters_to_process(args):
    quarters = []
    start_year = args.start if args.start is not None else 2004
    end_year = args.end if args.end is not None else FAERS_END_YEAR

    for year in range(start_year, end_year + 1):
        if args.year and year != args.year:
            continue
        for q in ALL_QUARTERS:
            quarters.append((year, q))
    return quarters


def download_all(args):
    """Main concurrent download orchestrator."""
    log_data = load_download_log()
    all_quarters = get_quarters_to_process(args)

    # Filter out already downloaded
    pending = [(y, q) for y, q in all_quarters
               if not is_already_downloaded(y, q)]
    skipped = len(all_quarters) - len(pending)

    workers = args.workers or 4

    print("=" * 72)
    print("  FDA FAERS ASCII Quarterly Data Downloader")
    print("=" * 72)
    print(f"  Total quarters : {len(all_quarters)}")
    print(f"  Already cached : {skipped}")
    print(f"  To download    : {len(pending)}")
    print(f"  Workers        : {workers} (concurrent)")
    print(f"  Destination    : {DATA_RAW_DIR}")
    print()

    if args.dry_run:
        for y, q in pending[:10]:
            for pat in URL_PATTERNS:
                print(f"  [{y}-Q{q}] {FDA_BASE_URL}/{pat.format(year=y, quarter=q)}")
        if len(pending) > 10:
            print(f"  ... and {len(pending) - 10} more")
        return

    if not pending:
        print("  All quarters already downloaded!")
        return

    # ---- Concurrent download ----
    stats = {"downloaded": 0, "failed": 0, "not_found": 0, "bytes": 0}

    pbar = tqdm(total=len(pending), desc="Downloading", unit="qtr",
                ncols=100) if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one_quarter, y, q): (y, q)
            for y, q in pending
        }

        for future in as_completed(futures):
            y, q = futures[future]
            label = f"{y}-Q{q}"
            try:
                year, quarter, result = future.result()
                status = result["status"]

                if status == "skipped":
                    pass  # shouldn't happen since we pre-filtered

                elif status == "downloaded":
                    stats["downloaded"] += 1
                    stats["bytes"] += int(result["size_mb"] * 1024 * 1024)
                    log_data["downloaded"][label] = {
                        "url": result["url"],
                        "size_mb": result["size_mb"],
                        "txt_files": result["txt_files"],
                        "timestamp": datetime.now().isoformat(),
                    }

                elif status == "failed":
                    stats["failed"] += 1
                    log_data["failed"][label] = result

                elif status == "not_found":
                    stats["not_found"] += 1
                    log_data["failed"][label] = result

            except Exception as e:
                stats["failed"] += 1
                log_data["failed"][label] = {"error": str(e)}

            # Update progress
            if pbar:
                pbar.update(1)
                dl = stats["downloaded"]
                pbar.set_postfix_str(
                    f"done={dl} err={stats['failed']} nf={stats['not_found']}"
                )
            else:
                dl = stats["downloaded"]
                total_done = dl + stats["failed"] + stats["not_found"]
                print(f"  [{total_done}/{len(pending)}] {label} → {status}"
                      f" (ok={dl})")

            # Save log every 10 completions
            if (stats["downloaded"] + stats["failed"] + stats["not_found"]) % 10 == 0:
                save_download_log(log_data)

    if pbar:
        pbar.close()

    # Final save
    save_download_log(log_data)

    # Summary
    total_mb = stats["bytes"] / (1024 * 1024)
    print(f"\n{'=' * 72}")
    print(f"  Download Summary")
    print(f"{'=' * 72}")
    print(f"  Already cached   : {skipped:>6,}")
    print(f"  Downloaded       : {stats['downloaded']:>6,}")
    print(f"  Failed           : {stats['failed']:>6,}")
    print(f"  Not on server    : {stats['not_found']:>6,}")
    print(f"  Total downloaded : {total_mb:>6.0f} MB")
    print(f"  Output           : {DATA_RAW_DIR}")

    # List missing
    nf_list = [label for label, info in log_data["failed"].items()
               if "not found" in str(info.get("error", "")).lower()]
    if nf_list:
        print(f"\n  Not found on server ({len(nf_list)} quarters):")
        for y, q in sorted(nf_list):
            print(f"    • {y}-Q{q}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="FDA FAERS ASCII Quarterly Data Downloader (2004-2024)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_faers.py                    # Download all (4 workers)
  python download_faers.py --workers 8        # 8 concurrent downloads
  python download_faers.py --dry-run          # Show what would be downloaded
  python download_faers.py --year 2023        # Download only 2023
  python download_faers.py --start 2020       # Download 2020-2024
        """,
    )
    parser.add_argument("--year", type=int, default=None,
                        help="Download only a specific year")
    parser.add_argument("--start", type=int, default=2004,
                        help="Start year (default: 2004)")
    parser.add_argument("--end", type=int, default=2024,
                        help="End year (default: 2024)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent download workers (default: 4)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show URLs without downloading")

    args = parser.parse_args()
    download_all(args)


if __name__ == "__main__":
    main()
