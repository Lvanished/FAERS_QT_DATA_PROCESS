#!/usr/bin/env python3
"""
=============================================================================
FAERS-QT/TdP Pipeline — Master Runner
=============================================================================
Runs the complete 8-step modular pipeline in sequence.

Usage:
  python scripts/run_pipeline.py              # Run all steps
  python scripts/run_pipeline.py --step 1     # Run only step 1
  python scripts/run_pipeline.py --from 4     # Resume from step 4
  python scripts/run_pipeline.py --dry-run    # Show what would run
=============================================================================
"""
import os
import sys
import time
import argparse
from datetime import datetime
from tqdm import tqdm

# Ensure scripts/ is on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

STEPS = [
    (1, "step1_load_dedup",     "Data Loading & Deduplication"),
    (2, "step2_screen_qt",      "QT/TdP Event Screening"),
    (3, "step3_drug_exposure",  "Drug Exposure Processing"),
    (4, "step4_compute_ror",    "Disproportionality Analysis (ROR/PRR)"),
    (5, "step5_filter_smiles",  "SMILES Candidate Filtering"),
    (6, "step6_acquire_smiles", "SMILES Acquisition (PubChem)"),
    (7, "step7_classify",       "Drug Classification"),
    (8, "step8_generate_outputs","Output Generation"),
]


def run_step(step_num, module_name, description):
    """Run a single pipeline step."""
    print(f"\n{'─' * 60}")
    print(f"  ▶ Step {step_num}: {description}")
    print(f"{'─' * 60}")
    t0 = time.time()

    try:
        mod = __import__(module_name)
        mod.main()
        elapsed = time.time() - t0
        print(f"  ✓ Step {step_num} completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  ✗ Step {step_num} FAILED after {elapsed:.0f}s: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="FAERS-QT/TdP Pipeline Master Runner",
    )
    parser.add_argument("--step", type=int, choices=range(1, 9),
                        help="Run only a specific step")
    parser.add_argument("--from", dest="from_step", type=int, choices=range(1, 9),
                        help="Resume pipeline from a specific step")
    parser.add_argument("--dry-run", action="store_true",
                        help="List steps without executing")

    args = parser.parse_args()

    banner = "=" * 60
    print(banner)
    print("  FAERS-QT/TdP Pharmacovigilance Pipeline")
    print(banner)
    print(f"  Project: {PROJECT_ROOT}")
    print(f"  Start:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    if args.dry_run:
        print("  Pipeline steps:")
        for num, mod, desc in STEPS:
            print(f"    {num}. {mod:<25s} — {desc}")
        return

    # Determine which steps to run
    if args.step:
        _, mod, desc = STEPS[args.step - 1]
        run_step(args.step, mod, desc)
    else:
        start_idx = (args.from_step or 1) - 1
        active_steps = STEPS[start_idx:]
        t_total = time.time()
        success_count = 0

        # Overall pipeline progress bar
        pbar = tqdm(active_steps, desc="Pipeline progress", unit="step", ncols=100,
                    file=sys.stderr)
        for num, mod, desc in pbar:
            pbar.set_postfix_str(f"Running Step {num}: {desc}")
            if run_step(num, mod, desc):
                success_count += 1
            else:
                print(f"\n  Pipeline halted at Step {num}.")
                pbar.close()
                break

        total_elapsed = time.time() - t_total
        print(f"\n{banner}")
        print(f"  Pipeline finished: {success_count}/{len(active_steps)} steps"
              f" in {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
        print(f"  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(banner)


if __name__ == "__main__":
    main()
