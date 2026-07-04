# FAERS-QT/TdP Pharmacovigilance Pipeline

This project builds a FAERS-based QT prolongation / Torsade de Pointes
pharmacovigilance signal table and drug-level training dataset.

FAERS is a spontaneous adverse-event reporting system. Results are reporting
association signals only; they are not causal risk estimates and cannot be used
to calculate incidence.

## Active Pipeline

Use the modular runner as the only current entrypoint:

```bash
python scripts/run_pipeline.py
```

Useful variants:

```bash
python scripts/run_pipeline.py --dry-run
python scripts/run_pipeline.py --step 1
python scripts/run_pipeline.py --from 4
```

The pipeline steps are:

1. `step1_load_dedup.py`: load FAERS ASCII files, deduplicate DEMO by `caseid`,
   apply FDA deleted-case files when present, and filter downstream tables.
2. `step2_screen_qt.py`: screen MedDRA QT/TdP event terms.
3. `step3_drug_exposure.py`: normalize PS drug exposure.
4. `step4_compute_ror.py`: compute 2x2 tables, ROR, PRR, and sensitivity sets.
5. `step5_filter_smiles.py`: select SMILES lookup candidates.
6. `step6_acquire_smiles.py`: acquire/cache PubChem and reference SMILES.
7. `step7_classify.py`: classify positive, negative, and excluded drugs.
8. `step8_generate_outputs.py`: write CSV outputs and `summary_report.md`.

## Archived Entrypoints

Older all-in-one/root-level scripts were moved to `scripts/archive/` and are
kept only for reference:

- `scripts/archive/faers_qt_screening.py`
- `scripts/archive/build_qt_training_dataset.py`
- `scripts/archive/run_all.py`
- `scripts/archive/run_from_step2.py`

Do not use archived scripts for new analyses unless intentionally comparing
against old behavior.

## Data Layout

```text
data/raw/          FAERS ASCII quarterly folders
data/reference/    CredibleMeds and DIQTA reference files
intermediate/      parquet and JSON intermediate outputs
output/            final CSVs, reports, and run logs
scripts/           active modular pipeline scripts
scripts/archive/   deprecated/legacy entrypoints
```

## Key Outputs

- `output/faers_qt_case_level.csv`
- `output/faers_qt_drug_case_level.csv`
- `output/faers_qt_signal_table.csv`
- `output/faers_qt_positive_drugs.csv`
- `output/faers_qt_negative_candidates.csv`
- `output/faers_qt_excluded_drugs.csv`
- `output/faers_qt_training_dataset.csv`
- `output/summary_report.md`

## References

- FDA FAERS Quarterly Data:
  https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html
- CredibleMeds: https://www.crediblemeds.org/
- MedDRA: https://www.meddra.org/
- PubChem: https://pubchem.ncbi.nlm.nih.gov/
