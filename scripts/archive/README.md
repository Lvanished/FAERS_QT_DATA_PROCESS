# Archived Pipeline Entrypoints

These files are retained for reference only. The active pipeline entrypoint is:

```bash
python scripts/run_pipeline.py
```

Archived files:

- `faers_qt_screening.py`: older standalone screening workflow.
- `build_qt_training_dataset.py`: older all-in-one training dataset builder.
- `run_all.py`: older root-level runner.
- `run_from_step2.py`: older root-level resume runner.

Use the modular `step1` through `step8` scripts through `scripts/run_pipeline.py`
for current analyses.
