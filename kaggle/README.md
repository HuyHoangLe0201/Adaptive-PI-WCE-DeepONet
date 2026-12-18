# Kaggle GPU Execution Notes (Paper B)

Local CPU workstations should only run unit tests (`pytest`) and Milestone 1 CPU diagnostics (`experiments/run_milestone1_diagnostics.py`).
Multi-seed full-budget runs (`configs/burgers_adaptive.yaml`, `configs/allencahn_enriched.yaml`) should be executed on Kaggle Tesla T4 / P100 GPUs.
