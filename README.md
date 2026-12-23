# RatchetGuard-FL (MRD-Guard) Reproducibility Package

This archive reproduces all 330 experimental runs, statistical tests, publication figures, and the 7-page IEEE IoT-J `.docx` manuscript for *RatchetGuard-FL: Stateful Post-Quantum Double-Ratchet Authentication and Spectral Discontinuity Defense Against Hijacked-Key Sybil Poisoning in IoT Federated Learning*.

## Contents
- `run_experiments_v3.py` — **Final frozen** 5-seed experimental suite (`S1–S4`, validation-only freezing on WUSTL-EHMS-2020 seed 42).
- `run_experiments.py` (v1) & `run_experiments_v2.py` (v2) — Earlier iterations retained for full scientific auditability (unshifted MAD `D_spec` in v1; permanent-ban accounting in v2).
- `exp_results_v3/` — Complete raw JSON/CSV logs (`all_runs.json`, `summary_metrics.csv`, `stats_tti.json`, `validation_selection.json`, `system_benchmarks.json`).
- `generate_figures.py` & `figs/` — Scripts and rendered 300-dpi PNG / vector PDF figures (`fig1`–`fig4`).
- `build_manuscript.py` — Generates the 7-page IEEE IoT-J `.docx` with native editable OMML equations and live log-bound tables.
- `configs/frozen_config.json` — Frozen hyperparameters, seeds, dataset splits, and architecture parameters.
- `references.bib` — Verified BibTeX bibliography (32 journal articles 2023–2026, 14 IEEE IoT-J).
- `requirements.txt` & `run_all.sh` — Environment lock and end-to-end execution script.

## Environment Disclosure
Executed on Python 3.11.2 / NumPy 2.1.3 / SciPy 1.15.2 (offline Linux VM, 2 CPU cores, 7.8 GiB RAM) without `liboqs`, `torch`, or `sklearn`. Symmetric ratcheting (`SHAKE256`) and keyed SRHT (`FWHT`) were benchmarked locally; ML-KEM-768 and ML-DSA-65 primitive sizes and microcontroller latencies are cited from NIST FIPS 203/204 and published RP2040 hardware studies.

## Quick Start
```bash
pip install -r requirements.txt
bash run_all.sh
```
