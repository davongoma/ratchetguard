#!/usr/bin/env bash
set -euo pipefail
echo "=== RatchetGuard-FL (MRD-Guard) Reproducibility Pipeline ==="
echo "1. Ensure TON_IoT.zip and WUSTL-EHMS-2020.zip are placed where run_experiments_v3.py expects them."
python3 run_experiments_v3.py
python3 generate_figures.py
python3 build_manuscript.py
echo "Done. Outputs saved to exp_results_v3/, figs/, and RatchetGuard_FL_IEEE_IoTJ_Manuscript.docx."
