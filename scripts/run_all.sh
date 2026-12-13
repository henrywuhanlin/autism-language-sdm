#!/bin/bash
# Results, tables and figures from the SDM-PSI maps, in dependency order. Run from the repository root after
# scripts/run_sdm.sh.
#
# Usage: bash scripts/run_all.sh            (PYTHON=<interpreter> to use another Python)
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python}
HERE="$(cd "$(dirname "$0")" && pwd)"
for s in sdm_report sdm_level_maps ms_results ms_study_table ms_text_numbers ms_level_check ms_tables ms_prisma \
         ms_figures ms_surfaces ms_composite_figures ms_funnels; do
    echo "== $s"
    "$PY" "$HERE/$s.py"
done
