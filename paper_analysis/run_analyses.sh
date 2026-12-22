#!/usr/bin/env bash
# Reproduce every table and figure of the paper (see README.md in this folder).
# Requires the tool's pipeline to have been run once (bash run_all.sh 1 in the
# repository root).  Outputs: ./output/ or $PAPER_ANALYSIS_OUT.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"                                   # paper_analysis/
PY="$(cd .. && python3 -c 'import paths; print(paths.PYTHON_ENV)')"     # the tool's environment

"$PY" cluster_statistics.py
"$PY" cluster_statistics.py --primary
"$PY" embed_variants.py
"$PY" compare_variants.py
"$PY" texture_controls.py
"$PY" size_free_comparison.py --embed-only   # embeddings and tests in separate
"$PY" size_free_comparison.py                # processes (avoids a thread deadlock)
"$PY" size_free_followup.py --embed-only     # post-hoc native-pixel-size variant
"$PY" size_free_followup.py
"$PY" registration_error.py
"$PY" spot_offset_check.py           # spot-to-image offsets before/after correction
"$PY" registration_inspection.py     # visual check sheets (verdicts filled in by hand)
"$PY" registration_inspection.py --summarize  # tally the recorded verdicts
"$PY" make_fig_overview.py
"$PY" make_fig_align.py
"$PY" make_fig_clusters.py
"$PY" make_fig_morphometrics.py
"$PY" make_tables.py
# Optional, runs the whole pipeline again in a throwaway workspace:
# "$PY" perf_benchmark.py

echo "done -> ${PAPER_ANALYSIS_OUT:-output}/"
