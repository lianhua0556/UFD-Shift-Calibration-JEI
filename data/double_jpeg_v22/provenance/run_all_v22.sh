#!/usr/bin/env bash
# One-command runner for Stage C: Setup -> Smoke Test -> Full 42-CSV Run -> Verify -> Paired Bootstrap Analysis
set -euo pipefail

KIT="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK_DIR:-/workspace/jei_v22_double_jpeg}"
export WORK_DIR="$WORK"
mkdir -p "$WORK"

echo "================================================================"
echo " Stage C (v22): Controlled Single- vs. Double-JPEG Experiment"
echo " KIT : $KIT"
echo " WORK: $WORK"
echo "================================================================"

bash "$KIT/01_setup_and_fetch_v22.sh" 2>&1 | tee "$WORK/setup_v22.log"

echo "=== Running Smoke Test (42 CSVs, 2 images/class) ==="
python3 -u "$KIT/02_run_double_jpeg.py" --work-dir "$WORK" --smoke 2>&1 | tee "$WORK/smoke_v22.log"

echo "=== Running Full Matrix (42 CSVs, 120,344 pre-sigmoid logits) ==="
python3 -u "$KIT/02_run_double_jpeg.py" --work-dir "$WORK" 2>&1 | tee "$WORK/full_v22.log"

echo "=== Final Verification ==="
python3 -u "$KIT/02_run_double_jpeg.py" --work-dir "$WORK" --verify-only

echo "=== Running Paired Bootstrap Analysis (2,000 replicates) ==="
python3 -u "$KIT/analyze_double_jpeg.py" \
    --results-dir "$WORK/results" \
    --out-dir "$WORK/analysis" \
    --n-boot 2000 \
    --seed 20261213

echo "================================================================"
echo " DONE! Download these files back to local before terminating:"
echo "   1) $WORK/vastai_v22_double_jpeg_results.tar.gz"
echo "   2) $WORK/analysis/v22_double_jpeg_summary.csv"
echo "   3) $WORK/analysis/v22_double_jpeg_paired_ci.csv"
echo "   4) $WORK/full_v22.log"
echo "================================================================"
