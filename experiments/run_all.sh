#!/usr/bin/env bash
# Reproduce the whole study. Each step skips work that is already done.
#   bash experiments/run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

# E1 + E3: 2 architectures x 3 training variants x 3 seeds = 18 models.
for seed in 0 1 2; do
  for arch in smallcnn resnet18; do
    for aug in none colorjitter stain; do
      $PY train.py --arch "$arch" --aug "$aug" --seed "$seed"
    done
  done
done

$PY sweep.py          # E2 (and E3 sweeps): every model over the full shift grid
$PY foundation.py     # extension: frozen Phikon + linear probes, swept over the same grid
$PY calibration.py    # E5: ECE under shift, with and without temperature scaling
$PY gradcam.py        # E4: Grad-CAM panels and stability statistics
$PY real_shift.py     # E7: Kather 2016 + NONORM real stain variation
$PY summarize.py      # tables + hypothesis verdicts -> results/RESULTS.md
$PY make_figures.py   # all figures -> results/figures/
