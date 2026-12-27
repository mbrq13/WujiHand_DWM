#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src:scripts:outputs/repositories/mjlab_research/src OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl
out=report/v0/build
mkdir -p "$out"
.venv/bin/python scripts/evaluate_crawl.py outputs/crawl/crawl-43-yaw-pilot-base/cpu_best_checkpoint.pt --common-weights --episodes 16 --seed 34043 --output "$out/replay" >"$out/replay.log"
.venv/bin/python -m pytest -q tests/test_crawl.py tests/test_crawl_dwm.py tests/test_support_audit.py tests/test_learning.py tests/test_vector_dmo.py > "$out/tests.log"
