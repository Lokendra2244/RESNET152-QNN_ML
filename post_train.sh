#!/bin/bash
# Waits for run_all.sh, then runs the comparison and the (clean-GPU) profiler.
source ~/qnn-env/bin/activate
cd "$(dirname "$0")"
mkdir -p results
until grep -q "ALL DONE" runs/run_all.log || ! pgrep -f run_all.sh >/dev/null; do sleep 20; done
grep -q "ALL DONE" runs/run_all.log || { echo "run_all.sh exited WITHOUT 'ALL DONE'"; }
echo "=== training finished $(date)"
for f in runs/*_s*.log; do grep -q "^TEST" "$f" && echo "ok   $f" || echo "FAIL $f"; done
python compare.py --runs runs --out results/compare > results/compare.log 2>&1 && echo "compare ok" || echo "compare FAILED"
# profiling must not share the GPU with anyone else's compute job
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
echo "=== profiling start $(date)"
python profile_hybrid.py --out results/profile_3050 > results/profile.log 2>&1 && echo "profile ok" || echo "profile FAILED"
echo "=== all done $(date)"
