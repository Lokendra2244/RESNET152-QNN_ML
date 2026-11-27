#!/bin/bash
# Full experiment: 3 seeds x {classical, hybrid (8q GPU sim), hybrid-ctrl (classical 8x8)}.
# Hybrid runs for seed s start in the background as soon as classical seed s finishes.
source ~/qnn-env/bin/activate
cd "$(dirname "$0")"
EPOCHS=${EPOCHS:-60}
for s in 42 43 44; do
  python train.py --model classical --seed $s --epochs $EPOCHS --out runs/classical_s$s > runs/classical_s$s.log 2>&1
  python train.py --model hybrid --middle torch     --backbone runs/classical_s$s/best.pth --seed $s --epochs $EPOCHS --workers 6 --out runs/hybrid_s$s > runs/hybrid_s$s.log 2>&1 &
  python train.py --model hybrid --middle classical --backbone runs/classical_s$s/best.pth --seed $s --epochs $EPOCHS --workers 6 --out runs/hctrl_s$s  > runs/hctrl_s$s.log  2>&1 &
done
wait
echo ALL DONE
