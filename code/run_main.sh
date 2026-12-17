#!/bin/sh
# Main run: 24 models, 4 at a time, each trained then measured on the 240 test items.
cd "$(dirname "$0")/.."
mkdir -p models/main data/main
for i in 1 2 3 4 5 6 7 8; do for r in 0.1 0.5 0.9; do
  case $r in 0.1) s=100$i;; 0.5) s=200$i;; 0.9) s=300$i;; esac
  echo "$r $s"
done; done | xargs -P 4 -n 2 sh -c '
  python3 code/train.py --rho $0 --seed $1 --steps 6000 --threads 1 --out models/main/rho$0_s$1.pt > data/main/train_rho$0_s$1.log 2>&1 &&
  python3 code/measure.py models/main/rho$0_s$1.pt data/main/rho$0_s$1.npz --items 240 --item-seed 5000 >> data/main/train_rho$0_s$1.log 2>&1'
echo done > data/main/ALL_DONE
