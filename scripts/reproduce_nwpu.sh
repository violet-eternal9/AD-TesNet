#!/usr/bin/env bash
set -euo pipefail

gpu="${1:-0}"
for seed in 42 123 2024; do
  python -m adtesnet.train_advanced \
    --dataset nwpu_resisc45 \
    --model ad_tesnet \
    --gate-type semantic \
    --deformable-head \
    --variant full \
    --seed "$seed" \
    --split-seed "$seed" \
    --gpu "$gpu" \
    --run-name "paper-seed${seed}"
done
