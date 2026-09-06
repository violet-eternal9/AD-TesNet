#!/usr/bin/env bash
set -euo pipefail

gpu="${1:-0}"
for seed in 42 123 2024; do
  common=(--dataset nwpu_resisc45 --model ad_tesnet --variant full --seed "$seed" --split-seed "$seed" --gpu "$gpu")
  python -m adtesnet.train_advanced "${common[@]}" --gate-type none --no-deformable-head --run-name "no-no-seed${seed}"
  python -m adtesnet.train_advanced "${common[@]}" --gate-type semantic --no-deformable-head --run-name "sg-only-seed${seed}"
  python -m adtesnet.train_advanced "${common[@]}" --gate-type none --deformable-head --run-name "deform-only-seed${seed}"
  python -m adtesnet.train_advanced "${common[@]}" --gate-type semantic --deformable-head --run-name "full-seed${seed}"
done
