#!/bin/bash
# Job entry point. Reproduces the reference end to end and scores it.
# HARDENING=1 additionally runs the hardening checks (seeds, variants,
# shortcuts through the hidden test; see scripts/hardening/).

set -e

cd /home/user

if [ "${HARDENING:-1}" = "1" ]; then
  bash scripts/hardening/run_all.sh
else
  bash scripts/reproduce.sh
  bash scripts/evaluate_train.sh
  bash scripts/evaluate_test.sh
fi
python validate.py --compare
