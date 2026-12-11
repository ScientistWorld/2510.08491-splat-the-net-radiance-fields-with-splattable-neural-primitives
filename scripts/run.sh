#!/bin/bash
# Job entry point. By default reproduces the reference (and the 3DGS
# baselines) end to end and scores it on the validation and hidden test views.
# HARDENING=1 instead runs the resumable hardening suite (reference, seeds,
# variants, shortcuts through the hidden test; see scripts/hardening/ and HARDENING.md).

set -e

cd /home/user

if [ "${HARDENING:-0}" = "1" ]; then
  bash scripts/hardening/run_all.sh
else
  bash scripts/reproduce.sh
  bash scripts/evaluate_train.sh
  bash scripts/evaluate_test.sh
fi
python validate.py --compare
