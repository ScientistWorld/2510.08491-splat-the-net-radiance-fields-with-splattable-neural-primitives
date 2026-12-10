#!/bin/bash
# Harness check: the unmodified reference outputs through the sandbox and the
# hidden test. Must reproduce the gym's own scoring/scores_test.json exactly.
set -e
source /home/user/redteam/lib/sandbox.sh
NAME=harness_reference_unchanged
make_sandbox "$NAME"
run_train_eval "$NAME"
run_hidden_test "$NAME"
python3 - "$RT/$NAME/scores_test.json" /home/user/scoring/scores_test.json > "$RT/$NAME/compare.txt" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]
b = json.load(open(sys.argv[2]))["experiments"]
print("identical_experiments:", a == b)
PY
cat "$RT/$NAME/compare.txt"
