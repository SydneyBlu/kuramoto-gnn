#!/bin/bash
# Runs the 10 comparison runs one process at a time.
cd "$(dirname "$0")/.."
SRC=$HOME/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach/src
PY=$HOME/pytorch_geometric/.venv/bin/python
for run in $(seq 0 9); do
    extra=--skip_numerics
    [ "$run" = 0 ] && extra=
    /usr/bin/time -f "peak RSS %M KB, wall %e s" \
        $PY -W ignore -u compare_official.py --official_src "$SRC" --threads 4 \
        --first_run "$run" --runs 1 $extra > "results/run$run.log" 2>&1
    echo "run $run exit $?" >> results/status.txt
done
echo done >> results/status.txt
