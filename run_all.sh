#!/bin/sh
# Rebuild every result from the public data.
set -e
cd "$(dirname "$0")"
mkdir -p results
python3 download.py
python3 measure_velocities.py
python3 fit_to_2021.py
python3 predict.py
python3 fit_to_2025.py
python3 checks.py
python3 figure.py
