#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== LeanCOCONUT pipeline ==="
python3 verify_setup.py
python3 -m src.data --download --prepare --verify
python3 -m src.model --test
python3 -m src.verifier
python3 -m src.train --all-stages --epochs 2
python3 -m src.eval --compare --fast
python3 -m src.analysis --diversity-gap --entropy-lens
python3 demo.py
echo "Done. See results/main_table.json"
