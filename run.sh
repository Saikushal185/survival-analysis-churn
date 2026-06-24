#!/usr/bin/env bash
# Generate subscriptions and run Kaplan-Meier, log-rank, and Cox PH.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/survival.py
echo ""
echo "See reports/survival_curves.png and reports/metrics.json"
